#!/usr/bin/env python3
"""
Fast cluster-based permutation analysis for MNE-TESA paper figures.

This script recomputes the GMFA, topography, and cluster-based permutation
statistics for a single stimulation site (or all subjects) and writes the
same CSV outputs as main.R, so the existing R figure generators can be used
without modification.

It uses Python's h5py for fast HDF5 loading and a vectorised sign-flip
cluster permutation test that is mathematically equivalent to the R version
in "Cluster-based permutation test Fisher z-scores.R".

Usage
-----
    python run_cluster_analysis.py --site PP
    python run_cluster_analysis.py --site DLPFC
    python run_cluster_analysis.py --site FEF
    python run_cluster_analysis.py --all          # all 54 recordings
"""

from __future__ import annotations

import argparse
import gc
import json
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import numpy as np
import pandas as pd
import scipy.io
from scipy.stats import pearsonr, shapiro, t, ttest_1samp, wilcoxon
from statsmodels.stats.multitest import multipletests

# Import the proven I/O and preprocessing helpers from main.py
from main import (
    DATA_ROOT,
    FDR_ALPHA,
    MNE_STEP_FILES,
    N_TIME_POINTS,
    OUTPUT_ROOT,
    SHAPIRO_ALPHA,
    T_MAX_MS,
    T_MIN_MS,
    VOLTS_TO_UVOLTS,
    _decode_cellstr,
    _gmfa,
    _load_hdf5,
    _load_mne,
    _match_channels,
    _prepare_tep,
    _topo,
)

warnings.filterwarnings("ignore", category=RuntimeWarning)

# Cluster test parameters (must match main.R)
CLUSTER_R_MIN = 0.90
CLUSTER_N_PERM = 5000
CLUSTER_ALPHA = 0.05
CLUSTER_SEED = 42


def _resample_linear(x: np.ndarray, num: int) -> np.ndarray:
    """Linear-interpolation downsampling to *num* points (matches R's resample_linear)."""
    if x.shape[0] == num:
        return x
    old_idx = np.arange(x.shape[0])
    new_idx = np.linspace(0, x.shape[0] - 1, num)
    # Support 2-D arrays (time x channels) by interpolating each column.
    if x.ndim == 1:
        return np.interp(new_idx, old_idx, x)
    out = np.empty((num, x.shape[1]), dtype=x.dtype)
    for c in range(x.shape[1]):
        out[:, c] = np.interp(new_idx, old_idx, x[:, c])
    return out


def _prepare_tep_linear(
    data_trials: np.ndarray,
    times_ms: np.ndarray,
    axis_time: int,
    matched_indices: List[Tuple[int, int]],
    scale: float = 1.0,
) -> np.ndarray:
    """Same as main._prepare_tep but uses linear interpolation for downsampling."""
    # Subset channels
    if axis_time == 1:  # (trials, times, channels)
        data_trials = data_trials[:, :, [i for i, _ in matched_indices]]
    else:  # (trials, channels, times)
        data_trials = data_trials[:, [j for _, j in matched_indices], :]

    # Extract time window
    mask = (times_ms >= T_MIN_MS) & (times_ms <= T_MAX_MS)
    slices = [slice(None)] * data_trials.ndim
    slices[axis_time] = mask
    data_win = data_trials[tuple(slices)]

    # Average across trials (axis 0)
    tep_win = np.mean(data_win, axis=0)

    # Move time axis to front for resampling
    time_axis_after = axis_time - 1
    if time_axis_after != 0:
        tep_win = np.moveaxis(tep_win, time_axis_after, 0)

    # Downsample with linear interpolation
    tep_ds = _resample_linear(tep_win, N_TIME_POINTS)
    return tep_ds * scale


def _paired_test(diff: np.ndarray) -> Tuple[float, float, str]:
    """Shapiro -> paired t or Wilcoxon on differences."""
    if len(diff) < 3:
        return np.nan, np.nan, "insufficient"
    if np.std(diff, ddof=1) < 1e-12:
        return 0.0, 1.0, "constant"
    _, p_norm = shapiro(diff)
    if p_norm < SHAPIRO_ALPHA:
        try:
            stat, p = wilcoxon(diff, mode="exact")
        except ValueError:
            stat, p = wilcoxon(diff)
        return stat, p, "wilcoxon"
    stat, p = ttest_1samp(diff, 0.0)
    return stat, p, "paired_t"


def _onesample_test(vals: np.ndarray) -> Tuple[float, float, str]:
    """Shapiro -> one-sample t or Wilcoxon against zero."""
    if len(vals) < 3:
        return np.nan, np.nan, "insufficient"
    if np.std(vals, ddof=1) < 1e-12:
        return float("inf"), 0.0, "constant"
    _, p_norm = shapiro(vals)
    if p_norm < SHAPIRO_ALPHA:
        try:
            stat, p = wilcoxon(vals, mode="exact")
        except ValueError:
            stat, p = wilcoxon(vals)
        return stat, p, "wilcoxon"
    stat, p = ttest_1samp(vals, 0.0)
    return stat, p, "one_sample_t"


def _cluster_perm_fisher_z(
    z_matrix: np.ndarray,
    r_min: float = CLUSTER_R_MIN,
    n_perm: int = CLUSTER_N_PERM,
    alpha: float = CLUSTER_ALPHA,
    cluster_alpha: float = CLUSTER_ALPHA,
    seed: int = CLUSTER_SEED,
    times: np.ndarray | None = None,
    block_ids: np.ndarray | None = None,
) -> Dict:
    """
    One-sample cluster-based permutation test on Fisher z-transformed
    topographical correlations. Tests H0: mean(z) <= atanh(r_min).
    """
    Z = np.asarray(z_matrix, dtype=float)
    if Z.ndim != 2:
        raise ValueError("z_matrix must be 2-D (subjects x timepoints)")
    S, T = Z.shape
    if block_ids is not None and np.asarray(block_ids).shape != (S,):
        raise ValueError("block_ids must contain one block label per observation")
    if S < 2:
        raise ValueError("At least two subjects required")
    df = S - 1
    z_min = np.arctanh(r_min)
    D = Z - z_min

    rng = np.random.default_rng(seed)

    def compute_t(Dmat: np.ndarray) -> np.ndarray:
        n = Dmat.shape[0]
        m = Dmat.mean(axis=0)
        s = Dmat.std(axis=0, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            tval = m / (s / np.sqrt(n))
        zero_sd = s == 0
        if np.any(zero_sd):
            tval = np.where(zero_sd & (m == 0), 0.0, tval)
            tval = np.where(zero_sd & (m > 0), np.inf, tval)
            tval = np.where(zero_sd & (m < 0), -np.inf, tval)
        return tval

    def find_clusters(tval: np.ndarray):
        crit = np.float64(scipy.stats.t.ppf(1 - cluster_alpha, df=df))
        selected = tval > crit
        if not np.any(selected):
            cols = [
                "cluster_id",
                "start",
                "end",
                "size",
                "mass",
                "mean_t",
                "max_t",
            ]
            if times is not None:
                cols += ["start_time", "end_time"]
            empty = pd.DataFrame(columns=cols)
            return empty, 0.0, crit
        # Identify TRUE run starts and ends robustly
        prev = np.concatenate(([False], selected[:-1]))
        nxt = np.concatenate((selected[1:], [False]))
        starts = np.where(selected & ~prev)[0]
        ends = np.where(selected & ~nxt)[0]
        masses = []
        mean_ts = []
        max_ts = []
        for s, e in zip(starts, ends):
            idx = np.arange(s, e + 1)
            masses.append(float(tval[idx].sum()))
            mean_ts.append(float(tval[idx].mean()))
            max_ts.append(float(tval[idx].max()))
        records = []
        for k, (s, e) in enumerate(zip(starts, ends)):
            rec = {
                "cluster_id": k + 1,
                "start": int(s) + 1,  # 1-based to match R
                "end": int(e) + 1,
                "size": int(e - s + 1),
                "mass": masses[k],
                "mean_t": mean_ts[k],
                "max_t": max_ts[k],
            }
            if times is not None:
                rec["start_time"] = times[s]
                rec["end_time"] = times[e]
            records.append(rec)
        clusters = pd.DataFrame.from_records(records)
        return clusters, float(np.max(masses)), crit

    t_obs = compute_t(D)
    obs_clusters, obs_max, crit = find_clusters(t_obs)
    mean_z = Z.mean(axis=0)
    mean_r = np.tanh(mean_z)

    if obs_max == 0:
        return {
            "p_value": 1.0,
            "significant": False,
            "observed_max_cluster_mass": 0.0,
            "observed_clusters": obs_clusters,
            "t_values": t_obs,
            "mean_z": mean_z,
            "mean_r": mean_r,
            "r_min": r_min,
            "z_min": z_min,
            "cluster_forming_threshold": crit,
            "n_subjects": S,
            "n_timepoints": T,
            "n_permutations": 0,
            "exact": False,
        }

    # sign-flip permutation matrix: (n_perm, S). With block_ids, all
    # observations from one participant receive the same sign.
    if block_ids is None:
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, S))
    else:
        block_ids = np.asarray(block_ids)
        if block_ids.shape != (S,):
            raise ValueError("block_ids must contain one block label per observation")
        _, block_index = np.unique(block_ids, return_inverse=True)
        block_signs = rng.choice(
            np.array([-1.0, 1.0]), size=(n_perm, int(block_index.max()) + 1)
        )
        signs = block_signs[:, block_index]
    # Compute null distribution in chunks to keep memory flat.
    chunk = 500
    null_max = np.empty(n_perm)
    for i in range(0, n_perm, chunk):
        end = min(i + chunk, n_perm)
        D_chunk = signs[i:end, :, None] * D[None, :, :]
        mean_c = D_chunk.mean(axis=1)
        var_c = D_chunk.var(axis=1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_chunk = mean_c / (np.sqrt(var_c) / np.sqrt(S))
        zero_sd = np.sqrt(var_c) == 0
        if np.any(zero_sd):
            t_chunk = np.where(zero_sd & (mean_c == 0), 0.0, t_chunk)
            t_chunk = np.where(zero_sd & (mean_c > 0), np.inf, t_chunk)
            t_chunk = np.where(zero_sd & (mean_c < 0), -np.inf, t_chunk)
        for j, tval in enumerate(t_chunk):
            _, mm, _ = find_clusters(tval)
            null_max[i + j] = mm

    p_value = (1 + np.sum(null_max >= obs_max - 1e-12)) / (n_perm + 1)

    return {
        "p_value": float(p_value),
        "significant": bool(p_value < alpha),
        "observed_max_cluster_mass": obs_max,
        "observed_clusters": obs_clusters,
        "t_values": t_obs,
        "mean_z": mean_z,
        "mean_r": mean_r,
        "r_min": r_min,
        "z_min": z_min,
        "cluster_forming_threshold": crit,
        "n_subjects": S,
        "n_timepoints": T,
        "n_permutations": n_perm,
        "exact": False,
    }



def _cluster_perm_gmfa(
    diff_matrix: np.ndarray,
    n_perm: int = 10000,
    cluster_alpha: float = 0.05,
    alpha: float = 0.05,
    alternative: str = "two.sided",
    seed: int = 42,
    times: np.ndarray | None = None,
    block_ids: np.ndarray | None = None,
) -> Dict:
    """
    Paired cluster-based permutation test on GMFA difference curves.

    Tests the null hypothesis of no systematic difference between two
    pipelines by randomly sign-flipping the subject-level paired differences
    (MATLAB - MNE) and comparing the observed maximum cluster mass against
    the permutation distribution.

    This is a Python port of cluster_perm_gmfa() from
    Cluster-based_permutation_test_GMFA.R.
    """
    D = np.asarray(diff_matrix, dtype=float)
    if D.ndim != 2:
        raise ValueError("diff_matrix must be 2-D (subjects x timepoints)")
    S, Tn = D.shape
    if block_ids is not None and np.asarray(block_ids).shape != (S,):
        raise ValueError("block_ids must contain one block label per observation")
    if S < 2:
        raise ValueError("At least two subjects required")
    if alternative not in {"two.sided", "greater", "less"}:
        raise ValueError("alternative must be 'two.sided', 'greater', or 'less'")

    df = S - 1
    rng = np.random.default_rng(seed)

    def compute_t(Dmat: np.ndarray) -> np.ndarray:
        n = Dmat.shape[0]
        m = Dmat.mean(axis=0)
        s = Dmat.std(axis=0, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            tval = m / (s / np.sqrt(n))
        zero_sd = s == 0
        if np.any(zero_sd):
            tval = np.where(zero_sd & (m == 0), 0.0, tval)
            tval = np.where(zero_sd & (m > 0), np.inf, tval)
            tval = np.where(zero_sd & (m < 0), -np.inf, tval)
        return tval

    def find_clusters(tval: np.ndarray):
        if alternative == "two.sided":
            crit = float(t.ppf(1 - cluster_alpha / 2, df=df))
            selected = np.abs(tval) > crit
            mass_fn = lambda idx: float(np.abs(tval[idx]).sum())
        elif alternative == "greater":
            crit = float(t.ppf(1 - cluster_alpha, df=df))
            selected = tval > crit
            mass_fn = lambda idx: float(tval[idx].sum())
        else:  # less
            crit = float(t.ppf(cluster_alpha, df=df))
            selected = tval < crit
            mass_fn = lambda idx: float((-tval[idx]).sum())

        if not np.any(selected):
            cols = ["cluster_id", "start", "end", "size", "mass"]
            if times is not None:
                cols += ["start_time", "end_time"]
            return pd.DataFrame(columns=cols), 0.0, crit

        prev = np.concatenate(([False], selected[:-1]))
        nxt = np.concatenate((selected[1:], [False]))
        starts = np.where(selected & ~prev)[0]
        ends = np.where(selected & ~nxt)[0]

        records = []
        for k, (s, e) in enumerate(zip(starts, ends)):
            idx = np.arange(s, e + 1)
            rec = {
                "cluster_id": k + 1,
                "start": int(s) + 1,  # 1-based to match R
                "end": int(e) + 1,
                "size": int(e - s + 1),
                "mass": mass_fn(idx),
            }
            if times is not None:
                rec["start_time"] = times[s]
                rec["end_time"] = times[e]
            records.append(rec)

        clusters = pd.DataFrame.from_records(records)
        return clusters, float(clusters["mass"].max()), crit

    t_obs = compute_t(D)
    obs_clusters, obs_max, crit = find_clusters(t_obs)

    if obs_max == 0:
        return {
            "p_value": 1.0,
            "significant": False,
            "observed_max_cluster_mass": 0.0,
            "observed_clusters": obs_clusters,
            "t_values": t_obs,
            "cluster_forming_threshold": crit,
            "n_subjects": S,
            "n_timepoints": Tn,
            "n_permutations": 0,
            "exact": False,
            "alternative": alternative,
            "cluster_alpha": cluster_alpha,
            "alpha": alpha,
        }

    if block_ids is None:
        signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, S))
    else:
        block_ids = np.asarray(block_ids)
        if block_ids.shape != (S,):
            raise ValueError("block_ids must contain one block label per observation")
        _, block_index = np.unique(block_ids, return_inverse=True)
        block_signs = rng.choice(
            np.array([-1.0, 1.0]), size=(n_perm, int(block_index.max()) + 1)
        )
        signs = block_signs[:, block_index]
    chunk = 500
    null_max = np.empty(n_perm)
    for i in range(0, n_perm, chunk):
        end = min(i + chunk, n_perm)
        D_chunk = signs[i:end, :, None] * D[None, :, :]
        mean_c = D_chunk.mean(axis=1)
        var_c = D_chunk.var(axis=1, ddof=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            t_chunk = mean_c / (np.sqrt(var_c) / np.sqrt(S))
        zero_sd = np.sqrt(var_c) == 0
        if np.any(zero_sd):
            t_chunk = np.where(zero_sd & (mean_c == 0), 0.0, t_chunk)
            t_chunk = np.where(zero_sd & (mean_c > 0), np.inf, t_chunk)
            t_chunk = np.where(zero_sd & (mean_c < 0), -np.inf, t_chunk)
        for j, tval in enumerate(t_chunk):
            _, mm, _ = find_clusters(tval)
            null_max[i + j] = mm

    p_value = (1 + np.sum(null_max >= obs_max - 1e-12)) / (n_perm + 1)

    if len(obs_clusters) > 0:
        obs_clusters = obs_clusters.copy()
        obs_clusters["p_value"] = [
            (1 + np.sum(null_max >= mass - 1e-12)) / (n_perm + 1)
            for mass in obs_clusters["mass"]
        ]

    return {
        "p_value": float(p_value),
        "significant": bool(p_value < alpha),
        "observed_max_cluster_mass": obs_max,
        "observed_clusters": obs_clusters,
        "null_distribution": null_max,
        "t_values": t_obs,
        "cluster_forming_threshold": crit,
        "n_subjects": S,
        "n_timepoints": Tn,
        "n_permutations": n_perm,
        "exact": False,
        "alternative": alternative,
        "cluster_alpha": cluster_alpha,
        "alpha": alpha,
    }


def _load_subject_pair(
    subj_dir: Path, source_key: str, target_key: str, step: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Return (gmfa_source, gmfa_target, fisher_z) for one subject/step."""
    name = subj_dir.name
    cum_dir = subj_dir / "cumulative"
    ind_dir = subj_dir / "individual"
    mne_dir = subj_dir / "mne"

    if source_key == "cumulative":
        src_path = cum_dir / f"{name}_cumulative_step{step}.mat"
    elif source_key == "individual":
        src_path = ind_dir / f"{name}_individual_step{step}.mat"
    elif source_key == "mne":
        src_path = mne_dir / MNE_STEP_FILES.get(step, "")
    else:
        return None

    if target_key == "cumulative":
        tgt_path = cum_dir / f"{name}_cumulative_step{step}.mat"
    elif target_key == "individual":
        tgt_path = ind_dir / f"{name}_individual_step{step}.mat"
    elif target_key == "mne":
        tgt_path = mne_dir / MNE_STEP_FILES.get(step, "")
    else:
        return None

    if not src_path.exists() or not tgt_path.exists():
        return None

    def _get_times_for_mne(step_num: int) -> np.ndarray:
        ref = cum_dir / f"{name}_cumulative_step{step_num}.mat"
        if ref.exists():
            try:
                with h5py.File(ref, "r") as f:
                    return f["times"][:].flatten()
            except Exception:
                pass
        return np.linspace(-1000, 999, 2000)

    try:
        if source_key == "mne":
            src_data, src_ch, _ = _load_mne(src_path)
            src_axis = 2
            src_times = _get_times_for_mne(step)
        else:
            src_data, src_times, src_ch, _ = _load_hdf5(src_path, slice_time=True)
            src_axis = 1

        if target_key == "mne":
            tgt_data, tgt_ch, _ = _load_mne(tgt_path)
            tgt_axis = 2
            tgt_times = _get_times_for_mne(step)
        else:
            tgt_data, tgt_times, tgt_ch, _ = _load_hdf5(tgt_path, slice_time=True)
            tgt_axis = 1
    except Exception as exc:
        print(f"  [{name}] Load error step {step}: {exc}")
        return None

    matched = _match_channels(src_ch, tgt_ch)
    if len(matched) == 0:
        return None

    scale_target = VOLTS_TO_UVOLTS if target_key == "mne" else 1.0
    try:
        tep_a = _prepare_tep_linear(src_data, src_times, src_axis, matched, scale=1.0)
        tep_b = _prepare_tep_linear(tgt_data, tgt_times, tgt_axis, matched, scale=scale_target)
    except Exception as exc:
        print(f"  [{name}] Prep error step {step}: {exc}")
        return None

    gmfa_a = _gmfa(tep_a)
    gmfa_b = _gmfa(tep_b)
    _, z = _topo(tep_a, tep_b)
    return gmfa_a, gmfa_b, z


def _compare_step(
    subject_dirs: List[Path], source_key: str, target_key: str, step: int
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, int] | None:
    gmfa_a_list: List[np.ndarray] = []
    gmfa_b_list: List[np.ndarray] = []
    z_list: List[np.ndarray] = []

    for subj_dir in subject_dirs:
        result = _load_subject_pair(subj_dir, source_key, target_key, step)
        if result is None:
            continue
        gmfa_a, gmfa_b, z = result
        gmfa_a_list.append(gmfa_a)
        gmfa_b_list.append(gmfa_b)
        z_list.append(z)

    n_subj = len(gmfa_a_list)
    if n_subj == 0:
        return None

    gmfa_a = np.stack(gmfa_a_list)
    gmfa_b = np.stack(gmfa_b_list)
    z_arr = np.stack(z_list)
    diff = gmfa_a - gmfa_b
    times = np.linspace(T_MIN_MS, T_MAX_MS, N_TIME_POINTS)

    # GMFA stats
    gmfa_stat = np.empty(N_TIME_POINTS)
    gmfa_p = np.empty(N_TIME_POINTS)
    gmfa_test = []
    for t in range(N_TIME_POINTS):
        stat, p, name = _paired_test(diff[:, t])
        gmfa_stat[t] = stat
        gmfa_p[t] = p
        gmfa_test.append(name)
    _, gmfa_p_fdr, _, _ = multipletests(gmfa_p, alpha=FDR_ALPHA, method="fdr_bh")

    # Topo stats (FDR reference)
    topo_stat = np.empty(N_TIME_POINTS)
    topo_p = np.empty(N_TIME_POINTS)
    topo_test = []
    for t in range(N_TIME_POINTS):
        stat, p, name = _onesample_test(z_arr[:, t])
        topo_stat[t] = stat
        topo_p[t] = p
        topo_test.append(name)
    _, topo_p_fdr, _, _ = multipletests(topo_p, alpha=FDR_ALPHA, method="fdr_bh")

    r_mean = np.tanh(np.mean(z_arr, axis=0))

    gmfa_df = pd.DataFrame(
        {
            "time_ms": times,
            "mean_gmfa_source": np.mean(gmfa_a, axis=0),
            "mean_gmfa_target": np.mean(gmfa_b, axis=0),
            "test_statistic": gmfa_stat,
            "p_uncorrected": gmfa_p,
            "p_fdr_bh": gmfa_p_fdr,
            "test_used": gmfa_test,
            "significant_fdr": gmfa_p_fdr < FDR_ALPHA,
        }
    )

    # GMFA cluster-based permutation test
    gmfa_cluster_res = _cluster_perm_gmfa(
        diff,
        n_perm=10000,
        alpha=CLUSTER_ALPHA,
        cluster_alpha=CLUSTER_ALPHA,
        seed=CLUSTER_SEED,
        times=times,
    )

    gmfa_in_cluster = np.zeros(N_TIME_POINTS, dtype=bool)
    gmfa_cluster_id = np.full(N_TIME_POINTS, np.nan)
    gmfa_cluster_p = np.full(N_TIME_POINTS, 1.0)
    gmfa_sig_cluster = np.zeros(N_TIME_POINTS, dtype=bool)
    if len(gmfa_cluster_res["observed_clusters"]) > 0:
        for k, row in gmfa_cluster_res["observed_clusters"].iterrows():
            idx_start = int(row["start"]) - 1
            idx_end = int(row["end"])
            gmfa_in_cluster[idx_start:idx_end] = True
            gmfa_cluster_id[idx_start:idx_end] = int(row["cluster_id"])
            cluster_p = float(row.get("p_value", gmfa_cluster_res["p_value"]))
            gmfa_cluster_p[idx_start:idx_end] = cluster_p
            gmfa_sig_cluster[idx_start:idx_end] = cluster_p < CLUSTER_ALPHA

    gmfa_df["in_cluster"] = gmfa_in_cluster
    gmfa_df["cluster_id"] = gmfa_cluster_id
    gmfa_df["cluster_p_value"] = gmfa_cluster_p
    gmfa_df["significant_cluster"] = gmfa_sig_cluster

    gmfa_cluster_summary = pd.DataFrame(
        {
            "n_subj": [n_subj],
            "p_value": [gmfa_cluster_res["p_value"]],
            "significant": [gmfa_cluster_res["significant"]],
            "observed_max_cluster_mass": [gmfa_cluster_res["observed_max_cluster_mass"]],
            "n_clusters": [len(gmfa_cluster_res["observed_clusters"])],
            "n_timepoints_in_cluster": [int(gmfa_in_cluster.sum())],
            "cluster_forming_threshold": [gmfa_cluster_res["cluster_forming_threshold"]],
            "n_permutations": [gmfa_cluster_res["n_permutations"]],
            "exact": [gmfa_cluster_res["exact"]],
        }
    )

    gmfa_cluster_details = gmfa_cluster_res["observed_clusters"].copy()

    # Topography cluster-based permutation test
    cluster_res = _cluster_perm_fisher_z(
        z_arr,
        r_min=CLUSTER_R_MIN,
        n_perm=CLUSTER_N_PERM,
        alpha=CLUSTER_ALPHA,
        cluster_alpha=CLUSTER_ALPHA,
        seed=CLUSTER_SEED,
        times=times,
    )

    in_cluster = np.zeros(N_TIME_POINTS, dtype=bool)
    cluster_id = np.full(N_TIME_POINTS, np.nan)
    if cluster_res["significant"] and len(cluster_res["observed_clusters"]) > 0:
        for k, row in cluster_res["observed_clusters"].iterrows():
            idx_start = int(row["start"]) - 1
            idx_end = int(row["end"])
            in_cluster[idx_start:idx_end] = True
            cluster_id[idx_start:idx_end] = int(row["cluster_id"])

    topo_df = pd.DataFrame(
        {
            "time_ms": times,
            "mean_r": r_mean,
            "mean_fisher_z": np.mean(z_arr, axis=0),
            "test_statistic": topo_stat,
            "p_uncorrected": topo_p,
            "p_fdr_bh": topo_p_fdr,
            "test_used": topo_test,
            "significant_fdr": topo_p_fdr < FDR_ALPHA,
            "in_cluster": in_cluster,
            "cluster_id": cluster_id,
            "cluster_r_min": cluster_res["r_min"],
            "cluster_z_min": cluster_res["z_min"],
        }
    )

    topo_cluster_summary = pd.DataFrame(
        {
            "n_subj": [n_subj],
            "r_min": [cluster_res["r_min"]],
            "z_min": [cluster_res["z_min"]],
            "p_value": [cluster_res["p_value"]],
            "significant": [cluster_res["significant"]],
            "observed_max_cluster_mass": [cluster_res["observed_max_cluster_mass"]],
            "n_clusters": [len(cluster_res["observed_clusters"])],
            "n_timepoints_in_cluster": [int(in_cluster.sum())],
            "cluster_forming_threshold": [cluster_res["cluster_forming_threshold"]],
            "n_permutations": [cluster_res["n_permutations"]],
            "exact": [cluster_res["exact"]],
        }
    )

    topo_cluster_details = cluster_res["observed_clusters"].copy()

    return gmfa_df, topo_df, gmfa_cluster_summary, gmfa_cluster_details, topo_cluster_summary, topo_cluster_details, n_subj


def _extract_location(subject_dir: Path) -> str:
    name = subject_dir.name
    if name.endswith("_DLPFC"):
        return "DLPFC"
    if name.endswith("_FEF"):
        return "FEF"
    if name.endswith("_PP"):
        return "PP"
    return "unknown"


def run_site(site: str | None, output_root: Path | None = None) -> None:
    if output_root is None:
        output_root = Path("analysis_outputs_r")
    all_dirs = sorted([d for d in DATA_ROOT.iterdir() if d.is_dir()])
    if site is None:
        subject_dirs = all_dirs
        block_label = "ALL SUBJECTS"
        loc_output_root = output_root
    else:
        subject_dirs = [d for d in all_dirs if _extract_location(d) == site]
        block_label = f"LOCATION: {site}"
        loc_output_root = output_root / "by_location" / site

    print(f"Found {len(subject_dirs)} subject directories for {block_label}.")
    cluster_rows: List[pd.DataFrame] = []
    gmfa_cluster_rows: List[pd.DataFrame] = []

    # End-result
    print("=" * 60)
    print("END-RESULT COMPARISON (step 15)")
    print("=" * 60)
    res = _compare_step(subject_dirs, "cumulative", "mne", 15)
    if res:
        gmfa_df, topo_df, gmfa_cs, gmfa_cd, topo_cs, topo_cd, n_subj = res
        out_dir = loc_output_root / "end_result"
        out_dir.mkdir(parents=True, exist_ok=True)
        gmfa_df.to_csv(out_dir / "end_result_gmfa.csv", index=False)
        topo_df.to_csv(out_dir / "end_result_topography.csv", index=False)
        gmfa_cs.to_csv(out_dir / "end_result_gmfa_cluster_summary.csv", index=False)
        gmfa_cd.to_csv(out_dir / "end_result_gmfa_cluster_details.csv", index=False)
        topo_cs.to_csv(out_dir / "end_result_cluster_summary.csv", index=False)
        topo_cd.to_csv(out_dir / "end_result_cluster_details.csv", index=False)
        topo_cs["comparison"] = "end_result"
        topo_cs["step"] = 15
        topo_cs["block"] = block_label
        cluster_rows.append(topo_cs)
        gmfa_cs["comparison"] = "end_result"
        gmfa_cs["step"] = 15
        gmfa_cs["block"] = block_label
        gmfa_cluster_rows.append(gmfa_cs)
        print(
            f"  N = {n_subj} | GMFA FDR sig: {int(gmfa_df['significant_fdr'].sum())} | "
            f"GMFA cluster p: {gmfa_cs['p_value'].iloc[0]:.4g}{'*' if gmfa_cs['significant'].iloc[0] else ''} | "
            f"Topo cluster p: {topo_cs['p_value'].iloc[0]:.4g}{'*' if topo_cs['significant'].iloc[0] else ''}"
        )
    del res
    gc.collect()

    # Cumulative
    print("\n" + "=" * 60)
    print("CUMULATIVE STEP COMPARISON")
    print("=" * 60)
    for step in range(1, 16):
        res = _compare_step(subject_dirs, "cumulative", "mne", step)
        if res is None:
            continue
        gmfa_df, topo_df, gmfa_cs, gmfa_cd, topo_cs, topo_cd, n_subj = res
        out_dir = loc_output_root / "cumulative" / f"step_{step:02d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"step_{step:02d}"
        gmfa_df.to_csv(out_dir / f"{prefix}_gmfa.csv", index=False)
        topo_df.to_csv(out_dir / f"{prefix}_topography.csv", index=False)
        gmfa_cs.to_csv(out_dir / f"{prefix}_gmfa_cluster_summary.csv", index=False)
        gmfa_cd.to_csv(out_dir / f"{prefix}_gmfa_cluster_details.csv", index=False)
        topo_cs.to_csv(out_dir / f"{prefix}_cluster_summary.csv", index=False)
        topo_cd.to_csv(out_dir / f"{prefix}_cluster_details.csv", index=False)
        topo_cs["comparison"] = "cumulative"
        topo_cs["step"] = step
        topo_cs["block"] = block_label
        cluster_rows.append(topo_cs)
        gmfa_cs["comparison"] = "cumulative"
        gmfa_cs["step"] = step
        gmfa_cs["block"] = block_label
        gmfa_cluster_rows.append(gmfa_cs)
        print(
            f"  Step {step:2d} | N = {n_subj} | GMFA FDR sig: {int(gmfa_df['significant_fdr'].sum())} | "
            f"GMFA cluster p: {gmfa_cs['p_value'].iloc[0]:.4g}{'*' if gmfa_cs['significant'].iloc[0] else ''} | "
            f"Topo cluster p: {topo_cs['p_value'].iloc[0]:.4g}{'*' if topo_cs['significant'].iloc[0] else ''}"
        )
        del res
        gc.collect()

    # Individual
    print("\n" + "=" * 60)
    print("INDIVIDUAL STEP INJECTION")
    print("=" * 60)
    for step in range(2, 16):
        res = _compare_step(subject_dirs, "individual", "mne", step)
        if res is None:
            continue
        gmfa_df, topo_df, gmfa_cs, gmfa_cd, topo_cs, topo_cd, n_subj = res
        out_dir = loc_output_root / "individual" / f"step_{step:02d}"
        out_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"step_{step:02d}"
        gmfa_df.to_csv(out_dir / f"{prefix}_gmfa.csv", index=False)
        topo_df.to_csv(out_dir / f"{prefix}_topography.csv", index=False)
        gmfa_cs.to_csv(out_dir / f"{prefix}_gmfa_cluster_summary.csv", index=False)
        gmfa_cd.to_csv(out_dir / f"{prefix}_gmfa_cluster_details.csv", index=False)
        topo_cs.to_csv(out_dir / f"{prefix}_cluster_summary.csv", index=False)
        topo_cd.to_csv(out_dir / f"{prefix}_cluster_details.csv", index=False)
        topo_cs["comparison"] = "individual"
        topo_cs["step"] = step
        topo_cs["block"] = block_label
        cluster_rows.append(topo_cs)
        gmfa_cs["comparison"] = "individual"
        gmfa_cs["step"] = step
        gmfa_cs["block"] = block_label
        gmfa_cluster_rows.append(gmfa_cs)
        print(
            f"  Step {step:2d} | N = {n_subj} | GMFA FDR sig: {int(gmfa_df['significant_fdr'].sum())} | "
            f"GMFA cluster p: {gmfa_cs['p_value'].iloc[0]:.4g}{'*' if gmfa_cs['significant'].iloc[0] else ''} | "
            f"Topo cluster p: {topo_cs['p_value'].iloc[0]:.4g}{'*' if topo_cs['significant'].iloc[0] else ''}"
        )
        del res
        gc.collect()

    # Global cluster summaries
    if cluster_rows:
        cluster_global = pd.concat(cluster_rows, ignore_index=True)
        cluster_global = cluster_global[
            [
                "block",
                "comparison",
                "step",
                "n_subj",
                "r_min",
                "p_value",
                "significant",
                "n_clusters",
                "n_timepoints_in_cluster",
                "observed_max_cluster_mass",
                "n_permutations",
                "exact",
            ]
        ]
        cluster_global.to_csv(loc_output_root / "cluster_test_summary.csv", index=False)
        print("\nCluster summary written to", loc_output_root / "cluster_test_summary.csv")

    if gmfa_cluster_rows:
        gmfa_cluster_global = pd.concat(gmfa_cluster_rows, ignore_index=True)
        gmfa_cluster_global = gmfa_cluster_global[
            [
                "block",
                "comparison",
                "step",
                "n_subj",
                "p_value",
                "significant",
                "n_clusters",
                "n_timepoints_in_cluster",
                "observed_max_cluster_mass",
                "n_permutations",
                "exact",
            ]
        ]
        gmfa_cluster_global.to_csv(loc_output_root / "gmfa_cluster_test_summary.csv", index=False)
        print("GMFA cluster summary written to", loc_output_root / "gmfa_cluster_test_summary.csv")

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print(f"Results saved to: {loc_output_root.resolve()}")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run cluster-based topography analysis for one site.")
    parser.add_argument(
        "--site",
        choices=["DLPFC", "FEF", "PP"],
        help="Stimulation site to analyse. Omit for all-subjects run.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Run on all 54 recordings (no site stratification).",
    )
    args = parser.parse_args()

    if args.all:
        run_site(None, output_root=Path("analysis_outputs_r"))
    elif args.site:
        run_site(args.site, output_root=Path("analysis_outputs_r"))
    else:
        parser.error("Specify --site or --all")


if __name__ == "__main__":
    main()
