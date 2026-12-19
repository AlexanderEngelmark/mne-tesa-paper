#!/usr/bin/env python3
"""Reusable cluster-based permutation statistics for the MNE-TESA comparison."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.io
from scipy.stats import shapiro, t, ttest_1samp, wilcoxon

from main import N_TIME_POINTS, SHAPIRO_ALPHA, T_MAX_MS, T_MIN_MS

# Cluster test parameters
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

    The test uses block-aware sign flips when block_ids are supplied.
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
