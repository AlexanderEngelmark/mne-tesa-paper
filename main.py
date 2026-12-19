#!/usr/bin/env python
"""
MNE-TESA Pipeline Comparison Analysis (memory-efficient streaming version)
==========================================================================

Quantitative comparison of the original MATLAB TESA pipeline and the
MNE-TESA Python implementation across three levels:

1. End-result comparison      (step 15)
2. Cumulative step comparison (steps 1–15)
3. Individual step injection  (steps 2–15)

Metrics
-------
* **GMFA** – standard deviation across channels of the trial-averaged TEP.
* **Topography similarity** – Pearson correlation of channel-wise TEP
  amplitudes, followed by Fisher's r-to-z transform.

Statistics
----------
Normality is checked with Shapiro-Wilk.  If violated (p < 0.05) the
non-parametric Wilcoxon test is used; otherwise a parametric t-test is
used.  Multiple comparisons across 60 time points are controlled with
Benjamini-Hochberg FDR (q = 0.05).

Usage
-----
    uv run python main.py

"""

from __future__ import annotations

import gc
import warnings
from pathlib import Path
from typing import Dict, List, Tuple

import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.io
from scipy.signal import resample
from scipy.stats import pearsonr, shapiro, ttest_1samp, wilcoxon
from statsmodels.stats.multitest import multipletests

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DATA_ROOT = Path("/media/alexander/T7/xnat_eeglab_mne")
OUTPUT_ROOT = Path("analysis_outputs")
OUTPUT_ROOT.mkdir(exist_ok=True)

T_MIN_MS = 11.0
T_MAX_MS = 250.0
N_TIME_POINTS = 60  # 250 Hz in the 11–250 ms window
FDR_ALPHA = 0.05
SHAPIRO_ALPHA = 0.05
VOLTS_TO_UVOLTS = 1e6

MNE_STEP_FILES = {
    1: "1_epochs.mat",
    2: "1b_const_amp.mat",
    3: "2_epochs_cubic.mat",
    4: "3_epochs_resample.mat",
    5: "4_bad_ch.mat",
    6: "5_const_amp.mat",
    7: "6_ICA_1.mat",
    8: "7_linear_interp.mat",
    9: "8_bandpass.mat",
    10: "9_notch.mat",
    11: "10_const_amp_2.mat",
    12: "11_ICA_2.mat",
    13: "12_epochs_cubic.mat",
    14: "13_interp_ch.mat",
    15: "14_avg_ref.mat",
}

warnings.filterwarnings("ignore", category=RuntimeWarning)


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _decode_cellstr(h5file: h5py.File, path: str) -> List[str]:
    """Decode MATLAB cell-array of strings from HDF5 v7.3."""
    ds = h5file[path]
    out = []
    for i in range(ds.shape[0]):
        ref = ds[i, 0]
        obj = h5file[ref]
        chars = obj[:].flatten()
        out.append("".join(chr(int(c)) for c in chars))
    return out


def _load_hdf5(
    path: Path, slice_time: bool = False
) -> Tuple[np.ndarray, np.ndarray, List[str], np.ndarray]:
    """Load trial-wise data from a MATLAB v7.3 file.

    Returns (data, times, ch_names, good_epochs).
    data shape: (trials, times, channels)
    If *slice_time* is True, only the 11–250 ms window is read from disk.
    """
    with h5py.File(path, "r") as f:
        times = f["times"][:].flatten()
        ch_names = _decode_cellstr(f, "ch_names")
        good_epochs = f["good_epochs"][:].flatten().astype(int)
        if slice_time:
            mask = (times >= T_MIN_MS) & (times <= T_MAX_MS)
            if mask.sum() == 0:
                data = f["data"][:]
            else:
                data = f["data"][:, mask, :]
                times = times[mask]
        else:
            data = f["data"][:]
    return data, times, ch_names, good_epochs


def _load_mne(path: Path) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Load trial-wise data from a scipy-readable MATLAB file (fast partial load).

    Returns (data, ch_names, good_epochs).
    data shape: (trials, channels, times)
    """
    from scipy.io.matlab import whosmat

    vars = whosmat(path)
    data_key = [v[0] for v in vars if v[0].startswith("mne_EEG")][0]
    m = scipy.io.loadmat(
        path, variable_names=[data_key, "ch_names", "good_epochs_py"]
    )
    data = m[data_key]
    arr = m["ch_names"]
    if arr.dtype == object:
        ch_names = [str(arr[i]).strip() for i in range(arr.shape[0])]
    else:
        ch_names = [str(arr[i]).strip() for i in range(arr.shape[0])]
    good_epochs = m["good_epochs_py"].flatten().astype(int)
    return data, ch_names, good_epochs


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------

def _match_channels(ch_a: List[str], ch_b: List[str]) -> List[Tuple[int, int]]:
    """Return matched (idx_a, idx_b) pairs (case-insensitive)."""
    norm_a = {c.upper().strip(): i for i, c in enumerate(ch_a)}
    norm_b = {c.upper().strip(): i for i, c in enumerate(ch_b)}
    common = sorted(set(norm_a) & set(norm_b))
    return [(norm_a[c], norm_b[c]) for c in common]


def _prepare_tep(
    data_trials: np.ndarray,
    times_ms: np.ndarray,
    axis_time: int,
    matched_indices: List[Tuple[int, int]],
    scale: float = 1.0,
) -> np.ndarray:
    """Subset channels, average trials, extract 11–250 ms, downsample to 60 pts."""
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

    # Downsample
    tep_ds = resample(tep_win, N_TIME_POINTS, axis=0)
    return tep_ds * scale


# ---------------------------------------------------------------------------
# Metrics and statistics
# ---------------------------------------------------------------------------

def _gmfa(tep: np.ndarray) -> np.ndarray:
    """tep shape: (times, channels) -> gmfa shape: (times,)"""
    return np.std(tep, axis=1, ddof=0)


def _topo(tep_a: np.ndarray, tep_b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pearson r and Fisher z at each time point."""
    n = tep_a.shape[0]
    r = np.empty(n)
    z = np.empty(n)
    for t in range(n):
        rt, _ = pearsonr(tep_a[t], tep_b[t])
        r[t] = rt
        if rt >= 0.9999999999:
            z[t] = 4.0
        elif rt <= -0.9999999999:
            z[t] = -4.0
        else:
            z[t] = 0.5 * np.log((1 + rt) / (1 - rt))
    return r, z


def _paired_test(diff: np.ndarray) -> Tuple[float, float, str]:
    """Shapiro -> paired t or Wilcoxon on differences."""
    if len(diff) < 3:
        return np.nan, np.nan, "insufficient"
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
    _, p_norm = shapiro(vals)
    if p_norm < SHAPIRO_ALPHA:
        try:
            stat, p = wilcoxon(vals, mode="exact")
        except ValueError:
            stat, p = wilcoxon(vals)
        return stat, p, "wilcoxon"
    stat, p = ttest_1samp(vals, 0.0)
    return stat, p, "one_sample_t"


# ---------------------------------------------------------------------------
# Streaming subject-level loader (memory-efficient)
# ---------------------------------------------------------------------------

def _load_subject_pair(
    subj_dir: Path,
    source_key: str,
    target_key: str,
    step: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """
    Load only the two files needed for a single comparison step,
    compute TEPs, and return (gmfa_source, gmfa_target, fisher_z).

    Returns None if files are missing or incompatible.
    """
    name = subj_dir.name
    cum_dir = subj_dir / "cumulative"
    ind_dir = subj_dir / "individual"
    mne_dir = subj_dir / "mne"

    # Resolve paths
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

    # MNE .mat files do not store times; grab the correct time vector from
    # the corresponding cumulative file for this step (pipelines share epoching).
    def _get_times_for_mne(step_num: int) -> np.ndarray:
        ref = cum_dir / f"{name}_cumulative_step{step_num}.mat"
        if ref.exists():
            try:
                with h5py.File(ref, "r") as f:
                    return f["times"][:].flatten()
            except Exception:
                pass
        # Fallback: construct a sensible 1000 Hz vector centred on TMS pulse
        # (covers -500 ms to +500 ms or -1000 ms to +1000 ms as needed)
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
        tep_a = _prepare_tep(src_data, src_times, src_axis, matched, scale=1.0)
        tep_b = _prepare_tep(tgt_data, tgt_times, tgt_axis, matched, scale=scale_target)
    except Exception as exc:
        print(f"  [{name}] Prep error step {step}: {exc}")
        return None

    gmfa_a = _gmfa(tep_a)
    gmfa_b = _gmfa(tep_b)
    _, z = _topo(tep_a, tep_b)
    return gmfa_a, gmfa_b, z


# ---------------------------------------------------------------------------
# Group-level comparison for a single step (streaming)
# ---------------------------------------------------------------------------

def _compare_step_streaming(
    subject_dirs: List[Path],
    source_key: str,
    target_key: str,
    step: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, int] | None:
    """Compute GMFA and topography tables for one step across all subjects.

    Loads data subject-by-subject to keep memory usage flat.
    """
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
        # Explicitly encourage garbage collection of large arrays
        del result

    n_subj = len(gmfa_a_list)
    if n_subj == 0:
        return None

    gmfa_a = np.stack(gmfa_a_list)
    gmfa_b = np.stack(gmfa_b_list)
    z_arr = np.stack(z_list)
    diff = gmfa_a - gmfa_b
    times = np.linspace(T_MIN_MS, T_MAX_MS, N_TIME_POINTS)
    
    # free per-subject arrays immediately
    del gmfa_a_list, gmfa_b_list, z_list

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

    # Topo stats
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

    gmfa_df = pd.DataFrame({
        "time_ms": times,
        "mean_gmfa_source": np.mean(gmfa_a, axis=0),
        "mean_gmfa_target": np.mean(gmfa_b, axis=0),
        "test_statistic": gmfa_stat,
        "p_uncorrected": gmfa_p,
        "p_fdr_bh": gmfa_p_fdr,
        "test_used": gmfa_test,
        "significant_fdr": gmfa_p_fdr < FDR_ALPHA,
    })

    topo_df = pd.DataFrame({
        "time_ms": times,
        "mean_r": r_mean,
        "mean_fisher_z": np.mean(z_arr, axis=0),
        "test_statistic": topo_stat,
        "p_uncorrected": topo_p,
        "p_fdr_bh": topo_p_fdr,
        "test_used": topo_test,
        "significant_fdr": topo_p_fdr < FDR_ALPHA,
    })

    return gmfa_df, topo_df, n_subj


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _plot_comparison(
    gmfa_df: pd.DataFrame,
    topo_df: pd.DataFrame,
    out_dir: Path,
    prefix: str,
    source_label: str = "MATLAB",
    target_label: str = "MNE-TESA",
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    # GMFA plot
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(gmfa_df["time_ms"], gmfa_df["mean_gmfa_source"], label=source_label, color="tab:blue")
    ax.plot(gmfa_df["time_ms"], gmfa_df["mean_gmfa_target"], label=target_label, color="tab:orange")
    sig = gmfa_df["significant_fdr"]
    if sig.any():
        y_lo, y_hi = ax.get_ylim()
        y_bar = y_lo + 0.03 * (y_hi - y_lo)
        ax.scatter(gmfa_df.loc[sig, "time_ms"], np.full(sig.sum(), y_bar),
                   marker="|", s=100, color="black", label="FDR significant")
        ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("GMFA (µV)")
    ax.set_title(f"{prefix.replace('_', ' ').title()} – GMFA")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}_gmfa.png", dpi=200)
    plt.close(fig)

    # Topography plot
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(topo_df["time_ms"], topo_df["mean_r"], color="tab:green")
    sig = topo_df["significant_fdr"]
    if sig.any():
        y_lo, y_hi = ax.get_ylim()
        y_bar = y_lo + 0.03 * (y_hi - y_lo)
        ax.scatter(topo_df.loc[sig, "time_ms"], np.full(sig.sum(), y_bar),
                   marker="|", s=100, color="black", label="FDR significant")
        ax.set_ylim(y_lo, y_hi)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Mean Pearson r")
    ax.set_ylim(0, 1.05)
    ax.set_title(f"{prefix.replace('_', ' ').title()} – Topography Similarity")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}_topography.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    subject_dirs = sorted([d for d in DATA_ROOT.iterdir() if d.is_dir()])
    print(f"Found {len(subject_dirs)} subject directories.\n")

    # =====================================================================
    # 1. End-result comparison
    # =====================================================================
    print("=" * 60)
    print("END-RESULT COMPARISON (step 15)")
    print("=" * 60)
    res = _compare_step_streaming(
        subject_dirs, "cumulative", "mne", 15
    )
    if res:
        gmfa_df, topo_df, n_subj = res
        out_dir = OUTPUT_ROOT / "end_result"
        out_dir.mkdir(parents=True, exist_ok=True)
        gmfa_df.to_csv(out_dir / "end_result_gmfa.csv", index=False)
        topo_df.to_csv(out_dir / "end_result_topography.csv", index=False)
        _plot_comparison(gmfa_df, topo_df, out_dir, "end_result")
        print(f"  N = {n_subj} | GMFA sig: {(gmfa_df['significant_fdr']).sum()} | Topo sig: {(topo_df['significant_fdr']).sum()}")
    del res
    gc.collect()

    # =====================================================================
    # 2. Cumulative step comparison
    # =====================================================================
    print("\n" + "=" * 60)
    print("CUMULATIVE STEP COMPARISON")
    print("=" * 60)
    for step in range(1, 16):
        res = _compare_step_streaming(
            subject_dirs, "cumulative", "mne", step
        )
        if res:
            gmfa_df, topo_df, n_subj = res
            out_dir = OUTPUT_ROOT / "cumulative" / f"step_{step:02d}"
            out_dir.mkdir(parents=True, exist_ok=True)
            prefix = f"step_{step:02d}"
            gmfa_df.to_csv(out_dir / f"{prefix}_gmfa.csv", index=False)
            topo_df.to_csv(out_dir / f"{prefix}_topography.csv", index=False)
            _plot_comparison(gmfa_df, topo_df, out_dir, prefix)
            print(f"  Step {step:2d} | N = {n_subj} | GMFA sig: {(gmfa_df['significant_fdr']).sum()} | Topo sig: {(topo_df['significant_fdr']).sum()}")
        del res
        gc.collect()

    # =====================================================================
    # 3. Individual step injection
    # =====================================================================
    print("\n" + "=" * 60)
    print("INDIVIDUAL STEP INJECTION")
    print("=" * 60)
    for step in range(2, 16):
        res = _compare_step_streaming(
            subject_dirs, "individual", "cumulative", step
        )
        if res:
            gmfa_df, topo_df, n_subj = res
            out_dir = OUTPUT_ROOT / "individual" / f"step_{step:02d}"
            out_dir.mkdir(parents=True, exist_ok=True)
            prefix = f"step_{step:02d}"
            gmfa_df.to_csv(out_dir / f"{prefix}_gmfa.csv", index=False)
            topo_df.to_csv(out_dir / f"{prefix}_topography.csv", index=False)
            _plot_comparison(gmfa_df, topo_df, out_dir, prefix,
                             source_label="Hybrid (MATLAB on MNE)", target_label="Pure MATLAB")
            print(f"  Step {step:2d} | N = {n_subj} | GMFA sig: {(gmfa_df['significant_fdr']).sum()} | Topo sig: {(topo_df['significant_fdr']).sum()}")
        del res
        gc.collect()

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print(f"Results saved to: {OUTPUT_ROOT.resolve()}")
    print("=" * 60)


if __name__ == "__main__":
    main()
