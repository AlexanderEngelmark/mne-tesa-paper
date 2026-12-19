#!/usr/bin/env python
"""Shared constants and I/O helpers for the MNE-TESA comparison."""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import h5py
import numpy as np
import scipy.io
from scipy.stats import pearsonr

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# SET THIS: root directory containing one folder per recording. Each recording
# folder is named {subject}_SP_{site} and contains the raw .set/.fdt files.
DATA_ROOT = Path("/path/to/xnat_eeglab_mne")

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


