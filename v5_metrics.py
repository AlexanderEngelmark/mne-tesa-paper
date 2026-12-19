#!/usr/bin/env python3
"""Per-recording metric and snapshot helpers for the v5 comparison."""

from __future__ import annotations

import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.io import loadmat

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from main import (  # noqa: E402
    MNE_STEP_FILES,
    N_TIME_POINTS,
    T_MAX_MS,
    T_MIN_MS,
    VOLTS_TO_UVOLTS,
    _gmfa,
    _load_hdf5,
    _load_mne,
    _match_channels,
    _topo,
)
from run_cluster_analysis import _prepare_tep_linear  # noqa: E402

PROTECTED_SUBDIRS = ["mne", "cumulative", "individual"]


# ---------------------------------------------------------------------------
# Safety snapshot of existing outputs
# ---------------------------------------------------------------------------

def snapshot_existing(data_root: Path) -> dict:
    """Record file count and total bytes for each protected folder."""
    snap = {}
    for subj in sorted(d for d in data_root.iterdir() if d.is_dir()):
        entry = {}
        for sub in PROTECTED_SUBDIRS:
            d = subj / sub
            if not d.exists():
                entry[sub] = None
                continue
            files = [f for f in d.rglob("*") if f.is_file()]
            entry[sub] = {
                "n_files": len(files),
                "total_bytes": sum(f.stat().st_size for f in files),
            }
        snap[subj.name] = entry
    return snap


def verify_snapshot(snap: dict, data_root: Path) -> list[str]:
    """Return a list of human-readable differences (empty = all unchanged)."""
    problems = []
    current = snapshot_existing(data_root)
    for subj, entry in snap.items():
        for sub, old in entry.items():
            new = current.get(subj, {}).get(sub)
            if old is None and new is None:
                continue
            if old is None or new is None:
                problems.append(f"{subj}/{sub}: existed={old is not None} -> {new is not None}")
                continue
            if old != new:
                problems.append(f"{subj}/{sub}: {old} -> {new}")
    return problems


# ---------------------------------------------------------------------------
# Metric computation (mirrors run_cluster_analysis._load_subject_pair, but
# with explicit file paths so the Python side can live in a tmp directory)
# ---------------------------------------------------------------------------

def _times_from_cumulative(cum_path: Path) -> np.ndarray:
    try:
        with h5py.File(cum_path, "r") as f:
            return f["times"][:].flatten()
    except Exception:
        return np.linspace(-1000, 999, 2000)


def compare_files(matlab_file: Path, mne_file: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (gmfa_matlab, gmfa_mne, r, z), each of length N_TIME_POINTS."""
    src_data, src_times, src_ch, _ = _load_hdf5(matlab_file, slice_time=True)
    tgt_data, tgt_ch, _ = _load_mne(mne_file)
    tgt_times = _times_from_cumulative(matlab_file)

    matched = _match_channels(src_ch, tgt_ch)
    if len(matched) == 0:
        raise ValueError("no common channels")

    tep_a = _prepare_tep_linear(src_data, src_times, 1, matched, scale=1.0)
    tep_b = _prepare_tep_linear(tgt_data, tgt_times, 2, matched, scale=VOLTS_TO_UVOLTS)

    r, z = _topo(tep_a, tep_b)
    return _gmfa(tep_a), _gmfa(tep_b), r, z


def metrics_individual(tmp_mne_dir: Path, tmp_ind_dir: Path, name: str) -> pd.DataFrame:
    """Individual comparison: tmp hybrid (MATLAB step k) vs tmp Python step k."""
    times = np.linspace(T_MIN_MS, T_MAX_MS, N_TIME_POINTS)
    rows = []
    for step in range(2, 16):
        ind_file = tmp_ind_dir / f"{name}_individual_step{step}.mat"
        mne_file = tmp_mne_dir / MNE_STEP_FILES.get(step, "")
        if not ind_file.exists() or not mne_file.exists():
            print(f"  [{name}] individual step {step}: missing file, skipped")
            continue
        try:
            gmfa_a, gmfa_b, r, z = compare_files(ind_file, mne_file)
        except Exception as exc:
            print(f"  [{name}] individual step {step}: metric error: {exc}")
            continue
        rows.append(
            pd.DataFrame(
                {
                    "step": step,
                    "time_ms": times,
                    "gmfa_matlab": gmfa_a,  # hybrid: MATLAB step on Python input
                    "gmfa_mne": gmfa_b,     # pure Python step k
                    "r": r,
                    "fisher_z": z,
                }
            )
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def _load_reverse(path: Path) -> tuple[np.ndarray, list[str]]:
    key = next(
        name for name, _, _ in __import__("scipy.io").io.whosmat(path)
        if name.startswith("mne_reverse_step")
    )
    mat = loadmat(path, variable_names=[key, "ch_names"])
    names = [str(value).strip() for value in mat["ch_names"].flatten()]
    return mat[key], names


def _load_pair(data_root: Path, reverse_root: Path, subject: str, step: int):
    matlab_path = (
        data_root / subject / "cumulative" / f"{subject}_cumulative_step{step}.mat"
    )
    reverse_path = (
        reverse_root / subject / f"{subject}_reverse_python_step{step}.mat"
    )
    if not matlab_path.is_file() or not reverse_path.is_file():
        raise FileNotFoundError(f"Missing step-{step} input for {subject}")

    matlab_data, window_times, matlab_ch, _ = _load_hdf5(
        matlab_path, slice_time=True
    )
    with h5py.File(matlab_path, "r") as h5file:
        full_times = h5file["times"][:].flatten()
    reverse_data, reverse_ch = _load_reverse(reverse_path)

    matched = _match_channels(matlab_ch, reverse_ch)
    if not matched:
        raise ValueError(f"No common channels for {subject}, step {step}")
    matlab_tep = _prepare_tep_linear(
        matlab_data, window_times, axis_time=1, matched_indices=matched
    )
    reverse_tep = _prepare_tep_linear(
        reverse_data,
        full_times,
        axis_time=2,
        matched_indices=matched,
        scale=VOLTS_TO_UVOLTS,
    )
    gmfa_matlab = _gmfa(matlab_tep)
    gmfa_python = _gmfa(reverse_tep)
    _, fisher_z = _topo(matlab_tep, reverse_tep)
    return gmfa_matlab, gmfa_python, fisher_z


