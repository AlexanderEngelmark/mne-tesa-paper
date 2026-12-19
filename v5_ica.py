#!/usr/bin/env python3
"""Shared ICA loading and classification helpers for the v5 comparison."""

from __future__ import annotations

import sys
from pathlib import Path
from types import MethodType

import h5py
import mne
import numpy as np
from scipy.io import loadmat

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "mne-tesa"))

from main import DATA_ROOT as DEFAULT_DATA_ROOT  # noqa: E402
from mne_tesa import ICA_TESA, tesa_class_comp  # noqa: E402

# SET THIS: Python executable used for the single-recording pipeline and
# reverse-injection subprocesses.
PYTHON_EXE = Path("/path/to/python")
# SET THIS: MATLAB executable used to launch the comparison scripts.
MATLAB_EXE = Path("/path/to/matlab")
OUT_ROOT = REPO / "analysis_outputs_v5"
INFO_ROOT = OUT_ROOT / "actual_ica_info"
CROSS_ROOT = OUT_ROOT / "cross_classification_v5"
CATEGORIES = ("tmsMuscle", "blink", "lat_eye_move", "persistant_muscle", "elecNoise")


def _ch_names_from_scipy(values: np.ndarray) -> list[str]:
    return [str(x).strip() for x in values.flatten()]


def load_python_info(path: Path) -> dict:
    d = loadmat(path)
    return {
        "unmixing": np.asarray(d["unmixing"], dtype=float),
        "topographies": np.asarray(d["topographies"], dtype=float),
        "ch_names": _ch_names_from_scipy(d["ch_names"]),
    }


def _matlab_label_indices(dataset: h5py.Dataset) -> np.ndarray:
    """Read 1-based MATLAB component labels, preserving empty categories."""
    raw = dataset[...]
    # MATLAB v7.3 stores numeric empty arrays as dimension metadata such as
    # [1, 0] (1 x 0 empty) or [0, 0]. Component labels are 1-based, so any
    # zero identifies this encoding rather than a genuine label array.
    if np.any(raw == 0):
        return np.array([], dtype=int)
    return raw.flatten().astype(int)


def load_matlab_classifier(path: Path) -> dict:
    with h5py.File(path, "r") as f:
        unmixing = f["unmixing"][:].T
        topographies = f["topographies"][:].T
        comp_vars = f["comp_vars"][:].flatten()
        ch_names = [
            "".join(chr(int(c)) for c in f[ref][:].flatten())
            for ref in f["ch_names"][:].flatten()
        ]
        labels = {}
        ica_round = int(path.stem.rsplit("ica", 1)[1])
        for category in CATEGORIES:
            if ica_round == 1 and category != "tmsMuscle":
                # Only TMS-muscle detection is enabled in ICA 1.
                labels[category] = []
                continue
            values = _matlab_label_indices(f["labels"][category])
            # MATLAB labels are 1-based; store Python-compatible 0-based indices.
            labels[category] = sorted((values - 1).tolist())
    return {
        "unmixing": unmixing,
        "topographies": topographies,
        "comp_vars": comp_vars,
        "ch_names": ch_names,
        "labels": labels,
    }


def epochs_for_decomposition(mat_path: Path, ch_names: list[str]) -> mne.Epochs:
    d = loadmat(mat_path)
    data_key = next(k for k in d if k.startswith("mne_EEG"))
    data = np.asarray(d[data_key], dtype=float)
    original_names = _ch_names_from_scipy(d["ch_names"])
    lookup = {name.upper(): i for i, name in enumerate(original_names)}
    indices = [lookup[name.upper()] for name in ch_names]
    data = data[:, indices, :]
    info = mne.create_info(ch_names, sfreq=1000.0, ch_types="eeg")
    epochs = mne.EpochsArray(data, info, tmin=-1.0, verbose=False)
    epochs.set_montage("standard_1020", match_case=False, on_missing="ignore")
    return epochs


def subject_complete(subject: str, out_dir: Path) -> bool:
    if not (OUT_ROOT / f"{subject}_individual_metrics.csv").exists():
        return False
    for round_ in (1, 2):
        for source in ("python", "matlab"):
            if not (out_dir / f"{subject}_{source}_matlab_classifier_ica{round_}.mat").exists():
                return False
            if not (out_dir / f"{subject}_{source}_python_classifier_ica{round_}.json").exists():
                return False
    return True


