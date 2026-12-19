#!/usr/bin/env python3
"""Repeated split-half reliability of final MNE-TESA and MATLAB TESA TEPs.

Each recording's preprocessed epochs are randomly divided into two equally
sized, disjoint halves. TEPs are computed separately for each half, restricted
to 11--250 ms, and downsampled to 60 points using the main analysis method.
GMFA MAD and topography similarity quantify trial-sampling variability within
each pipeline; the preprocessing pipeline itself is not rerun per split.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.io import loadmat

from run_cluster_analysis import _prepare_tep_linear


def _load_python(path: Path) -> tuple[np.ndarray, np.ndarray]:
    data = np.asarray(loadmat(path, variable_names=["mne_EEG14"])["mne_EEG14"])
    # The final Python step is sampled at 1 kHz and spans -1 to +1 s.
    times_ms = np.arange(data.shape[-1], dtype=float) - 1000.0
    return data * 1e6, times_ms


def _load_matlab(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with h5py.File(path, "r") as h5file:
        # Convert the stored epochs x times x channels to epochs x channels x times.
        data = np.transpose(h5file["data"][:], (0, 2, 1))
        times_ms = h5file["times"][:].flatten()
    return data, times_ms


def _tep(data: np.ndarray, indices: np.ndarray, times_ms: np.ndarray) -> np.ndarray:
    matched = [(i, i) for i in range(data.shape[1])]
    return _prepare_tep_linear(
        data[indices], times_ms, 2, matched, scale=1.0
    )


def _gmfa(tep: np.ndarray) -> np.ndarray:
    return np.std(tep, axis=1, ddof=0)


def _topography_z(tep_a: np.ndarray, tep_b: np.ndarray) -> np.ndarray:
    a = tep_a - tep_a.mean(axis=1, keepdims=True)
    b = tep_b - tep_b.mean(axis=1, keepdims=True)
    denominator = np.sqrt(np.sum(a * a, axis=1) * np.sum(b * b, axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.sum(a * b, axis=1) / denominator
        z = np.arctanh(r)
    # Match main._topo: avoid infinities for numerically perfect correlations.
    z = np.where(r >= 0.9999999999, 4.0, z)
    z = np.where(r <= -0.9999999999, -4.0, z)
    return z


def split_half_recording(
    subject: str,
    python_file: Path,
    matlab_file: Path,
    n_splits: int = 100,
    seed: int = 42,
) -> pd.DataFrame:
    """Compute repeated within-pipeline split-half metrics for one recording."""
    rng = np.random.default_rng(seed)
    rows = []
    for pipeline, loader, path in (
        ("MNE-TESA", _load_python, python_file),
        ("MATLAB TESA", _load_matlab, matlab_file),
    ):
        data, times_ms = loader(path)
        n_epochs = data.shape[0]
        if n_epochs < 4:
            raise ValueError(f"Too few final epochs for split-half analysis: {subject} {pipeline}")
        for split in range(n_splits):
            permutation = rng.permutation(n_epochs)
            n_half = n_epochs // 2
            indices_a = permutation[:n_half]
            indices_b = permutation[n_half : 2 * n_half]
            tep_a = _tep(data, indices_a, times_ms)
            tep_b = _tep(data, indices_b, times_ms)
            gmfa_a, gmfa_b = _gmfa(tep_a), _gmfa(tep_b)
            z = _topography_z(tep_a, tep_b)
            mean_z = float(np.nanmean(z))
            rows.append(
                {
                    "subject": subject,
                    "site": subject.rsplit("_", 1)[-1],
                    "pipeline": pipeline,
                    "split": split,
                    "n_epochs": n_epochs,
                    "n_epochs_per_half": n_half,
                    "gmfa_mad": float(np.mean(np.abs(gmfa_a - gmfa_b))),
                    "mean_fisher_z": mean_z,
                    "mean_r": float(np.tanh(mean_z)),
                    "min_r": float(np.nanmin(np.tanh(z))),
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, required=True,
                        help="Directory containing per-recording reliability CSVs")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.input_root.glob("*.csv"))
    if len(files) != 54:
        raise SystemExit(f"Expected 54 reliability files, found {len(files)}")
    data = pd.concat((pd.read_csv(path) for path in files), ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(args.output, index=False)
    summary = data.groupby(["site", "pipeline"], as_index=False).agg(
        n_recordings=("subject", "nunique"),
        n_splits=("split", "nunique"),
        mean_gmfa_mad=("gmfa_mad", "mean"),
        sd_gmfa_mad=("gmfa_mad", "std"),
        mean_fisher_z=("mean_fisher_z", "mean"),
    )
    summary["mean_r"] = np.tanh(summary["mean_fisher_z"])
    summary.to_csv(args.output.with_name("split_half_reliability_by_site.csv"), index=False)
    pooled = data.groupby("pipeline", as_index=False).agg(
        n_recordings=("subject", "nunique"),
        mean_gmfa_mad=("gmfa_mad", "mean"),
        sd_gmfa_mad=("gmfa_mad", "std"),
        mean_fisher_z=("mean_fisher_z", "mean"),
    )
    pooled["mean_r"] = np.tanh(pooled["mean_fisher_z"])
    pooled.to_csv(args.output.with_name("split_half_reliability_pooled.csv"), index=False)
    print(f"Wrote split-half reliability summaries beneath {args.output.parent}")


if __name__ == "__main__":
    main()
