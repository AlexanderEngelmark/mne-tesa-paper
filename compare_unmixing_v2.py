#!/usr/bin/env python3
"""
compare_unmixing_v2.py

Compare ICA unmixing matrices between MNE-TESA and MATLAB TESA for each
recording and ICA round, using the matrices extracted by
run_unmixing_matrices.py into analysis_outputs_ica_comp_v2/ica_info/<subject>/
(Python: ica{1,2}_info.mat; MATLAB: <subject>_matlab_ica{1,2}.mat).

Both decompositions were fitted on identical input data (the MATLAB side is the
hybrid injection: MATLAB FastICA on the Python pre-ICA epochs), so any
difference in the matrices reflects the decomposition itself, not the input.

For each (subject, round): channels are aligned by name, components are matched
greedily by absolute topography correlation, and for each matched pair we
report the topography correlation and the unmixing-row correlation.

Outputs:
  analysis_outputs_ica_comp_v2/ica_info/unmixing_comparison_pairs.csv
  analysis_outputs_ica_comp_v2/ica_info/unmixing_comparison_summary.csv

Usage:
    python compare_unmixing_v2.py
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.io import loadmat

INFO_ROOT = Path("analysis_outputs_ica_comp_v2") / "ica_info"


def load_python_ica(path: Path) -> dict:
    d = loadmat(path)
    return {
        "unmixing": d["unmixing"],                       # comps x chans
        "topographies": d["topographies"],               # chans x comps
        "ch_names": [str(c).strip() for c in d["ch_names"].flatten()],
    }


def load_matlab_ica(path: Path) -> dict:
    with h5py.File(path, "r") as f:
        unmixing = f["unmixing"][:].T                    # HDF5 is column-major
        topographies = f["topographies"][:].T
        ch_names = []
        for ref in f["ch_names"][:].flatten():
            ch_names.append("".join(chr(c) for c in f[ref][:].flatten()))
    return {"unmixing": unmixing, "topographies": topographies, "ch_names": ch_names}


def _corr_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Absolute Pearson correlation between each row of a and each row of b."""
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    na = np.linalg.norm(a, axis=1, keepdims=True)
    nb = np.linalg.norm(b, axis=1, keepdims=True)
    na[na == 0] = 1.0
    nb[nb == 0] = 1.0
    return np.abs((a / na) @ (b / nb).T)


def greedy_match(corr: np.ndarray) -> list[tuple[int, int, float]]:
    """Greedy 1-to-1 matching by descending absolute correlation."""
    pairs = []
    corr = corr.copy()
    while corr.size and corr.max() > 0:
        i, j = np.unravel_index(np.argmax(corr), corr.shape)
        pairs.append((int(i), int(j), float(corr[i, j])))
        corr[i, :] = 0
        corr[:, j] = 0
    return pairs


def compare_one(subject: str, round_: int) -> tuple[list[dict], dict]:
    info_dir = INFO_ROOT / subject
    py = load_python_ica(info_dir / f"ica{round_}_info.mat")
    mat = load_matlab_ica(info_dir / f"{subject}_matlab_ica{round_}.mat")

    # Align channels by name (case-insensitive, preserve Python order)
    mat_upper = {c.upper(): i for i, c in enumerate(mat["ch_names"])}
    common_py = [i for i, c in enumerate(py["ch_names"]) if c.upper() in mat_upper]
    common_mat = [mat_upper[py["ch_names"][i].upper()] for i in common_py]

    py_unmix = py["unmixing"][:, common_py]              # comps x common chans
    py_topo = py["topographies"][common_py, :]           # common chans x comps
    mat_unmix = mat["unmixing"][:, common_mat]
    mat_topo = mat["topographies"][common_mat, :]

    matches = greedy_match(_corr_rows(py_topo.T, mat_topo.T))

    pairs = []
    for py_idx, mat_idx, topo_r in matches:
        unmix_r = float(_corr_rows(py_unmix[py_idx : py_idx + 1],
                                   mat_unmix[mat_idx : mat_idx + 1])[0, 0])
        pairs.append(
            {
                "subject": subject,
                "ica_round": round_,
                "py_component": py_idx,
                "matlab_component": mat_idx,
                "topography_abs_r": topo_r,
                "unmixing_abs_r": unmix_r,
            }
        )

    topo_rs = np.array([p["topography_abs_r"] for p in pairs])
    unmix_rs = np.array([p["unmixing_abs_r"] for p in pairs])
    summary = {
        "subject": subject,
        "ica_round": round_,
        "n_components_py": py["unmixing"].shape[0],
        "n_components_matlab": mat["unmixing"].shape[0],
        "n_common_channels": len(common_py),
        "n_matched": len(pairs),
        "mean_topography_abs_r": float(topo_rs.mean()) if len(topo_rs) else np.nan,
        "median_topography_abs_r": float(np.median(topo_rs)) if len(topo_rs) else np.nan,
        "mean_unmixing_abs_r": float(unmix_rs.mean()) if len(unmix_rs) else np.nan,
        "median_unmixing_abs_r": float(np.median(unmix_rs)) if len(unmix_rs) else np.nan,
        "frac_matched_topo_r_ge_0.9": float((topo_rs >= 0.9).mean()) if len(topo_rs) else np.nan,
    }
    return pairs, summary


def main() -> None:
    subjects = sorted(
        d.name for d in INFO_ROOT.iterdir()
        if d.is_dir() and (d / "ica1_info.mat").exists()
    )
    all_pairs, all_summaries = [], []
    for subject in subjects:
        for round_ in (1, 2):
            mat_file = INFO_ROOT / subject / f"{subject}_matlab_ica{round_}.mat"
            if not mat_file.exists():
                print(f"Skipping {subject} ICA {round_}: MATLAB matrices missing")
                continue
            try:
                pairs, summary = compare_one(subject, round_)
            except Exception as exc:  # noqa: BLE001
                print(f"ERROR {subject} ICA {round_}: {exc!r}")
                continue
            all_pairs.extend(pairs)
            all_summaries.append(summary)
            print(
                f"{subject} ICA {round_}: {summary['n_matched']} matched, "
                f"mean topo |r| = {summary['mean_topography_abs_r']:.3f}, "
                f"mean unmixing |r| = {summary['mean_unmixing_abs_r']:.3f}"
            )

    pairs_df = pd.DataFrame(all_pairs)
    summ_df = pd.DataFrame(all_summaries)
    pairs_df.to_csv(INFO_ROOT / "unmixing_comparison_pairs.csv", index=False)
    summ_df.to_csv(INFO_ROOT / "unmixing_comparison_summary.csv", index=False)
    print(f"\nWrote {INFO_ROOT / 'unmixing_comparison_pairs.csv'}")
    print(f"Wrote {INFO_ROOT / 'unmixing_comparison_summary.csv'}")

    print("\n=== Overall ===")
    for round_ in (1, 2):
        sub = summ_df[summ_df["ica_round"] == round_]
        if sub.empty:
            continue
        print(
            f"ICA {round_}: N = {len(sub)} recordings | "
            f"mean topo |r| = {sub['mean_topography_abs_r'].mean():.3f} | "
            f"mean unmixing |r| = {sub['mean_unmixing_abs_r'].mean():.3f} | "
            f"mean frac matched with topo |r| >= 0.9 = "
            f"{sub['frac_matched_topo_r_ge_0.9'].mean():.3f}"
        )


if __name__ == "__main__":
    main()
