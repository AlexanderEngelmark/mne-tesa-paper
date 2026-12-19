#!/usr/bin/env python3
"""Aggregate the non-destructive v3 reviewer follow-up outputs.

Run after run_review_followup_v3.py has completed all 54 recordings.
All outputs are written beneath analysis_outputs_v3/; v1/v2 outputs and the
study dataset are only read.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

from compare_unmixing_v2 import _corr_rows, greedy_match
from main import DATA_ROOT, _load_hdf5
from run_review_followup_v3 import (
    CATEGORIES,
    CROSS_ROOT,
    INFO_ROOT,
    OUT_ROOT,
    _matlab_label_indices,
    load_matlab_classifier,
    load_python_info,
)


def _labels_from_hdf5(group: h5py.Group) -> dict[str, list[int]]:
    labels = {}
    for category in CATEGORIES:
        values = _matlab_label_indices(group[category])
        labels[category] = sorted((values - 1).tolist())
    return labels


def _union(labels: dict[str, list[int]]) -> set[int]:
    return set().union(*(set(labels[c]) for c in CATEGORIES))


def _label_for_component(labels: dict[str, list[int]], component: int) -> str:
    matches = [c for c in CATEGORIES if component in labels[c]]
    return ";".join(matches)


def _jaccard(a: set[int], b: set[int]) -> float:
    union = a | b
    return len(a & b) / len(union) if union else 1.0


def load_own_matlab(subject: str, round_: int) -> dict:
    path = INFO_ROOT / subject / f"{subject}_matlab_own_ica{round_}.mat"
    with h5py.File(path, "r") as f:
        return {
            "unmixing": f["unmixing"][:].T,
            "topographies": f["topographies"][:].T,
            "ch_names": [
                "".join(chr(int(c)) for c in f[ref][:].flatten())
                for ref in f["ch_names"][:].flatten()
            ],
            "labels": _labels_from_hdf5(f["labels"]),
        }


def component_variance(data: np.ndarray, unmixing: np.ndarray) -> np.ndarray:
    sources = np.einsum("kc,etc->ekt", unmixing, data)
    variances = np.var(sources.mean(axis=0), axis=1, ddof=1)
    return 100 * variances / variances.sum()


def summarize_cross_classification() -> None:
    category_rows = []
    overall_rows = []
    component_rows = []
    unmixing_rows = []
    subjects = sorted(d.name for d in CROSS_ROOT.iterdir() if d.is_dir())
    if len(subjects) != 54:
        raise RuntimeError(f"Expected 54 cross-classification folders, found {len(subjects)}")

    for subject in subjects:
        out_dir = CROSS_ROOT / subject
        for round_ in (1, 2):
            for decomposition in ("python", "matlab"):
                python_payload = json.loads(
                    (out_dir / f"{subject}_{decomposition}_python_classifier_ica{round_}.json").read_text()
                )
                matlab_payload = load_matlab_classifier(
                    out_dir / f"{subject}_{decomposition}_matlab_classifier_ica{round_}.mat"
                )
                py_labels = python_payload["labels"]
                mat_labels = matlab_payload["labels"]
                comp_vars = np.asarray(python_payload["comp_vars"])
                if not np.allclose(comp_vars, matlab_payload["comp_vars"], rtol=1e-6, atol=1e-4):
                    raise RuntimeError(f"Variance mismatch: {subject} ICA {round_} {decomposition}")
                py_union, mat_union = _union(py_labels), _union(mat_labels)
                n_components = int(python_payload["n_components"])
                overall_rows.append({
                    "subject": subject,
                    "ica_round": round_,
                    "decomposition": decomposition,
                    "n_components": n_components,
                    "python_removed": len(py_union),
                    "matlab_removed": len(mat_union),
                    "python_retained": n_components - len(py_union),
                    "matlab_retained": n_components - len(mat_union),
                    "python_removed_variance_pct": comp_vars[sorted(py_union)].sum() if py_union else 0.0,
                    "matlab_removed_variance_pct": comp_vars[sorted(mat_union)].sum() if mat_union else 0.0,
                    "overall_jaccard": _jaccard(py_union, mat_union),
                    "exact_overall_agreement": py_union == mat_union,
                })
                for category in CATEGORIES:
                    py_set, mat_set = set(py_labels[category]), set(mat_labels[category])
                    category_rows.append({
                        "subject": subject,
                        "ica_round": round_,
                        "decomposition": decomposition,
                        "category": category,
                        "python_count": len(py_set),
                        "matlab_count": len(mat_set),
                        "intersection": len(py_set & mat_set),
                        "union": len(py_set | mat_set),
                        "jaccard": _jaccard(py_set, mat_set),
                    })
                for component in range(n_components):
                    component_rows.append({
                        "subject": subject,
                        "ica_round": round_,
                        "decomposition": decomposition,
                        "component": component,
                        "variance_pct": comp_vars[component],
                        "python_label": _label_for_component(py_labels, component),
                        "matlab_label": _label_for_component(mat_labels, component),
                    })

            # Compare newly fitted, epoch-matched decompositions directly.
            py_info = load_python_info(INFO_ROOT / subject / f"ica{round_}_info.mat")
            mat_info = load_matlab_classifier(
                out_dir / f"{subject}_matlab_matlab_classifier_ica{round_}.mat"
            )
            mat_upper = {c.upper(): i for i, c in enumerate(mat_info["ch_names"])}
            common_py = [i for i, c in enumerate(py_info["ch_names"]) if c.upper() in mat_upper]
            common_mat = [mat_upper[py_info["ch_names"][i].upper()] for i in common_py]
            py_unmix = py_info["unmixing"][:, common_py]
            py_topo = py_info["topographies"][common_py, :]
            mat_unmix = mat_info["unmixing"][:, common_mat]
            mat_topo = mat_info["topographies"][common_mat, :]
            matches = greedy_match(_corr_rows(py_topo.T, mat_topo.T))
            topo_rs, unmix_rs = [], []
            for py_idx, mat_idx, topo_r in matches:
                topo_rs.append(topo_r)
                unmix_rs.append(float(_corr_rows(
                    py_unmix[py_idx:py_idx + 1], mat_unmix[mat_idx:mat_idx + 1]
                )[0, 0]))
            unmixing_rows.append({
                "subject": subject,
                "ica_round": round_,
                "n_components_py": py_info["unmixing"].shape[0],
                "n_components_matlab": mat_info["unmixing"].shape[0],
                "n_matched": len(matches),
                "mean_topography_abs_r": np.mean(topo_rs),
                "median_topography_abs_r": np.median(topo_rs),
                "mean_unmixing_abs_r": np.mean(unmix_rs),
                "median_unmixing_abs_r": np.median(unmix_rs),
                "frac_matched_topo_r_ge_0.9": np.mean(np.asarray(topo_rs) >= 0.9),
            })

    category_df = pd.DataFrame(category_rows)
    overall_df = pd.DataFrame(overall_rows)
    category_df.to_csv(OUT_ROOT / "cross_classification_by_category.csv", index=False)
    overall_df.to_csv(OUT_ROOT / "cross_classification_overall.csv", index=False)
    pd.DataFrame(component_rows).to_csv(OUT_ROOT / "component_variance.csv", index=False)
    category_df.groupby(["ica_round", "decomposition", "category"], as_index=False).agg(
        mean_python_count=("python_count", "mean"),
        mean_matlab_count=("matlab_count", "mean"),
        mean_jaccard=("jaccard", "mean"),
        mean_intersection=("intersection", "mean"),
        n_recordings=("subject", "nunique"),
    ).to_csv(OUT_ROOT / "cross_classification_category_summary.csv", index=False)
    overall_df.groupby(["ica_round", "decomposition"], as_index=False).agg(
        mean_components=("n_components", "mean"),
        mean_python_retained=("python_retained", "mean"),
        mean_matlab_retained=("matlab_retained", "mean"),
        mean_python_removed_variance_pct=("python_removed_variance_pct", "mean"),
        mean_matlab_removed_variance_pct=("matlab_removed_variance_pct", "mean"),
        mean_overall_jaccard=("overall_jaccard", "mean"),
        exact_agreement_proportion=("exact_overall_agreement", "mean"),
        n_recordings=("subject", "nunique"),
    ).to_csv(OUT_ROOT / "cross_classification_summary.csv", index=False)
    pd.DataFrame(unmixing_rows).to_csv(OUT_ROOT / "unmixing_comparison_summary.csv", index=False)


def summarize_actual_pipelines() -> None:
    summary_rows = []
    component_rows = []
    subjects = sorted(d.name for d in CROSS_ROOT.iterdir() if d.is_dir())
    for subject in subjects:
        for round_ in (1, 2):
            # Actual Python pipeline outputs from the controlled analysis.
            payload = json.loads(
                (CROSS_ROOT / subject / f"{subject}_python_python_classifier_ica{round_}.json").read_text()
            )
            for pipeline, labels, comp_vars in (
                ("MNE-TESA", payload["labels"], np.asarray(payload["comp_vars"])),
            ):
                removed = _union(labels)
                n_components = int(payload["n_components"])
                summary_rows.append({
                    "subject": subject, "ica_round": round_, "pipeline": pipeline,
                    "n_components": n_components, "n_removed": len(removed),
                    "n_retained": n_components - len(removed),
                    "removed_variance_pct": comp_vars[sorted(removed)].sum() if removed else 0.0,
                    "retained_variance_pct": 100 - (comp_vars[sorted(removed)].sum() if removed else 0.0),
                })

            # Actual MATLAB own-chain decomposition and labels, with variance
            # reconstructed from the untouched cumulative pre-ICA data.
            own = load_own_matlab(subject, round_)
            cumulative_step = 6 if round_ == 1 else 11
            path = DATA_ROOT / subject / "cumulative" / f"{subject}_cumulative_step{cumulative_step}.mat"
            data, _, data_ch_names, _ = _load_hdf5(path, slice_time=False)
            lookup = {c.upper(): i for i, c in enumerate(data_ch_names)}
            indices = [lookup[c.upper()] for c in own["ch_names"]]
            comp_vars = component_variance(data[:, :, indices], own["unmixing"])
            removed = _union(own["labels"])
            n_components = own["unmixing"].shape[0]
            summary_rows.append({
                "subject": subject, "ica_round": round_, "pipeline": "MATLAB TESA",
                "n_components": n_components, "n_removed": len(removed),
                "n_retained": n_components - len(removed),
                "removed_variance_pct": comp_vars[sorted(removed)].sum() if removed else 0.0,
                "retained_variance_pct": 100 - (comp_vars[sorted(removed)].sum() if removed else 0.0),
            })
            for component in range(n_components):
                component_rows.append({
                    "subject": subject, "ica_round": round_, "pipeline": "MATLAB TESA",
                    "component": component, "variance_pct": comp_vars[component],
                    "label": _label_for_component(own["labels"], component),
                })

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT_ROOT / "actual_pipeline_component_summary.csv", index=False)
    summary.groupby(["ica_round", "pipeline"], as_index=False).agg(
        mean_components=("n_components", "mean"),
        mean_removed=("n_removed", "mean"),
        mean_retained=("n_retained", "mean"),
        mean_removed_variance_pct=("removed_variance_pct", "mean"),
        mean_retained_variance_pct=("retained_variance_pct", "mean"),
        n_recordings=("subject", "nunique"),
    ).to_csv(OUT_ROOT / "actual_pipeline_component_summary_by_pipeline.csv", index=False)
    pd.DataFrame(component_rows).to_csv(OUT_ROOT / "actual_matlab_component_variance.csv", index=False)


def summarize_interpolation_windows() -> None:
    rows = []
    for path in sorted(OUT_ROOT.glob("*_individual_metrics.csv")):
        subject = path.name.replace("_individual_metrics.csv", "")
        data = pd.read_csv(path)
        data["abs_difference"] = (data["gmfa_matlab"] - data["gmfa_mne"]).abs()
        for step in (3, 8, 13):
            step_data = data[data["step"] == step]
            for region, mask in (
                ("11-15.1_ms", step_data["time_ms"] <= 15.1),
                ("after_15.1_ms", step_data["time_ms"] > 15.1),
            ):
                selected = step_data[mask]
                rows.append({
                    "subject": subject, "step": step, "region": region,
                    "mad": selected["abs_difference"].mean(),
                    "max_abs_difference": selected["abs_difference"].max(),
                    "n_timepoints": len(selected),
                })
    pd.DataFrame(rows).to_csv(OUT_ROOT / "interpolation_window_check.csv", index=False)


def main() -> None:
    metric_files = list(OUT_ROOT.glob("*_individual_metrics.csv"))
    if len(metric_files) != 54:
        raise SystemExit(f"Expected 54 individual metric files, found {len(metric_files)}")
    subprocess.run(
        [sys.executable, "aggregate_metrics_v2.py", "--in-root", str(OUT_ROOT),
         "--out-root", str(OUT_ROOT / "aggregate")],
        check=True,
    )
    summarize_cross_classification()
    summarize_actual_pipelines()
    summarize_interpolation_windows()
    print(f"All reviewer follow-up summaries written to {OUT_ROOT}")


if __name__ == "__main__":
    main()
