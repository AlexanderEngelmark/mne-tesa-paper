#!/usr/bin/env python
"""
compare_ica_labels.py

Aggregate and compare ICA component labels produced by the MNE-TESA and
MATLAB TESA automated component-selection algorithms.

Reads per-subject JSON files from analysis_outputs_ica_comp/ and writes a
summary CSV with agreement metrics for each subject, ICA round, and artifact
category.

Note: For ICA 1 the pipelines are configured to detect and remove only
TMS-muscle components, so agreement metrics are computed only for the
tmsMuscle category in ICA 1. Counts for other ICA 1 categories are still
reported for reference.
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


CATEGORIES = ["tmsMuscle", "blink", "lat_eye_move", "persistant_muscle", "elecNoise"]
LOCATIONS = ["DLPFC", "FEF", "PP"]


def extract_location(subject_name):
    """Extract stimulation location from a subject folder name.

    Subject folders are named like ``GWM130_SP_DLPFC``; the location is the
    trailing token after the last underscore.
    """
    for loc in LOCATIONS:
        if subject_name.endswith(f"_{loc}") or f"_{loc}_" in subject_name or subject_name.endswith(loc):
            # Handle both ``name_loc`` and ``name_SP_loc`` patterns.
            if subject_name.endswith(loc):
                return loc
    # Fallback: last token if it matches one of the known locations.
    tokens = subject_name.split("_")
    if tokens[-1] in LOCATIONS:
        return tokens[-1]
    if len(tokens) >= 2 and tokens[-2] == "SP" and tokens[-1] in LOCATIONS:
        return tokens[-1]
    return "unknown"


def _to_int_list(x):
    """Normalize a scalar or list of component indices to a sorted list of ints."""
    if x is None:
        return []
    if isinstance(x, int):
        return [x]
    if isinstance(x, float):
        return [int(x)] if not (x != x) else []  # drop NaN
    return sorted(int(v) for v in x)


def load_labels(subject_name, output_dir):
    """Load MNE-TESA and MATLAB TESA labels for one subject if both exist."""
    mne_file = output_dir / f"{subject_name}_mne_tesa_labels.json"
    mat_file = output_dir / f"{subject_name}_matlab_tesa_labels.json"

    if not mne_file.exists() or not mat_file.exists():
        return None

    with open(mne_file) as f:
        mne_labels = json.load(f)
    with open(mat_file) as f:
        mat_labels = json.load(f)

    # Normalize MATLAB single-element arrays that were encoded as scalars
    for labels in (mne_labels, mat_labels):
        for ica_round in ("ica1", "ica2"):
            if ica_round not in labels:
                continue
            for cat in CATEGORIES:
                labels[ica_round][cat] = _to_int_list(labels[ica_round].get(cat, []))

    # Ensure n_components is a scalar int
    for labels in (mne_labels, mat_labels):
        for key in ("n_components_ica1", "n_components_ica2"):
            if key in labels and isinstance(labels[key], list):
                labels[key] = labels[key][0] if labels[key] else None

    # Also normalize nested n_components in each ICA round
    for labels in (mne_labels, mat_labels):
        for ica_round in ("ica1", "ica2"):
            if ica_round not in labels:
                continue
            nc = labels[ica_round].get("n_components")
            if isinstance(nc, list):
                labels[ica_round]["n_components"] = nc[0] if nc else None

    return {"mne": mne_labels, "matlab": mat_labels}


def agreement_metrics(py_set, mat_set, n_components):
    """Compute agreement metrics between two sets of component indices."""
    inter = py_set & mat_set
    union = py_set | mat_set
    py_only = py_set - mat_set
    mat_only = mat_set - py_set
    neither = set(range(n_components)) - union

    n_py = len(py_set)
    n_mat = len(mat_set)
    n_inter = len(inter)
    n_union = len(union)
    n_py_only = len(py_only)
    n_mat_only = len(mat_only)
    n_neither = len(neither)

    jaccard = n_inter / n_union if n_union > 0 else float("nan")

    # Treat MATLAB as reference
    sensitivity = n_inter / n_mat if n_mat > 0 else float("nan")
    specificity = n_neither / (n_components - n_mat) if (n_components - n_mat) > 0 else float("nan")

    # Treat Python as reference
    sensitivity_py = n_inter / n_py if n_py > 0 else float("nan")
    specificity_py = n_neither / (n_components - n_py) if (n_components - n_py) > 0 else float("nan")

    return {
        "n_py": n_py,
        "n_matlab": n_mat,
        "n_agreement": n_inter,
        "n_union": n_union,
        "n_py_only": n_py_only,
        "n_matlab_only": n_mat_only,
        "n_neither": n_neither,
        "jaccard": jaccard,
        "sensitivity_vs_matlab": sensitivity,
        "specificity_vs_matlab": specificity,
        "sensitivity_vs_py": sensitivity_py,
        "specificity_vs_py": specificity_py,
    }


def compare_subject(labels):
    """Return list of per-category comparison rows for one subject."""
    rows = []
    mne = labels["mne"]
    matlab = labels["matlab"]

    for ica_round in ["ica1", "ica2"]:
        mne_ica = mne.get(ica_round, {})
        mat_ica = matlab.get(ica_round, {})

        # Number of components: prefer explicit field, else infer from union of labels
        n_components = None
        if ica_round == "ica1":
            n_components = mne.get("n_components_ica1") or mat_ica.get("n_components")
        else:
            n_components = mne.get("n_components_ica2") or mat_ica.get("n_components")

        # Fallback: infer from max labeled component index + 1
        if n_components is None:
            all_indices = []
            for cat in CATEGORIES:
                all_indices.extend(mne_ica.get(cat, []))
                all_indices.extend(mat_ica.get(cat, []))
            n_components = max(all_indices) + 1 if all_indices else 0

        # ICA 1: both pipelines are configured to detect/remove only TMS-muscle
        # components, so agreement metrics for other categories are not meaningful.
        categories_to_compare = ["tmsMuscle"] if ica_round == "ica1" else CATEGORIES

        for cat in CATEGORIES:
            py_set = set(mne_ica.get(cat, []))
            mat_set = set(mat_ica.get(cat, []))

            if cat in categories_to_compare:
                metrics = agreement_metrics(py_set, mat_set, n_components)
            else:
                # Keep counts for reference, but do not compute agreement metrics.
                metrics = {
                    "n_py": len(py_set),
                    "n_matlab": len(mat_set),
                    "n_agreement": float("nan"),
                    "n_union": float("nan"),
                    "n_py_only": float("nan"),
                    "n_matlab_only": float("nan"),
                    "n_neither": float("nan"),
                    "jaccard": float("nan"),
                    "sensitivity_vs_matlab": float("nan"),
                    "specificity_vs_matlab": float("nan"),
                    "sensitivity_vs_py": float("nan"),
                    "specificity_vs_py": float("nan"),
                }

            row = {
                "subject": mne.get("subject", "unknown"),
                "ica_round": ica_round,
                "category": cat,
                "n_components": n_components,
            }
            row.update(metrics)
            rows.append(row)

    return rows


def count_summary_rows(labels, location):
    """Return per-subject count rows for each ICA round and category.

    Count-based comparison avoids the ICA permutation problem: we only compare
    *how many* components each pipeline labeled in a given category, not which
    component indices were labeled.
    """
    rows = []
    mne = labels["mne"]
    matlab = labels["matlab"]
    subject = mne.get("subject", "unknown")

    for ica_round in ["ica1", "ica2"]:
        mne_ica = mne.get(ica_round, {})
        mat_ica = matlab.get(ica_round, {})

        # ICA 1: only tmsMuscle is comparable; other categories are not removed.
        categories_to_compare = ["tmsMuscle"] if ica_round == "ica1" else CATEGORIES

        for cat in categories_to_compare:
            n_py = len(set(mne_ica.get(cat, [])))
            n_mat = len(set(mat_ica.get(cat, [])))
            rows.append({
                "subject": subject,
                "location": location,
                "ica_round": ica_round,
                "category": cat,
                "n_py": n_py,
                "n_matlab": n_mat,
                "count_diff": n_py - n_mat,
                "count_abs_diff": abs(n_py - n_mat),
                "both_zero": (n_py == 0) and (n_mat == 0),
            })

    return rows


def _paired_test(diff):
    """Run Shapiro-Wilk + paired t-test or Wilcoxon signed-rank test."""
    diff = np.asarray(diff, dtype=float)
    diff = diff[~np.isnan(diff)]
    if len(diff) < 3:
        return {"test_statistic": np.nan, "p_value": np.nan, "test_used": "insufficient"}
    if np.std(diff, ddof=1) < 1e-12:
        return {"test_statistic": 0.0, "p_value": 1.0, "test_used": "constant"}
    shapiro = stats.shapiro(diff)
    if shapiro.pvalue < 0.05:
        res = stats.wilcoxon(diff)
        return {"test_statistic": res.statistic, "p_value": res.pvalue, "test_used": "wilcoxon"}
    res = stats.ttest_rel(np.zeros_like(diff), diff)
    return {"test_statistic": res.statistic, "p_value": res.pvalue, "test_used": "paired_t"}


def aggregate_counts_by_location(count_df):
    """Aggregate count-based comparison statistics per location/round/category."""
    agg_rows = []
    for (location, ica_round, category), group in count_df.groupby(
        ["location", "ica_round", "category"], sort=False
    ):
        n_subjects = len(group)
        mean_py = group["n_py"].mean()
        mean_mat = group["n_matlab"].mean()
        diff = group["count_diff"].to_numpy()
        test_res = _paired_test(diff)

        # Correlation across subjects (only meaningful when variance exists)
        py_counts = group["n_py"].to_numpy()
        mat_counts = group["n_matlab"].to_numpy()
        if len(py_counts) >= 3 and np.std(py_counts) > 0 and np.std(mat_counts) > 0:
            pearson_r, pearson_p = stats.pearsonr(py_counts, mat_counts)
            spearman_r, spearman_p = stats.spearmanr(py_counts, mat_counts)
        else:
            pearson_r = pearson_p = spearman_r = spearman_p = np.nan

        agg_rows.append({
            "location": location,
            "ica_round": ica_round,
            "category": category,
            "n_subjects": n_subjects,
            "mean_n_py": mean_py,
            "mean_n_matlab": mean_mat,
            "mean_count_diff": np.mean(diff),
            "sd_count_diff": np.std(diff, ddof=1),
            "mean_abs_count_diff": group["count_abs_diff"].mean(),
            "n_both_zero": int(group["both_zero"].sum()),
            "test_statistic": test_res["test_statistic"],
            "p_value": test_res["p_value"],
            "test_used": test_res["test_used"],
            "pearson_r": pearson_r,
            "pearson_p": pearson_p,
            "spearman_r": spearman_r,
            "spearman_p": spearman_p,
        })

    return pd.DataFrame(agg_rows)


def main():
    parser = argparse.ArgumentParser(
        description="Compare MNE-TESA and MATLAB TESA ICA component labels."
    )
    parser.add_argument(
        "--labels_dir",
        default="analysis_outputs_ica_comp",
        help="Directory containing *_mne_tesa_labels.json and *_matlab_tesa_labels.json files.",
    )
    parser.add_argument(
        "--output",
        default="analysis_outputs_ica_comp/ica_label_comparison_summary.csv",
        help="Path to write the summary CSV.",
    )
    args = parser.parse_args()

    labels_dir = Path(args.labels_dir)
    labels_dir.mkdir(parents=True, exist_ok=True)

    # Find all subjects that have both label files
    mne_files = sorted(labels_dir.glob("*_mne_tesa_labels.json"))
    subject_names = [f.stem.replace("_mne_tesa_labels", "") for f in mne_files]

    all_rows = []
    count_rows = []
    for subject in subject_names:
        labels = load_labels(subject, labels_dir)
        if labels is None:
            print(f"Skipping {subject}: missing one of the label files.")
            continue
        location = extract_location(subject)

        rows = compare_subject(labels)
        for row in rows:
            row["location"] = location
        all_rows.extend(rows)

        count_rows.extend(count_summary_rows(labels, location))

    if not all_rows:
        print("No matched label pairs found. Exiting.")
        return

    # Index-based summary (kept for reference; Jaccard/sensitivity are NaN for
    # non-tmsMuscle ICA 1 categories).
    df = pd.DataFrame(all_rows)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved index-based comparison summary to {output_path}")

    # Count-based summary (the meaningful comparison for ICA labels).
    count_df = pd.DataFrame(count_rows)
    count_output = output_path.parent / "ica_label_count_summary.csv"
    count_df.to_csv(count_output, index=False)
    print(f"Saved count-based comparison summary to {count_output}")

    # Location-aggregated count summary.
    agg_df = aggregate_counts_by_location(count_df)
    agg_output = output_path.parent / "ica_label_count_by_location.csv"
    agg_df.to_csv(agg_output, index=False)
    print(f"Saved location-aggregated count summary to {agg_output}")

    print(f"Subjects compared: {df['subject'].nunique()}")
    print("Subjects per location:")
    print(count_df.groupby("location")["subject"].nunique().to_string())


if __name__ == "__main__":
    main()
