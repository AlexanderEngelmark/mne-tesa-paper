#!/usr/bin/env python
"""
summarise_ica_category_comparison.py

Aggregate the per-subject category-wise ICA comparison into a paper-ready
table of counts, count differences, matched proportions, and topography
correlations. Also writes a LaTeX table snippet.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def summarise(summary_csv, output_dir):
    df = pd.read_csv(summary_csv)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Drop categories with zero components in both pipelines for all subjects
    df = df[(df["n_mne"] > 0) | (df["n_matlab"] > 0)].copy()

    # Proportion of classified components that have a counterpart
    df["prop_mne_matched"] = np.where(
        df["n_mne"] > 0, df["n_mne_matched"] / df["n_mne"], np.nan
    )
    df["prop_matlab_matched"] = np.where(
        df["n_matlab"] > 0, df["n_matlab_matched"] / df["n_matlab"], np.nan
    )

    grouped = df.groupby(["ica_round", "category"])

    rows = []
    for (ica_round, category), sub in grouped:
        n_subjects = len(sub)
        rows.append({
            "ica_round": ica_round,
            "category": category,
            "n_subjects": n_subjects,
            "n_mne_mean": sub["n_mne"].mean(),
            "n_mne_sd": sub["n_mne"].std(ddof=0),
            "n_matlab_mean": sub["n_matlab"].mean(),
            "n_matlab_sd": sub["n_matlab"].std(ddof=0),
            "count_diff_mean": sub["count_diff"].mean(),
            "count_diff_sd": sub["count_diff"].std(ddof=0),
            "prop_mne_matched_mean": sub["prop_mne_matched"].mean(),
            "prop_matlab_matched_mean": sub["prop_matlab_matched"].mean(),
            "mean_corr_matched_mean": sub["mean_corr_matched"].mean(),
            "mean_corr_matched_median": sub["mean_corr_matched"].median(),
            "mean_corr_matched_min": sub["mean_corr_matched"].min(),
            "mean_corr_matched_max": sub["mean_corr_matched"].max(),
        })

    agg = pd.DataFrame(rows)
    agg_path = output_dir / "ica_category_comparison_aggregate.csv"
    agg.to_csv(agg_path, index=False)
    print(f"Saved aggregate summary to {agg_path}")

    # LaTeX table snippet
    tex_lines = [
        "\\begin{table}[htbp]",
        "\\centering",
        "\\caption{Category-wise agreement of ICA component classifications between MNE-TESA and MATLAB-TESA.}",
        "\\label{tab:ica_category_agreement}",
        "\\begin{tabular}{llrrrrrr}",
        "\\toprule",
        "ICA round & Category & $\\bar{n}_{\\text{MNE}}$ & $\\bar{n}_{\\text{MATLAB}}$ & $\\Delta$ count & $\\bar{r}_{\\text{matched}}$ & $\\%_{\\text{MNE}}$ & $\\%_{\\text{MATLAB}}$ \\\\",
        "\\midrule",
    ]

    for _, row in agg.iterrows():
        tex_lines.append(
            f"{int(row['ica_round'])} & {row['category']} & "
            f"{row['n_mne_mean']:.1f} ({row['n_mne_sd']:.1f}) & "
            f"{row['n_matlab_mean']:.1f} ({row['n_matlab_sd']:.1f}) & "
            f"{row['count_diff_mean']:.1f} ({row['count_diff_sd']:.1f}) & "
            f"{row['mean_corr_matched_mean']:.2f} & "
            f"{row['prop_mne_matched_mean']*100:.0f} & "
            f"{row['prop_matlab_matched_mean']*100:.0f} \\\\"
        )

    tex_lines.extend([
        "\\bottomrule",
        "\\end{tabular}",
        "\\end{table}",
    ])

    tex_path = output_dir / "ica_category_comparison_table.tex"
    tex_path.write_text("\n".join(tex_lines))
    print(f"Saved LaTeX table to {tex_path}")

    return agg


def main():
    parser = argparse.ArgumentParser(
        description="Aggregate category-wise ICA comparison results."
    )
    parser.add_argument("summary_csv", help="Path to ica_component_category_match_summary.csv")
    parser.add_argument("--output_dir", default=".", help="Where to write aggregate outputs")
    args = parser.parse_args()
    summarise(args.summary_csv, args.output_dir)


if __name__ == "__main__":
    main()
