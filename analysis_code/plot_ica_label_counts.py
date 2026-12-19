#!/usr/bin/env python
"""Generate publication-ready figures for the count-based ICA label comparison.

Reads ``analysis_outputs_ica_comp/ica_label_count_summary.csv`` and writes
PNG figures to ``analysis_outputs_ica_comp/figures/``.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_mean_counts(count_df, out_dir):
    """Grouped bar chart of mean component counts per pipeline/location/category."""
    locations = ["DLPFC", "FEF", "PP"]
    ica_rounds = ["ica1", "ica2"]

    fig, axes = plt.subplots(
        nrows=2, ncols=3, figsize=(14, 8), sharey=False, constrained_layout=True
    )

    for row_idx, ica_round in enumerate(ica_rounds):
        for col_idx, location in enumerate(locations):
            ax = axes[row_idx, col_idx]
            sub = count_df[(count_df["ica_round"] == ica_round) & (count_df["location"] == location)]
            if sub.empty:
                ax.set_visible(False)
                continue

            summary = (
                sub.groupby("category")[["n_py", "n_matlab"]]
                .mean()
                .reindex([c for c in count_df["category"].unique() if c in sub["category"].unique()])
            )

            x = range(len(summary))
            width = 0.35
            ax.bar([i - width / 2 for i in x], summary["n_py"], width, label="MNE-TESA", color="#1f77b4")
            ax.bar([i + width / 2 for i in x], summary["n_matlab"], width, label="MATLAB TESA", color="#ff7f0e")

            ax.set_xticks(x)
            ax.set_xticklabels(summary.index, rotation=45, ha="right")
            ax.set_ylabel("Mean number of components")
            ax.set_title(f"{ica_round.upper()} — {location}")
            ax.legend(frameon=False)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    fig.suptitle("ICA component counts by pipeline, location, and artifact category", fontsize=14)
    out_path = out_dir / "ica_label_count_mean_bars.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}")


def plot_scatter_counts(count_df, out_dir):
    """Scatter plots of Python vs MATLAB counts per category, coloured by location."""
    categories = count_df["category"].unique().tolist()
    ica_rounds = ["ica1", "ica2"]
    colors = {"DLPFC": "#1f77b4", "FEF": "#2ca02c", "PP": "#d62728"}

    fig, axes = plt.subplots(
        nrows=len(ica_rounds), ncols=len(categories), figsize=(16, 7), constrained_layout=True
    )

    for row_idx, ica_round in enumerate(ica_rounds):
        for col_idx, category in enumerate(categories):
            ax = axes[row_idx, col_idx]
            sub = count_df[(count_df["ica_round"] == ica_round) & (count_df["category"] == category)]
            if sub.empty:
                ax.set_visible(False)
                continue

            for location, group in sub.groupby("location"):
                ax.scatter(
                    group["n_matlab"],
                    group["n_py"],
                    alpha=0.6,
                    s=40,
                    color=colors.get(location, "gray"),
                    label=location,
                )

            max_val = max(sub["n_py"].max(), sub["n_matlab"].max())
            if max_val > 0:
                ax.plot([0, max_val], [0, max_val], "k--", lw=1, alpha=0.5)
            ax.set_xlabel("MATLAB TESA count")
            ax.set_ylabel("MNE-TESA count")
            ax.set_title(f"{ica_round.upper()} — {category}")
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", frameon=False, title="Location")
    fig.suptitle("MNE-TESA vs MATLAB TESA component counts", fontsize=14)
    out_path = out_dir / "ica_label_count_scatter.png"
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot ICA label count comparison.")
    parser.add_argument(
        "--count_csv",
        default="analysis_outputs_ica_comp/ica_label_count_summary.csv",
        help="Path to the count-based summary CSV.",
    )
    parser.add_argument(
        "--out_dir",
        default="analysis_outputs_ica_comp/figures",
        help="Directory to write PNG figures.",
    )
    args = parser.parse_args()

    count_df = pd.read_csv(args.count_csv)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_mean_counts(count_df, out_dir)
    plot_scatter_counts(count_df, out_dir)


if __name__ == "__main__":
    main()
