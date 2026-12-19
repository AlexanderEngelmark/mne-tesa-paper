#!/usr/bin/env python3
"""Aggregate all v5 pipeline, reliability, ICA, and reverse-injection outputs."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import h5py
import pandas as pd

import aggregate_metrics_v5 as aggregate
import v5_ica as runner
import v5_ica_summary as base
from split_half_reliability_v5 import main as reliability_main

OUT_ROOT = runner.REPO / "analysis_outputs_v5"
CROSS_ROOT = OUT_ROOT / "cross_classification_v5"
ACTUAL_INFO_ROOT = OUT_ROOT / "actual_ica_info"
base.OUT_ROOT = OUT_ROOT
base.CROSS_ROOT = CROSS_ROOT


def load_controlled_python(path: Path) -> dict:
    """Read the Python decomposition preserved in the v5 controlled output."""
    subject = path.parent.name
    round_ = int(path.stem.replace("ica", "").replace("_info", ""))
    return runner.load_matlab_classifier(
        CROSS_ROOT / subject / f"{subject}_python_matlab_classifier_ica{round_}.mat"
    )


def load_own_matlab(subject: str, round_: int) -> dict:
    """Read the newly generated v5 actual-MATLAB decomposition and labels."""
    path = ACTUAL_INFO_ROOT / subject / f"{subject}_own_ica{round_}_info.mat"
    with h5py.File(path, "r") as f:
        return {
            "unmixing": f["unmixing"][:].T,
            "topographies": f["topographies"][:].T,
            "ch_names": [
                "".join(chr(int(c)) for c in f[ref][:].flatten())
                for ref in f["ch_names"][:].flatten()
            ],
            "labels": base._labels_from_hdf5(f["labels"]),
        }


def aggregate_reverse() -> None:
    files = sorted(OUT_ROOT.glob("*_reverse_metrics.csv"))
    if len(files) != 54:
        raise RuntimeError(f"Expected 54 reverse metric files, found {len(files)}")
    out_root = OUT_ROOT / "reverse_aggregate"
    rows = []
    for step in (3, 7, 8, 12, 13):
        frames = []
        for path in files:
            frame = pd.read_csv(path)
            frame["subject"] = path.name.replace("_reverse_metrics.csv", "")
            frames.append(frame)
        data = pd.concat(frames, ignore_index=True)
        data = data[data["step"] == step]
        for site in ("ALL", "DLPFC", "FEF", "PP"):
            selected = data if site == "ALL" else data[
                data["subject"].str.endswith(f"_{site}")
            ]
            result = aggregate.analyse_one(selected, site, "reverse", step)
            aggregate.write_site_outputs(result, out_root)
            rows.append(result["summary"])
    out_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_root / "aggregate_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-aggregate", action="store_true")
    args = parser.parse_args()
    if len(list(OUT_ROOT.glob("*_cumulative_metrics.csv"))) != 54:
        raise SystemExit("Expected 54 cumulative metric files")
    if len(list(OUT_ROOT.glob("*_individual_metrics.csv"))) != 54:
        raise SystemExit("Expected 54 individual metric files")

    if not args.skip_aggregate:
        subprocess.run(
            [sys.executable, "aggregate_metrics_v5.py", "--in-root", str(OUT_ROOT),
             "--out-root", str(OUT_ROOT / "aggregate")],
            check=True,
        )

    # Redirect the established v3 ICA summarizers to newly generated v5 data.
    base.load_python_info = load_controlled_python
    base.load_own_matlab = load_own_matlab
    base.summarize_cross_classification()
    base.summarize_actual_pipelines()
    base.summarize_interpolation_windows()

    sys.argv = [
        "split_half_reliability_v5.py", "--input-root", str(OUT_ROOT / "reliability"),
        "--output", str(OUT_ROOT / "split_half_reliability.csv"),
    ]
    reliability_main()
    aggregate_reverse()
    subprocess.run(
        [
            sys.executable,
            "analysis_code/compare_ica_categories.py",
            "--mne_root", str(OUT_ROOT / "category_comparison_inputs" / "mne"),
            "--matlab_root", str(OUT_ROOT / "category_comparison_inputs" / "matlab"),
            "--output_dir", str(OUT_ROOT / "category_comparison"),
            "--count_output", str(OUT_ROOT / "ica_label_count_summary.csv"),
        ],
        check=True,
    )
    print(f"All v5 summaries written beneath {OUT_ROOT}")


if __name__ == "__main__":
    main()
