#!/usr/bin/env python3
"""Compare reverse-injection outputs with MATLAB cumulative step outputs.

For each supported step k, both compared branches start from the same MATLAB
cumulative step k-1 data. The reverse-injection output applies Python step k;
the reference is MATLAB cumulative step k. GMFA differences are therefore
reported as MATLAB minus Python, matching the forward-injection convention.

The analysis uses the same 11--250 ms window, linear downsampling to 60 points,
GMFA definition, Fisher-z topography summary, and cluster permutation tests as
run_cluster_analysis.py. It reads existing data only and writes CSV results to
a new or empty output directory. No manuscript files are modified.
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.io import loadmat

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from main import (  # noqa: E402
    N_TIME_POINTS,
    T_MAX_MS,
    T_MIN_MS,
    VOLTS_TO_UVOLTS,
    _gmfa,
    _load_hdf5,
    _match_channels,
    _topo,
)
from run_cluster_analysis import (
    CLUSTER_ALPHA,
    CLUSTER_N_PERM,
    CLUSTER_R_MIN,
    CLUSTER_SEED,
    _cluster_perm_fisher_z,
    _cluster_perm_gmfa,
    _prepare_tep_linear,
)

STEPS = (3, 7, 8, 12, 13)
SITES = ("ALL", "DLPFC", "FEF", "PP")
TIMES = np.linspace(T_MIN_MS, T_MAX_MS, N_TIME_POINTS)


def _site(subject: str) -> str:
    return subject.rsplit("_", 1)[-1]


def _load_reverse(path: Path) -> tuple[np.ndarray, list[str]]:
    key = next(name for name, _, _ in __import__("scipy.io").io.whosmat(path)
               if name.startswith("mne_reverse_step"))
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


def _cluster_columns(cluster_result: dict) -> pd.DataFrame:
    columns = pd.DataFrame(
        {
            "in_cluster": np.zeros(N_TIME_POINTS, dtype=bool),
            "cluster_id": np.full(N_TIME_POINTS, np.nan),
            "cluster_p_value": np.ones(N_TIME_POINTS),
            "significant_cluster": np.zeros(N_TIME_POINTS, dtype=bool),
        }
    )
    for _, row in cluster_result["observed_clusters"].iterrows():
        start = int(row["start"]) - 1
        stop = int(row["end"])
        p_value = float(row.get("p_value", cluster_result["p_value"]))
        columns.loc[start:stop - 1, "in_cluster"] = True
        columns.loc[start:stop - 1, "cluster_id"] = int(row["cluster_id"])
        columns.loc[start:stop - 1, "cluster_p_value"] = p_value
        columns.loc[start:stop - 1, "significant_cluster"] = p_value < CLUSTER_ALPHA
    return columns


def _summarise_cohort(
    names: list[str],
    matlab: np.ndarray,
    python: np.ndarray,
    fisher_z: np.ndarray,
    site: str,
    step: int,
    output_root: Path,
) -> dict:
    difference = matlab - python
    absolute_difference = np.abs(difference)
    mean_r_by_time = np.tanh(fisher_z.mean(axis=0))

    gmfa_cluster = _cluster_perm_gmfa(
        difference,
        n_perm=10000,
        cluster_alpha=CLUSTER_ALPHA,
        alpha=CLUSTER_ALPHA,
        seed=CLUSTER_SEED,
        times=TIMES,
    )
    gmfa_columns = _cluster_columns(gmfa_cluster)
    gmfa_df = pd.concat(
        [
            pd.DataFrame(
                {
                    "time_ms": TIMES,
                    "mean_gmfa_matlab": matlab.mean(axis=0),
                    "mean_gmfa_python": python.mean(axis=0),
                    "mean_abs_difference": absolute_difference.mean(axis=0),
                }
            ),
            gmfa_columns,
        ],
        axis=1,
    )

    topo_cluster = _cluster_perm_fisher_z(
        fisher_z,
        r_min=CLUSTER_R_MIN,
        n_perm=CLUSTER_N_PERM,
        cluster_alpha=CLUSTER_ALPHA,
        alpha=CLUSTER_ALPHA,
        seed=CLUSTER_SEED,
        times=TIMES,
    )
    topo_columns = _cluster_columns(topo_cluster)
    topo_df = pd.concat(
        [
            pd.DataFrame(
                {
                    "time_ms": TIMES,
                    "mean_r": mean_r_by_time,
                    "mean_fisher_z": fisher_z.mean(axis=0),
                }
            ),
            topo_columns,
        ],
        axis=1,
    )

    out_dir = output_root / site / f"step_{step:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"step_{step:02d}"
    gmfa_df.to_csv(out_dir / f"{prefix}_gmfa.csv", index=False)
    topo_df.to_csv(out_dir / f"{prefix}_topography.csv", index=False)
    gmfa_cluster["observed_clusters"].to_csv(
        out_dir / f"{prefix}_gmfa_cluster_details.csv", index=False
    )
    topo_cluster["observed_clusters"].to_csv(
        out_dir / f"{prefix}_topography_cluster_details.csv", index=False
    )
    pd.DataFrame(
        {
            "subject": names,
            "gmfa_mad": absolute_difference.mean(axis=1),
            "gmfa_max_abs_difference": absolute_difference.max(axis=1),
        }
    ).to_csv(out_dir / f"{prefix}_per_subject.csv", index=False)

    post_window = TIMES > 15.1
    early_window = ~post_window
    return {
        "site": site,
        "step": step,
        "n_subj": len(names),
        "gmfa_mad": absolute_difference.mean(),
        "gmfa_mad_sd": absolute_difference.mean(axis=1).std(ddof=1),
        "gmfa_mad_sem": absolute_difference.mean(axis=1).std(ddof=1) / np.sqrt(len(names)),
        "gmfa_mad_11_to_15_1_ms": absolute_difference[:, early_window].mean(),
        "gmfa_mad_after_15_1_ms": absolute_difference[:, post_window].mean(),
        "gmfa_max_abs_after_15_1_ms": absolute_difference[:, post_window].max(),
        "mean_r": np.nanmean(mean_r_by_time),
        "min_mean_r": np.nanmin(mean_r_by_time),
        "gmfa_cluster_p": gmfa_cluster["p_value"],
        "gmfa_cluster_significant": gmfa_cluster["significant"],
        "gmfa_n_significant_timepoints": int(gmfa_columns["significant_cluster"].sum()),
        "topography_r_gt_0_9_cluster_p": topo_cluster["p_value"],
        "topography_r_gt_0_9_significant": topo_cluster["significant"],
    }


def _forward_comparison(output_root: Path) -> None:
    aggregate = pd.read_csv("analysis_outputs_v3/aggregate/aggregate_summary.csv")
    forward = aggregate.loc[
        (aggregate["comparison"] == "individual") & aggregate["step"].isin(STEPS),
        ["site", "step", "mean_mad", "mean_r", "gmfa_cluster_p"],
    ].rename(
        columns={
            "mean_mad": "forward_gmfa_mad",
            "mean_r": "forward_mean_r",
            "gmfa_cluster_p": "forward_gmfa_cluster_p",
        }
    )
    reverse = pd.read_csv(output_root / "reverse_injection_summary.csv")
    comparison = forward.merge(reverse, on=["site", "step"], validate="one_to_one")
    comparison["gmfa_mad_reverse_minus_forward"] = (
        comparison["gmfa_mad"] - comparison["forward_gmfa_mad"]
    )
    comparison["mean_r_reverse_minus_forward"] = (
        comparison["mean_r"] - comparison["forward_mean_r"]
    )
    comparison.to_csv(output_root / "forward_vs_reverse_summary.csv", index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--reverse-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    reverse_root = args.reverse_root.resolve()
    output_root = args.output_root.resolve()
    if output_root == data_root or data_root in output_root.parents:
        raise SystemExit("Output root must be outside the source dataset")
    if output_root.exists() and any(output_root.iterdir()):
        raise SystemExit(f"Refusing to overwrite non-empty output directory: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)

    subjects = sorted(path.name for path in data_root.iterdir() if path.is_dir())
    summary_rows = []
    for step in STEPS:
        names, matlab_curves, python_curves, z_curves = [], [], [], []
        for subject in subjects:
            print(f"[{subject}] compare reverse step {step}", flush=True)
            matlab, python, fisher_z = _load_pair(
                data_root, reverse_root, subject, step
            )
            names.append(subject)
            matlab_curves.append(matlab)
            python_curves.append(python)
            z_curves.append(fisher_z)
            del matlab, python, fisher_z
            gc.collect()
        matlab_array = np.stack(matlab_curves)
        python_array = np.stack(python_curves)
        z_array = np.stack(z_curves)
        for site in SITES:
            indices = [
                index for index, name in enumerate(names)
                if site == "ALL" or _site(name) == site
            ]
            row = _summarise_cohort(
                [names[index] for index in indices],
                matlab_array[indices],
                python_array[indices],
                z_array[indices],
                site,
                step,
                output_root,
            )
            summary_rows.append(row)
            print(
                f"  {site}: N={row['n_subj']}; "
                f"GMFA MAD={row['gmfa_mad']:.6g} uV; "
                f"mean r={row['mean_r']:.6f}; "
                f"GMFA cluster p={row['gmfa_cluster_p']:.6g}",
                flush=True,
            )
        del matlab_array, python_array, z_array
        gc.collect()

    pd.DataFrame(summary_rows).to_csv(
        output_root / "reverse_injection_summary.csv", index=False
    )
    _forward_comparison(output_root)
    print(f"Comparison complete: {output_root}", flush=True)


if __name__ == "__main__":
    main()
