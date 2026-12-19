#!/usr/bin/env python3
"""
aggregate_metrics_v5.py

Aggregate v5 per-recording metrics into group-level statistics. Pooled tests
use participant-blocked sign flips (the three sites from each participant are
flipped together); site-specific tests retain one independent block per
recording. Legacy defaults in aggregate_metrics_v2.py are unchanged:

- GMFA paired cluster-based permutation test (largest-significant-cluster
  counting rule as adopted 2026-10-06)
- Topography one-sample cluster-based permutation test (mean r > 0.9)
- GMFA MAD (mean absolute difference) and cross-subject SEM time courses

for each comparison (cumulative steps 1-15, individual steps 2-15,
end-result = cumulative step 15) and each site (ALL, DLPFC, FEF, PP).

Outputs (under --out-root, default analysis_outputs_v2/aggregate/):
  aggregate_summary.csv                     one row per (comparison, step, site)
  <site>/end_result/end_result_gmfa.csv     per-timepoint GMFA stats (old schema)
  <site>/end_result/end_result_topography.csv
  <site>/end_result/end_result_{gmfa_,}cluster_{summary,details}.csv
  <site>/cumulative/step_XX/step_XX_{gmfa,topography}.csv + cluster CSVs
  <site>/individual/step_XX/...             (same)
  mad/<site>/end_result/end_result_mad_timecourse.csv
  mad/gmfa_mad_summary.csv

The <site>/ tree mirrors analysis_outputs_r/by_location/<site>/ so that
r_analysis/generate_location_figures.R can be reused unchanged apart from the
output-root path.

Usage:
    python aggregate_metrics_v2.py            # everything
    python aggregate_metrics_v2.py --site FEF
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from main import N_TIME_POINTS, T_MAX_MS, T_MIN_MS
from run_cluster_analysis import (
    CLUSTER_ALPHA,
    CLUSTER_N_PERM,
    CLUSTER_R_MIN,
    CLUSTER_SEED,
    FDR_ALPHA,
    _cluster_perm_fisher_z,
    _cluster_perm_gmfa,
    _onesample_test,
    _paired_test,
)

IN_ROOT = Path("analysis_outputs_v2")
OUT_ROOT = Path("analysis_outputs_v2") / "aggregate"
TIMES = np.linspace(T_MIN_MS, T_MAX_MS, N_TIME_POINTS)
SITES = ["ALL", "DLPFC", "FEF", "PP"]


def site_of(subject: str) -> str:
    for s in ("DLPFC", "FEF", "PP"):
        if subject.endswith("_" + s):
            return s
    return "unknown"


def load_metrics(kind: str, in_root: Path) -> pd.DataFrame:
    """Load all per-subject metric CSVs of one kind into one long dataframe."""
    frames = []
    for f in sorted(in_root.glob(f"*_{kind}_metrics.csv")):
        df = pd.read_csv(f)
        df["subject"] = f.name.replace(f"_{kind}_metrics.csv", "")
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No *_{kind}_metrics.csv files in {in_root}")
    out = pd.concat(frames, ignore_index=True)
    out["site"] = out["subject"].map(site_of)
    return out


def _pointwise_paired(diff: np.ndarray) -> tuple[np.ndarray, np.ndarray, list]:
    stat = np.full(diff.shape[1], np.nan)
    p = np.full(diff.shape[1], np.nan)
    names = []
    for t in range(diff.shape[1]):
        d = diff[:, t]
        d = d[~np.isnan(d)]
        s, pp, nm = _paired_test(d)
        stat[t], p[t] = s, pp
        names.append(nm)
    return stat, p, names


def _pointwise_onesample(z: np.ndarray) -> tuple[np.ndarray, np.ndarray, list]:
    stat = np.full(z.shape[1], np.nan)
    p = np.full(z.shape[1], np.nan)
    names = []
    for t in range(z.shape[1]):
        v = z[:, t]
        v = v[~np.isnan(v)]
        s, pp, nm = _onesample_test(v)
        stat[t], p[t] = s, pp
        names.append(nm)
    return stat, p, names


def _fdr(p: np.ndarray) -> np.ndarray:
    mask = ~np.isnan(p)
    out = np.full_like(p, np.nan)
    if mask.sum() > 0:
        _, out[mask], _, _ = multipletests(p[mask], alpha=FDR_ALPHA, method="fdr_bh")
    return out


def analyse_one(df_step: pd.DataFrame, site: str, comparison: str, step: int) -> dict:
    """Run both cluster tests + MAD for one site/step.

    Returns a dict with the summary row plus the per-timepoint data frames and
    cluster summary/details frames in the old analysis_outputs_r schema.
    """
    pivot_gm = df_step.pivot(index="subject", columns="time_ms", values="gmfa_matlab")
    pivot_gn = df_step.pivot(index="subject", columns="time_ms", values="gmfa_mne")
    pivot_z = df_step.pivot(index="subject", columns="time_ms", values="fisher_z")
    # Align subject order across pivots
    pivot_gn = pivot_gn.loc[pivot_gm.index]
    pivot_z = pivot_z.loc[pivot_gm.index]

    A = pivot_gm.to_numpy()
    B = pivot_gn.to_numpy()
    Z = pivot_z.to_numpy()
    diff = A - B
    n_subj = A.shape[0]
    mean_z = np.nanmean(Z, axis=0)
    r_mean = np.tanh(mean_z)
    mad_t = np.nanmean(np.abs(diff), axis=0)
    mad_subj = np.nanmean(np.abs(diff), axis=1)
    # Pooled analyses contain three sites per participant. Flip all three
    # together so the permutation accounts for within-participant dependence.
    block_ids = (
        np.array([subject.split("_", 1)[0] for subject in pivot_gm.index])
        if site == "ALL" else None
    )
    n_blocks = len(np.unique(block_ids)) if block_ids is not None else n_subj

    gmfa_res = _cluster_perm_gmfa(
        diff, n_perm=10000, alpha=CLUSTER_ALPHA, cluster_alpha=CLUSTER_ALPHA,
        seed=CLUSTER_SEED, times=TIMES, block_ids=block_ids,
    )
    topo_res = _cluster_perm_fisher_z(
        Z, r_min=CLUSTER_R_MIN, n_perm=CLUSTER_N_PERM, alpha=CLUSTER_ALPHA,
        cluster_alpha=CLUSTER_ALPHA, seed=CLUSTER_SEED, times=TIMES,
        block_ids=block_ids,
    )

    # Largest-significant-cluster counting rule for GMFA
    gmfa_sig_points = 0
    if gmfa_res["significant"] and len(gmfa_res["observed_clusters"]) > 0:
        gmfa_sig_points = int(gmfa_res["observed_clusters"]["size"].max())

    # --- per-timepoint GMFA frame (old schema) ---
    gmfa_stat, gmfa_p, gmfa_test = _pointwise_paired(diff)
    gmfa_p_fdr = _fdr(gmfa_p)
    gmfa_df = pd.DataFrame(
        {
            "time_ms": TIMES,
            "mean_gmfa_source": np.nanmean(A, axis=0),
            "mean_gmfa_target": np.nanmean(B, axis=0),
            "test_statistic": gmfa_stat,
            "p_uncorrected": gmfa_p,
            "p_fdr_bh": gmfa_p_fdr,
            "test_used": gmfa_test,
            "significant_fdr": gmfa_p_fdr < FDR_ALPHA,
        }
    )
    gmfa_in_cluster = np.zeros(N_TIME_POINTS, dtype=bool)
    gmfa_cluster_id = np.full(N_TIME_POINTS, np.nan)
    gmfa_cluster_p = np.full(N_TIME_POINTS, 1.0)
    gmfa_sig_cluster = np.zeros(N_TIME_POINTS, dtype=bool)
    if len(gmfa_res["observed_clusters"]) > 0:
        for _, row in gmfa_res["observed_clusters"].iterrows():
            s, e = int(row["start"]) - 1, int(row["end"])
            gmfa_in_cluster[s:e] = True
            gmfa_cluster_id[s:e] = int(row["cluster_id"])
            cp = float(row.get("p_value", gmfa_res["p_value"]))
            gmfa_cluster_p[s:e] = cp
            gmfa_sig_cluster[s:e] = cp < CLUSTER_ALPHA
    gmfa_df["in_cluster"] = gmfa_in_cluster
    gmfa_df["cluster_id"] = gmfa_cluster_id
    gmfa_df["cluster_p_value"] = gmfa_cluster_p
    gmfa_df["significant_cluster"] = gmfa_sig_cluster

    gmfa_cluster_summary = pd.DataFrame(
        {
            "n_subj": [n_subj],
            "p_value": [gmfa_res["p_value"]],
            "significant": [gmfa_res["significant"]],
            "observed_max_cluster_mass": [gmfa_res["observed_max_cluster_mass"]],
            "n_clusters": [len(gmfa_res["observed_clusters"])],
            "n_timepoints_in_cluster": [int(gmfa_in_cluster.sum())],
            "cluster_forming_threshold": [gmfa_res["cluster_forming_threshold"]],
            "n_permutations": [gmfa_res["n_permutations"]],
            "exact": [gmfa_res["exact"]],
        }
    )
    gmfa_cluster_details = gmfa_res["observed_clusters"].copy()

    # --- per-timepoint topography frame (old schema) ---
    topo_stat, topo_p, topo_test = _pointwise_onesample(Z)
    topo_p_fdr = _fdr(topo_p)
    in_cluster = np.zeros(N_TIME_POINTS, dtype=bool)
    cluster_id = np.full(N_TIME_POINTS, np.nan)
    if topo_res["significant"] and len(topo_res["observed_clusters"]) > 0:
        for _, row in topo_res["observed_clusters"].iterrows():
            s, e = int(row["start"]) - 1, int(row["end"])
            in_cluster[s:e] = True
            cluster_id[s:e] = int(row["cluster_id"])
    topo_df = pd.DataFrame(
        {
            "time_ms": TIMES,
            "mean_r": r_mean,
            "mean_fisher_z": mean_z,
            "test_statistic": topo_stat,
            "p_uncorrected": topo_p,
            "p_fdr_bh": topo_p_fdr,
            "test_used": topo_test,
            "significant_fdr": topo_p_fdr < FDR_ALPHA,
            "in_cluster": in_cluster,
            "cluster_id": cluster_id,
            "cluster_r_min": topo_res["r_min"],
            "cluster_z_min": topo_res["z_min"],
        }
    )
    topo_cluster_summary = pd.DataFrame(
        {
            "n_subj": [n_subj],
            "r_min": [topo_res["r_min"]],
            "z_min": [topo_res["z_min"]],
            "p_value": [topo_res["p_value"]],
            "significant": [topo_res["significant"]],
            "observed_max_cluster_mass": [topo_res["observed_max_cluster_mass"]],
            "n_clusters": [len(topo_res["observed_clusters"])],
            "n_timepoints_in_cluster": [int(in_cluster.sum())],
            "cluster_forming_threshold": [topo_res["cluster_forming_threshold"]],
            "n_permutations": [topo_res["n_permutations"]],
            "exact": [topo_res["exact"]],
        }
    )
    topo_cluster_details = topo_res["observed_clusters"].copy()

    # --- MAD time course (for figure SEM bands) ---
    sem = lambda x: np.nanstd(x, axis=0, ddof=1) / np.sqrt((~np.isnan(x)).sum(axis=0))  # noqa: E731
    mad_timecourse = pd.DataFrame(
        {
            "time_ms": TIMES,
            "mean_gmfa_matlab": np.nanmean(A, axis=0),
            "sem_gmfa_matlab": sem(A),
            "mean_gmfa_mne": np.nanmean(B, axis=0),
            "sem_gmfa_mne": sem(B),
            "mad": mad_t,
        }
    )

    summary = {
        "site": site,
        "comparison": comparison,
        "step": step,
        "n_subj": n_subj,
        "n_permutation_blocks": n_blocks,
        "mean_r": float(np.nanmean(r_mean)),
        "min_r": float(np.nanmin(r_mean)),
        "mean_mad": float(mad_subj.mean()),
        "sd_mad": float(mad_subj.std(ddof=1)),
        "sem_mad": float(mad_subj.std(ddof=1) / np.sqrt(n_subj)),
        "median_mad": float(np.median(mad_subj)),
        "min_mad": float(mad_subj.min()),
        "max_mad": float(mad_subj.max()),
        "gmfa_cluster_p": gmfa_res["p_value"],
        "gmfa_significant": gmfa_res["significant"],
        "gmfa_sig_points_largest_cluster": gmfa_sig_points,
        "topo_cluster_p": topo_res["p_value"],
        "topo_significant": topo_res["significant"],
        "topo_cluster_size": (
            int(topo_res["observed_clusters"]["size"].sum())
            if topo_res["significant"] and len(topo_res["observed_clusters"]) > 0
            else 0
        ),
    }

    return {
        "summary": summary,
        "gmfa_df": gmfa_df,
        "topo_df": topo_df,
        "gmfa_cluster_summary": gmfa_cluster_summary,
        "gmfa_cluster_details": gmfa_cluster_details,
        "topo_cluster_summary": topo_cluster_summary,
        "topo_cluster_details": topo_cluster_details,
        "mad_timecourse": mad_timecourse,
    }


def write_site_outputs(res: dict, out_root: Path) -> None:
    """Write one (site, comparison, step) result in the old per-site schema."""
    site, comparison, step = (
        res["summary"]["site"],
        res["summary"]["comparison"],
        res["summary"]["step"],
    )
    if comparison == "cumulative" and step == 15:
        out_dir = out_root / site / "end_result"
        prefix = "end_result"
    else:
        out_dir = out_root / site / comparison / f"step_{step:02d}"
        prefix = f"step_{step:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    res["gmfa_df"].to_csv(out_dir / f"{prefix}_gmfa.csv", index=False)
    res["topo_df"].to_csv(out_dir / f"{prefix}_topography.csv", index=False)
    res["gmfa_cluster_summary"].to_csv(out_dir / f"{prefix}_gmfa_cluster_summary.csv", index=False)
    res["gmfa_cluster_details"].to_csv(out_dir / f"{prefix}_gmfa_cluster_details.csv", index=False)
    res["topo_cluster_summary"].to_csv(out_dir / f"{prefix}_cluster_summary.csv", index=False)
    res["topo_cluster_details"].to_csv(out_dir / f"{prefix}_cluster_details.csv", index=False)

    if prefix == "end_result":
        # The end result IS cumulative step 15: also write it under
        # cumulative/step_15 so step-wise consumers see the full 1-15 range.
        step_dir = out_root / site / "cumulative" / "step_15"
        step_dir.mkdir(parents=True, exist_ok=True)
        for key, suffix in [
            ("gmfa_df", "gmfa"), ("topo_df", "topography"),
            ("gmfa_cluster_summary", "gmfa_cluster_summary"),
            ("gmfa_cluster_details", "gmfa_cluster_details"),
            ("topo_cluster_summary", "cluster_summary"),
            ("topo_cluster_details", "cluster_details"),
        ]:
            res[key].to_csv(step_dir / f"step_15_{suffix}.csv", index=False)

        mad_dir = out_root / "mad" / site / "end_result"
        mad_dir.mkdir(parents=True, exist_ok=True)
        res["mad_timecourse"].to_csv(mad_dir / "end_result_mad_timecourse.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", choices=SITES, default=None)
    ap.add_argument("--in-root", type=Path, default=IN_ROOT)
    ap.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = ap.parse_args()
    sites = [args.site] if args.site else SITES
    in_root, out_root = args.in_root, args.out_root

    rows = []
    for kind, steps in [("cumulative", range(1, 16)), ("individual", range(2, 16))]:
        df = load_metrics(kind, in_root)
        for step in steps:
            df_step = df[df["step"] == step]
            if df_step.empty:
                continue
            for site in sites:
                sub = df_step if site == "ALL" else df_step[df_step["site"] == site]
                if sub["subject"].nunique() < 2:
                    continue
                res = analyse_one(sub, site, kind, step)
                row = res["summary"]
                rows.append(row)
                write_site_outputs(res, out_root)
                print(
                    f"{kind} step {step:2d} | {site:5s} | N={row['n_subj']:2d} | "
                    f"mean_r={row['mean_r']:.3f} | MAD={row['mean_mad']:.3f} uV | "
                    f"GMFA p={row['gmfa_cluster_p']:.4g} | topo p={row['topo_cluster_p']:.4g}"
                )

    out = pd.DataFrame(rows)
    out_root.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_root / "aggregate_summary.csv", index=False)
    print(f"\nWrote {out_root / 'aggregate_summary.csv'}")

    # MAD summary in the old gmfa_mad_summary.csv schema. The end result
    # (cumulative step 15) is written both as "cumulative" step 15 and as
    # "end_result", matching the old analysis_outputs_mad layout.
    mad_rows = []
    for r in rows:
        comparisons = [r["comparison"]]
        if r["comparison"] == "cumulative" and r["step"] == 15:
            comparisons.append("end_result")
        for comp in comparisons:
            mad_rows.append(
                {
                    "site": r["site"],
                    "comparison": comp,
                    "step": r["step"],
                    "n_subj": r["n_subj"],
                    "mean_mad": r["mean_mad"],
                    "sd_mad": r["sd_mad"],
                    "sem_mad": r["sem_mad"],
                    "median_mad": r["median_mad"],
                    "min_mad": r["min_mad"],
                    "max_mad": r["max_mad"],
                }
            )
    mad_dir = out_root / "mad"
    mad_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(mad_rows).to_csv(mad_dir / "gmfa_mad_summary.csv", index=False)
    print(f"Wrote {mad_dir / 'gmfa_mad_summary.csv'}")


if __name__ == "__main__":
    main()
