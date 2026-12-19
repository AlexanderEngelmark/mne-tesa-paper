#!/usr/bin/env python3
"""
rerun_pipeline_tmp.py

Non-destructive re-run of the MNE-TESA pipeline with the fixed cubic-spline
interpolation, using a per-subject tmp-folder design:

  1. Run the full 15-step Python pipeline (analysis_code/process_v2.py) into a
     tmp directory, also saving ICA labels to analysis_outputs_ica_comp_v2/.
  2. Compute per-subject comparison metrics (GMFA, topography Pearson r /
     Fisher z) for the cumulative comparison against the EXISTING MATLAB
     cumulative outputs in DATA_ROOT (read-only).
  3. Run the MATLAB hybrid individual step injection
     (analysis_code/compare_individual_tmp.m) into the tmp directory and
     compute the individual-comparison metrics against the tmp Python outputs.
  4. Delete ONLY the subject's tmp directory; compute nothing into, and delete
     nothing from, the existing DATA_ROOT folders.

Safety: before the run, a snapshot of file counts and byte sizes of every
existing mne/, cumulative/ and individual/ folder is stored in the manifest;
`--verify` re-checks them afterwards.

Outputs (repository):
  analysis_outputs_v2/<subject>_cumulative_metrics.csv   (step, time_ms, gmfa_matlab, gmfa_mne, r, z)
  analysis_outputs_v2/<subject>_individual_metrics.csv   (same, hybrid vs pure Python)
  analysis_outputs_v2/run_manifest.json
  analysis_outputs_ica_comp_v2/<subject>_mne_tesa_labels.json

Usage:
    python rerun_pipeline_tmp.py --subject GWM130_SP_DLPFC   # single subject
    python rerun_pipeline_tmp.py                             # all 54
    python rerun_pipeline_tmp.py --verify                    # only check snapshot
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT))

from main import (  # noqa: E402
    DATA_ROOT as DEFAULT_DATA_ROOT,
    MNE_STEP_FILES,
    N_TIME_POINTS,
    T_MAX_MS,
    T_MIN_MS,
    VOLTS_TO_UVOLTS,
    _gmfa,
    _load_hdf5,
    _load_mne,
    _match_channels,
    _topo,
)
from run_cluster_analysis import _prepare_tep_linear  # noqa: E402

PYTHON_EXE = str(REPO_ROOT / ".venv312" / "bin" / "python")
MATLAB_EXE = "/usr/local/MATLAB/R2023b/bin/matlab"
DEFAULT_TMP_ROOT = Path("/media/alexander/T7/mne_tesa_rerun_tmp")
OUT_ROOT = REPO_ROOT / "analysis_outputs_v2"
LABELS_DIR = REPO_ROOT / "analysis_outputs_ica_comp_v2"
MANIFEST = OUT_ROOT / "run_manifest.json"
SNAPSHOT = OUT_ROOT / "pre_run_snapshot.json"

PROTECTED_SUBDIRS = ["mne", "cumulative", "individual"]


# ---------------------------------------------------------------------------
# Safety snapshot of existing outputs
# ---------------------------------------------------------------------------

def snapshot_existing(data_root: Path) -> dict:
    """Record file count and total bytes for each protected folder."""
    snap = {}
    for subj in sorted(d for d in data_root.iterdir() if d.is_dir()):
        entry = {}
        for sub in PROTECTED_SUBDIRS:
            d = subj / sub
            if not d.exists():
                entry[sub] = None
                continue
            files = [f for f in d.rglob("*") if f.is_file()]
            entry[sub] = {
                "n_files": len(files),
                "total_bytes": sum(f.stat().st_size for f in files),
            }
        snap[subj.name] = entry
    return snap


def verify_snapshot(snap: dict, data_root: Path) -> list[str]:
    """Return a list of human-readable differences (empty = all unchanged)."""
    problems = []
    current = snapshot_existing(data_root)
    for subj, entry in snap.items():
        for sub, old in entry.items():
            new = current.get(subj, {}).get(sub)
            if old is None and new is None:
                continue
            if old is None or new is None:
                problems.append(f"{subj}/{sub}: existed={old is not None} -> {new is not None}")
                continue
            if old != new:
                problems.append(f"{subj}/{sub}: {old} -> {new}")
    return problems


# ---------------------------------------------------------------------------
# Metric computation (mirrors run_cluster_analysis._load_subject_pair, but
# with explicit file paths so the Python side can live in a tmp directory)
# ---------------------------------------------------------------------------

def _times_from_cumulative(cum_path: Path) -> np.ndarray:
    try:
        with h5py.File(cum_path, "r") as f:
            return f["times"][:].flatten()
    except Exception:
        return np.linspace(-1000, 999, 2000)


def compare_files(matlab_file: Path, mne_file: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (gmfa_matlab, gmfa_mne, r, z), each of length N_TIME_POINTS."""
    src_data, src_times, src_ch, _ = _load_hdf5(matlab_file, slice_time=True)
    tgt_data, tgt_ch, _ = _load_mne(mne_file)
    tgt_times = _times_from_cumulative(matlab_file)

    matched = _match_channels(src_ch, tgt_ch)
    if len(matched) == 0:
        raise ValueError("no common channels")

    tep_a = _prepare_tep_linear(src_data, src_times, 1, matched, scale=1.0)
    tep_b = _prepare_tep_linear(tgt_data, tgt_times, 2, matched, scale=VOLTS_TO_UVOLTS)

    r, z = _topo(tep_a, tep_b)
    return _gmfa(tep_a), _gmfa(tep_b), r, z


def metrics_vs_cumulative(subj_dir: Path, tmp_mne_dir: Path) -> pd.DataFrame:
    """Cumulative comparison: existing MATLAB step files vs tmp Python files."""
    name = subj_dir.name
    times = np.linspace(T_MIN_MS, T_MAX_MS, N_TIME_POINTS)
    rows = []
    for step in range(1, 16):
        matlab_file = subj_dir / "cumulative" / f"{name}_cumulative_step{step}.mat"
        mne_file = tmp_mne_dir / MNE_STEP_FILES.get(step, "")
        if not matlab_file.exists() or not mne_file.exists():
            print(f"  [{name}] step {step}: missing file, skipped")
            continue
        try:
            gmfa_a, gmfa_b, r, z = compare_files(matlab_file, mne_file)
        except Exception as exc:
            print(f"  [{name}] step {step}: metric error: {exc}")
            continue
        rows.append(
            pd.DataFrame(
                {
                    "step": step,
                    "time_ms": times,
                    "gmfa_matlab": gmfa_a,
                    "gmfa_mne": gmfa_b,
                    "r": r,
                    "fisher_z": z,
                }
            )
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def metrics_individual(tmp_mne_dir: Path, tmp_ind_dir: Path, name: str) -> pd.DataFrame:
    """Individual comparison: tmp hybrid (MATLAB step k) vs tmp Python step k."""
    times = np.linspace(T_MIN_MS, T_MAX_MS, N_TIME_POINTS)
    rows = []
    for step in range(2, 16):
        ind_file = tmp_ind_dir / f"{name}_individual_step{step}.mat"
        mne_file = tmp_mne_dir / MNE_STEP_FILES.get(step, "")
        if not ind_file.exists() or not mne_file.exists():
            print(f"  [{name}] individual step {step}: missing file, skipped")
            continue
        try:
            gmfa_a, gmfa_b, r, z = compare_files(ind_file, mne_file)
        except Exception as exc:
            print(f"  [{name}] individual step {step}: metric error: {exc}")
            continue
        rows.append(
            pd.DataFrame(
                {
                    "step": step,
                    "time_ms": times,
                    "gmfa_matlab": gmfa_a,  # hybrid: MATLAB step on Python input
                    "gmfa_mne": gmfa_b,     # pure Python step k
                    "r": r,
                    "fisher_z": z,
                }
            )
        )
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ---------------------------------------------------------------------------
# Per-subject orchestration
# ---------------------------------------------------------------------------

def run_subject(subj_dir: Path, skip_matlab: bool, keep_tmp: bool, tmp_root: Path) -> dict:
    name = subj_dir.name
    set_files = [f for f in subj_dir.glob("*.set") if not f.name.startswith("._")]
    if len(set_files) != 1:
        return {"subject": name, "status": "error", "error": f"expected 1 .set, found {len(set_files)}"}
    set_file = set_files[0]

    tmp_subj = tmp_root / name
    tmp_mne = tmp_subj / "mne"
    tmp_ind = tmp_subj / "individual"
    tmp_mne.mkdir(parents=True, exist_ok=True)
    tmp_ind.mkdir(parents=True, exist_ok=True)

    record = {"subject": name, "started": datetime.now().isoformat()}
    t0 = time.time()

    try:
        # 1. Python pipeline (fixed interpolation) into tmp
        print(f"[{name}] running Python pipeline...")
        subprocess.run(
            [PYTHON_EXE, str(REPO_ROOT / "analysis_code" / "process_v2.py"),
             str(set_file), str(tmp_mne), "--labels_dir", str(LABELS_DIR)],
            check=True,
        )
        record["python_pipeline_s"] = time.time() - t0

        # 2. Cumulative metrics (existing MATLAB outputs are read-only inputs)
        print(f"[{name}] computing cumulative metrics...")
        cum = metrics_vs_cumulative(subj_dir, tmp_mne)
        if not cum.empty:
            cum.to_csv(OUT_ROOT / f"{name}_cumulative_metrics.csv", index=False)
        record["cumulative_steps"] = sorted(cum["step"].unique().tolist()) if not cum.empty else []

        if not skip_matlab:
            # 3. MATLAB hybrid individual injection into tmp
            print(f"[{name}] running MATLAB individual step injection...")
            t1 = time.time()
            subprocess.run(
                [MATLAB_EXE, "-batch",
                 f"addpath('{REPO_ROOT / 'analysis_code'}'); "
                 f"compare_individual_tmp('{set_file}', '{tmp_mne}', '{tmp_ind}', '128')"],
                check=True,
            )
            record["matlab_individual_s"] = time.time() - t1

            # 4. Individual metrics
            print(f"[{name}] computing individual metrics...")
            ind = metrics_individual(tmp_mne, tmp_ind, name)
            if not ind.empty:
                ind.to_csv(OUT_ROOT / f"{name}_individual_metrics.csv", index=False)
            record["individual_steps"] = sorted(ind["step"].unique().tolist()) if not ind.empty else []

        record["status"] = "ok"
    except subprocess.CalledProcessError as exc:
        record["status"] = "error"
        record["error"] = str(exc)
    except Exception as exc:  # noqa: BLE001
        record["status"] = "error"
        record["error"] = repr(exc)
    finally:
        record["total_s"] = time.time() - t0
        if not keep_tmp and tmp_subj.exists():
            shutil.rmtree(tmp_subj)  # tmp ONLY -- never touches DATA_ROOT
            print(f"[{name}] tmp cleaned.")

    return record


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subject", help="Process a single subject (folder name).")
    ap.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT,
                    help=f"Dataset root with one folder per recording (default: {DEFAULT_DATA_ROOT}).")
    ap.add_argument("--tmp-root", type=Path, default=DEFAULT_TMP_ROOT,
                    help=f"Scratch root for per-subject intermediates (default: {DEFAULT_TMP_ROOT}). "
                         "Must NOT be inside the data root.")
    ap.add_argument("--skip-matlab", action="store_true",
                    help="Skip the MATLAB hybrid injection (Python side only).")
    ap.add_argument("--keep-tmp", action="store_true",
                    help="Keep tmp intermediates (for debugging).")
    ap.add_argument("--verify", action="store_true",
                    help="Only verify the pre-run snapshot against the current state.")
    args = ap.parse_args()

    data_root = args.data_root.resolve()
    tmp_root = args.tmp_root.resolve()

    if not data_root.is_dir():
        sys.exit(f"Data root not found: {data_root}")
    if tmp_root == data_root or data_root in tmp_root.parents:
        sys.exit(f"Refusing to run: tmp root {tmp_root} is inside data root {data_root}.")

    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    if args.verify:
        if not SNAPSHOT.exists():
            sys.exit("No pre-run snapshot found.")
        snap = json.loads(SNAPSHOT.read_text())
        problems = verify_snapshot(snap, data_root)
        if problems:
            print("SNAPSHOT VERIFICATION FAILED:")
            for p in problems:
                print("  " + p)
            sys.exit(1)
        print("Snapshot verification passed: all existing outputs unchanged.")
        return

    # Safety snapshot (refuse to overwrite an existing one)
    if not SNAPSHOT.exists():
        print("Taking pre-run snapshot of existing outputs...")
        snap = snapshot_existing(data_root)
        SNAPSHOT.write_text(json.dumps(snap, indent=2))
        print(f"Snapshot written to {SNAPSHOT}")
    else:
        print(f"Using existing snapshot {SNAPSHOT}")

    subject_dirs = sorted(d for d in data_root.iterdir() if d.is_dir())
    if args.subject:
        subject_dirs = [d for d in subject_dirs if d.name == args.subject]
        if not subject_dirs:
            sys.exit(f"Subject not found: {args.subject}")

    manifest = {"started": datetime.now().isoformat(), "records": []}
    for subj_dir in subject_dirs:
        print(f"\n{'=' * 60}\n{subj_dir.name}\n{'=' * 60}")
        rec = run_subject(subj_dir, args.skip_matlab, args.keep_tmp, tmp_root)
        manifest["records"].append(rec)
        MANIFEST.write_text(json.dumps(manifest, indent=2))  # save after each subject
        print(f"[{rec['subject']}] status={rec['status']} ({rec.get('total_s', 0):.0f} s)")

    manifest["finished"] = datetime.now().isoformat()
    n_ok = sum(r["status"] == "ok" for r in manifest["records"])
    manifest["n_ok"] = n_ok
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    print(f"\nRun complete: {n_ok}/{len(manifest['records'])} subjects ok.")
    print(f"Manifest: {MANIFEST}")
    print("Run `python rerun_pipeline_tmp.py --verify` to check that existing outputs are unchanged.")


if __name__ == "__main__":
    main()
