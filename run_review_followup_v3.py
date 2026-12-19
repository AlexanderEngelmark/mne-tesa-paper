#!/usr/bin/env python3
"""Non-destructive reviewer follow-up pipeline.

For each recording this script:
1. Runs the fixed Python pipeline into a retained scratch directory.
2. Runs epoch-preserving MATLAB individual-step injection (v3).
3. Applies MATLAB and Python classifiers to identical ICA decompositions.
4. Writes new individual metrics and component-variance outputs.

Nothing is deleted. Existing dataset folders and v1/v2 analysis outputs are
only read. All new intermediates are retained under --tmp-root.

Usage:
    python run_review_followup_v3.py --subject GWM130_SP_DLPFC
    python run_review_followup_v3.py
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
from types import MethodType

import h5py
import mne
import numpy as np
import pandas as pd
from scipy.io import loadmat

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "mne-tesa"))

from main import DATA_ROOT as DEFAULT_DATA_ROOT  # noqa: E402
from rerun_pipeline_tmp import metrics_individual, snapshot_existing, verify_snapshot  # noqa: E402
from mne_tesa import ICA_TESA, tesa_class_comp  # noqa: E402

PYTHON_EXE = REPO / ".venv312" / "bin" / "python"
MATLAB_EXE = "/usr/local/MATLAB/R2023b/bin/matlab"
OUT_ROOT = REPO / "analysis_outputs_v3"
V2_ROOT = REPO / "analysis_outputs_v2"
INFO_ROOT = REPO / "analysis_outputs_ica_comp_v2" / "ica_info"
CROSS_ROOT = OUT_ROOT / "cross_classification_v3"
CATEGORIES = ("tmsMuscle", "blink", "lat_eye_move", "persistant_muscle", "elecNoise")


def _ch_names_from_scipy(values: np.ndarray) -> list[str]:
    return [str(x).strip() for x in values.flatten()]


def load_python_info(path: Path) -> dict:
    d = loadmat(path)
    return {
        "unmixing": np.asarray(d["unmixing"], dtype=float),
        "topographies": np.asarray(d["topographies"], dtype=float),
        "ch_names": _ch_names_from_scipy(d["ch_names"]),
    }


def _matlab_label_indices(dataset: h5py.Dataset) -> np.ndarray:
    """Read 1-based MATLAB component labels, preserving empty categories."""
    raw = dataset[...]
    # MATLAB v7.3 stores numeric empty arrays as dimension metadata such as
    # [1, 0] (1 x 0 empty) or [0, 0]. Component labels are 1-based, so any
    # zero identifies this encoding rather than a genuine label array.
    if np.any(raw == 0):
        return np.array([], dtype=int)
    return raw.flatten().astype(int)


def load_matlab_classifier(path: Path) -> dict:
    with h5py.File(path, "r") as f:
        unmixing = f["unmixing"][:].T
        topographies = f["topographies"][:].T
        comp_vars = f["comp_vars"][:].flatten()
        ch_names = [
            "".join(chr(int(c)) for c in f[ref][:].flatten())
            for ref in f["ch_names"][:].flatten()
        ]
        labels = {}
        ica_round = int(path.stem.rsplit("ica", 1)[1])
        for category in CATEGORIES:
            if ica_round == 1 and category != "tmsMuscle":
                # Only TMS-muscle detection is enabled in ICA 1.
                labels[category] = []
                continue
            values = _matlab_label_indices(f["labels"][category])
            # MATLAB labels are 1-based; store Python-compatible 0-based indices.
            labels[category] = sorted((values - 1).tolist())
    return {
        "unmixing": unmixing,
        "topographies": topographies,
        "comp_vars": comp_vars,
        "ch_names": ch_names,
        "labels": labels,
    }


def epochs_for_decomposition(mat_path: Path, ch_names: list[str]) -> mne.Epochs:
    d = loadmat(mat_path)
    data_key = next(k for k in d if k.startswith("mne_EEG"))
    data = np.asarray(d[data_key], dtype=float)
    original_names = _ch_names_from_scipy(d["ch_names"])
    lookup = {name.upper(): i for i, name in enumerate(original_names)}
    indices = [lookup[name.upper()] for name in ch_names]
    data = data[:, indices, :]
    info = mne.create_info(ch_names, sfreq=1000.0, ch_types="eeg")
    epochs = mne.EpochsArray(data, info, tmin=-1.0, verbose=False)
    epochs.set_montage("standard_1020", match_case=False, on_missing="ignore")
    return epochs


def python_classify(
    epochs: mne.Epochs,
    unmixing: np.ndarray,
    topographies: np.ndarray,
    ch_names: list[str],
    ica_round: int,
) -> tuple[dict, np.ndarray]:
    """Apply the actual MNE-TESA classifier to a stored decomposition."""
    n_components = unmixing.shape[0]
    ica = ICA_TESA(n_components=n_components, method="fastica", random_state=42)
    ica.ch_names = list(ch_names)
    ica.labels_ = {}

    source_data = np.einsum("kc,ect->ekt", unmixing, epochs.get_data())
    source_info = mne.create_info(
        [f"ICA{i + 1:03d}" for i in range(n_components)],
        sfreq=epochs.info["sfreq"],
        ch_types="misc",
    )
    sources = mne.EpochsArray(
        source_data, source_info, events=epochs.events, tmin=epochs.tmin, verbose=False
    )
    ica.get_components = MethodType(lambda self: topographies, ica)
    ica.get_sources = MethodType(
        lambda self, inst, start=None, stop=None: sources.copy(), ica
    )

    kwargs = dict(
        tmsMuscle=True,
        tmsMuscleThresh=8,
        tmsMuscleWin=[0.011, 0.030],
        exclusive=True,
    )
    if ica_round == 1:
        kwargs.update(
            blink=False,
            lat_eye_move=False,
            persistant_muscle=False,
            electrode_noise=False,
        )
    else:
        kwargs.update(
            blink=True,
            blinkThresh=2.5,
            blinkElecs=["Fp1", "Fp2"],
            lat_eye_move=True,
            lat_eye_moveThresh=2.0,
            lat_eye_move_elecs=["F7", "F8"],
            persistant_muscle=True,
            persistant_muscle_thresh=0.5,
            muscleFreqIn=[7, 70],
            muscleFreqEx=[48, 52],
            electrode_noise=True,
            elec_noise_thresh=4,
        )
    labels, _ = tesa_class_comp(epochs, ica, **kwargs)
    labels = {category: sorted(map(int, labels[category])) for category in CATEGORIES}

    # This is the same trial-averaged component-variance definition used by
    # TESA's compselect: var(mean(icaact across trials)) / sum across components.
    component_variance = np.var(source_data.mean(axis=0), axis=1, ddof=1)
    comp_vars = 100 * component_variance / component_variance.sum()
    return labels, comp_vars


def run_python_classifiers(subject: str, tmp_mne: Path, out_dir: Path) -> None:
    for ica_round, filename in ((1, "5_const_amp.mat"), (2, "10_const_amp_2.mat")):
        for source in ("python", "matlab"):
            out_file = out_dir / f"{subject}_{source}_python_classifier_ica{ica_round}.json"
            if out_file.exists():
                continue
            if source == "python":
                decomposition = load_python_info(INFO_ROOT / subject / f"ica{ica_round}_info.mat")
            else:
                mat_file = out_dir / f"{subject}_matlab_matlab_classifier_ica{ica_round}.mat"
                decomposition = load_matlab_classifier(mat_file)
            epochs = epochs_for_decomposition(tmp_mne / filename, decomposition["ch_names"])
            labels, comp_vars = python_classify(
                epochs,
                decomposition["unmixing"],
                decomposition["topographies"],
                decomposition["ch_names"],
                ica_round,
            )
            payload = {
                "subject": subject,
                "ica_round": ica_round,
                "decomposition": source,
                "classifier": "python",
                "n_components": int(decomposition["unmixing"].shape[0]),
                "labels": labels,
                "comp_vars": comp_vars.tolist(),
            }
            out_file.write_text(json.dumps(payload, indent=2))


def subject_complete(subject: str, out_dir: Path) -> bool:
    if not (OUT_ROOT / f"{subject}_individual_metrics.csv").exists():
        return False
    for round_ in (1, 2):
        for source in ("python", "matlab"):
            if not (out_dir / f"{subject}_{source}_matlab_classifier_ica{round_}.mat").exists():
                return False
            if not (out_dir / f"{subject}_{source}_python_classifier_ica{round_}.json").exists():
                return False
    return True


def run_subject(subj_dir: Path, tmp_root: Path) -> dict:
    subject = subj_dir.name
    started = time.time()
    record = {"subject": subject, "started": datetime.now().isoformat()}
    out_dir = CROSS_ROOT / subject
    out_dir.mkdir(parents=True, exist_ok=True)
    if subject_complete(subject, out_dir):
        record.update(status="ok", resumed=True, total_s=time.time() - started)
        return record

    set_files = [f for f in subj_dir.glob("*.set") if not f.name.startswith("._")]
    if len(set_files) != 1:
        return {**record, "status": "error", "error": f"Expected one .set, found {len(set_files)}"}
    set_file = set_files[0]
    tmp_subj = tmp_root / subject
    tmp_mne = tmp_subj / "mne"
    tmp_ind = tmp_subj / "individual"
    tmp_labels = tmp_subj / "labels"
    tmp_mne.mkdir(parents=True, exist_ok=True)
    tmp_ind.mkdir(parents=True, exist_ok=True)
    tmp_labels.mkdir(parents=True, exist_ok=True)

    try:
        if not all((tmp_mne / name).exists() for name in ("5_const_amp.mat", "10_const_amp_2.mat", "14_avg_ref.mat")):
            print(f"[{subject}] running retained Python pipeline", flush=True)
            subprocess.run(
                [str(PYTHON_EXE), str(REPO / "analysis_code" / "process_v2.py"),
                 str(set_file), str(tmp_mne), "--labels_dir", str(tmp_labels)],
                check=True,
            )

        print(f"[{subject}] running corrected MATLAB injection and classifiers", flush=True)
        matlab_command = (
            f"addpath('{REPO / 'analysis_code'}'); "
            f"compare_individual_tmp_v3('{set_file}', '{tmp_mne}', '{tmp_ind}', '128'); "
            f"cross_classify_ica_v3('{set_file}', '{tmp_mne}', '{INFO_ROOT / subject}', "
            f"'{out_dir}', '128');"
        )
        subprocess.run([MATLAB_EXE, "-batch", matlab_command], check=True)

        print(f"[{subject}] running Python classifiers on identical decompositions", flush=True)
        run_python_classifiers(subject, tmp_mne, out_dir)

        metric_file = OUT_ROOT / f"{subject}_individual_metrics.csv"
        if not metric_file.exists():
            metrics = metrics_individual(tmp_mne, tmp_ind, subject)
            if metrics.empty or metrics["step"].nunique() != 14:
                raise RuntimeError(f"Incomplete individual metrics for {subject}")
            metrics.to_csv(metric_file, index=False)
        metrics = pd.read_csv(metric_file)
        for interpolation_step in (3, 8, 13):
            selected = metrics[(metrics["step"] == interpolation_step) & (metrics["time_ms"] > 15.1)]
            max_difference = (selected["gmfa_matlab"] - selected["gmfa_mne"]).abs().max()
            if max_difference > 1e-6:
                raise RuntimeError(
                    f"Post-window interpolation difference in {subject} step {interpolation_step}: {max_difference}"
                )
        if not subject_complete(subject, out_dir):
            raise RuntimeError(f"Missing cross-classification outputs for {subject}")
        record.update(status="ok", resumed=False)
    except subprocess.CalledProcessError as exc:
        record.update(status="error", error=f"Subprocess failed with exit code {exc.returncode}")
    except Exception as exc:  # noqa: BLE001
        record.update(status="error", error=repr(exc))
    record["total_s"] = time.time() - started
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--tmp-root", type=Path, default=Path("/media/alexander/T7/mne_tesa_review_followup_v3_tmp"))
    args = parser.parse_args()
    data_root = args.data_root.resolve()
    tmp_root = args.tmp_root.resolve()
    if not data_root.is_dir():
        raise SystemExit(f"Data root not found: {data_root}")
    if tmp_root == data_root or data_root in tmp_root.parents:
        raise SystemExit("Scratch root must not be inside the read-only dataset root")
    if tmp_root == OUT_ROOT or OUT_ROOT in tmp_root.parents:
        raise SystemExit("Scratch root must not contain the new analysis-output root")

    OUT_ROOT.mkdir(exist_ok=True)
    CROSS_ROOT.mkdir(exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)
    snapshot_file = OUT_ROOT / "pre_run_snapshot.json"
    if not snapshot_file.exists():
        snapshot_file.write_text(json.dumps(snapshot_existing(data_root), indent=2))

    # Cumulative results are unaffected by the hybrid epoch-alignment fix.
    # Copy them into v3 so one aggregator can consume a complete dataset.
    for source in V2_ROOT.glob("*_cumulative_metrics.csv"):
        destination = OUT_ROOT / source.name
        if not destination.exists():
            shutil.copy2(source, destination)

    subjects = sorted(d for d in data_root.iterdir() if d.is_dir())
    if args.subject:
        subjects = [d for d in subjects if d.name == args.subject]
        if not subjects:
            raise SystemExit(f"Subject not found: {args.subject}")

    manifest_path = OUT_ROOT / "run_manifest.json"
    manifest = {"started": datetime.now().isoformat(), "records": []}
    for subj_dir in subjects:
        print(f"\n=== {subj_dir.name} ===", flush=True)
        record = run_subject(subj_dir, tmp_root)
        manifest["records"].append(record)
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"{subj_dir.name}: {record['status']} ({record['total_s']:.0f} s)", flush=True)
        if record["status"] != "ok":
            raise SystemExit(f"Stopping after failure in {subj_dir.name}: {record.get('error')}")

    problems = verify_snapshot(json.loads(snapshot_file.read_text()), data_root)
    if problems:
        raise SystemExit("Protected dataset outputs changed:\n" + "\n".join(problems))
    manifest.update(
        finished=datetime.now().isoformat(),
        n_ok=sum(r["status"] == "ok" for r in manifest["records"]),
        protected_snapshot_verified=True,
        scratch_retained=str(tmp_root),
    )
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Completed {manifest['n_ok']}/{len(subjects)} recordings; all intermediates retained.")


if __name__ == "__main__":
    main()
