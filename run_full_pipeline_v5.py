#!/usr/bin/env python3
"""Non-destructive full v5 pipeline rerun with harmonized blink detection.

Both actual pipelines, forward injection, and controlled ICA comparisons are
computed per recording. Blink detection requires both Fp1 and Fp2, matched
case-insensitively. Repeated split-half reliability is computed from the final
preprocessed epochs before new scratch is removed. All original data and all
previous outputs are preserved.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import time
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.io import loadmat

import v5_metrics as metrics_base
import v5_ica as base
from split_half_reliability_v5 import split_half_recording

OUT_ROOT = base.REPO / "analysis_outputs_v5"
CROSS_ROOT = OUT_ROOT / "cross_classification_v5"
VALIDATION_ROOT = OUT_ROOT / "validation"
RELIABILITY_ROOT = OUT_ROOT / "reliability"
REVERSE_INFO_ROOT = OUT_ROOT / "reverse_ica_info"
ACTUAL_INFO_ROOT = OUT_ROOT / "actual_ica_info"
CATEGORY_INPUT_ROOT = OUT_ROOT / "category_comparison_inputs"
REVERSE_STEPS = (3, 7, 8, 12, 13)

# SET THIS: scratch directory for per-recording intermediates. It must be
# outside the read-only source dataset and outside this repository.
DEFAULT_TMP_ROOT = Path("/path/to/scratch/mne_tesa_full_pipeline_v5_tmp")

base.OUT_ROOT = OUT_ROOT
base.CROSS_ROOT = CROSS_ROOT


def paired_blink_electrodes(ch_names: list[str]) -> tuple[list[str], bool]:
    lookup = {name.upper(): name for name in ch_names}
    electrodes = [lookup[name] for name in ("FP1", "FP2") if name in lookup]
    return electrodes, len(electrodes) == 2


def python_classify(
    epochs: base.mne.Epochs,
    unmixing: np.ndarray,
    topographies: np.ndarray,
    ch_names: list[str],
    ica_round: int,
) -> tuple[dict, np.ndarray]:
    """Apply the actual v5 MNE-TESA classifier to a stored decomposition."""
    n_components = unmixing.shape[0]
    ica = base.ICA_TESA(n_components=n_components, method="fastica", random_state=42)
    ica.ch_names = list(ch_names)
    ica.labels_ = {}
    source_data = np.einsum("kc,ect->ekt", unmixing, epochs.get_data())
    source_info = base.mne.create_info(
        [f"ICA{i + 1:03d}" for i in range(n_components)],
        sfreq=epochs.info["sfreq"], ch_types="misc",
    )
    sources = base.mne.EpochsArray(
        source_data, source_info, events=epochs.events,
        tmin=epochs.tmin, verbose=False,
    )
    ica.get_components = base.MethodType(lambda self: topographies, ica)
    ica.get_sources = base.MethodType(
        lambda self, inst, start=None, stop=None: sources.copy(), ica
    )
    kwargs = dict(
        tmsMuscle=True, tmsMuscleThresh=8, tmsMuscleWin=[0.011, 0.030],
        exclusive=True,
    )
    if ica_round == 1:
        kwargs.update(
            blink=False, lat_eye_move=False,
            persistant_muscle=False, electrode_noise=False,
        )
    else:
        blink_elecs, blink_enabled = paired_blink_electrodes(ch_names)
        kwargs.update(
            blink=blink_enabled, blinkThresh=2.5, blinkElecs=blink_elecs,
            lat_eye_move=True, lat_eye_moveThresh=2.0,
            lat_eye_move_elecs=["F7", "F8"],
            persistant_muscle=True, persistant_muscle_thresh=0.5,
            muscleFreqIn=[7, 70], muscleFreqEx=[48, 52],
            electrode_noise=True, elec_noise_thresh=4,
        )
    labels, _ = base.tesa_class_comp(epochs, ica, **kwargs)
    labels = {category: sorted(map(int, labels[category])) for category in base.CATEGORIES}
    component_variance = np.var(source_data.mean(axis=0), axis=1, ddof=1)
    comp_vars = 100 * component_variance / component_variance.sum()
    return labels, comp_vars


def run_python_classifiers(subject: str, tmp_mne: Path, info_dir: Path, out_dir: Path) -> None:
    for ica_round, filename in ((1, "5_const_amp.mat"), (2, "10_const_amp_2.mat")):
        for source in ("python", "matlab"):
            out_file = out_dir / f"{subject}_{source}_python_classifier_ica{ica_round}.json"
            if out_file.exists():
                continue
            if source == "python":
                decomposition = base.load_python_info(info_dir / f"ica{ica_round}_info.mat")
            else:
                decomposition = base.load_matlab_classifier(
                    out_dir / f"{subject}_matlab_matlab_classifier_ica{ica_round}.mat"
                )
            epochs = base.epochs_for_decomposition(tmp_mne / filename, decomposition["ch_names"])
            labels, comp_vars = python_classify(
                epochs, decomposition["unmixing"], decomposition["topographies"],
                decomposition["ch_names"], ica_round,
            )
            payload = {
                "subject": subject, "ica_round": ica_round,
                "decomposition": source, "classifier": "python",
                "n_components": int(decomposition["unmixing"].shape[0]),
                "labels": labels, "comp_vars": comp_vars.tolist(),
            }
            out_file.write_text(json.dumps(payload, indent=2))


def metrics_cumulative(tmp_cum: Path, tmp_mne: Path, subject: str) -> pd.DataFrame:
    times = np.linspace(metrics_base.T_MIN_MS, metrics_base.T_MAX_MS, metrics_base.N_TIME_POINTS)
    rows = []
    for step in range(1, 16):
        matlab_file = tmp_cum / f"{subject}_cumulative_step{step}.mat"
        mne_file = tmp_mne / metrics_base.MNE_STEP_FILES[step]
        gmfa_a, gmfa_b, r, z = metrics_base.compare_files(matlab_file, mne_file)
        rows.append(pd.DataFrame({
            "step": step, "time_ms": times,
            "gmfa_matlab": gmfa_a, "gmfa_mne": gmfa_b,
            "r": r, "fisher_z": z,
        }))
    return pd.concat(rows, ignore_index=True)


def validate_interpolation(subject: str, tmp_subj: Path) -> dict:
    record = {"subject": subject, "steps": {}}
    for step, filename, key in (
        (3, "1b_const_amp.mat", "mne_EEG1b"),
        (13, "11_ICA_2.mat", "mne_EEG11"),
    ):
        python_path = tmp_subj / "mne" / filename
        hybrid_path = tmp_subj / "individual" / f"{subject}_individual_step{step}.mat"
        python_data = loadmat(python_path, variable_names=[key])[key]
        with h5py.File(hybrid_path, "r") as h5file:
            times = h5file["times"][:].flatten()
            indices = np.flatnonzero((times >= -2) & (times <= 15))
            hybrid_data = np.transpose(h5file["data"][:, indices, :], (0, 2, 1))
        difference = python_data[:, :, indices] * 1e6 - hybrid_data
        changed = int(np.count_nonzero(difference))
        if changed == 0:
            raise RuntimeError(f"{subject} Step {step} remained a silent no-op")
        record["steps"][str(step)] = {
            "changed_values": changed,
            "max_abs_input_output_difference_uv": float(np.max(np.abs(difference))),
        }
        del python_data, hybrid_data, difference
    return record


def validate_policies(tmp_subj: Path, subject: str) -> dict:
    python_policy = json.loads((tmp_subj / "mne" / "ica2_policy.json").read_text())
    with h5py.File(tmp_subj / "cumulative" / f"{subject}_ica2_policy.mat", "r") as h5file:
        matlab_enabled = bool(np.asarray(h5file["blink_detection_enabled"]).item())
    if python_policy["blink_policy"] != "require_both_Fp1_Fp2_case_insensitive":
        raise RuntimeError(f"Unexpected Python blink policy for {subject}")
    return {
        "python_blink_enabled": bool(python_policy["blink_enabled"]),
        "python_blink_electrodes": python_policy["blink_electrodes"],
        "matlab_blink_enabled": matlab_enabled,
        "blink_policy": "require_both_Fp1_Fp2_case_insensitive",
    }


def recording_complete(subject: str) -> bool:
    return (
        (OUT_ROOT / f"{subject}_cumulative_metrics.csv").exists()
        and (OUT_ROOT / f"{subject}_individual_metrics.csv").exists()
        and (VALIDATION_ROOT / f"{subject}.json").exists()
        and (RELIABILITY_ROOT / f"{subject}.csv").exists()
        and (OUT_ROOT / f"{subject}_reverse_metrics.csv").exists()
        and all(
            (REVERSE_INFO_ROOT / subject / f"{subject}_reverse_python_ica{round_}_info.mat").exists()
            for round_ in (1, 2)
        )
        and all(
            (ACTUAL_INFO_ROOT / subject / f"{subject}_own_ica{round_}_info.mat").exists()
            for round_ in (1, 2)
        )
        and all(
            (CATEGORY_INPUT_ROOT / "mne" / subject / f"ica{round_}_info.mat").exists()
            for round_ in (1, 2)
        )
        and all(
            (CATEGORY_INPUT_ROOT / "matlab" / subject / "cumulative" /
             f"{subject}_cumulative_step{step}_ica.mat").exists()
            for step in (7, 12)
        )
        and base.subject_complete(subject, CROSS_ROOT / subject)
    )


def run_subject(subj_dir: Path, tmp_root: Path, n_splits: int, keep_scratch: bool) -> dict:
    subject = subj_dir.name
    started = time.time()
    record = {"subject": subject, "started": datetime.now().isoformat()}
    tmp_subj = tmp_root / subject
    tmp_mne = tmp_subj / "mne"
    tmp_ind = tmp_subj / "individual"
    tmp_cum = tmp_subj / "cumulative"
    tmp_info = tmp_subj / "ica_info"
    tmp_labels = tmp_subj / "labels"
    out_dir = CROSS_ROOT / subject
    for directory in (tmp_mne, tmp_ind, tmp_cum, tmp_info, tmp_labels, out_dir):
        directory.mkdir(parents=True, exist_ok=True)

    set_files = [f for f in subj_dir.glob("*.set") if not f.name.startswith("._")]
    if len(set_files) != 1:
        raise RuntimeError(f"Expected one .set for {subject}, found {len(set_files)}")
    set_file = set_files[0]

    python_complete = all(
        (tmp_mne / name).exists()
        for name in ("14_avg_ref.mat", "ica1_info.mat", "ica2_info.mat", "ica2_policy.json")
    )
    if not python_complete:
        subprocess.run(
            [str(base.PYTHON_EXE), str(base.REPO / "analysis_code" / "process_v5.py"),
             str(set_file), str(tmp_mne), "--labels_dir", str(tmp_labels)],
            check=True,
        )
    for round_ in (1, 2):
        shutil.copy2(tmp_mne / f"ica{round_}_info.mat", tmp_info / f"ica{round_}_info.mat")

    matlab_complete = (
        all((tmp_cum / f"{subject}_cumulative_step{step}.mat").exists() for step in range(1, 16))
        and all((tmp_ind / f"{subject}_individual_step{step}.mat").exists() for step in range(2, 16))
        and (tmp_cum / f"{subject}_ica2_policy.mat").exists()
        and all((tmp_cum / f"{subject}_own_ica{round_}_info.mat").exists() for round_ in (1, 2))
        and all(
            (out_dir / f"{subject}_{source}_matlab_classifier_ica{round_}.mat").exists()
            for round_ in (1, 2) for source in ("python", "matlab")
        )
    )
    if not matlab_complete:
        matlab_command = (
            f"addpath('{base.REPO / 'analysis_code'}'); "
            f"compare_full_tmp_v5('{set_file}', '{tmp_mne}', '{tmp_ind}', '{tmp_cum}', '128'); "
            f"cross_classify_ica_v5('{set_file}', '{tmp_mne}', '{tmp_info}', '{out_dir}', '128');"
        )
        subprocess.run([base.MATLAB_EXE, "-batch", matlab_command], check=True)
    actual_info_dir = ACTUAL_INFO_ROOT / subject
    actual_info_dir.mkdir(parents=True, exist_ok=True)
    for round_ in (1, 2):
        info_name = f"{subject}_own_ica{round_}_info.mat"
        shutil.copy2(tmp_cum / info_name, actual_info_dir / info_name)
    category_mne_dir = CATEGORY_INPUT_ROOT / "mne" / subject
    category_matlab_dir = CATEGORY_INPUT_ROOT / "matlab" / subject / "cumulative"
    category_mne_dir.mkdir(parents=True, exist_ok=True)
    category_matlab_dir.mkdir(parents=True, exist_ok=True)
    for round_ in (1, 2):
        shutil.copy2(
            tmp_mne / f"ica{round_}_info.mat",
            category_mne_dir / f"ica{round_}_info.mat",
        )
        step = 7 if round_ == 1 else 12
        shutil.copy2(
            tmp_cum / f"{subject}_own_ica{round_}_info.mat",
            category_matlab_dir / f"{subject}_cumulative_step{step}_ica.mat",
        )
    run_python_classifiers(subject, tmp_mne, tmp_info, out_dir)

    cumulative = metrics_cumulative(tmp_cum, tmp_mne, subject)
    individual = metrics_base.metrics_individual(tmp_mne, tmp_ind, subject)
    if cumulative["step"].nunique() != 15 or individual["step"].nunique() != 14:
        raise RuntimeError(f"Incomplete metrics for {subject}")
    cumulative.to_csv(OUT_ROOT / f"{subject}_cumulative_metrics.csv", index=False)
    individual.to_csv(OUT_ROOT / f"{subject}_individual_metrics.csv", index=False)

    # Reverse sensitivity analysis uses the newly generated MATLAB cumulative
    # inputs before any scratch cleanup. Only compact metrics and ICA matrices
    # are retained in the repository.
    tmp_reverse = tmp_subj / "reverse"
    reverse_info_dir = REVERSE_INFO_ROOT / subject
    reverse_info_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [str(base.PYTHON_EXE), str(base.REPO / "analysis_code" / "reverse_injection_v5.py"),
         "--data-root", str(tmp_root), "--output-root", str(tmp_reverse),
         "--subject", subject],
        check=True,
    )
    reverse_rows = []
    for step in REVERSE_STEPS:
        gmfa_a, gmfa_b, fisher_z = metrics_base._load_pair(
            tmp_root, tmp_reverse, subject, step
        )
        reverse_rows.append(pd.DataFrame({
            "step": step, "time_ms": np.linspace(
                metrics_base.T_MIN_MS, metrics_base.T_MAX_MS, metrics_base.N_TIME_POINTS
            ),
            "gmfa_matlab": gmfa_a, "gmfa_mne": gmfa_b, "fisher_z": fisher_z,
        }))
    pd.concat(reverse_rows, ignore_index=True).to_csv(
        OUT_ROOT / f"{subject}_reverse_metrics.csv", index=False
    )
    for step in (7, 12):
        round_ = 1 if step == 7 else 2
        info_path = tmp_reverse / subject / f"{subject}_reverse_python_ica{round_}_info.mat"
        shutil.copy2(info_path, reverse_info_dir / info_path.name)

    validation = validate_interpolation(subject, tmp_subj)
    validation.update(validate_policies(tmp_subj, subject))
    (VALIDATION_ROOT / f"{subject}.json").write_text(json.dumps(validation, indent=2))

    reliability = split_half_recording(
        subject, tmp_mne / "14_avg_ref.mat",
        tmp_cum / f"{subject}_cumulative_step15.mat", n_splits=n_splits,
    )
    reliability.to_csv(RELIABILITY_ROOT / f"{subject}.csv", index=False)
    if not recording_complete(subject):
        raise RuntimeError(f"Final output verification failed for {subject}")

    record.update(
        status="ok", interpolation_validated=True,
        split_half_completed=True, n_splits=n_splits,
        **validate_policies(tmp_subj, subject),
    )
    if not keep_scratch:
        resolved_root = tmp_root.resolve()
        resolved_subject = tmp_subj.resolve()
        if resolved_subject.parent != resolved_root or resolved_subject.name.startswith("."):
            raise RuntimeError(f"Unsafe scratch cleanup path: {resolved_subject}")
        shutil.rmtree(resolved_subject)
        record["new_scratch_removed"] = True
    else:
        record["new_scratch_removed"] = False
    record["total_s"] = time.time() - started
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subject")
    parser.add_argument(
        "--data-root", type=Path, default=base.DEFAULT_DATA_ROOT,
        help="Dataset root with one folder per recording. Set DATA_ROOT in main.py "
             "or pass this option.",
    )
    parser.add_argument("--tmp-root", type=Path, default=DEFAULT_TMP_ROOT)
    parser.add_argument("--n-splits", type=int, default=100)
    parser.add_argument("--keep-scratch", action="store_true")
    args = parser.parse_args()
    if args.n_splits < 1:
        raise SystemExit("--n-splits must be positive")

    data_root = args.data_root.resolve()
    tmp_root = args.tmp_root.resolve()
    if not data_root.is_dir():
        raise SystemExit(f"Data root not found: {data_root}")
    if tmp_root == data_root or data_root in tmp_root.parents:
        raise SystemExit("Scratch root must not be inside the read-only dataset")
    if tmp_root == OUT_ROOT or OUT_ROOT in tmp_root.parents:
        raise SystemExit("Scratch root must not contain the v5 output root")
    for directory in (
        OUT_ROOT, CROSS_ROOT, VALIDATION_ROOT, RELIABILITY_ROOT,
        REVERSE_INFO_ROOT, ACTUAL_INFO_ROOT, CATEGORY_INPUT_ROOT,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    tmp_root.mkdir(parents=True, exist_ok=True)

    snapshot_file = OUT_ROOT / "pre_run_snapshot.json"
    if not snapshot_file.exists():
        snapshot_file.write_text(json.dumps(metrics_base.snapshot_existing(data_root), indent=2))

    subjects = sorted(path for path in data_root.iterdir() if path.is_dir())
    if args.subject:
        subjects = [path for path in subjects if path.name == args.subject]
        if not subjects:
            raise SystemExit(f"Subject not found: {args.subject}")

    manifest_path = OUT_ROOT / "run_manifest.json"
    manifest = {
        "started": datetime.now().isoformat(), "records": [],
        "blink_policy": "require_both_Fp1_Fp2_case_insensitive",
        "n_splits": args.n_splits,
        "scratch_policy": "retained" if args.keep_scratch else "new_v5_scratch_removed_after_validation",
    }
    for subj_dir in subjects:
        subject = subj_dir.name
        print(f"\n=== {subject} ===", flush=True)
        started = time.time()
        if recording_complete(subject) and not (tmp_root / subject).exists():
            record = {
                "subject": subject, "status": "ok", "resumed": True,
                "total_s": time.time() - started,
            }
        else:
            try:
                record = run_subject(subj_dir, tmp_root, args.n_splits, args.keep_scratch)
                record["resumed"] = False
            except Exception as exc:  # noqa: BLE001
                record = {
                    "subject": subject, "status": "error", "error": repr(exc),
                    "total_s": time.time() - started,
                }
        manifest["records"].append(record)
        manifest_path.write_text(json.dumps(manifest, indent=2))
        print(f"{subject}: {record['status']} ({record['total_s']:.0f} s)", flush=True)
        if record["status"] != "ok":
            raise SystemExit(f"Stopping after failure in {subject}: {record.get('error')}")

    problems = metrics_base.verify_snapshot(json.loads(snapshot_file.read_text()), data_root)
    if problems:
        raise SystemExit("Protected dataset outputs changed:\n" + "\n".join(problems))
    manifest.update(
        finished=datetime.now().isoformat(),
        n_ok=sum(record["status"] == "ok" for record in manifest["records"]),
        protected_snapshot_verified=True,
        scratch_root=str(tmp_root),
    )
    manifest_path.write_text(json.dumps(manifest, indent=2))
    print(f"Completed {manifest['n_ok']}/{len(subjects)} recordings.", flush=True)


if __name__ == "__main__":
    main()
