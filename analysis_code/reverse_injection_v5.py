#!/usr/bin/env python3
"""Reverse individual-step injection: Python steps on MATLAB cumulative inputs.

For each requested step k, this script reads the untouched MATLAB TESA
cumulative output at step k-1, applies the MNE-TESA implementation of step k,
and writes the result to a separate output directory. It does not run either
full pipeline and never writes inside the source dataset.

Supported sensitivity-analysis steps:
    3   first cubic-spline interpolation (input: MATLAB cumulative step 2)
    7   ICA 1, TMS-muscle only           (input: MATLAB cumulative step 6)
    8   linear interpolation             (input: MATLAB cumulative step 7)
    12  ICA 2, all artefact categories   (input: MATLAB cumulative step 11)
    13  second cubic-spline interpolation(input: MATLAB cumulative step 12)

The reverse output can subsequently be compared with MATLAB cumulative step k.
Existing reverse outputs are retained and skipped. Original subject data and
previous analysis outputs are read-only inputs and are never modified.

Example (not executed as part of manuscript preparation):
    python analysis_code/reverse_injection.py \
        --data-root /path/to/xnat_eeglab_mne \
        --output-root /path/to/scratch/mne_tesa_reverse_injection_tmp \
        --subject GWM130_SP_DLPFC

Activate the conda environment created from environment.yml before running.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import h5py
import mne
import numpy as np
from scipy.io import savemat
from mne.preprocessing import fix_stim_artifact

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# SET THIS: scratch directory used by run_full_pipeline_v5.py. Reverse output
# must not be written directly to this directory.
V5_TMP_ROOT = Path("/path/to/scratch/mne_tesa_full_pipeline_v5_tmp")

from analysis_code.process_v5 import save_ica_info  # noqa: E402
from mne_tesa import (  # noqa: E402
    ICA_TESA,
    tesa_class_comp,
    tesa_interp_cubic_spline,
    tesa_replace_constant_amplitude,
)

SUPPORTED_STEPS = (3, 7, 8, 12, 13)
CHANNEL_NAMES = {
    "FP1": "Fp1", "FP2": "Fp2", "FPZ": "Fpz", "FZ": "Fz",
    "CZ": "Cz", "PZ": "Pz", "IZ": "Iz", "CPZ": "CPz",
    "FCZ": "FCz", "POZ": "POz", "OZ": "Oz",
}


def _load_hdf5(path: Path) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Load full trial-wise data from a MATLAB v7.3 file."""
    with h5py.File(path, "r") as h5file:
        times = h5file["times"][:].flatten()
        names = []
        for ref in h5file["ch_names"][:, 0]:
            chars = h5file[ref][:].flatten()
            names.append("".join(chr(int(char)) for char in chars))
        good_epochs = h5file["good_epochs"][:].flatten().astype(int)
        data = h5file["data"][:]
    return data, times, names, good_epochs


def load_matlab_epochs(path: Path) -> tuple[mne.Epochs, np.ndarray]:
    """Convert a MATLAB cumulative v7.3 file from microvolts to MNE volts."""
    data, times_ms, ch_names, good_epochs = _load_hdf5(path)
    data = np.transpose(data, (0, 2, 1)) / 1e6
    ch_names = [CHANNEL_NAMES.get(name, name) for name in ch_names]
    sfreq = 1000.0 / float(np.median(np.diff(times_ms)))
    info = mne.create_info(ch_names, sfreq=sfreq, ch_types="eeg")
    n_epochs, _, n_times = data.shape
    events = np.column_stack(
        (
            np.arange(n_epochs, dtype=int) * n_times,
            np.zeros(n_epochs, dtype=int),
            np.ones(n_epochs, dtype=int),
        )
    )
    epochs = mne.EpochsArray(
        data,
        info,
        events=events,
        event_id={"TMS": 1},
        tmin=float(times_ms[0] / 1000.0),
        baseline=None,
        verbose=False,
    )
    epochs.selection = good_epochs.astype(int) - 1
    epochs.set_montage(
        mne.channels.make_standard_montage("standard_1020"),
        match_case=False,
        on_missing="ignore",
    )
    return epochs, good_epochs.astype(int) - 1


def classify_ica(epochs: mne.Epochs, step: int, ica: ICA_TESA) -> dict:
    """Apply the v5 classification settings, requiring both blink electrodes."""
    if step == 7:
        labels, _ = tesa_class_comp(
            epochs,
            ica,
            tmsMuscle=True,
            tmsMuscleThresh=8,
            tmsMuscleWin=[0.011, 0.030],
            blink=False,
            lat_eye_move=False,
            persistant_muscle=False,
            electrode_noise=False,
        )
        ica.exclude = [int(c) for c in labels["tmsMuscle"]]
    else:
        channel_lookup = {name.upper(): name for name in ica.ch_names}
        blink_elecs = [
            channel_lookup[name] for name in ("FP1", "FP2") if name in channel_lookup
        ]
        blink_enabled = len(blink_elecs) == 2
        labels, _ = tesa_class_comp(
            epochs,
            ica,
            tmsMuscle=True,
            tmsMuscleThresh=8,
            tmsMuscleWin=[0.011, 0.030],
            blink=blink_enabled,
            blinkThresh=2.5,
            blinkElecs=blink_elecs,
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
        ica.exclude = sorted(
            {int(c) for components in labels.values() for c in components}
        )
    return {
        category: sorted({int(c) for c in components})
        for category, components in labels.items()
    }


def apply_reverse_step(epochs: mne.Epochs, step: int) -> tuple[mne.Epochs, ICA_TESA | None, dict | None]:
    """Apply one Python step to a copy of the MATLAB-derived epochs."""
    epochs = epochs.copy()
    if step in (3, 13):
        return (
            tesa_interp_cubic_spline(
                epochs,
                inst_type="epochs",
                tmin=-0.002,
                tmax=0.015,
                interp_win=[0.001, 0.001],
                events=epochs.events,
            ),
            None,
            None,
        )
    if step == 8:
        epochs = tesa_replace_constant_amplitude(
            epochs,
            inst_type="epochs",
            tmin=-0.002,
            tmax=0.015,
            events=epochs.events,
        )
        return (
            fix_stim_artifact(
                epochs,
                events=epochs.events,
                tmin=-0.002,
                tmax=0.015,
                mode="linear",
                stim_channel=None,
            ),
            None,
            None,
        )

    noise_cov = (
        mne.make_ad_hoc_cov(epochs.info, std=dict(eeg=1.0)) if step == 7 else None
    )
    ica = ICA_TESA(
        n_components=None,
        noise_cov=noise_cov,
        random_state=42,
        method="fastica",
        fit_params=None,
        max_iter="auto",
        allow_ref_meg=False,
        verbose=False,
    )
    ica.fit(epochs)
    labels = classify_ica(epochs, step, ica)
    ica.apply(epochs)
    return epochs, ica, labels


def output_paths(output_dir: Path, subject: str, step: int) -> tuple[Path, Path | None]:
    output = output_dir / f"{subject}_reverse_python_step{step}.mat"
    ica_info = (
        output_dir / f"{subject}_reverse_python_ica{1 if step == 7 else 2}_info.mat"
        if step in (7, 12)
        else None
    )
    return output, ica_info


def run_subject_step(
    data_root: Path,
    output_root: Path,
    subject: str,
    step: int,
) -> str:
    """Run one reverse step unless both of its output files already exist."""
    output_dir = output_root / subject
    output, ica_info = output_paths(output_dir, subject, step)
    if output.exists() and (ica_info is None or ica_info.exists()):
        return f"kept existing {output.name}"

    source = (
        data_root
        / subject
        / "cumulative"
        / f"{subject}_cumulative_step{step - 1}.mat"
    )
    if not source.is_file():
        raise FileNotFoundError(f"Required MATLAB cumulative input not found: {source}")

    epochs, good_epochs = load_matlab_epochs(source)
    epochs, ica, labels = apply_reverse_step(epochs, step)
    output_dir.mkdir(parents=True, exist_ok=True)
    savemat(
        output,
        {
            f"mne_reverse_step{step}": epochs.get_data(),
            "ch_names": np.array(epochs.ch_names, dtype="U64"),
            "good_epochs_py": good_epochs,
            "source_step": step - 1,
            "source_pipeline": "MATLAB TESA cumulative",
            "units": "volts",
        },
    )
    if ica is not None and ica_info is not None:
        save_ica_info(ica, ica_info, labels=labels)
    return f"saved {output.name}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--subject", action="append", help="Repeat for multiple recordings")
    parser.add_argument(
        "--steps",
        nargs="+",
        type=int,
        default=list(SUPPORTED_STEPS),
        choices=SUPPORTED_STEPS,
    )
    args = parser.parse_args()

    data_root = args.data_root.resolve()
    output_root = args.output_root.resolve()
    if not data_root.is_dir():
        raise SystemExit(f"Dataset root not found: {data_root}")
    allowed_scratch = V5_TMP_ROOT.resolve()
    nested_v5_scratch = data_root == allowed_scratch and allowed_scratch in output_root.parents
    if output_root == data_root or (data_root in output_root.parents and not nested_v5_scratch):
        raise SystemExit("Output root must be outside the read-only source dataset")
    if output_root == allowed_scratch:
        raise SystemExit("Use a recording-specific v5 reverse output directory")

    subjects = args.subject or sorted(
        path.name for path in data_root.iterdir() if path.is_dir()
    )
    for subject in subjects:
        for step in args.steps:
            print(f"[{subject}] reverse Python step {step}", flush=True)
            result = run_subject_step(data_root, output_root, subject, step)
            print(f"  {result}", flush=True)


if __name__ == "__main__":
    main()
