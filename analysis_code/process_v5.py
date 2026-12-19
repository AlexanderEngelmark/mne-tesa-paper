#!/usr/bin/env python
"""
process_v5.py

Process a single subject's EEGLAB .set file through the full 15-step TESA
pipeline (with the fixed tesa_interp_cubic_spline) AND save the ICA component
labels selected by the MNE-TESA automated component classification.
The v5 ICA 2 policy requires both Fp1 and Fp2 for blink detection, with
case-insensitive channel-name matching.

This merges analysis_code/process.py (all 15 steps) with the ICA label saving
from analysis_code/process_ica_comp.py, so the tmp-folder re-run produces both
the step-wise .mat intermediates and the ICA comparison labels in one pass.

Labels are written to a *separate* labels directory (default:
analysis_outputs_ica_comp_v2/) so the existing analysis_outputs_ica_comp/
outputs from the previous pipeline version are never overwritten.
"""

import sys
import json
import argparse
from pathlib import Path

# Add project root to path so mne_tesa_uti can be imported
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mne
import numpy as np
from scipy.io import savemat
from mne.preprocessing import fix_stim_artifact
from mne_faster import find_bad_channels, find_bad_epochs
from mne_tesa import (
    tesa_interp_cubic_spline,
    tesa_replace_constant_amplitude,
    ICA_TESA,
    tesa_class_comp,
    tesa_notch_filter_epochs,
    tesa_bandpass_filter_epochs,
)
from mne_tesa_uti import rename_channels

DEFAULT_LABELS_DIR = (
    Path(__file__).resolve().parent.parent / "analysis_outputs_ica_comp_v2"
)


def save_ica_info(ica, output_path, labels=None):
    """Save ICA unmixing/mixing matrices, channel names, and labels.

    Parameters
    ----------
    ica : ICA_TESA
        Fitted ICA object.
    output_path : str | Path
        Destination .mat file path.
    labels : dict | None
        Optional dict mapping category name to list of component indices,
        e.g. {"tmsMuscle": [3], "blink": []}.
    """
    info = {
        "unmixing": ica.unmixing_matrix_ @ ica.pca_components_[: ica.n_components_, :],
        "topographies": ica.get_components(),
        "mixing": ica.mixing_matrix_,
        "ch_names": np.array(ica.ch_names, dtype="U64"),
        "n_components": int(ica.n_components_),
        "exclude": np.array(ica.exclude, dtype=int),
    }
    if labels is not None:
        info["labels"] = labels
    savemat(output_path, info)


def process_subject(set_file, output_dir, labels_dir=DEFAULT_LABELS_DIR):
    print(f"\nProcessing: {set_file}")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    labels_dir = Path(labels_dir)
    subject_name = Path(set_file).stem

    # ----------------------------------------------------------------------
    # 1. Load the .set file (saved from EEGLAB after loading .dat)
    # ----------------------------------------------------------------------
    raw = mne.io.read_raw_eeglab(set_file, preload=True)
    raw = rename_channels(raw)
    raw.set_channel_types({"TRIGGER": "stim"})
    montage = mne.channels.make_standard_montage("standard_1020")
    raw.set_montage(montage, on_missing="warn")

    # ----------------------------------------------------------------------
    # 2. Find events (try multiple descriptions)
    # ----------------------------------------------------------------------
    event_descriptions = ["Response/R128", "Stimulus/A", "128", "191"]
    events = None
    for desc in event_descriptions:
        try:
            events, event_dict = mne.events_from_annotations(raw, event_id={desc: 1})
            print(f"Found events using description: '{desc}'")
            break
        except Exception:
            print(f"Could not find events for description: '{desc}'. Trying next...")
    if events is None:
        raise RuntimeError("No events found.")

    # Define interpolation window around TMS pulse
    tmin_cut, tmax_cut = -0.002, 0.015

    # ----------------------------------------------------------------------
    # 3. Epoch and baseline correction
    # ----------------------------------------------------------------------
    epochs = (
        mne.Epochs(
            raw,
            events=events,
            tmin=-1,
            tmax=1,
            detrend=None,
            baseline=(-0.5, -0.01),
            preload=True,
        )
        .drop_channels(["TRIGGER"])
        .crop(tmin=-1.0, tmax=0.9999)
    )

    # Save step 1
    data = epochs.get_data()  # shape (epochs, channels, time)
    good_epochs = list(range(len(epochs)))  # 0-based indices
    ch_names = epochs.ch_names
    ch_names_all = list(ch_names)  # full channel set (restored at step 16)
    montage = epochs.get_montage()
    savemat(
        output_dir / "1_epochs.mat",
        {"mne_EEG1": data, "good_epochs_py": good_epochs, "ch_names": ch_names},
    )

    # ----------------------------------------------------------------------
    # 4. Constant amplitude replacement (first time)
    # ----------------------------------------------------------------------
    epochs = tesa_replace_constant_amplitude(
        epochs, inst_type="epochs", tmin=tmin_cut, tmax=tmax_cut, events=events
    )
    data = epochs.get_data()
    good_epochs = list(range(len(epochs)))
    savemat(
        output_dir / "1b_const_amp.mat",
        {"mne_EEG1b": data, "good_epochs_py": good_epochs, "ch_names": ch_names},
    )

    # ----------------------------------------------------------------------
    # 5. Cubic spline interpolation (first time)
    # ----------------------------------------------------------------------
    epochs = tesa_interp_cubic_spline(
        epochs,
        inst_type="epochs",
        tmin=tmin_cut,
        tmax=tmax_cut,
        interp_win=[0.001, 0.001],
        events=events,
    )
    data = epochs.get_data()
    good_epochs = list(range(len(epochs)))
    savemat(
        output_dir / "2_epochs_cubic.mat",
        {"mne_EEG2": data, "good_epochs_py": good_epochs, "ch_names": ch_names},
    )

    # ----------------------------------------------------------------------
    # 6. Resample to 1000 Hz
    # ----------------------------------------------------------------------
    epochs.resample(1000, method="polyphase")
    data = epochs.get_data()
    good_epochs = list(range(len(epochs)))
    savemat(
        output_dir / "3_epochs_resample.mat",
        {"mne_EEG3": data, "good_epochs_py": good_epochs, "ch_names": ch_names},
    )

    # ----------------------------------------------------------------------
    # 7. FASTER: bad channel and epoch rejection
    # ----------------------------------------------------------------------
    epochs.info["bads"] = find_bad_channels(epochs, thres=3)
    bad_epochs = find_bad_epochs(epochs, thres=3)
    epochs.drop(bad_epochs)
    # Drop bad channels from the data so downstream ICA uses the same channel
    # set as TESA (which removes bad channels after FASTER). The dropped
    # channels are remembered and restored by interpolation at step 16,
    # matching TESA's pop_interp with the original channel locations.
    dropped_chs = list(epochs.info["bads"])
    if dropped_chs:
        epochs.drop_channels(dropped_chs)
    data = epochs.get_data()
    good_epochs = epochs.selection.tolist()  # 0-based kept indices
    ch_names = epochs.ch_names  # after dropping bad channels
    savemat(
        output_dir / "4_bad_ch.mat",
        {"mne_EEG4": data, "good_epochs_py": good_epochs, "ch_names": ch_names},
    )

    # ----------------------------------------------------------------------
    # 8. Constant amplitude replacement (second time)
    # ----------------------------------------------------------------------
    epochs = tesa_replace_constant_amplitude(
        epochs, inst_type="epochs", tmin=tmin_cut, tmax=tmax_cut, events=events
    )
    data = epochs.get_data()
    good_epochs = epochs.selection.tolist()
    savemat(
        output_dir / "5_const_amp.mat",
        {"mne_EEG5": data, "good_epochs_py": good_epochs, "ch_names": ch_names},
    )

    # ----------------------------------------------------------------------
    # 9. ICA 1 (TMS-muscle only)
    # ----------------------------------------------------------------------
    noise_cov = mne.make_ad_hoc_cov(epochs.info, std=dict(eeg=1.0))
    ica1 = ICA_TESA(
        n_components=None,
        noise_cov=noise_cov,
        random_state=42,
        method="fastica",
        fit_params=None,
        max_iter="auto",
        allow_ref_meg=False,
        verbose=False,
    )
    ica1.fit(epochs)
    suggested1, _ = tesa_class_comp(
        epochs,
        ica1,
        tmsMuscle=True,
        tmsMuscleThresh=8,
        tmsMuscleWin=[0.011, 0.030],
        blink=False,
        lat_eye_move=False,
        persistant_muscle=False,
        electrode_noise=False,
    )
    # Only remove TMS-muscle components in the first ICA
    idxs_flat = [int(c) for c in suggested1["tmsMuscle"]]
    print(f"ICA1 removing components: {idxs_flat}")
    ica1.exclude = idxs_flat

    # Store ICA1 classification labels for later comparison
    n_components_ica1 = ica1.n_components_
    ica1_labels = {
        category: sorted(list({int(c) for c in comps}))
        for category, comps in suggested1.items()
    }

    # Save ICA1 info before applying (so excluded indices are recorded)
    save_ica_info(ica1, output_dir / "ica1_info.mat", labels=ica1_labels)
    ica1.apply(epochs)
    data = epochs.get_data()
    good_epochs = epochs.selection.tolist()
    savemat(
        output_dir / "6_ICA_1.mat",
        {"mne_EEG6": data, "good_epochs_py": good_epochs, "ch_names": ch_names},
    )

    # ----------------------------------------------------------------------
    # 10. Linear interpolation (constant amplitude + linear)
    # ----------------------------------------------------------------------
    epochs = tesa_replace_constant_amplitude(
        epochs, inst_type="epochs", tmin=tmin_cut, tmax=tmax_cut, events=events
    )
    epochs = fix_stim_artifact(
        epochs,
        events=events,
        tmin=tmin_cut,
        tmax=tmax_cut,
        mode="linear",
        stim_channel=None,
    )
    data = epochs.get_data()
    good_epochs = epochs.selection.tolist()
    savemat(
        output_dir / "7_linear_interp.mat",
        {"mne_EEG7": data, "good_epochs_py": good_epochs, "ch_names": ch_names},
    )

    # ----------------------------------------------------------------------
    # 11. Bandpass filter 1-100 Hz
    # ----------------------------------------------------------------------
    epochs = tesa_bandpass_filter_epochs(epochs, l_freq=1, h_freq=100, order=2)
    data = epochs.get_data()
    good_epochs = epochs.selection.tolist()
    savemat(
        output_dir / "8_bandpass.mat",
        {"mne_EEG8": data, "good_epochs_py": good_epochs, "ch_names": ch_names},
    )

    # ----------------------------------------------------------------------
    # 12. Notch filter 48-52 Hz
    # ----------------------------------------------------------------------
    epochs = tesa_notch_filter_epochs(epochs)
    data = epochs.get_data()
    good_epochs = epochs.selection.tolist()
    savemat(
        output_dir / "9_notch.mat",
        {"mne_EEG9": data, "good_epochs_py": good_epochs, "ch_names": ch_names},
    )

    # ----------------------------------------------------------------------
    # 13. Constant amplitude replacement (third time)
    # ----------------------------------------------------------------------
    epochs = tesa_replace_constant_amplitude(
        epochs, inst_type="epochs", tmin=tmin_cut, tmax=tmax_cut, events=events
    )
    data = epochs.get_data()
    good_epochs = epochs.selection.tolist()
    savemat(
        output_dir / "10_const_amp_2.mat",
        {"mne_EEG10": data, "good_epochs_py": good_epochs, "ch_names": ch_names},
    )

    # ----------------------------------------------------------------------
    # 14. ICA 2 (all artifact types)
    # ----------------------------------------------------------------------
    ica2 = ICA_TESA(
        n_components=None,
        noise_cov=None,
        random_state=42,
        method="fastica",
        fit_params=None,
        max_iter="auto",
        allow_ref_meg=False,
        verbose=False,
    )
    ica2.fit(epochs)
    # Harmonized v5 policy: blink detection requires both Fp1 and Fp2.
    # Match channel names case-insensitively but pass their actual labels to
    # the classifier. Skip detection when either electrode is unavailable.
    channel_lookup = {name.upper(): name for name in ica2.ch_names}
    blink_elecs = [
        channel_lookup[name] for name in ("FP1", "FP2") if name in channel_lookup
    ]
    blink_enabled = len(blink_elecs) == 2
    print(
        f"ICA2 blink detection: {'on' if blink_enabled else 'off'}; "
        f"electrodes={blink_elecs}"
    )
    suggested2, _ = tesa_class_comp(
        epochs,
        ica2,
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
    # Collect all component indices to remove (de-duplicated union across
    # categories, since a component can carry multiple category labels)
    idxs_lists = [
        suggested2["blink"],
        suggested2["tmsMuscle"],
        suggested2["lat_eye_move"],
        suggested2["persistant_muscle"],
        suggested2["elecNoise"],
    ]
    idxs_flat2 = sorted(list({int(c) for sublist in idxs_lists for c in sublist}))
    print(f"ICA2 removing components: {idxs_flat2}")
    ica2.exclude = idxs_flat2

    # Store ICA2 classification labels for later comparison
    n_components_ica2 = ica2.n_components_
    ica2_labels = {
        category: sorted(list({int(c) for c in comps}))
        for category, comps in suggested2.items()
    }

    save_ica_info(ica2, output_dir / "ica2_info.mat", labels=ica2_labels)
    (output_dir / "ica2_policy.json").write_text(
        json.dumps(
            {
                "blink_policy": "require_both_Fp1_Fp2_case_insensitive",
                "blink_enabled": blink_enabled,
                "blink_electrodes": blink_elecs,
            },
            indent=2,
        )
    )
    ica2.apply(epochs)
    data = epochs.get_data()
    good_epochs = epochs.selection.tolist()
    savemat(
        output_dir / "11_ICA_2.mat",
        {"mne_EEG11": data, "good_epochs_py": good_epochs, "ch_names": ch_names},
    )

    # ----------------------------------------------------------------------
    # 15. Cubic spline interpolation (second time; fixed in tesa_interp_cubic_spline)
    # ----------------------------------------------------------------------
    epochs = tesa_interp_cubic_spline(
        epochs,
        inst_type="epochs",
        tmin=tmin_cut,
        tmax=tmax_cut,
        interp_win=[0.001, 0.001],
        events=events,
    )
    data = epochs.get_data()
    good_epochs = epochs.selection.tolist()
    savemat(
        output_dir / "12_epochs_cubic.mat",
        {"mne_EEG12": data, "good_epochs_py": good_epochs, "ch_names": ch_names},
    )

    # ----------------------------------------------------------------------
    # 16. Interpolate bad channels
    # ----------------------------------------------------------------------
    # Restore the channels dropped after FASTER (TESA removes them before the
    # ICA rounds but interpolates them back here from the original locations).
    if dropped_chs:
        add_info = mne.create_info(dropped_chs, epochs.info["sfreq"], ch_types="eeg")
        add_data = np.full((len(epochs), len(dropped_chs), len(epochs.times)), np.nan)
        add_epo = mne.EpochsArray(
            add_data, add_info,
            events=epochs.events, event_id=epochs.event_id,
            tmin=epochs.tmin, verbose=False,
        )
        epochs.add_channels([add_epo], force_update_info=True)
        epochs.reorder_channels(ch_names_all)
        epochs.info["bads"] = dropped_chs
        epochs.set_montage(montage, match_case=False, on_missing="ignore")
    epochs.interpolate_bads()
    ch_names = epochs.ch_names  # full channel set again
    data = epochs.get_data()
    good_epochs = epochs.selection.tolist()
    savemat(
        output_dir / "13_interp_ch.mat",
        {"mne_EEG13": data, "good_epochs_py": good_epochs, "ch_names": ch_names},
    )

    # ----------------------------------------------------------------------
    # 17. Average reference
    # ----------------------------------------------------------------------
    epochs.set_eeg_reference("average")
    data = epochs.get_data()
    good_epochs = epochs.selection.tolist()
    savemat(
        output_dir / "14_avg_ref.mat",
        {"mne_EEG14": data, "good_epochs_py": good_epochs, "ch_names": ch_names},
    )

    # ----------------------------------------------------------------------
    # Save component labels
    # ----------------------------------------------------------------------
    labels = {
        "subject": subject_name,
        "ica1": ica1_labels,
        "ica2": ica2_labels,
        "n_components_ica1": int(n_components_ica1),
        "n_components_ica2": int(n_components_ica2),
    }
    labels_dir.mkdir(parents=True, exist_ok=True)
    labels_file = labels_dir / f"{subject_name}_mne_tesa_labels.json"
    with open(labels_file, "w") as f:
        json.dump(labels, f, indent=2)
    print(f"Saved MNE-TESA component labels to {labels_file}")

    print(f"Finished processing {set_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run full TESA pipeline on a single .set file and save ICA labels."
    )
    parser.add_argument("set_file", help="Path to the .set file")
    parser.add_argument("output_dir", help="Directory where .mat files will be saved")
    parser.add_argument(
        "--labels_dir",
        default=str(DEFAULT_LABELS_DIR),
        help="Directory for ICA label JSONs (default: analysis_outputs_ica_comp_v2/)",
    )
    args = parser.parse_args()
    process_subject(args.set_file, args.output_dir, args.labels_dir)
