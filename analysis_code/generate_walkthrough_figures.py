#!/usr/bin/env python3
"""
generate_walkthrough_figures.py

Regenerate the Methods walkthrough figures for one example subject from the
fixed-pipeline step files (process_v5.py output kept in a tmp dir), replicating
the layout of the current manuscript figures:

  epochs_1_evoked_baseline_correct.png  - evoked, full window, 10 kHz
  epochs_2_evoked_const_amp.png         - evoked, -100..300 ms, interp band
  epochs_3_evoked_cubic_spline.png      - evoked, -100..300 ms, interp band
  epochs_7_evoked_BP_filter.png         - evoked, -100..300 ms, interp band
  epochs_8_evoked_N_filter.png          - evoked, -100..300 ms, interp band
  epochs_9_interp_bad.png               - evoked, -300..300 ms, interp band
  ica_decay_comp.png                    - ICA 1 TMS-muscle component (3 panels)
  ica_1_overlay_no_decay.png            - evoked before/after ICA 1 (full window)
  ica_2_overlay.png                     - evoked before/after ICA 2 (full window)
  ica2_blink_comp.png                   - ICA 2 component per category (3 panels)
  ica2_lat_eye_move_comp.png
  ica2_persistant_muscle_comp.png
  ica2_cortical_comp.png                - first unlabeled (cortical) component

Reviewer cosmetics applied (Nigel Rogasch): component time axes in ms (not s)
and component spectra limited to 0-100 Hz (not 0-500 Hz).

Output goes to a separate directory so the generated figures can be compared
with the manuscript versions before being copied into the paper source.

Usage:
    python analysis_code/generate_walkthrough_figures.py \
        /path/to/scratch/mne_tesa_rerun_tmp/GWM130_SP_PP_walkthrough/mne \
        figures/walkthrough_GWM130_SP_PP
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import mne
import numpy as np
from scipy.io import loadmat
from scipy.signal import welch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

# SET THIS: example recording's raw EEGLAB .set file, used for the montage.
DEFAULT_RAW_SET = Path("/path/to/xnat_eeglab_mne/GWM130_SP_PP/GWM130_SP_PP.set")

RAW_SET = None  # set from argv[3]
INTERP_WIN_MS = (-2, 15)


def load_step(mne_dir: Path, fname: str, field: str):
    d = loadmat(mne_dir / fname)
    data = d[field]  # (epochs, chans, times), volts
    ch_names = [str(c).strip() for c in d["ch_names"].flatten()]
    n_times = data.shape[2]
    srate = 10000.0 if n_times == 20000 else 1000.0
    times = np.arange(n_times) / srate * 1000.0 - 1000.0
    return data, ch_names, times, srate


def make_evoked(data, ch_names, srate, montage):
    """Build an MNE Evoked (volts; MNE displays EEG in µV) on the montage."""
    keep = [c.upper() in {n.upper() for n in montage.ch_names} for c in ch_names]
    names = [c for c, k in zip(ch_names, keep) if k]
    data = data[:, keep, :]
    info = mne.create_info(names, sfreq=srate, ch_types="eeg")
    info.set_montage(montage, match_case=False, on_missing="ignore")
    evoked = mne.EvokedArray(data.mean(axis=0), info, tmin=-1.0)
    evoked.nave = data.shape[0]
    return evoked


def butterfly(evoked, out_path, tlim_ms, ylim=None, band=True):
    fig = evoked.plot(
        spatial_colors=True, show=False, time_unit="ms",
        window_title=None, titles=None,
    )
    ax = fig.axes[0]
    ax.set_xlim(*tlim_ms)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if band:
        ax.axvspan(INTERP_WIN_MS[0], INTERP_WIN_MS[1], color="orange", alpha=0.15)
    ax.set_xlabel("Time (ms)")
    fig.set_size_inches(12.8, 6)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def overlay(before, after, ch_names, times, out_path, nave):
    """Evoked overlay: before (red) vs after (black), full window, seconds."""
    fig, ax = plt.subplots(figsize=(12.8, 9.6))
    t_s = times / 1000.0
    for ch in range(before.shape[1]):
        ax.plot(t_s, before[:, ch, :].mean(axis=0) * 1e6, color="red", lw=0.5)
    for ch in range(after.shape[1]):
        ax.plot(t_s, after[:, ch, :].mean(axis=0) * 1e6, color="black", lw=0.5)
    ax.set_xlim(t_s[0], t_s[-1])
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("µV")
    ax.set_title(
        f"Signals before (red) and after (black) cleaning\n"
        f"EEG ({before.shape[1]} channels)",
        loc="left",
    )
    ax.text(1.0, 1.02, f"N$_{{ave}}$={nave}", transform=ax.transAxes, ha="right")
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def component_figure(topo, activations, times_ms, srate, comp_label, info, out_path):
    """Three-panel ICA component figure: topography, spectrum, mean time course.

    activations: (epochs, times) in arbitrary units. Reviewer fixes: spectrum
    limited to 0-100 Hz, time axis in ms.
    """
    fig = plt.figure(figsize=(12.14, 8.72))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.35, wspace=0.3)

    ax_topo = fig.add_subplot(gs[0, 0])
    mne.viz.plot_topomap(topo, info, axes=ax_topo, show=False, contours=6)
    ax_topo.set_title(comp_label)

    ax_spec = fig.add_subplot(gs[0, 1])
    freqs, psd = welch(activations, fs=srate, axis=1, nperseg=min(activations.shape[1], 2048))
    psd_db = 10 * np.log10(psd)
    mean_db = psd_db.mean(axis=0)
    sd_db = psd_db.std(axis=0)
    keep = freqs <= 100  # reviewer fix: was 0-500 Hz
    ax_spec.plot(freqs[keep], mean_db[keep], color="black", lw=1.5)
    ax_spec.fill_between(freqs[keep], (mean_db - sd_db)[keep], (mean_db + sd_db)[keep],
                         color="gray", alpha=0.5)
    ax_spec.set_xlabel("Frequency (Hz)")
    ax_spec.set_ylabel("Power (dB/Hz re 1 AU²)")
    ax_spec.set_title("Spectrum")

    ax_ts = fig.add_subplot(gs[1, :])
    mean_act = activations.mean(axis=0)
    sd_act = activations.std(axis=0)
    ax_ts.plot(times_ms, mean_act, color="black", lw=1.5)
    ax_ts.fill_between(times_ms, mean_act - sd_act, mean_act + sd_act,
                       color="gray", alpha=0.5)
    ax_ts.axvline(0, color="black", ls="--", lw=1)
    ax_ts.axhline(0, color="black", lw=0.5)
    ax_ts.set_xlabel("Time (ms)")  # reviewer fix: was seconds
    ax_ts.set_ylabel("AU")

    fig.savefig(out_path, dpi=100)
    plt.close(fig)


def ica_activations(unmixing, data):
    """Project channel data (epochs, chans, times) to ICA sources."""
    return np.einsum("ij,ejt->eit", unmixing, data)


def main() -> None:
    global RAW_SET
    mne_dir = Path(sys.argv[1])
    out_dir = Path(sys.argv[2])
    RAW_SET = Path(sys.argv[3]) if len(sys.argv) > 3 else DEFAULT_RAW_SET
    out_dir.mkdir(parents=True, exist_ok=True)

    raw = mne.io.read_raw_eeglab(RAW_SET, preload=False, verbose=False)
    montage = raw.get_montage()

    # --- Evoked step figures ---
    steps = [
        ("1_epochs.mat", "mne_EEG1", "epochs_1_evoked_baseline_correct.png", (-1000, 1000), (-50, 50), False),
        ("1b_const_amp.mat", "mne_EEG1b", "epochs_2_evoked_const_amp.png", (-100, 300), None, True),
        ("2_epochs_cubic.mat", "mne_EEG2", "epochs_3_evoked_cubic_spline.png", (-100, 300), None, True),
        ("8_bandpass.mat", "mne_EEG8", "epochs_7_evoked_BP_filter.png", (-100, 300), None, True),
        ("9_notch.mat", "mne_EEG9", "epochs_8_evoked_N_filter.png", (-100, 300), None, True),
        ("13_interp_ch.mat", "mne_EEG13", "epochs_9_interp_bad.png", (-300, 300), None, True),
    ]
    for fname, field, out_name, tlim, ylim, band in steps:
        data, ch_names, times, srate = load_step(mne_dir, fname, field)
        evoked = make_evoked(data, ch_names, srate, montage)
        butterfly(evoked, out_dir / out_name, tlim, ylim=ylim, band=band)
        print(f"saved {out_name}")

    # --- ICA overlays ---
    pre1, ch1, t1, sr1 = load_step(mne_dir, "5_const_amp.mat", "mne_EEG5")
    post1, _, _, _ = load_step(mne_dir, "6_ICA_1.mat", "mne_EEG6")
    overlay(pre1, post1, ch1, t1, out_dir / "ica_1_overlay_no_decay.png", pre1.shape[0])
    print("saved ica_1_overlay_no_decay.png")

    pre2, ch2, t2, sr2 = load_step(mne_dir, "10_const_amp_2.mat", "mne_EEG10")
    post2, _, _, _ = load_step(mne_dir, "11_ICA_2.mat", "mne_EEG11")
    overlay(pre2, post2, ch2, t2, out_dir / "ica_2_overlay.png", pre2.shape[0])
    print("saved ica_2_overlay.png")

    # --- ICA component figures ---
    for round_, pre, chs, ts, sr, ica_file, prefix in [
        (1, pre1, ch1, t1, sr1, "ica1_info.mat", "ica_decay_comp.png"),
        (2, pre2, ch2, t2, sr2, "ica2_info.mat", None),
    ]:
        info = loadmat(mne_dir / ica_file, struct_as_record=False, squeeze_me=True)
        unmixing = info["unmixing"]
        topographies = info["topographies"]
        ica_ch = [str(c).strip() for c in info["ch_names"].flatten()]
        labels = info["labels"]
        lab = {k: np.atleast_1d(getattr(labels, k)).astype(int).tolist()
               for k in labels._fieldnames}

        # Align pre-ICA data channels to ICA channel order; scale to µV so the
        # activations are in readable arbitrary units (matches the old figures)
        pos = {c.upper(): i for i, c in enumerate(chs)}
        order = [pos[c.upper()] for c in ica_ch]
        acts = ica_activations(unmixing, pre[:, order, :] * 1e6)

        # ICA channel montage info
        ica_info_mne = mne.create_info(ica_ch, sfreq=1000.0, ch_types="eeg")
        ica_info_mne.set_montage(montage, match_case=False, on_missing="ignore")

        if round_ == 1:
            comps = lab.get("tmsMuscle", [])
            if comps:
                comp = comps[0]  # one example, as in the manuscript figure
                component_figure(topographies[:, comp], acts[:, comp, :], ts, sr,
                                 f"ICA{comp:03d}", ica_info_mne, out_dir / prefix)
                print(f"saved {prefix} (ICA{comp:03d})")
        else:
            picked = {
                "blink": lab.get("blink", []),
                "lat_eye_move": lab.get("lat_eye_move", []),
                "persistant_muscle": lab.get("persistant_muscle", []),
            }
            for cat, fname in [
                ("blink", "ica2_blink_comp.png"),
                ("lat_eye_move", "ica2_lat_eye_move_comp.png"),
                ("persistant_muscle", "ica2_persistant_muscle_comp.png"),
            ]:
                comps = picked[cat]
                if not comps:
                    print(f"WARNING: no {cat} component found; skipping {fname}")
                    continue
                comp = comps[0]
                component_figure(topographies[:, comp], acts[:, comp, :], ts, sr,
                                 f"ICA{comp:03d}", ica_info_mne, out_dir / fname)
                print(f"saved {fname} (ICA{comp:03d})")

            # Cortical example: first component with no artefact label
            artefact = set()
            for v in lab.values():
                artefact.update(v)
            unlabeled = [c for c in range(unmixing.shape[0]) if c not in artefact]
            if unlabeled:
                comp = unlabeled[0]
                component_figure(topographies[:, comp], acts[:, comp, :], ts, sr,
                                 f"ICA{comp:03d}", ica_info_mne,
                                 out_dir / "ica2_cortical_comp.png")
                print(f"saved ica2_cortical_comp.png (ICA{comp:03d})")


if __name__ == "__main__":
    main()
