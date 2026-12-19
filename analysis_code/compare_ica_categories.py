#!/usr/bin/env python
"""
compare_ica_categories.py

Compare ICA component classifications between MNE-TESA and MATLAB-TESA at the
level of artefact categories rather than component indices.  For each ICA
round and each artefact category, the script extracts the components that each
pipeline labelled as that category and asks: "Do those components look similar
in scalp topography?"

This avoids the arbitrary ICA component-ordering problem.  Outputs are:

- ica_component_category_match_summary.csv
    Per subject / ICA round / category counts and correlation statistics.
- ica_component_category_match_details.csv
    One row per component, listing its best match in the other pipeline.
- ica_label_count_summary.csv
    Per subject / ICA round / category component counts for each pipeline.
- ica_component_category_match.png
    Visual summary of counts and best-match correlations.
"""
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.io import loadmat
import matplotlib.pyplot as plt


# Normalised category names and the possible keys under which they may appear
# in the saved label structs (MNE and MATLAB use slightly different naming).
CATEGORIES = {
    "tmsMuscle": ["tmsMuscle"],
    "blink": ["blink"],
    "lat_eye_move": ["lat_eye_move", "latEyeMove"],
    "persistant_muscle": ["persistant_muscle", "persistantMuscle", "persistanMuscle"],
    "elecNoise": ["elecNoise", "elec_noise"],
}

ICA_ROUNDS = {
    1: {"mne_file": "ica1_info.mat", "mat_file": "{subject}_cumulative_step7_ica.mat", "mat_subdir": "cumulative"},
    2: {"mne_file": "ica2_info.mat", "mat_file": "{subject}_cumulative_step12_ica.mat", "mat_subdir": "cumulative"},
}


def _clean_names(ch_arr):
    """Return a list of clean channel-name strings from a scipy-loaded array."""
    names = []
    for c in np.asarray(ch_arr).flatten():
        s = str(c).strip()
        s = s.strip("[]'\"")
        names.append(s)
    return np.array(names)


def _get_label_field(labels_struct, possible_names):
    """Return the first non-empty label array found under possible_names."""
    field_names = (
        labels_struct._fieldnames
        if hasattr(labels_struct, "_fieldnames")
        else labels_struct.dtype.names
    )
    for name in possible_names:
        if name in field_names:
            arr = getattr(labels_struct, name)
            arr = np.asarray(arr).flatten()
            if len(arr) > 0 and not np.all(arr == 0):
                return sorted({int(x) for x in arr if x != 0})
    return []


def _decode_h5_labels(labels_group, f):
    """Decode labels saved in an HDF5 v7.3 struct."""
    decoded = {}
    for field in labels_group.keys():
        data = labels_group[field]
        vals = data[:]
        if data.dtype == np.dtype("O"):
            indices = []
            for ref in vals.flatten():
                if isinstance(ref, h5py.Reference):
                    d = f[ref]
                    if isinstance(d, h5py.Dataset):
                        indices.extend(int(x) for x in d[:].flatten() if x != 0)
            decoded[field] = sorted(set(indices))
        else:
            flat = vals.flatten()
            # MATLAB v7.3 numeric empty arrays can carry a zero dimension
            # placeholder (e.g. [1, 0]); component labels are 1-based, so any
            # zero identifies this encoding rather than a genuine label array.
            if len(flat) > 0 and not np.any(flat == 0):
                decoded[field] = sorted(int(x) for x in flat)
            else:
                decoded[field] = []
    return decoded


def load_mne_ica_info(path):
    """Load ICA info saved by process_ica_comp.py."""
    m = loadmat(path, struct_as_record=False, squeeze_me=True)
    labels_struct = m["labels"]
    labels = {}
    field_names = (
        labels_struct._fieldnames
        if hasattr(labels_struct, "_fieldnames")
        else labels_struct.dtype.names
    )
    for cat, possible in CATEGORIES.items():
        labels[cat] = []
        for name in possible:
            if name in field_names:
                arr = getattr(labels_struct, name)
                arr = np.asarray(arr).flatten()
                if len(arr) > 0 and not np.all(arr == 0):
                    labels[cat].extend(int(x) for x in arr)
        labels[cat] = sorted(set(labels[cat]))
    return {
        "unmixing": m["unmixing"],
        "topographies": m["topographies"],
        "ch_names": _clean_names(m["ch_names"]),
        "n_components": int(np.asarray(m["n_components"]).flatten()[0]),
        "labels": labels,
    }


def load_matlab_ica_info(path):
    """Load ICA info saved by compare_ica_comp.m."""
    with h5py.File(path, "r") as f:
        topographies = f["topographies"][:]
        unmixing = f["unmixing"][:]
        n_components = int(f["n_components"][:].flatten()[0])

        ch_refs = f["ch_names"][:]
        ch_names = []
        for ref in ch_refs.flatten():
            if isinstance(ref, h5py.Reference):
                name_arr = f[ref][:]
                name = "".join(chr(int(c)) for c in name_arr.flatten())
                ch_names.append(name.strip())

        decoded = _decode_h5_labels(f["labels"], f)
        labels = {}
        for cat, possible in CATEGORIES.items():
            labels[cat] = sorted({
                i - 1
                for name in possible if name in decoded
                for i in decoded[name]
            })

    # HDF5 v7.3 may transpose 2-D matrices relative to MATLAB.  Use
    # n_components to decide which axis is components.
    if topographies.shape[1] == n_components:
        pass  # already (channels, components)
    elif topographies.shape[0] == n_components:
        topographies = topographies.T
    else:
        raise ValueError(
            f"Cannot interpret topography shape {topographies.shape} "
            f"with n_components={n_components}"
        )

    return {
        "unmixing": unmixing,
        "topographies": topographies,
        "ch_names": np.array(ch_names),
        "n_components": n_components,
        "labels": labels,
    }


def match_channels(ch_a, ch_b):
    """Return common channels and indices into a and b (case-insensitive)."""
    norm_a = np.array([c.upper().strip() for c in ch_a])
    norm_b = np.array([c.upper().strip() for c in ch_b])
    common = sorted(set(norm_a) & set(norm_b))
    idx_a = np.array([np.where(norm_a == c)[0][0] for c in common], dtype=int)
    idx_b = np.array([np.where(norm_b == c)[0][0] for c in common], dtype=int)
    return common, idx_a, idx_b


def topography_correlations(topo_a, topo_b):
    """
    Compute absolute Pearson correlation between columns of topo_a and topo_b.

    topo_a, topo_b : arrays of shape (n_channels, n_components)
    """
    a = topo_a - np.mean(topo_a, axis=0, keepdims=True)
    b = topo_b - np.mean(topo_b, axis=0, keepdims=True)
    a_norm = a / (np.sqrt(np.sum(a ** 2, axis=0, keepdims=True)) + 1e-12)
    b_norm = b / (np.sqrt(np.sum(b ** 2, axis=0, keepdims=True)) + 1e-12)
    return np.abs(a_norm.T @ b_norm)


def compare_category(topo_mne, topo_mat, mne_comps, mat_comps, threshold=0.8):
    """
    For one category, compute best-match correlations and counts.

    Returns
    -------
    summary : dict
        Counts and correlation statistics.
    details : list of dict
        One entry per component (MNE and MATLAB) with its best match.
    """
    if len(mne_comps) == 0 or len(mat_comps) == 0:
        return {
            "n_mne": len(mne_comps),
            "n_matlab": len(mat_comps),
            "n_mne_matched": 0,
            "n_matlab_matched": 0,
            "mean_corr_matched": np.nan,
            "median_corr_matched": np.nan,
            "min_corr_matched": np.nan,
            "max_corr_matched": np.nan,
            "count_diff": len(mne_comps) - len(mat_comps),
        }, []

    C = topography_correlations(topo_mne[:, mne_comps], topo_mat[:, mat_comps])

    # Best MATLAB match for each MNE component
    mat_best_idx = C.argmax(axis=1)
    mat_best_corr = C.max(axis=1)

    # Best MNE match for each MATLAB component
    mne_best_idx = C.argmax(axis=0)
    mne_best_corr = C.max(axis=0)

    mne_matched = np.sum(mat_best_corr >= threshold)
    matlab_matched = np.sum(mne_best_corr >= threshold)

    all_matched_corrs = []
    details = []
    for i, mne_i in enumerate(mne_comps):
        corr = float(mat_best_corr[i])
        matched = corr >= threshold
        if matched:
            all_matched_corrs.append(corr)
        details.append({
            "direction": "mne_to_matlab",
            "source_idx": int(mne_i),
            "target_idx": int(mat_comps[mat_best_idx[i]]),
            "correlation": corr,
            "matched": matched,
        })

    for j, mat_j in enumerate(mat_comps):
        corr = float(mne_best_corr[j])
        matched = corr >= threshold
        if matched:
            all_matched_corrs.append(corr)
        details.append({
            "direction": "matlab_to_mne",
            "source_idx": int(mat_j),
            "target_idx": int(mne_comps[mne_best_idx[j]]),
            "correlation": corr,
            "matched": matched,
        })

    if all_matched_corrs:
        matched_corrs = np.array(all_matched_corrs)
        stats = {
            "mean_corr_matched": float(np.mean(matched_corrs)),
            "median_corr_matched": float(np.median(matched_corrs)),
            "min_corr_matched": float(np.min(matched_corrs)),
            "max_corr_matched": float(np.max(matched_corrs)),
        }
    else:
        stats = {
            "mean_corr_matched": np.nan,
            "median_corr_matched": np.nan,
            "min_corr_matched": np.nan,
            "max_corr_matched": np.nan,
        }

    summary = {
        "n_mne": len(mne_comps),
        "n_matlab": len(mat_comps),
        "n_mne_matched": int(mne_matched),
        "n_matlab_matched": int(matlab_matched),
        "count_diff": len(mne_comps) - len(mat_comps),
        **stats,
    }
    return summary, details


def compare_subject(subject, mne_dir, mat_dir, threshold=0.8):
    """Run category-wise comparison for one subject across both ICA rounds."""
    summary_rows = []
    detail_rows = []

    for ica_round, files in ICA_ROUNDS.items():
        mne_path = Path(mne_dir) / subject / files["mne_file"]
        mat_path = (
            Path(mat_dir)
            / subject
            / files.get("mat_subdir", "individual")
            / files["mat_file"].format(subject=subject)
        )
        if not mne_path.exists() or not mat_path.exists():
            continue

        mne_info = load_mne_ica_info(mne_path)
        mat_info = load_matlab_ica_info(mat_path)

        common, idx_mne, idx_mat = match_channels(mne_info["ch_names"], mat_info["ch_names"])
        topo_mne = mne_info["topographies"][idx_mne, :]
        topo_mat = mat_info["topographies"][idx_mat, :]

        for cat in CATEGORIES:
            summary, details = compare_category(
                topo_mne,
                topo_mat,
                mne_info["labels"].get(cat, []),
                mat_info["labels"].get(cat, []),
                threshold=threshold,
            )
            summary_rows.append({
                "subject": subject,
                "ica_round": ica_round,
                "category": cat,
                "n_channels_common": len(common),
                "n_components_mne": mne_info["n_components"],
                "n_components_matlab": mat_info["n_components"],
                "corr_threshold": threshold,
                **summary,
            })
            for d in details:
                detail_rows.append({
                    "subject": subject,
                    "ica_round": ica_round,
                    "category": cat,
                    **d,
                })

    return summary_rows, detail_rows


def find_subjects(mne_root, matlab_root):
    """Find subjects that have both MNE and MATLAB ICA info."""
    mne_subjects = {p.name for p in Path(mne_root).iterdir() if p.is_dir()}
    matlab_subjects = {p.name for p in Path(matlab_root).iterdir() if p.is_dir()}
    return sorted(mne_subjects & matlab_subjects)


def plot_summary(summary_df, output_path, ica_round=2, dpi=300):
    """Create a cleaner figure summarising ICA component-count agreement.

    Parameters
    ----------
    summary_df : pd.DataFrame
        Per-subject / ICA-round / category summary from compare_subject().
    output_path : str | Path
        Destination PNG file.
    ica_round : int
        Which ICA round to visualise (default: 2, where most artefacts are removed).
    dpi : int
        Output resolution.
    """
    if summary_df.empty:
        return

    df = summary_df[summary_df["ica_round"] == ica_round].copy()
    if df.empty:
        return

    # Human-readable category labels (preserve a sensible order)
    label_map = {
        "tmsMuscle": "TMS-evoked muscle",
        "blink": "Blink",
        "lat_eye_move": "Lateral eye movement",
        "persistant_muscle": "Persistent muscle",
        "elecNoise": "Electrode noise",
    }
    order = ["tmsMuscle", "blink", "lat_eye_move", "persistant_muscle", "elecNoise"]
    order = [c for c in order if c in df["category"].unique()]

    df["category_label"] = df["category"].map(label_map).fillna(df["category"])
    cat_labels = [label_map[c] for c in order]

    COL_MNE = "#d95f02"     # MNE-TESA orange
    COL_MATLAB = "#1f4e79"  # MATLAB TESA blue

    fig, axes = plt.subplots(1, 2, figsize=(12, max(4.5, len(order) * 0.9)))

    # -------------------------------------------------------------------------
    # Left panel: mean component counts (MNE vs MATLAB side-by-side)
    # -------------------------------------------------------------------------
    ax = axes[0]
    agg = (
        df.groupby("category")[["n_mne", "n_matlab"]]
        .mean()
        .reindex(order)
    )

    y = np.arange(len(order))
    height = 0.35
    ax.barh(y + height / 2, agg["n_mne"], height, label="MNE-TESA", color=COL_MNE)
    ax.barh(y - height / 2, agg["n_matlab"], height, label="MATLAB TESA", color=COL_MATLAB)

    ax.set_yticks(y)
    ax.set_yticklabels(cat_labels)
    ax.set_xlabel("Mean number of components")
    ax.set_title("ICA 2 component counts by category")
    ax.legend(loc="lower right", frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # -------------------------------------------------------------------------
    # Right panel: per-subject mean matched topography correlations
    # -------------------------------------------------------------------------
    ax = axes[1]
    for i, cat in enumerate(order):
        sub = df[df["category"] == cat]
        vals = sub["mean_corr_matched"].dropna().values
        if len(vals) == 0:
            continue
        # Strip plot with small horizontal jitter
        jitter = (np.random.RandomState(42 + i).rand(len(vals)) - 0.5) * 0.25
        y_vals = np.full_like(vals, i, dtype=float) + jitter
        ax.scatter(vals, y_vals, s=25, alpha=0.5, color=COL_MATLAB, edgecolors="none")
        # Mean marker
        ax.scatter(np.mean(vals), i, s=80, marker="D", color=COL_MNE, zorder=5, label="Mean" if i == 0 else "")

    ax.axvline(0.8, color="#e41a1c", linestyle="--", linewidth=1.0, label="Matching threshold")
    ax.set_yticks(y)
    ax.set_yticklabels(cat_labels)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean matched topography correlation")
    ax.set_title("Topography similarity of matched components")
    ax.legend(loc="lower right", frameon=True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi, bbox_inches="tight")
    plt.close()


def main():
    parser = argparse.ArgumentParser(
        description="Compare ICA classifications by artefact category."
    )
    parser.add_argument("--mne_root", required=True, help="Root of MNE-TESA ICA outputs")
    parser.add_argument("--matlab_root", required=True, help="Root of MATLAB-TESA ICA outputs")
    parser.add_argument("--output_dir", default=".", help="Where to write CSVs and figure")
    parser.add_argument(
        "--count_output",
        default=None,
        help="Optional path for the per-subject ICA count summary CSV.",
    )
    parser.add_argument("--corr_threshold", type=float, default=0.8, help="Correlation threshold for a match")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    subjects = find_subjects(args.mne_root, args.matlab_root)
    print(f"Found {len(subjects)} subjects with both MNE and MATLAB ICA info.")

    all_summary = []
    all_details = []
    for subject in subjects:
        print(f"Processing {subject} ...")
        summary, details = compare_subject(
            subject, args.mne_root, args.matlab_root, threshold=args.corr_threshold
        )
        all_summary.extend(summary)
        all_details.extend(details)

    summary_df = pd.DataFrame(all_summary)
    details_df = pd.DataFrame(all_details)
    count_df = summary_df[["subject", "ica_round", "category", "n_mne", "n_matlab"]].rename(
        columns={"n_mne": "n_py"}
    ).copy()
    count_df["location"] = count_df["subject"].str.rsplit("_", n=1).str[-1]
    count_df["ica_round"] = count_df["ica_round"].map({1: "ica1", 2: "ica2"})
    count_df = count_df[["subject", "location", "ica_round", "category", "n_py", "n_matlab"]]
    count_path = Path(args.count_output) if args.count_output else output_dir / "ica_label_count_summary.csv"

    summary_path = output_dir / "ica_component_category_match_summary.csv"
    details_path = output_dir / "ica_component_category_match_details.csv"
    plot_path = output_dir / "ica_component_category_match.png"

    summary_df.to_csv(summary_path, index=False)
    details_df.to_csv(details_path, index=False)
    count_df.to_csv(count_path, index=False)
    plot_summary(summary_df, plot_path)

    print(f"Saved summary to {summary_path}")
    print(f"Saved details to {details_path}")
    print(f"Saved count summary to {count_path}")
    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()
