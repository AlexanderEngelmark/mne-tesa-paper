# MNE-TESA code

Code that reproduces the results in:

> Engelmark, A., Wegmann, B., Wahlgren, C., Rogasch, N. C., & Thordstein, M.
> "MNE-TESA: comparing preprocessing of TMS-EEG data between MATLAB and Python."

This bundle contains only the code that runs the two pipelines and produces
the numbers and figures in the paper. It does not contain the raw TMS-EEG
dataset or the pre-computed output CSVs.

## What is here

```
run_full_pipeline_v5.py          Orchestrator: both pipelines + all comparisons
summarize_full_v5.py             Aggregates per-recording outputs into group results
run_cluster_analysis.py          Cluster-based permutation tests (GMFA, topography)
aggregate_metrics_v5.py          Group-level aggregation used by summarize_full_v5
aggregate_metrics_v2.py          Legacy aggregation backend (kept for API reuse)
rerun_pipeline_tmp.py            Per-recording metric helpers reused by the v5 run
run_review_followup_v3.py        Shared loader/classifier helpers reused by the v5 run
summarize_review_followup_v3.py  ICA/classification/variance summarizers
split_half_reliability_v5.py     100-split reliability benchmark
compare_unmixing_v2.py           Greedy topography/unmixing matching helpers
main.py                          Shared constants and I/O helpers
mne_tesa_uti.py                  Channel-name normalisation used by the pipeline
extract_hdf5_info.py             HDF5 metadata helper

analysis_code/
  process_v5.py                  MNE-TESA 15-step pipeline (single recording)
  process_v2.py                  Earlier pipeline variant (reverse injection helper)
  compare_full_tmp_v5.m          MATLAB TESA cumulative + individual injection
  cross_classify_ica_v5.m        MATLAB classifiers on identical decompositions
  refresh_actual_ica_v5.m        Actual-MATLAB ICA metadata correction
  reverse_injection_v5.py        Python steps applied to MATLAB cumulative inputs
  compare_reverse_injection.py   Reverse-injection comparison metrics
  compare_ica_categories.py      ICA category-level topography matching + figure
  compare_ica_labels.py          ICA label-count aggregation
  summarise_ica_category_comparison.py  Category comparison summary helper
  plot_ica_label_counts.py       ICA count figures
  run_ica_categories_v2.sh       Symlink staging wrapper for the category match
  generate_walkthrough_figures.py Methods walkthrough figures (one example subject)

mne-tesa/                        The MNE-TESA Python package (mne_tesa, plotly_evoked)
TESA/                            Reference MATLAB TESA plugin
r_analysis/                      R figure generators and the legacy comparison driver
```

## Prerequisites

### Data

The pipeline expects the Biabani et al. (2024) dataset in EEGLAB format. The
default location is `/media/alexander/T7/xnat_eeglab_mne`, with one directory
per recording named `{subject}_SP_{site}` containing the raw `.set`/`.fdt`
files. Site is one of `DLPFC`, `FEF`, `PP`. Override with
`--data-root` on `run_full_pipeline_v5.py`.

### Software

The published results were produced with:

- Python 3.12.3 (the `.venv312` environment)
- R 4.3.3
- MATLAB R2023b (23.2.0.3097123, Update 11)
- EEGLAB with the FASTER plugin (`find_bad_channels`, `find_bad_epochs`,
  `hurst_exponent`) and the FastICA plugin

Python dependency versions are pinned in `requirements.txt` and
`environment.yml`.

### MATLAB paths

`compare_full_tmp_v5.m`, `cross_classify_ica_v5.m`, and
`refresh_actual_ica_v5.m` reference EEGLAB and FastICA by absolute path.
Before running, edit these variables at the top of each file:

- `eeglab_dir` (EEGLAB installation)
- `fastica_dir` (FastICA plugin)

The `TESA/` directory is added automatically relative to the repository.

### R library path

The R scripts load packages from `/home/alexander/R_libs` via `.libPaths()`.
Change this to your own R library path, then install the packages used:
`ggplot2`, `dplyr`, `tidyr`, `cowplot`, and `gridExtra` for the figure
generators; the legacy comparison driver `01_run_comparisons.R` additionally
requires `rhdf5`, `R.matlab`, `broom`, and `jsonlite`.

## Fixed parameters

These are hard-coded to reproduce the manuscript values:

- Analysis window: 11-250 ms post-TMS, downsampled to 60 time points
- GMFA: standard deviation of the trial-averaged TEP across channels
- Topography: channel-wise Pearson correlation, Fisher z-transformed
- Cluster-forming alpha: 0.05; GMFA permutations: 10000; topography
  permutations: 5000; seed: 42
- Pooled analyses: the three sites from one participant form one sign-flip block
- ICA FastICA: symmetric/parallel, logcosh (tanh derivative), seed 42
- Blink policy: requires both `Fp1` and `Fp2`, case-insensitive
- ICA 1 thresholds: TMS-muscle window 11-30 ms, amplitude factor 8
- ICA 2 thresholds: blink 2.5, lateral eye movement 2.0, persistent muscle 0.5
  (MNE combined score; MATLAB slope -0.31), electrode noise z 4

## Run order

From this directory, with the data root and MATLAB paths configured:

1. Create and activate the Python environment:

   ```bash
   conda env create -f environment.yml
   conda activate mne-tesa-paper
   pip install -e ./mne-tesa
   ```

2. Run both pipelines plus all comparisons for all 54 recordings:

   ```bash
   python run_full_pipeline_v5.py \
       --data-root /path/to/xnat_eeglab_mne \
       --tmp-root /scratch/mne_tesa_v5_tmp
   ```

   This runs the Python pipeline (`process_v5.py`), the MATLAB cumulative and
   individual comparisons (`compare_full_tmp_v5.m`), controlled ICA
   (`cross_classify_ica_v5.m`), reverse injection
   (`reverse_injection_v5.py`), and 100-split reliability, then verifies the
   interpolation steps and writes per-recording metrics under
   `analysis_outputs_v5/`.

3. Aggregate everything:

   ```bash
   python summarize_full_v5.py
   ```

   This writes the end-result/cumulative/individual aggregates, controlled and
   actual-pipeline ICA summaries, interpolation-window check, split-half
   summaries, and reverse-injection aggregates.

4. ICA label-count table and figures:

   ```bash
   python analysis_code/compare_ica_labels.py \
       --labels_dir /tmp/ica_labels_staging \
       --output analysis_outputs_v5/ica_label_comparison_summary.csv
   python analysis_code/plot_ica_label_counts.py \
       --count_csv analysis_outputs_v5/ica_label_count_summary.csv \
       --out_dir analysis_outputs_v5/figures
   bash analysis_code/run_ica_categories_v2.sh
   ```

   The label staging directory must contain one `*_mne_tesa_labels.json` and
   one `*_matlab_tesa_labels.json` per recording. Both are produced by the v5
   run; see the script docstrings for their exact names.

5. Generate the manuscript figures:

   ```bash
   MNE_TESA_FIG_BASE=analysis_outputs_v5/aggregate \
   MNE_TESA_MAD_BASE=analysis_outputs_v5/aggregate/mad \
   Rscript r_analysis/generate_location_figures.R
   python analysis_code/generate_walkthrough_figures.py \
       /path/to/example_subject_mne_dir \
       analysis_outputs_v5/walkthrough_figures
   ```

   The R script writes `r_*_*.png` files; the walkthrough script writes the
   Methods `epochs_*`, `ica_*` example figures.

## Expected outputs

The authoritative outputs land under `analysis_outputs_v5/`:

- `<subject>_{cumulative,individual,reverse}_metrics.csv` (per recording)
- `aggregate/aggregate_summary.csv` and the per-site trees
- `cross_classification_v5/` and its summary CSVs
- `actual_pipeline_component_summary*.csv`
- `unmixing_comparison_summary.csv`
- `interpolation_window_check.csv`
- `split_half_reliability*.csv`
- `reverse_aggregate/aggregate_summary.csv`
- `ica_label_count_summary.csv`, `category_comparison/`, `figures/`

The manuscript's end-result GMFA MAD of 0.316 uV (ALL), the site-specific
cluster p-values (DLPFC 0.0049, FEF 0.0116, PP 0.317), and the end-result mean
topography correlations (0.921-0.930) come from
`aggregate/aggregate_summary.csv`.

## Hardware

The full run requires enough free disk for the per-recording scratch
intermediates (the default scratch root is `/media/alexander/T7/...`). No GPU
is used. The 54 recordings completed in roughly 5-6 hours on the author's
machine.

## Citation and version

This snapshot is version `v1.0.0`, matching the submitted manuscript. Cite it
via its DOI (to be minted on Zenodo after archival) together with the paper
and the Biabani et al. (2024) dataset. See `CITATION.cff`.
