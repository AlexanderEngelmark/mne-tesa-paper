# MNE-TESA comparison code

Code that reproduces the results in:

> Engelmark, A., Wegmann, B., Wahlgren, C., Rogasch, N. C., & Thordstein, M.
> "MNE-TESA: comparing preprocessing of TMS-EEG data between MATLAB and Python."

This bundle contains only the code that runs the two pipelines and produces
the numbers and figures in the paper. It does not contain the raw TMS-EEG
dataset or the pre-computed output CSVs.


## What is here

```
run_full_pipeline_v5.py          Both pipelines + all comparisons
summarize_full_v5.py             Aggregates per-recording outputs into group results
run_cluster_analysis.py          Cluster-based permutation tests (GMFA, topography)
aggregate_metrics_v5.py          Group-level aggregation used by summarize_full_v5
v5_metrics.py                    Per-recording metric and snapshot helpers
v5_ica.py                        Shared ICA loader/classifier helpers
v5_ica_summary.py                ICA/classification/variance summarizers
split_half_reliability_v5.py     100-split reliability benchmark
main.py                          Shared constants and I/O helpers
mne_tesa_uti.py                  Channel-name normalisation used by the pipeline

analysis_code/
  process_v5.py                  MNE-TESA 15-step pipeline (single recording)
  compare_full_tmp_v5.m          MATLAB TESA cumulative + individual injection
  cross_classify_ica_v5.m        MATLAB classifiers on identical decompositions
  reverse_injection_v5.py        Python steps applied to MATLAB cumulative inputs
  compare_ica_categories.py      ICA category matching, count summary, and figure
  plot_ica_label_counts.py       ICA count figures
  generate_walkthrough_figures.py Methods walkthrough figures (one example subject)

mne-tesa/                        The MNE-TESA Python package (mne_tesa, plotly_evoked)
TESA/                            Reference MATLAB TESA plugin
generate_location_figures.R      Per-site and pooled figure generator
```

## Prerequisites

### Data

The pipeline expects the Biabani et al. (2024) dataset in EEGLAB format, with
one directory per recording named `{subject}_SP_{site}` containing the raw
`.set`/`.fdt` files. Site is one of `DLPFC`, `FEF`, `PP`.

Set `DATA_ROOT` near the top of `main.py` to your dataset directory. The
placeholder is `/path/to/xnat_eeglab_mne`; the same value is used by the
Python and R drivers.

### Software

The published results were produced with:

- Python 3.12.3
- R 4.3.3
- MATLAB R2023b (23.2.0.3097123, Update 11)
- EEGLAB with the FASTER plugin (`find_bad_channels`, `find_bad_epochs`,
  `hurst_exponent`) and the FastICA plugin

Python dependency versions are pinned in `requirements.txt` and
`environment.yml`.

### MATLAB paths

`compare_full_tmp_v5.m` and `cross_classify_ica_v5.m` contain placeholder
paths that must be edited before running:

- `eeglab_dir` (EEGLAB installation)
- `fastica_dir` (FastICA plugin)

The `TESA/` directory is added automatically relative to the repository.

### Paths you must set

All machine-specific paths are neutral placeholders in the source files.
Edit these before the first run:

- `main.py`: `DATA_ROOT`
- `run_full_pipeline_v5.py`: `DEFAULT_TMP_ROOT`
- `v5_ica.py`: `PYTHON_EXE`, `MATLAB_EXE`
- `v5_metrics.py`: no configurable paths
- `analysis_code/compare_full_tmp_v5.m`: `eeglab_dir`, `fastica_dir`
- `analysis_code/cross_classify_ica_v5.m`: `eeglab_dir`, `fastica_dir`
- `analysis_code/reverse_injection_v5.py`: `V5_TMP_ROOT`
- `analysis_code/generate_walkthrough_figures.py`: `DEFAULT_RAW_SET`
- `generate_location_figures.R`: `IMG_DIR`, `OUT_BASE`, `MAD_BASE`, and
  `R_LIB_PATH` if needed

The Python and MATLAB executable paths are read from `v5_ica.py` by
`run_full_pipeline_v5.py`.

### R libraries

The R figure generator uses the normal R library search path by default. If
the required packages are installed in a separate library, set `R_LIB_PATH`
at the top of the script before running. It requires `ggplot2`, `dplyr`,
`tidyr`, and `cowplot`.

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

From this directory, after setting the path constants listed above:

1. Create and activate the Python environment:

   ```bash
   conda env create -f environment.yml
   conda activate mne-tesa-paper
   pip install -e ./mne-tesa
   ```

2. Run both pipelines plus all comparisons for all 54 recordings:

   ```bash
   python run_full_pipeline_v5.py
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

4. ICA count figures:

   ```bash
   python analysis_code/plot_ica_label_counts.py \
       --count_csv analysis_outputs_v5/ica_label_count_summary.csv \
       --out_dir analysis_outputs_v5/figures
   ```

   `summarize_full_v5.py` runs `compare_ica_categories.py` on the staged
   `category_comparison_inputs/` tree to produce both
   `category_comparison/` and `ica_label_count_summary.csv`.

5. Generate the manuscript figures:

   ```bash
   Rscript generate_location_figures.R
   python analysis_code/generate_walkthrough_figures.py \
       /path/to/scratch/mne_tesa_rerun_tmp/GWM130_SP_PP_walkthrough/mne \
       figures/walkthrough_GWM130_SP_PP
   ```

   `generate_location_figures.R` writes the `r_*_*.png` figures using
   `OUT_BASE` and `MAD_BASE` (set to `analysis_outputs_v5/aggregate` and
   `analysis_outputs_v5/aggregate/mad` by default). The walkthrough script
   writes the Methods `epochs_*`, `ica_*` example figures.

## Expected outputs

The outputs land under `analysis_outputs_v5/`:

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

