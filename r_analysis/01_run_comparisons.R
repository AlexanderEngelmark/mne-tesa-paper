#!/usr/bin/env Rscript
# ============================================================================
# MNE-TESA Pipeline Comparison -- Statistical Analysis
# ============================================================================
# Author:    [Your name]
# Date:      2026-05-26
# Purpose:   Compare two TMS-EEG preprocessing pipelines (MATLAB TESA vs.
#            Python MNE-TESA) on 54 subjects using group-level paired
#            statistics at 60 post-stimulus time points.
#
# Comparison levels (Rogasch et al., 2022 design):
#   1. END-RESULT   -- step 15 of both pipelines
#   2. CUMULATIVE   -- step k of MATLAB vs step k of MNE, for k = 1..15
#   3. INDIVIDUAL   -- "hybrid" step k vs pure-MATLAB step k, for k = 2..15
#                      (isolates the effect of a single algorithm)
#
# OUTPUT:  CSV files + PNG diagnostic plots in analysis_outputs_r/
# ============================================================================

.libPaths("/home/alexander/R_libs")

library(rhdf5)      # HDF5 I/O for MATLAB v7.3 files
library(R.matlab)   # MAT I/O for scipy-readable v5/v7 files
library(dplyr)      # data wrangling
library(ggplot2)    # plotting
library(broom)      # tidy model outputs (unused but kept for compatibility)
library(jsonlite)   # parsing Python helper output

# Load cluster-based permutation test for Fisher z topography similarity
source(file.path(getwd(), "Cluster-based permutation test Fisher z-scores.R"))

# ---------------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------------
# DATA_ROOT    -- read-only external drive with one folder per subject
# OUTPUT_ROOT  -- where CSVs and PNGs are written (created if missing)
# T_MIN/T_MAX  -- analysis window: 11 ms to 250 ms post-TMS (avoids stimulus
#                  artefact and edge effects)
# N_TIME_POINTS-- downsampled to 60 points (250 Hz effective) to reduce
#                  multiple-comparison burden while preserving TEP peaks
# FDR_ALPHA    -- Benjamini-Hochberg FDR threshold q = 0.05
# SHAPIRO_ALPHA-- normality check at alpha = 0.05; non-normal -> Wilcoxon
# VOLTS_TO_UVOLTS -- MNE stores volts, MATLAB stores microvolts
# ---------------------------------------------------------------------------

DATA_ROOT       <- "/media/alexander/T7/xnat_eeglab_mne"
OUTPUT_ROOT     <- "analysis_outputs_r"
T_MIN_MS        <- 11.0
T_MAX_MS        <- 250.0
N_TIME_POINTS   <- 60
FDR_ALPHA       <- 0.05
SHAPIRO_ALPHA   <- 0.05
VOLTS_TO_UVOLTS <- 1e6

# Cluster-based permutation test parameters for topography similarity
# Tests H0: mean Fisher z <= atanh(r_min) vs H1: mean Fisher z > atanh(r_min)
CLUSTER_R_MIN       <- 0.90   # minimum acceptable mean topography correlation
CLUSTER_N_PERM      <- 5000   # Monte Carlo sign-flip permutations
CLUSTER_ALPHA       <- 0.05   # final significance and cluster-forming alpha
CLUSTER_SEED        <- 42     # reproducibility seed

# MNE-TESA intermediate files are stored in each subject's "mne/" subfolder.
# Keys are pipeline step numbers; values are the corresponding .mat filenames.
MNE_STEP_FILES <- list(
  "1"  = "1_epochs.mat",
  "2"  = "1b_const_amp.mat",
  "3"  = "2_epochs_cubic.mat",
  "4"  = "3_epochs_resample.mat",
  "5"  = "4_bad_ch.mat",
  "6"  = "5_const_amp.mat",
  "7"  = "6_ICA_1.mat",
  "8"  = "7_linear_interp.mat",
  "9"  = "8_bandpass.mat",
  "10" = "9_notch.mat",
  "11" = "10_const_amp_2.mat",
  "12" = "11_ICA_2.mat",
  "13" = "12_epochs_cubic.mat",
  "14" = "13_interp_ch.mat",
  "15" = "14_avg_ref.mat"
)

if (!dir.exists(OUTPUT_ROOT)) dir.create(OUTPUT_ROOT, recursive = TRUE)

# ---------------------------------------------------------------------------
# 2. I/O HELPERS
# ---------------------------------------------------------------------------
# MATLAB files come in TWO formats in this project:
#   * HDF5 (v7.3) -- cumulative/individual files; read with rhdf5::h5read
#   * v5/v7       -- MNE intermediate files; read with R.matlab::readMat
#
# HDF5 arrays from MATLAB are stored Fortran-order.  When rhdf5 reads them
# the dimensions appear as (channels, times, trials).  We aperm() to
# (trials, times, channels) to match the Python convention.
# ---------------------------------------------------------------------------

# In-memory cache so we do not spawn the Python helper repeatedly for the
# same file when loading metadata.
hdf5_meta_cache <- new.env(parent = emptyenv())

#' Load trial-wise EEG data from a MATLAB v7.3 HDF5 file
#'
#' @param path       Full path to .mat file
#' @param slice_time If TRUE, keep only T_MIN_MS:T_MAX_MS inside the loader
#'                   (saves memory for large files)
#' @return List with components:
#'   $data        -- numeric array, shape (trials, times, channels)
#'   $times       -- numeric vector of sample times in milliseconds
#'   $ch_names    -- character vector of channel names
#'   $good_epochs -- integer vector of epoch indices retained by the pipeline
load_hdf5 <- function(path, slice_time = FALSE) {
  # ---- metadata extraction ------------------------------------------------
  # Channel names in MATLAB HDF5 are stored as cell arrays of character
  # arrays, which rhdf5 cannot decode cleanly.  We delegate to a small
  # Python helper (extract_hdf5_info.py) that returns JSON.
  if (exists(path, envir = hdf5_meta_cache)) {
    meta <- get(path, envir = hdf5_meta_cache)
  } else {
    py_cmd <- sprintf("%s %s %s",
                      file.path(getwd(), ".venv", "bin", "python"),
                      file.path(getwd(), "extract_hdf5_info.py"),
                      path)
    json_str <- system(py_cmd, intern = TRUE)
    meta <- jsonlite::fromJSON(paste(json_str, collapse = ""))
    assign(path, meta, envir = hdf5_meta_cache)
  }

  times       <- as.numeric(meta$times)
  ch_names    <- meta$ch_names
  good_epochs <- as.integer(meta$good_epochs)

  # ---- numeric data -------------------------------------------------------
  data <- rhdf5::h5read(path, "data")

  if (slice_time) {
    mask <- times >= T_MIN_MS & times <= T_MAX_MS
    if (sum(mask) > 0) {
      data <- data[, mask, , drop = FALSE]   # (ch, t, trials) -> subset t
      times <- times[mask]
    }
  }

  # Transpose from (channels, times, trials) to (trials, times, channels)
  data <- aperm(data, c(3, 2, 1))

  list(data = data, times = times, ch_names = ch_names, good_epochs = good_epochs)
}

#' Load trial-wise EEG data from a scipy-readable MATLAB v5/v7 file
#'
#' @param path Full path to .mat file
#' @return List with components:
#'   $data        -- numeric array, shape (trials, channels, times)
#'   $ch_names    -- character vector of channel names
#'   $good_epochs -- integer vector (converted from 0-based Python to 1-based R)
load_mne <- function(path) {
  m <- readMat(path)
  # R.matlab replaces underscores with dots in variable names
  data_key <- grep("^mne[._]EEG", names(m), value = TRUE)[1]
  data     <- m[[data_key]]
  arr      <- m[["ch.names"]]
  ch_names <- trimws(as.character(arr))
  good_epochs <- as.integer(m[["good.epochs.py"]]) + 1   # 0-based -> 1-based
  list(data = data, ch_names = ch_names, good_epochs = good_epochs)
}

# ---------------------------------------------------------------------------
# 3. DATA PREPARATION
# ---------------------------------------------------------------------------
# Each pipeline stores data in a different axis order:
#   MATLAB cumulative/individual : (trials, times, channels)  -> axis_time = 2
#   MNE .mat files               : (trials, channels, times)  -> axis_time = 3
#
# prepare_tep() averages trials, extracts the 11--250 ms window, linearly
# interpolates each channel to N_TIME_POINTS = 60, and applies unit scaling.
# ---------------------------------------------------------------------------

#' Case-insensitive channel matching (MATLAB "FP1" == MNE "Fp1")
match_channels <- function(ch_a, ch_b) {
  norm_a <- toupper(trimws(ch_a))
  norm_b <- toupper(trimws(ch_b))
  common <- sort(intersect(norm_a, norm_b))
  idx_a  <- match(common, norm_a)
  idx_b  <- match(common, norm_b)
  mapply(function(a, b) c(a, b), idx_a, idx_b, SIMPLIFY = FALSE)
}

#' Linear-interpolation downsampling
#'
#' R's approx() is used instead of FFT-based resampling (Python default) to
#' avoid Gibbs artefacts at the sharp TMS-artefact transition.  For the
#' modest 60-point target used here, linear interpolation yields virtually
#' identical group-level statistics while being more robust to edge effects.
resample_linear <- function(x, num) {
  if (length(x) == num) return(x)
  old_idx <- seq_along(x)
  new_idx <- seq(1, length(x), length.out = num)
  approx(x = old_idx, y = x, xout = new_idx, method = "linear")$y
}

#' Prepare Trial-Averaged Evoked Potential (TEP) for comparison
#'
#' Steps:
#'   1. Subset to common channels (matched by name, case-insensitive)
#'   2. Extract 11--250 ms time window
#'   3. Average across trials  -> matrix (times, channels)
#'   4. Downsample each channel to 60 points via linear interpolation
#'   5. Scale (MNE data are multiplied by 1e6 to convert V -> uV)
prepare_tep <- function(data_trials, times_ms, axis_time, matched_indices, scale = 1.0) {
  idx_src <- sapply(matched_indices, `[[`, 1)
  idx_tgt <- sapply(matched_indices, `[[`, 2)

  if (axis_time == 2) {
    data_trials <- data_trials[, , idx_src, drop = FALSE]
  } else {
    data_trials <- data_trials[, idx_tgt, , drop = FALSE]
  }

  mask <- times_ms >= T_MIN_MS & times_ms <= T_MAX_MS
  if (axis_time == 2) {
    data_win <- data_trials[, mask, , drop = FALSE]
  } else {
    data_win <- data_trials[, , mask, drop = FALSE]
  }

  # Average across trials (dimension 1)
  tep_win <- apply(data_win, c(2, 3), mean)

  # Ensure time is the first dimension
  if (axis_time == 3) {
    tep_win <- aperm(tep_win, c(2, 1))
  }

  # Downsample each channel to N_TIME_POINTS
  tep_ds <- apply(tep_win, 2, resample_linear, num = N_TIME_POINTS)
  if (is.vector(tep_ds)) {
    tep_ds <- matrix(tep_ds, ncol = 1)
  }

  tep_ds * scale
}

# ---------------------------------------------------------------------------
# 4. METRICS
# ---------------------------------------------------------------------------
# GMFA  -- Global Mean Field Amplitude = SD across channels of the trial-
#          averaged TEP at each time point.  Gives a single scalar time
#          course that captures overall evoked-response strength.
#
# TOPO  -- Spatial topography similarity.  At each time point we compute
#          Pearson r between the two pipelines' channel-wise amplitude
#          vectors.  r is Fisher z-transformed (atanh) to stabilise variance
#          before group-level testing.
# ---------------------------------------------------------------------------

#' Global Mean Field Amplitude
#' @param tep matrix (times x channels)
#' @return numeric vector of length n_times
gmfa <- function(tep) {
  apply(tep, 1, sd, na.rm = TRUE)
}

#' Topography similarity: Pearson r + Fisher z at every time point
#' @param tep_a matrix (times x channels) -- pipeline A
#' @param tep_b matrix (times x channels) -- pipeline B
#' @return list($r = vector of Pearson r, $z = vector of Fisher z)
topo <- function(tep_a, tep_b) {
  n <- nrow(tep_a)
  r <- numeric(n)
  z <- numeric(n)
  for (t in seq_len(n)) {
    rt <- cor(tep_a[t, ], tep_b[t, ], use = "complete.obs")
    if (is.na(rt)) rt <- 0
    r[t] <- rt
    # Guard against perfect correlations (atanh(1) = Inf)
    if (rt >= 0.9999999999) {
      z[t] <- 4.0
    } else if (rt <= -0.9999999999) {
      z[t] <- -4.0
    } else {
      z[t] <- 0.5 * log((1 + rt) / (1 - rt))   # Fisher z = atanh(r)
    }
  }
  list(r = r, z = z)
}

# ---------------------------------------------------------------------------
# 5. STATISTICAL TESTS
# ---------------------------------------------------------------------------
# For GMFA we have PAIRED observations (same subject, two pipelines).
# For topography we have one Fisher-z value per subject; we test whether
# the group mean differs from zero (one-sample test).
#
# Procedure at each time point (Rogasch et al., 2022):
#   1. Shapiro-Wilk test on the 54 values -> check normality
#   2. If normal  -> parametric t-test
#      If not    -> Wilcoxon signed-rank test
#   3. p.adjust(..., method = "fdr") across the 60 time points
#
# Edge-case guards:
#   * Fewer than 3 subjects -> insufficient
#   * SD < 1e-12 (essentially constant data, e.g. all perfect r=1) ->
#     paired: p = 1.0 (no difference); one-sample: p = 0.0 (z >> 0)
# ---------------------------------------------------------------------------

#' Paired test for GMFA differences at a single time point
#' @param diff numeric vector of paired differences (MATLAB - MNE), length = n_subjects
#' @return list(stat, p, test_name)
paired_test <- function(diff) {
  if (length(diff) < 3) {
    return(list(stat = NA_real_, p = NA_real_, test_name = "insufficient"))
  }
  if (sd(diff, na.rm = TRUE) < 1e-12) {
    return(list(stat = 0.0, p = 1.0, test_name = "constant"))
  }
  sw <- tryCatch(shapiro.test(diff), error = function(e) NULL)
  p_norm <- if (is.null(sw)) 1.0 else sw$p.value
  if (p_norm < SHAPIRO_ALPHA) {
    wt <- tryCatch(wilcox.test(diff, mu = 0, exact = TRUE), error = function(e) NULL)
    if (is.null(wt)) {
      return(list(stat = NA_real_, p = NA_real_, test_name = "wilcoxon_failed"))
    }
    return(list(stat = wt$statistic, p = wt$p.value, test_name = "wilcoxon"))
  }
  tt <- tryCatch(t.test(diff, mu = 0), error = function(e) NULL)
  if (is.null(tt)) {
    return(list(stat = NA_real_, p = NA_real_, test_name = "t_test_failed"))
  }
  return(list(stat = tt$statistic, p = tt$p.value, test_name = "paired_t"))
}

#' One-sample test for Fisher z values at a single time point
#' @param vals numeric vector of Fisher z values, length = n_subjects
#' @return list(stat, p, test_name)
onesample_test <- function(vals) {
  if (length(vals) < 3) {
    return(list(stat = NA_real_, p = NA_real_, test_name = "insufficient"))
  }
  if (sd(vals, na.rm = TRUE) < 1e-12) {
    return(list(stat = Inf, p = 0.0, test_name = "constant"))
  }
  sw <- tryCatch(shapiro.test(vals), error = function(e) NULL)
  p_norm <- if (is.null(sw)) 1.0 else sw$p.value
  if (p_norm < SHAPIRO_ALPHA) {
    wt <- wilcox.test(vals, mu = 0, exact = TRUE)
    return(list(stat = wt$statistic, p = wt$p.value, test_name = "wilcoxon"))
  }
  tt <- tryCatch(t.test(vals, mu = 0), error = function(e) NULL)
  if (is.null(tt)) {
    return(list(stat = NA_real_, p = NA_real_, test_name = "t_test_failed"))
  }
  return(list(stat = tt$statistic, p = tt$p.value, test_name = "one_sample_t"))
}

# ---------------------------------------------------------------------------
# 6. SUBJECT-LEVEL LOADER
# ---------------------------------------------------------------------------
# For each subject we load ONE step from the SOURCE pipeline and the same
# step from the TARGET pipeline, match channels, prepare TEPs, and compute
# GMFA + topography vectors.
#
# source_key / target_key can be:
#   "cumulative"  -- MATLAB TESA cumulative output
#   "individual"  -- hybrid output (MATLAB step k applied to MNE step k-1)
#   "mne"         -- MNE-TESA output
# ---------------------------------------------------------------------------

load_subject_pair <- function(subj_dir, source_key, target_key, step) {
  name    <- basename(subj_dir)
  cum_dir <- file.path(subj_dir, "cumulative")
  ind_dir <- file.path(subj_dir, "individual")
  mne_dir <- file.path(subj_dir, "mne")

  src_path <- switch(source_key,
    cumulative = file.path(cum_dir, sprintf("%s_cumulative_step%d.mat", name, step)),
    individual = file.path(ind_dir, sprintf("%s_individual_step%d.mat", name, step)),
    mne        = file.path(mne_dir, MNE_STEP_FILES[[as.character(step)]]),
    NULL
  )
  tgt_path <- switch(target_key,
    cumulative = file.path(cum_dir, sprintf("%s_cumulative_step%d.mat", name, step)),
    individual = file.path(ind_dir, sprintf("%s_individual_step%d.mat", name, step)),
    mne        = file.path(mne_dir, MNE_STEP_FILES[[as.character(step)]]),
    NULL
  )

  if (is.null(src_path) || is.null(tgt_path)) return(NULL)
  if (!file.exists(src_path) || !file.exists(tgt_path)) return(NULL)

  # MNE .mat files do NOT store a time vector; we borrow it from the
  # corresponding cumulative HDF5 file for that subject and step.
  get_times_for_mne <- function(step_num) {
    ref <- file.path(cum_dir, sprintf("%s_cumulative_step%d.mat", name, step_num))
    if (file.exists(ref)) {
      tryCatch({
        return(as.numeric(rhdf5::h5read(ref, "times")))
      }, error = function(e) NULL)
    }
    seq(-1000, 999, length.out = 2000)
  }

  load_result <- tryCatch({
    if (source_key == "mne") {
      src <- load_mne(src_path)
    } else {
      src <- load_hdf5(src_path, slice_time = TRUE)
    }
    if (target_key == "mne") {
      tgt <- load_mne(tgt_path)
    } else {
      tgt <- load_hdf5(tgt_path, slice_time = TRUE)
    }

    src_data  <- src$data
    src_ch    <- src$ch_names
    src_times <- if (source_key == "mne") get_times_for_mne(step) else src$times
    src_axis  <- if (source_key == "mne") 3 else 2

    tgt_data  <- tgt$data
    tgt_ch    <- tgt$ch_names
    tgt_times <- if (target_key == "mne") get_times_for_mne(step) else tgt$times
    tgt_axis  <- if (target_key == "mne") 3 else 2

    list(ok = TRUE,
         src_data = src_data, src_axis = src_axis, src_times = src_times, src_ch = src_ch,
         tgt_data = tgt_data, tgt_axis = tgt_axis, tgt_times = tgt_times, tgt_ch = tgt_ch)
  }, error = function(e) {
    message(sprintf("  [%s] Load error step %d: %s", name, step, conditionMessage(e)))
    list(ok = FALSE)
  })

  if (!load_result$ok) return(NULL)

  matched <- match_channels(load_result$src_ch, load_result$tgt_ch)
  if (length(matched) == 0) return(NULL)

  scale_target <- if (target_key == "mne") VOLTS_TO_UVOLTS else 1.0
  prep_ok <- TRUE
  tryCatch({
    tep_a <- prepare_tep(load_result$src_data, load_result$src_times,
                         load_result$src_axis, matched, scale = 1.0)
    tep_b <- prepare_tep(load_result$tgt_data, load_result$tgt_times,
                         load_result$tgt_axis, matched, scale = scale_target)
  }, error = function(e) {
    message(sprintf("  [%s] Prep error step %d: %s", name, step, conditionMessage(e)))
    prep_ok <<- FALSE
  })
  if (!prep_ok) return(NULL)

  list(gmfa_a = gmfa(tep_a), gmfa_b = gmfa(tep_b), z = topo(tep_a, tep_b)$z)
}

# ---------------------------------------------------------------------------
# 7. GROUP-LEVEL COMPARISON FOR A SINGLE STEP
# ---------------------------------------------------------------------------
# Iterates over all subjects, collects GMFA and Fisher-z vectors, then runs
# the statistical battery (paired_test / onesample_test) at each of the 60
# downsampled time points, followed by Benjamini-Hochberg FDR correction.
#
# Returns a list with:
#   $gmfa_df  -- data frame of GMFA means + test results
#   $topo_df  -- data frame of topography means + test results
#   $n_subj   -- number of successfully processed subjects
# ---------------------------------------------------------------------------

compare_step_streaming <- function(subject_dirs, source_key, target_key, step) {
  gmfa_a_list <- list()
  gmfa_b_list <- list()
  z_list      <- list()

  for (subj_dir in subject_dirs) {
    result <- load_subject_pair(subj_dir, source_key, target_key, step)
    if (is.null(result)) next
    gmfa_a_list[[length(gmfa_a_list) + 1]] <- result$gmfa_a
    gmfa_b_list[[length(gmfa_b_list) + 1]] <- result$gmfa_b
    z_list[[length(z_list) + 1]]           <- result$z
  }

  n_subj <- length(gmfa_a_list)
  if (n_subj == 0) return(NULL)

  gmfa_a <- do.call(rbind, gmfa_a_list)
  gmfa_b <- do.call(rbind, gmfa_b_list)
  z_arr  <- do.call(rbind, z_list)
  diff   <- gmfa_a - gmfa_b
  times  <- seq(T_MIN_MS, T_MAX_MS, length.out = N_TIME_POINTS)

  # ---- GMFA: paired test at each time point ------------------------------
  gmfa_stat <- numeric(N_TIME_POINTS)
  gmfa_p    <- numeric(N_TIME_POINTS)
  gmfa_test <- character(N_TIME_POINTS)
  for (t in seq_len(N_TIME_POINTS)) {
    res          <- paired_test(diff[, t])
    gmfa_stat[t] <- res$stat
    gmfa_p[t]    <- res$p
    gmfa_test[t] <- res$test_name
  }
  gmfa_p_fdr <- p.adjust(gmfa_p, method = "fdr")

  # ---- Topography: one-sample test on Fisher z at each time point --------
  topo_stat <- numeric(N_TIME_POINTS)
  topo_p    <- numeric(N_TIME_POINTS)
  topo_test <- character(N_TIME_POINTS)
  for (t in seq_len(N_TIME_POINTS)) {
    res          <- onesample_test(z_arr[, t])
    topo_stat[t] <- res$stat
    topo_p[t]    <- res$p
    topo_test[t] <- res$test_name
  }
  topo_p_fdr <- p.adjust(topo_p, method = "fdr")

  # Mean Pearson r back-transformed from mean Fisher z
  r_mean <- tanh(apply(z_arr, 2, mean))

  gmfa_df <- data.frame(
    time_ms          = times,
    mean_gmfa_source = apply(gmfa_a, 2, mean),
    mean_gmfa_target = apply(gmfa_b, 2, mean),
    test_statistic   = gmfa_stat,
    p_uncorrected    = gmfa_p,
    p_fdr_bh         = gmfa_p_fdr,
    test_used        = gmfa_test,
    significant_fdr  = gmfa_p_fdr < FDR_ALPHA
  )

  topo_df <- data.frame(
    time_ms       = times,
    mean_r        = r_mean,
    mean_fisher_z = apply(z_arr, 2, mean),
    test_statistic= topo_stat,
    p_uncorrected = topo_p,
    p_fdr_bh      = topo_p_fdr,
    test_used     = topo_test,
    significant_fdr = topo_p_fdr < FDR_ALPHA
  )

  # ---- Topography: cluster-based permutation test for minimum similarity ----
  cluster_res <- cluster_perm_fisher_z_min_similarity(
    z_arr,
    r_min = CLUSTER_R_MIN,
    n_perm = CLUSTER_N_PERM,
    cluster_alpha = CLUSTER_ALPHA,
    alpha = CLUSTER_ALPHA,
    seed = CLUSTER_SEED,
    time = times,
    return_null = FALSE
  )

  # Mark time points inside any observed cluster (significant or not)
  in_cluster <- rep(FALSE, N_TIME_POINTS)
  cluster_id <- rep(NA_integer_, N_TIME_POINTS)
  if (nrow(cluster_res$observed_clusters) > 0) {
    for (k in seq_len(nrow(cluster_res$observed_clusters))) {
      idx <- cluster_res$observed_clusters$start[k]:cluster_res$observed_clusters$end[k]
      in_cluster[idx] <- TRUE
      cluster_id[idx] <- k
    }
  }

  topo_df$in_cluster     <- in_cluster
  topo_df$cluster_id     <- cluster_id
  topo_df$cluster_r_min  <- cluster_res$r_min
  topo_df$cluster_z_min  <- cluster_res$z_min

  cluster_summary <- data.frame(
    n_subj = n_subj,
    r_min = cluster_res$r_min,
    z_min = cluster_res$z_min,
    p_value = cluster_res$p_value,
    significant = cluster_res$significant,
    observed_max_cluster_mass = cluster_res$observed_max_cluster_mass,
    n_clusters = nrow(cluster_res$observed_clusters),
    n_timepoints_in_cluster = sum(in_cluster),
    cluster_forming_threshold = cluster_res$cluster_forming_threshold,
    n_permutations = cluster_res$n_permutations,
    exact = cluster_res$exact,
    stringsAsFactors = FALSE
  )

  list(
    gmfa_df = gmfa_df,
    topo_df = topo_df,
    cluster_summary = cluster_summary,
    cluster_details = cluster_res$observed_clusters,
    n_subj = n_subj
  )
}

# ---------------------------------------------------------------------------
# 8. DIAGNOSTIC PLOTTING
# ---------------------------------------------------------------------------
# Produces two PNGs per comparison:
#   *_gmfa.png        -- overlaid GMFA time courses with significance ticks
#   *_topography.png  -- mean Pearson r with significance ticks
# ---------------------------------------------------------------------------

plot_comparison <- function(gmfa_df, topo_df, out_dir, prefix,
                            source_label = "MATLAB", target_label = "MNE-TESA",
                            cluster_summary = NULL, cluster_details = NULL) {
  if (!dir.exists(out_dir)) dir.create(out_dir, recursive = TRUE)

  p1 <- ggplot(gmfa_df, aes(x = time_ms)) +
    geom_line(aes(y = mean_gmfa_source, color = source_label)) +
    geom_line(aes(y = mean_gmfa_target, color = target_label)) +
    {if (any(gmfa_df$significant_fdr, na.rm = TRUE)) {
      geom_point(data = gmfa_df[gmfa_df$significant_fdr, ],
                 aes(y = min(gmfa_df$mean_gmfa_source, gmfa_df$mean_gmfa_target) +
                       0.03 * diff(range(c(gmfa_df$mean_gmfa_source, gmfa_df$mean_gmfa_target)))),
                 shape = "|", size = 3, color = "black")
    } else {
      NULL
    }} +
    labs(x = "Time (ms)", y = "GMFA (\u00B5V)",
         title = paste0(prefix, " \u2013 GMFA")) +
    scale_color_manual(values = c(source_label = "#1f77b4", target_label = "#ff7f0e"),
                       name = "Pipeline") +
    theme_minimal()
  ggsave(file.path(out_dir, paste0(prefix, "_gmfa.png")), plot = p1,
         width = 10, height = 5, dpi = 200)

  p2 <- ggplot(topo_df, aes(x = time_ms, y = mean_r)) +
    geom_line(color = "#2ca02c") +
    ylim(0, 1.05) +
    # Minimum acceptable similarity threshold
    geom_hline(yintercept = ifelse(is.null(cluster_summary), 0, cluster_summary$r_min),
               linetype = "dashed", color = "red", alpha = 0.6) +
    # Pointwise FDR-significant time points
    {if (any(topo_df$significant_fdr, na.rm = TRUE)) {
      geom_point(data = topo_df[topo_df$significant_fdr, ],
                 aes(y = 0.03), shape = "|", size = 3, color = "black")
    } else {
      NULL
    }} +
    # Significant cluster intervals (shaded band near top)
    {if (!is.null(cluster_summary) && cluster_summary$significant &&
         !is.null(cluster_details) && nrow(cluster_details) > 0) {
      sig_clusters <- cluster_details
      # Keep only clusters that are part of the significant result
      rect_df <- data.frame(
        xmin = sig_clusters$start_time,
        xmax = sig_clusters$end_time,
        ymin = 0.98,
        ymax = 1.02
      )
      geom_rect(data = rect_df,
                aes(xmin = xmin, xmax = xmax, ymin = ymin, ymax = ymax),
                fill = "blue", alpha = 0.3, inherit.aes = FALSE)
    } else {
      NULL
    }} +
    labs(x = "Time (ms)", y = "Mean Pearson r",
         title = paste0(prefix, " \u2013 Topography Similarity")) +
    theme_minimal()

  # Add cluster-test annotation if available
  if (!is.null(cluster_summary)) {
    p2 <- p2 +
      annotate("text",
               x = max(topo_df$time_ms, na.rm = TRUE),
               y = 0.15,
               label = sprintf("cluster p = %.4g%s",
                               cluster_summary$p_value,
                               ifelse(cluster_summary$significant, " *", "")),
               hjust = 1, size = 3.5, color = "blue")
  }

  ggsave(file.path(out_dir, paste0(prefix, "_topography.png")), plot = p2,
         width = 10, height = 5, dpi = 200)
}

# ---------------------------------------------------------------------------
# 9. MAIN EXECUTION
# ---------------------------------------------------------------------------
# Three comparison blocks are run sequentially.  Each block streams through
# subjects one at a time to keep memory usage modest (~2 GB peak).
# ---------------------------------------------------------------------------

main <- function(run_end_result = TRUE,
                   cumulative_steps = 1:15,
                   individual_steps = 2:15) {
  subject_dirs <- sort(list.dirs(DATA_ROOT, full.names = TRUE, recursive = FALSE))
  cat(sprintf("Found %d subject directories.\n\n", length(subject_dirs)))

  # Collect cluster summaries across all comparisons for a global table
  cluster_summary_list <- list()

  # =====================================================================
  # 9.1 END-RESULT: step 15 (MATLAB cumulative vs MNE)
  # =====================================================================
  if (run_end_result) {
  cat(strrep("=", 60), "\n")
  cat("END-RESULT COMPARISON (step 15)\n")
  cat(strrep("=", 60), "\n")
  res <- compare_step_streaming(subject_dirs, "cumulative", "mne", 15)
  if (!is.null(res)) {
    out_dir <- file.path(OUTPUT_ROOT, "end_result")
    dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
    write.csv(res$gmfa_df, file.path(out_dir, "end_result_gmfa.csv"), row.names = FALSE)
    write.csv(res$topo_df, file.path(out_dir, "end_result_topography.csv"), row.names = FALSE)
    write.csv(res$cluster_summary, file.path(out_dir, "end_result_cluster_summary.csv"), row.names = FALSE)
    write.csv(res$cluster_details, file.path(out_dir, "end_result_cluster_details.csv"), row.names = FALSE)
    plot_comparison(res$gmfa_df, res$topo_df, out_dir, "end_result",
                    cluster_summary = res$cluster_summary,
                    cluster_details = res$cluster_details)
    cs <- res$cluster_summary
    cs$comparison <- "end_result"
    cs$step <- 15
    cluster_summary_list[[length(cluster_summary_list) + 1]] <- cs
    cat(sprintf("  N = %d | GMFA sig: %d | Topo sig (FDR): %d | Topo cluster p: %.4g%s\n",
                res$n_subj,
                sum(res$gmfa_df$significant_fdr),
                sum(res$topo_df$significant_fdr),
                res$cluster_summary$p_value,
                ifelse(res$cluster_summary$significant, " *", "")))
  }
  rm(res); invisible(gc())
  } else {
    cat("Skipping end-result comparison.\n")
  }

  # =====================================================================
  # 9.2 CUMULATIVE: step k MATLAB vs step k MNE, k = 1..15
  # =====================================================================
  if (length(cumulative_steps) > 0) {
  cat("\n", strrep("=", 60), "\n")
  cat("CUMULATIVE STEP COMPARISON\n")
  cat(strrep("=", 60), "\n")
  for (step in cumulative_steps) {
    res <- compare_step_streaming(subject_dirs, "cumulative", "mne", step)
    if (!is.null(res)) {
      out_dir <- file.path(OUTPUT_ROOT, "cumulative", sprintf("step_%02d", step))
      dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
      prefix <- sprintf("step_%02d", step)
      write.csv(res$gmfa_df, file.path(out_dir, paste0(prefix, "_gmfa.csv")), row.names = FALSE)
      write.csv(res$topo_df, file.path(out_dir, paste0(prefix, "_topography.csv")), row.names = FALSE)
      write.csv(res$cluster_summary, file.path(out_dir, paste0(prefix, "_cluster_summary.csv")), row.names = FALSE)
      write.csv(res$cluster_details, file.path(out_dir, paste0(prefix, "_cluster_details.csv")), row.names = FALSE)
      plot_comparison(res$gmfa_df, res$topo_df, out_dir, prefix,
                      cluster_summary = res$cluster_summary,
                      cluster_details = res$cluster_details)
      cs <- res$cluster_summary
      cs$comparison <- "cumulative"
      cs$step <- step
      cluster_summary_list[[length(cluster_summary_list) + 1]] <- cs
      cat(sprintf("  Step %2d | N = %d | GMFA sig: %d | Topo sig (FDR): %d | Topo cluster p: %.4g%s\n",
                  step, res$n_subj,
                  sum(res$gmfa_df$significant_fdr),
                  sum(res$topo_df$significant_fdr),
                  res$cluster_summary$p_value,
                  ifelse(res$cluster_summary$significant, " *", "")))
    }
    rm(res); invisible(gc())
  }
  } else {
    cat("Skipping cumulative step comparison.\n")
  }

  # =====================================================================
  # 9.3 INDIVIDUAL: hybrid step k vs pure-MATLAB step k, k = 2..15
  # =====================================================================
  if (length(individual_steps) > 0) {
  # "Hybrid" = apply MATLAB algorithm k to MNE output from step k-1.
  # This isolates the effect of algorithm k alone.
  # =====================================================================
  cat("\n", strrep("=", 60), "\n")
  cat("INDIVIDUAL STEP INJECTION\n")
  cat(strrep("=", 60), "\n")
  for (step in individual_steps) {
    res <- compare_step_streaming(subject_dirs, "individual", "mne", step)
    if (!is.null(res)) {
      out_dir <- file.path(OUTPUT_ROOT, "individual", sprintf("step_%02d", step))
      dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
      prefix <- sprintf("step_%02d", step)
      write.csv(res$gmfa_df, file.path(out_dir, paste0(prefix, "_gmfa.csv")), row.names = FALSE)
      write.csv(res$topo_df, file.path(out_dir, paste0(prefix, "_topography.csv")), row.names = FALSE)
      write.csv(res$cluster_summary, file.path(out_dir, paste0(prefix, "_cluster_summary.csv")), row.names = FALSE)
      write.csv(res$cluster_details, file.path(out_dir, paste0(prefix, "_cluster_details.csv")), row.names = FALSE)
      plot_comparison(res$gmfa_df, res$topo_df, out_dir, prefix,
                      source_label = "Hybrid (MATLAB on MNE)",
                      target_label = "Pure Python (MNE-TESA)",
                      cluster_summary = res$cluster_summary,
                      cluster_details = res$cluster_details)
      cs <- res$cluster_summary
      cs$comparison <- "individual"
      cs$step <- step
      cluster_summary_list[[length(cluster_summary_list) + 1]] <- cs
      cat(sprintf("  Step %2d | N = %d | GMFA sig: %d | Topo sig (FDR): %d | Topo cluster p: %.4g%s\n",
                  step, res$n_subj,
                  sum(res$gmfa_df$significant_fdr),
                  sum(res$topo_df$significant_fdr),
                  res$cluster_summary$p_value,
                  ifelse(res$cluster_summary$significant, " *", "")))
    }
    rm(res); invisible(gc())
  }
  } else {
    cat("Skipping individual step comparison.\n")
  }

  # -----------------------------------------------------------------------
  # Global cluster-test summary
  # -----------------------------------------------------------------------
  if (length(cluster_summary_list) > 0) {
    cluster_global <- do.call(rbind, cluster_summary_list)
    cluster_global <- cluster_global[, c("comparison", "step", "n_subj", "r_min",
                                         "p_value", "significant", "n_clusters",
                                         "n_timepoints_in_cluster", "observed_max_cluster_mass",
                                         "n_permutations", "exact")]
    write.csv(cluster_global,
              file.path(OUTPUT_ROOT, "cluster_test_summary.csv"),
              row.names = FALSE)
    cat("\nGlobal cluster-test summary written to cluster_test_summary.csv\n")
  }

  cat("\n", strrep("=", 60), "\n")
  cat("ANALYSIS COMPLETE\n")
  cat(sprintf("Results saved to: %s\n", normalizePath(OUTPUT_ROOT)))
  cat(strrep("=", 60), "\n")
}

if (sys.nframe() == 0) {
  args <- commandArgs(trailingOnly = TRUE)

  run_end_result <- TRUE
  cumulative_steps <- 1:15
  individual_steps <- 2:15

  if ("--skip-end-result" %in% args) run_end_result <- FALSE
  if ("--skip-cumulative" %in% args) cumulative_steps <- integer(0)
  if ("--skip-individual" %in% args) individual_steps <- integer(0)

  # Parse step ranges like 9:15 or 9-15
  parse_step_arg <- function(arg) {
    parts <- strsplit(arg, "[:,-]")[[1]]
    if (length(parts) == 1) return(as.integer(parts))
    if (length(parts) == 2) return(as.integer(parts[1]):as.integer(parts[2]))
    stop("Cannot parse step range: ", arg)
  }

  for (i in seq_along(args)) {
    if (args[i] == "--cumulative-steps" && i < length(args)) {
      cumulative_steps <- parse_step_arg(args[i + 1])
    }
    if (args[i] == "--individual-steps" && i < length(args)) {
      individual_steps <- parse_step_arg(args[i + 1])
    }
  }

  main(run_end_result = run_end_result,
       cumulative_steps = cumulative_steps,
       individual_steps = individual_steps)
}
