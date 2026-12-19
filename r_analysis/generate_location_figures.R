#!/usr/bin/env Rscript
# ============================================================================
# MNE-TESA Paper -- Per-Location Publication Figure Generator
# ============================================================================
# Generates the five summary manuscript figures for each stimulation site
# (DLPFC, FEF, PP) using the aggregated per-site outputs (by default the v2
# re-run outputs in analysis_outputs_v3/aggregate/<site>/; override with the
# MNE_TESA_FIG_BASE / MNE_TESA_MAD_BASE environment variables).
#
# Output: mypaper_jnm/Img/r_<site>_*.png
# ============================================================================

.libPaths("/home/alexander/R_libs")

library(ggplot2)
library(dplyr)
library(tidyr)
library(cowplot)

IMG_DIR <- "mypaper_jnm/Img"
if (!dir.exists(IMG_DIR)) dir.create(IMG_DIR, recursive = TRUE)

COL_MATLAB <- "#1f4e79"
COL_MNE    <- "#d95f02"
COL_TOPO   <- "#2ca02c"
COL_BG     <- "#f8f8f8"

step_labels <- c(
  "1"  = "1.Epoch",     "2" = "2.Const.Amp", "3" = "3.Cubic",
  "4"  = "4.Resample",  "5" = "5.FASTER",    "6" = "6.Const.Amp",
  "7"  = "7.ICA1",      "8" = "8.Linear",    "9" = "9.Bandpass",
  "10" = "10.Notch",    "11" = "11.Const.Amp", "12" = "12.ICA2",
  "13" = "13.Cubic",    "14" = "14.Interp",  "15" = "15.Avg.Ref"
)

site_label <- function(site) if (site == "ALL") "All recordings" else site

theme_pub <- function() {
  theme_minimal(base_size = 14) +
    theme(
      panel.background  = element_rect(fill = COL_BG, colour = NA),
      plot.background   = element_rect(fill = "white", colour = NA),
      panel.grid.major  = element_line(colour = "#e0e0e0", linewidth = 0.3),
      panel.grid.minor  = element_line(colour = "#f0f0f0", linewidth = 0.2),
      axis.title        = element_text(face = "bold", size = 14),
      plot.title        = element_text(face = "bold", size = 16, hjust = 0.5),
      legend.position   = "bottom",
      legend.title      = element_text(face = "bold"),
      legend.background = element_rect(fill = "white", colour = "#cccccc"),
      plot.margin       = margin(10, 10, 10, 10)
    )
}

generate_end_result_figures <- function(site, output_root, img_dir) {
  gmfa_end <- read.csv(file.path(output_root, "end_result", "end_result_gmfa.csv"))
  topo_end <- read.csv(file.path(output_root, "end_result", "end_result_topography.csv"))

  # Cross-subject SEM bands + MAD from the MAD analysis (compute_gmfa_mad.py)
  mad_tc_path <- file.path(MAD_BASE, site, "end_result",
                           "end_result_mad_timecourse.csv")
  mad_tc <- if (file.exists(mad_tc_path)) read.csv(mad_tc_path) else NULL

  gmfa_long <- gmfa_end %>%
    select(time_ms, mean_gmfa_source, mean_gmfa_target) %>%
    pivot_longer(cols = c(mean_gmfa_source, mean_gmfa_target),
                 names_to = "pipeline", values_to = "gmfa")
  gmfa_long$pipeline <- factor(gmfa_long$pipeline,
                               levels = c("mean_gmfa_source", "mean_gmfa_target"),
                               labels = c("MATLAB TESA", "MNE-TESA"))

  p_gmfa <- ggplot(gmfa_long, aes(x = time_ms, y = gmfa, colour = pipeline))
  if (!is.null(mad_tc)) {
    # Shaded bands: +/- 1 standard error of the mean across subjects
    sem_long <- mad_tc %>%
      select(time_ms, mean_gmfa_matlab, sem_gmfa_matlab,
             mean_gmfa_mne, sem_gmfa_mne) %>%
      pivot_longer(cols = -time_ms,
                   names_to = c(".value", "pipeline"),
                   names_pattern = "(mean_gmfa|sem_gmfa)_(.*)") %>%
      mutate(pipeline = factor(pipeline,
                               levels = c("matlab", "mne"),
                               labels = c("MATLAB TESA", "MNE-TESA")))
    p_gmfa <- p_gmfa +
      geom_ribbon(data = sem_long,
                  aes(x = time_ms, ymin = mean_gmfa - sem_gmfa,
                      ymax = mean_gmfa + sem_gmfa, fill = pipeline),
                  inherit.aes = FALSE, alpha = 0.2, colour = NA) +
      scale_fill_manual(values = c("MATLAB TESA" = COL_MATLAB, "MNE-TESA" = COL_MNE))
  }
  p_gmfa <- p_gmfa +
    geom_line(linewidth = 0.9) +
    scale_colour_manual(values = c("MATLAB TESA" = COL_MATLAB, "MNE-TESA" = COL_MNE)) +
    labs(title = paste0(site, " — End-result GMFA Comparison"),
         x = "Time (ms)", y = "GMFA (µV)", colour = "Pipeline", fill = "Pipeline") +
    theme_pub()

  ggsave(file.path(img_dir, paste0("r_", tolower(site), "_end_result_gmfa.png")),
         plot = p_gmfa, width = 10, height = 5.5, dpi = 300, bg = "white")

  # Descriptive correlation bands: r = 0.6 (modest) and r = 0.8 (strong).
  # No significance markers are shown.
  p_topo <- ggplot(topo_end, aes(x = time_ms, y = mean_r)) +
    geom_line(linewidth = 0.9, colour = COL_TOPO) +
    geom_hline(yintercept = 0, linetype = "dashed", colour = "#999999", linewidth = 0.4) +
    geom_hline(yintercept = c(0.6, 0.8), linetype = "dotted", colour = "#777777", linewidth = 0.5) +
    scale_y_continuous(limits = c(0, 1.05), breaks = seq(0, 1, by = 0.2)) +
    labs(title = paste0(site, " — End-result Topography Similarity"),
         x = "Time (ms)", y = "Mean Pearson r") +
    theme_pub() +
    theme(legend.position = "none")

  ggsave(file.path(img_dir, paste0("r_", tolower(site), "_end_result_topo.png")),
         plot = p_topo, width = 10, height = 5.5, dpi = 300, bg = "white")
}

# GMFA MAD lookup from the MAD analysis (compute_gmfa_mad.py outputs)
.gmfa_mad_summary <- NULL
gmfa_mad_lookup <- function(site, comparison, step) {
  if (is.null(.gmfa_mad_summary)) {
    path <- file.path(MAD_BASE, "gmfa_mad_summary.csv")
    if (!file.exists(path)) return(NA_real_)
    .gmfa_mad_summary <<- read.csv(path)
  }
  row <- .gmfa_mad_summary %>%
    filter(.data$site == !!site, .data$comparison == !!comparison,
           .data$step == !!step)
  if (nrow(row) == 0) return(NA_real_)
  row$mean_mad[1]
}

# Number of cluster-significant GMFA time points following the manuscript's
# counting rule: size of the LARGEST cluster when the cluster test is
# significant (p < 0.05), zero otherwise. Smaller clusters are not counted.
gmfa_sig_largest <- function(step_dir, prefix) {
  sum_path <- file.path(step_dir, paste0(prefix, "_gmfa_cluster_summary.csv"))
  det_path <- file.path(step_dir, paste0(prefix, "_gmfa_cluster_details.csv"))
  if (!file.exists(sum_path) || !file.exists(det_path)) return(NA_integer_)
  s <- read.csv(sum_path)
  if (s$p_value[1] >= 0.05) return(0L)
  d <- read.csv(det_path)
  if (nrow(d) == 0) return(0L)
  as.integer(d$size[which.max(d$mass)])
}

generate_cumulative_summary <- function(site, output_root, img_dir) {
  cum_summary <- data.frame(
    step = integer(), stage = character(),
    mean_r = numeric(), gmfa_sig = integer(), topo_sig = integer(),
    stringsAsFactors = FALSE
  )

  for (step in 1:15) {
    prefix <- sprintf("step_%02d", step)
    topo_path <- file.path(output_root, "cumulative", prefix, paste0(prefix, "_topography.csv"))
    gmfa_path <- file.path(output_root, "cumulative", prefix, paste0(prefix, "_gmfa.csv"))

    if (file.exists(topo_path) && file.exists(gmfa_path)) {
      topo <- read.csv(topo_path)
      gmfa <- read.csv(gmfa_path)
      gmfa_sig <- gmfa_sig_largest(file.path(output_root, "cumulative", prefix), prefix)
      mad_val <- gmfa_mad_lookup(site, "cumulative", step)
      topo$significant_fdr <- topo$significant_fdr == "True"
      cum_summary <- rbind(cum_summary, data.frame(
        step = step,
        stage = step_labels[as.character(step)],
        mean_r = mean(topo$mean_r, na.rm = TRUE),
        gmfa_sig = gmfa_sig,
        gmfa_mad = mad_val,
        topo_sig = sum(topo$significant_fdr == TRUE, na.rm = TRUE),
        stringsAsFactors = FALSE
      ))
    }
  }

  cum_summary$stage <- factor(cum_summary$stage, levels = cum_summary$stage)

  # Zoom the y-axis to the observed range (reviewer request), keeping 1.0 in view
  r_ymin <- max(0, min(cum_summary$mean_r, na.rm = TRUE) - 0.02)

  p_cum_r <- ggplot(cum_summary, aes(x = step, y = mean_r)) +
    geom_line(linewidth = 0.7, colour = COL_MATLAB) +
    geom_point(size = 3, colour = COL_MATLAB) +
    scale_x_continuous(breaks = 1:15, labels = cum_summary$stage) +
    scale_y_continuous(limits = c(r_ymin, 1.005)) +
    labs(x = NULL, y = "Mean Pearson r", title = paste0(site_label(site), " — Cumulative Steps")) +
    theme_pub() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 10),
          legend.position = "none")

  p_cum_gmfa <- ggplot(cum_summary, aes(x = step, y = gmfa_mad)) +
    geom_col(fill = COL_MNE, width = 0.7, alpha = 0.8) +
    scale_x_continuous(breaks = 1:15, labels = cum_summary$stage) +
    labs(x = "Pipeline Step", y = "GMFA MAD (µV)") +
    theme_pub() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 10),
          legend.position = "none")

  p_combined <- plot_grid(p_cum_r, p_cum_gmfa, ncol = 1, align = "v", rel_heights = c(1, 1))
  ggsave(file.path(img_dir, paste0("r_", tolower(site), "_cumulative_summary.png")),
         plot = p_combined, width = 10, height = 8, dpi = 300, bg = "white")
}

generate_individual_summary <- function(site, output_root, img_dir) {
  ind_summary <- data.frame(
    step = integer(), stage = character(),
    mean_r = numeric(), gmfa_sig = integer(), topo_sig = integer(),
    stringsAsFactors = FALSE
  )

  for (step in 2:15) {
    prefix <- sprintf("step_%02d", step)
    topo_path <- file.path(output_root, "individual", prefix, paste0(prefix, "_topography.csv"))
    gmfa_path <- file.path(output_root, "individual", prefix, paste0(prefix, "_gmfa.csv"))

    if (file.exists(topo_path) && file.exists(gmfa_path)) {
      topo <- read.csv(topo_path)
      gmfa <- read.csv(gmfa_path)
      gmfa_sig <- gmfa_sig_largest(file.path(output_root, "individual", prefix), prefix)
      mad_val <- gmfa_mad_lookup(site, "individual", step)
      topo$significant_fdr <- topo$significant_fdr == "True"
      ind_summary <- rbind(ind_summary, data.frame(
        step = step,
        stage = step_labels[as.character(step)],
        mean_r = mean(topo$mean_r, na.rm = TRUE),
        gmfa_sig = gmfa_sig,
        gmfa_mad = mad_val,
        topo_sig = sum(topo$significant_fdr == TRUE, na.rm = TRUE),
        stringsAsFactors = FALSE
      ))
    }
  }

  ind_summary$stage <- factor(ind_summary$stage, levels = ind_summary$stage)

  # Zoom the y-axis to the observed range (reviewer request), keeping 1.0 in view
  r_ymin <- max(0, min(ind_summary$mean_r, na.rm = TRUE) - 0.02)

  p_ind_r <- ggplot(ind_summary, aes(x = step, y = mean_r)) +
    geom_line(linewidth = 0.7, colour = COL_MATLAB) +
    geom_point(size = 3, colour = COL_MATLAB) +
    scale_x_continuous(breaks = ind_summary$step, labels = ind_summary$stage) +
    scale_y_continuous(limits = c(r_ymin, 1.005)) +
    labs(x = NULL, y = "Mean Pearson r", title = paste0(site_label(site), " — Individual Step Injection")) +
    theme_pub() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 10),
          legend.position = "none")

  p_ind_gmfa <- ggplot(ind_summary, aes(x = step, y = gmfa_mad)) +
    geom_col(fill = COL_MNE, width = 0.7, alpha = 0.8) +
    scale_x_continuous(breaks = ind_summary$step, labels = ind_summary$stage) +
    labs(x = "Pipeline Step", y = "GMFA MAD (µV)") +
    theme_pub() +
    theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 10),
          legend.position = "none")

  p_combined <- plot_grid(p_ind_r, p_ind_gmfa, ncol = 1, align = "v", rel_heights = c(1, 1))
  ggsave(file.path(img_dir, paste0("r_", tolower(site), "_individual_summary.png")),
         plot = p_combined, width = 10, height = 8, dpi = 300, bg = "white")
}

generate_step_examples <- function(site, output_root, img_dir) {
  make_step_panel <- function(step, title_text) {
    prefix <- sprintf("step_%02d", step)
    gmfa_path <- file.path(output_root, "cumulative", prefix, paste0(prefix, "_gmfa.csv"))
    topo_path <- file.path(output_root, "cumulative", prefix, paste0(prefix, "_topography.csv"))

    if (!file.exists(gmfa_path) || !file.exists(topo_path)) return(NULL)

    gmfa <- read.csv(gmfa_path)
    topo <- read.csv(topo_path)
    mean_r <- mean(topo$mean_r, na.rm = TRUE)

    gmfa_long <- gmfa %>%
      select(time_ms, mean_gmfa_source, mean_gmfa_target) %>%
      pivot_longer(cols = c(mean_gmfa_source, mean_gmfa_target),
                   names_to = "pipeline", values_to = "gmfa")
    gmfa_long$pipeline <- factor(gmfa_long$pipeline,
                                 levels = c("mean_gmfa_source", "mean_gmfa_target"),
                                 labels = c("MATLAB TESA", "MNE-TESA"))

    diff_df <- gmfa %>%
      mutate(
        diff = mean_gmfa_source - mean_gmfa_target,
        ymax = pmax(mean_gmfa_source, mean_gmfa_target),
        ymin = pmin(mean_gmfa_source, mean_gmfa_target)
      )

    ggplot() +
      geom_ribbon(data = diff_df, aes(x = time_ms, ymin = ymin, ymax = ymax),
                  fill = "#e41a1c", alpha = 0.12) +
      geom_line(data = gmfa_long,
                aes(x = time_ms, y = gmfa, colour = pipeline, linetype = pipeline),
                linewidth = 0.9, alpha = 0.85) +
      annotate("text", x = Inf, y = Inf,
               label = sprintf("mean r = %.4f", mean_r),
               hjust = 1.15, vjust = 1.6, size = 3.8, fontface = "bold",
               colour = "#333333") +
      scale_colour_manual(values = c("MATLAB TESA" = COL_MATLAB, "MNE-TESA" = COL_MNE)) +
      scale_linetype_manual(values = c("MATLAB TESA" = "solid", "MNE-TESA" = "dashed")) +
      labs(title = title_text, x = "Time (ms)", y = "GMFA (µV)") +
      theme_minimal(base_size = 13) +
      theme(
        panel.background = element_rect(fill = COL_BG, colour = NA),
        plot.background  = element_rect(fill = "white", colour = NA),
        panel.grid.major = element_line(colour = "#e0e0e0", linewidth = 0.3),
        panel.grid.minor = element_line(colour = "#f0f0f0", linewidth = 0.2),
        axis.title       = element_text(face = "bold", size = 12),
        plot.title       = element_text(face = "bold", size = 13, hjust = 0.5),
        legend.position  = "none",
        plot.margin      = margin(8, 8, 8, 8)
      )
  }

  p_s3  <- make_step_panel(3,  "Step 3: Cubic spline (near-perfect agreement)")
  p_s7  <- make_step_panel(7,  "Step 7: ICA 1, first visible divergence")
  p_s12 <- make_step_panel(12, "Step 12: ICA 2, large accumulated divergence")
  p_s15 <- make_step_panel(15, "Step 15: End-result")

  if (all(!sapply(list(p_s3, p_s7, p_s12, p_s15), is.null))) {
    p_examples <- plot_grid(p_s3, p_s7, p_s12, p_s15, ncol = 2, align = "hv")

    legend_df <- data.frame(
      pipeline = factor(c("MATLAB TESA", "MNE-TESA"),
                        levels = c("MATLAB TESA", "MNE-TESA")),
      x = c(1, 2), y = c(1, 1)
    )
    p_legend <- ggplot(legend_df, aes(x = x, y = y, colour = pipeline, linetype = pipeline)) +
      geom_line(linewidth = 1) +
      scale_colour_manual(values = c("MATLAB TESA" = COL_MATLAB, "MNE-TESA" = COL_MNE)) +
      scale_linetype_manual(values = c("MATLAB TESA" = "solid", "MNE-TESA" = "dashed")) +
      theme_void(base_size = 12) +
      theme(legend.position = "bottom", legend.title = element_blank(),
            legend.text = element_text(size = 11), legend.key.size = unit(1, "cm")) +
      guides(colour = guide_legend(override.aes = list(linewidth = 1.2))) +
      labs(colour = "Pipeline", linetype = "Pipeline")

    legend_only <- cowplot::get_legend(p_legend)
    p_final <- plot_grid(p_examples, legend_only, ncol = 1, rel_heights = c(1, 0.08))

    ggsave(file.path(img_dir, paste0("r_", tolower(site), "_step_examples.png")),
           plot = p_final, width = 12, height = 9.5, dpi = 300, bg = "white")
  }
}

# Base directories for the aggregated outputs. Defaults are the v2 re-run
# outputs (analysis_outputs_v3/aggregate/, written by aggregate_metrics_v2.py).
# Set MNE_TESA_FIG_BASE / MNE_TESA_MAD_BASE to regenerate figures from the old
# analysis_outputs_r/by_location/ + analysis_outputs_mad/ outputs instead.
OUT_BASE <- Sys.getenv("MNE_TESA_FIG_BASE", "analysis_outputs_v3/aggregate")
MAD_BASE <- Sys.getenv("MNE_TESA_MAD_BASE", "analysis_outputs_v3/aggregate/mad")

main <- function() {
  sites <- c("DLPFC", "FEF", "PP", "ALL")

  for (site in sites) {
    cat(sprintf("Generating figures for %s...\n", site))
    output_root <- file.path(OUT_BASE, site)

    generate_end_result_figures(site, output_root, IMG_DIR)
    generate_cumulative_summary(site, output_root, IMG_DIR)
    generate_individual_summary(site, output_root, IMG_DIR)
    generate_step_examples(site, output_root, IMG_DIR)

    cat(sprintf("  Done: %s\n", site))
  }
}

if (sys.nframe() == 0) {
  main()
}
