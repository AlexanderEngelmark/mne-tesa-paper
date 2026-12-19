#!/usr/bin/env Rscript
# ============================================================================
# MNE-TESA Paper -- Publication Figure Generator
# ============================================================================
# Author:    [Your name]
# Date:      2026-05-26
# Purpose:   Reads the CSV outputs produced by 01_run_comparisons.R and
#            creates the five high-resolution PNG figures embedded in the
#            LaTeX manuscript.
#
# Input:     analysis_outputs_r/  (end_result/, cumulative/, individual/)
# Output:    mypaper/Img/         (5 PNG files at 300 dpi)
#
# Figures produced:
#   1. r_end_result_gmfa.png      -- 2-panel end-result GMFA comparison
#   2. r_end_result_topo.png      -- end-result topography similarity
#   3. r_cumulative_summary.png   -- mean r + sig-count bar chart (steps 1-15)
#   4. r_individual_summary.png   -- same for individual step injection
#   5. r_step_examples.png        -- 2x2 grid of representative GMFA curves
#
# NOTE: Figure 5 (r_step_examples) is generated separately by
#       03_generate_step_examples.R because it uses a different panel
#       selection (steps 3, 7, 12, 15) tailored to the final paper text.
# ============================================================================

.libPaths("/home/alexander/R_libs")

library(ggplot2)
library(dplyr)
library(tidyr)
library(gridExtra)   # grid.arrange (kept for compatibility)
library(cowplot)     # plot_grid for multi-panel layouts

OUTPUT_ROOT <- "analysis_outputs_r"
IMG_DIR     <- "mypaper_jnm/Img"

if (!dir.exists(IMG_DIR)) dir.create(IMG_DIR, recursive = TRUE)

# ---------------------------------------------------------------------------
# Colour palette & theme
# ---------------------------------------------------------------------------
COL_MATLAB <- "#1f4e79"   # dark blue  -- MATLAB TESA
COL_MNE    <- "#d95f02"   # orange     -- MNE-TESA
COL_SIG    <- "#e41a1c"   # red        -- FDR-significance markers
COL_TOPO   <- "#2ca02c"   # green      -- topography similarity line
COL_BG     <- "#f8f8f8"   # light grey -- panel background

#' Publication-ready ggplot2 theme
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

# ---------------------------------------------------------------------------
# FIGURE 1: End-result GMFA
# ---------------------------------------------------------------------------
# Displays the mean GMFA time course for MATLAB TESA (blue) and MNE-TESA
# (orange) after all 15 preprocessing steps.  Red upward triangles mark
# cluster-significant time points (paired sign-flip permutation test,
# cluster-corrected p < 0.05).
# ---------------------------------------------------------------------------

cat("Generating end-result GMFA figure...\n")

gmfa_end <- read.csv(file.path(OUTPUT_ROOT, "end_result", "end_result_gmfa.csv"))

# Use cluster-based GMFA significance when available, fall back to FDR otherwise
if ("significant_cluster" %in% names(gmfa_end)) {
  gmfa_end$significant_cluster <- gmfa_end$significant_cluster == "True"
  gmfa_sig_col <- "significant_cluster"
} else {
  gmfa_end$significant_fdr <- gmfa_end$significant_fdr == "True"
  gmfa_sig_col <- "significant_fdr"
}

gmfa_long <- gmfa_end %>%
  select(time_ms, mean_gmfa_source, mean_gmfa_target, all_of(gmfa_sig_col)) %>%
  pivot_longer(cols = c(mean_gmfa_source, mean_gmfa_target),
               names_to = "pipeline", values_to = "gmfa")

gmfa_long$pipeline <- factor(gmfa_long$pipeline,
                             levels = c("mean_gmfa_source", "mean_gmfa_target"),
                             labels = c("MATLAB TESA", "MNE-TESA"))

gmfa_min <- min(gmfa_end$mean_gmfa_source, gmfa_end$mean_gmfa_target, na.rm = TRUE)
marker_y <- max(0, gmfa_min - 0.15)

p_gmfa_end <- ggplot(gmfa_long, aes(x = time_ms, y = gmfa, colour = pipeline)) +
  geom_line(linewidth = 0.9) +
  # Significance markers: red triangles at the bottom of the plot
  geom_point(data = gmfa_end %>% filter(!!sym(gmfa_sig_col) == TRUE),
             aes(x = time_ms, y = marker_y),
             inherit.aes = FALSE, colour = COL_SIG, shape = 17, size = 2.5) +
  scale_colour_manual(values = c("MATLAB TESA" = COL_MATLAB, "MNE-TESA" = COL_MNE)) +
  labs(
    title = "End-result GMFA Comparison",
    x = "Time (ms)",
    y = "GMFA (\u00B5V)",
    colour = "Pipeline"
  ) +
  theme_pub()

ggsave(file.path(IMG_DIR, "r_end_result_gmfa.png"), plot = p_gmfa_end,
       width = 10, height = 5.5, dpi = 300, bg = "white")

# ---------------------------------------------------------------------------
# FIGURE 2: End-result Topography Similarity
# ---------------------------------------------------------------------------
# Displays mean Pearson r across the 54 subjects at each time point.
# The dashed horizontal line at y = 0 is the null hypothesis for the
# Fisher-z one-sample test.  Red triangles mark FDR-significant time points.
# ---------------------------------------------------------------------------

cat("Generating end-result topography figure...\n")

topo_end <- read.csv(file.path(OUTPUT_ROOT, "end_result", "end_result_topography.csv"))

# Use cluster-based topography significance if available, fall back to FDR otherwise
if ("significant_cluster" %in% names(topo_end)) {
  topo_end$significant_cluster <- topo_end$significant_cluster == "True"
  topo_sig <- topo_end %>% filter(significant_cluster == TRUE)
} else if ("in_cluster" %in% names(topo_end)) {
  topo_end$in_cluster <- topo_end$in_cluster == "True"
  topo_sig <- topo_end %>% filter(in_cluster == TRUE)
} else {
  topo_end$significant_fdr <- topo_end$significant_fdr == "True"
  topo_sig <- topo_end %>% filter(significant_fdr == TRUE)
}

p_topo_end <- ggplot(topo_end, aes(x = time_ms, y = mean_r)) +
  geom_line(linewidth = 0.9, colour = COL_TOPO) +
  geom_point(data = topo_sig,
             aes(x = time_ms, y = 0.03),
             colour = COL_SIG, shape = 17, size = 2.5) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "#999999", linewidth = 0.4) +
  geom_hline(yintercept = 0.9, linetype = "dashed", colour = COL_SIG, linewidth = 0.4) +
  scale_y_continuous(limits = c(0, 1.05), breaks = seq(0, 1, by = 0.25)) +
  labs(
    title = "End-result Topography Similarity",
    x = "Time (ms)",
    y = "Mean Pearson r"
  ) +
  theme_pub() +
  theme(legend.position = "none")

ggsave(file.path(IMG_DIR, "r_end_result_topo.png"), plot = p_topo_end,
       width = 10, height = 5.5, dpi = 300, bg = "white")

# ---------------------------------------------------------------------------
# FIGURE 3: Cumulative Summary (steps 1-15)
# ---------------------------------------------------------------------------
# Two-panel figure:
#   TOP  -- mean Pearson r at each cumulative step (line + points)
#   BOTTOM -- number of cluster-significant GMFA time points per step (bar chart)
#
# This gives a compact overview of how pipeline agreement degrades as
# preprocessing progresses.
# ---------------------------------------------------------------------------

cat("Generating cumulative summary figure...\n")

step_labels <- c(
  "1"  = "1.Epoch",    "2" = "2.Const.Amp", "3" = "3.Cubic",
  "4"  = "4.Resample", "5" = "5.FASTER",    "6" = "6.Const.Amp",
  "7"  = "7.ICA1",     "8" = "8.Linear",    "9" = "9.Bandpass",
  "10" = "10.Notch",   "11" = "11.Const.Amp", "12" = "12.ICA2",
  "13" = "13.Cubic",   "14" = "14.Interp",  "15" = "15.Avg.Ref"
)

# Aggregate data across all 15 cumulative steps
cum_summary <- data.frame(
  step = integer(), stage = character(),
  mean_r = numeric(), gmfa_sig = integer(), topo_sig = integer(),
  stringsAsFactors = FALSE
)

for (step in 1:15) {
  prefix <- sprintf("step_%02d", step)
  topo_path <- file.path(OUTPUT_ROOT, "cumulative", prefix, paste0(prefix, "_topography.csv"))
  gmfa_path <- file.path(OUTPUT_ROOT, "cumulative", prefix, paste0(prefix, "_gmfa.csv"))

  if (file.exists(topo_path) && file.exists(gmfa_path)) {
    topo <- read.csv(topo_path)
    gmfa <- read.csv(gmfa_path)
    if ("significant_cluster" %in% names(gmfa)) {
      gmfa$significant_cluster <- gmfa$significant_cluster == "True"
      gmfa_sig <- sum(gmfa$significant_cluster == TRUE, na.rm = TRUE)
    } else {
      gmfa$significant_fdr <- gmfa$significant_fdr == "True"
      gmfa_sig <- sum(gmfa$significant_fdr == TRUE, na.rm = TRUE)
    }
    topo$significant_fdr <- topo$significant_fdr == "True"
    cum_summary <- rbind(cum_summary, data.frame(
      step = step,
      stage = step_labels[as.character(step)],
      mean_r = mean(topo$mean_r, na.rm = TRUE),
      gmfa_sig = gmfa_sig,
      topo_sig = sum(topo$significant_fdr == TRUE, na.rm = TRUE),
      stringsAsFactors = FALSE
    ))
  }
}

cum_summary$stage <- factor(cum_summary$stage, levels = cum_summary$stage)

# Top panel: mean Pearson r across steps
p_cum_r <- ggplot(cum_summary, aes(x = step, y = mean_r)) +
  geom_line(linewidth = 0.7, colour = COL_MATLAB) +
  geom_point(size = 3, colour = COL_MATLAB) +
  scale_x_continuous(breaks = 1:15, labels = cum_summary$stage) +
  scale_y_continuous(limits = c(0, 1.05), breaks = seq(0, 1, by = 0.2)) +
  labs(x = NULL, y = "Mean Pearson r") +
  theme_pub() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 10),
        legend.position = "none")

# Bottom panel: cluster-significant GMFA counts per step
p_cum_gmfa <- ggplot(cum_summary, aes(x = step, y = gmfa_sig)) +
  geom_col(fill = COL_MNE, width = 0.7, alpha = 0.8) +
  geom_hline(yintercept = 60, linetype = "dashed", colour = "#999999", linewidth = 0.4) +
  scale_x_continuous(breaks = 1:15, labels = cum_summary$stage) +
  scale_y_continuous(limits = c(0, 62), breaks = seq(0, 60, by = 20)) +
  labs(x = "Pipeline Step", y = "Cluster-sig. GMFA points") +
  theme_pub() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 10),
        legend.position = "none")

p_cum_combined <- plot_grid(p_cum_r, p_cum_gmfa, ncol = 1, align = "v", rel_heights = c(1, 1))

ggsave(file.path(IMG_DIR, "r_cumulative_summary.png"), plot = p_cum_combined,
       width = 10, height = 8, dpi = 300, bg = "white")

# ---------------------------------------------------------------------------
# FIGURE 4: Individual Step Summary (steps 2-15)
# ---------------------------------------------------------------------------
# Same layout as Figure 3 but for the individual step injection.  Bars show
# how many cluster-significant time points occur when a SINGLE algorithm is isolated.
# This identifies which steps are the true sources of divergence.
# ---------------------------------------------------------------------------

cat("Generating individual summary figure...\n")

ind_summary <- data.frame(
  step = integer(), stage = character(),
  mean_r = numeric(), gmfa_sig = integer(), topo_sig = integer(),
  stringsAsFactors = FALSE
)

for (step in 2:15) {
  prefix <- sprintf("step_%02d", step)
  topo_path <- file.path(OUTPUT_ROOT, "individual", prefix, paste0(prefix, "_topography.csv"))
  gmfa_path <- file.path(OUTPUT_ROOT, "individual", prefix, paste0(prefix, "_gmfa.csv"))

  if (file.exists(topo_path) && file.exists(gmfa_path)) {
    topo <- read.csv(topo_path)
    gmfa <- read.csv(gmfa_path)
    if ("significant_cluster" %in% names(gmfa)) {
      gmfa$significant_cluster <- gmfa$significant_cluster == "True"
      gmfa_sig <- sum(gmfa$significant_cluster == TRUE, na.rm = TRUE)
    } else {
      gmfa$significant_fdr <- gmfa$significant_fdr == "True"
      gmfa_sig <- sum(gmfa$significant_fdr == TRUE, na.rm = TRUE)
    }
    topo$significant_fdr <- topo$significant_fdr == "True"
    ind_summary <- rbind(ind_summary, data.frame(
      step = step,
      stage = step_labels[as.character(step)],
      mean_r = mean(topo$mean_r, na.rm = TRUE),
      gmfa_sig = gmfa_sig,
      topo_sig = sum(topo$significant_fdr == TRUE, na.rm = TRUE),
      stringsAsFactors = FALSE
    ))
  }
}

ind_summary$stage <- factor(ind_summary$stage, levels = ind_summary$stage)

p_ind_r <- ggplot(ind_summary, aes(x = step, y = mean_r)) +
  geom_line(linewidth = 0.7, colour = COL_MATLAB) +
  geom_point(size = 3, colour = COL_MATLAB) +
  scale_x_continuous(breaks = ind_summary$step, labels = ind_summary$stage) +
  scale_y_continuous(limits = c(0, 1.05), breaks = seq(0, 1, by = 0.2)) +
  labs(x = NULL, y = "Mean Pearson r") +
  theme_pub() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 10),
        legend.position = "none")

p_ind_gmfa <- ggplot(ind_summary, aes(x = step, y = gmfa_sig)) +
  geom_col(fill = COL_MNE, width = 0.7, alpha = 0.8) +
  geom_hline(yintercept = 60, linetype = "dashed", colour = "#999999", linewidth = 0.4) +
  scale_x_continuous(breaks = ind_summary$step, labels = ind_summary$stage) +
  scale_y_continuous(limits = c(0, 62), breaks = seq(0, 60, by = 20)) +
  labs(x = "Pipeline Step", y = "Cluster-sig. GMFA points") +
  theme_pub() +
  theme(axis.text.x = element_text(angle = 45, hjust = 1, size = 10),
        legend.position = "none")

p_ind_combined <- plot_grid(p_ind_r, p_ind_gmfa, ncol = 1, align = "v", rel_heights = c(1, 1))

ggsave(file.path(IMG_DIR, "r_individual_summary.png"), plot = p_ind_combined,
       width = 10, height = 8, dpi = 300, bg = "white")

cat("All summary figures generated successfully in", IMG_DIR, "\n")
