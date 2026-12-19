#!/usr/bin/env Rscript
# ============================================================================
# MNE-TESA Paper -- Representative Step Examples (Figure 15)
# ============================================================================
# Author:    [Your name]
# Date:      2026-05-26
# Purpose:   Create the 2x2 grid figure that illustrates GMFA divergence at
#            four key cumulative steps, embedded in the Results section.
#
# Panel selection rationale (chosen to match the rewritten Results text):
#   Step 3  -- near-perfect agreement (baseline; r = 0.9994)
#   Step 7  -- FIRST clearly visible divergence (ICA 1; r = 0.966)
#   Step 12 -- large accumulated divergence (ICA 2; r = 0.874)
#   Step 15 -- final end-result after all 15 steps (r = 0.877)
#
# Visual design choices:
#   * Solid blue line  = MATLAB TESA
#   * Dashed orange line = MNE-TESA
#     (even when curves overlap, the dashed pattern makes both visible)
#   * Red shaded ribbon between curves = highlights regions of divergence
#   * Shared legend below the grid = avoids repeating legend in every panel
# ============================================================================

.libPaths("/home/alexander/R_libs")

library(ggplot2)
library(dplyr)
library(tidyr)
library(cowplot)

OUTPUT_ROOT <- "analysis_outputs_r"
IMG_DIR     <- "mypaper/Img"

COL_MATLAB <- "#1f4e79"   # dark blue
COL_MNE    <- "#d95f02"   # orange
COL_BG     <- "#f8f8f8"   # light background

#' Publication theme for the step-example panels
theme_pub <- function() {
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

#' Build a single panel of the 2x2 grid
#'
#' @param step       Integer pipeline step (1-15)
#' @param title_text Character string for the panel title
#' @return ggplot object
make_step_panel <- function(step, title_text) {
  prefix <- sprintf("step_%02d", step)
  gmfa_path <- file.path(OUTPUT_ROOT, "cumulative", prefix, paste0(prefix, "_gmfa.csv"))
  topo_path <- file.path(OUTPUT_ROOT, "cumulative", prefix, paste0(prefix, "_topography.csv"))

  if (!file.exists(gmfa_path) || !file.exists(topo_path)) return(NULL)

  gmfa <- read.csv(gmfa_path)
  topo <- read.csv(topo_path)
  mean_r <- mean(topo$mean_r, na.rm = TRUE)

  # Convert wide to long format for overlaid line plot
  gmfa_long <- gmfa %>%
    select(time_ms, mean_gmfa_source, mean_gmfa_target) %>%
    pivot_longer(cols = c(mean_gmfa_source, mean_gmfa_target),
                 names_to = "pipeline", values_to = "gmfa")
  gmfa_long$pipeline <- factor(gmfa_long$pipeline,
                               levels = c("mean_gmfa_source", "mean_gmfa_target"),
                               labels = c("MATLAB TESA", "MNE-TESA"))

  # Compute point-wise min/max for the divergence ribbon
  diff_df <- gmfa %>%
    mutate(
      diff = mean_gmfa_source - mean_gmfa_target,
      ymax = pmax(mean_gmfa_source, mean_gmfa_target),
      ymin = pmin(mean_gmfa_source, mean_gmfa_target)
    )

  ggplot() +
    # Red ribbon fills the gap between the two curves
    geom_ribbon(data = diff_df, aes(x = time_ms, ymin = ymin, ymax = ymax),
                fill = "#e41a1c", alpha = 0.12) +
    # Overlaid lines: solid blue (MATLAB) + dashed orange (MNE)
    geom_line(data = gmfa_long,
              aes(x = time_ms, y = gmfa, colour = pipeline, linetype = pipeline),
              linewidth = 0.9, alpha = 0.85) +
    # Mean Pearson r annotation (top-right corner)
    annotate("text", x = Inf, y = Inf,
             label = sprintf("mean r = %.4f", mean_r),
             hjust = 1.15, vjust = 1.6, size = 3.8, fontface = "bold",
             colour = "#333333") +
    scale_colour_manual(values = c("MATLAB TESA" = COL_MATLAB, "MNE-TESA" = COL_MNE)) +
    scale_linetype_manual(values = c("MATLAB TESA" = "solid", "MNE-TESA" = "dashed")) +
    labs(title = title_text, x = "Time (ms)", y = "GMFA (\u00B5V)") +
    theme_pub()
}

# ---------------------------------------------------------------------------
# Build the four panels
# ---------------------------------------------------------------------------
p_s3  <- make_step_panel(3,  "Step 3: Cubic spline (near-perfect agreement)")
p_s7  <- make_step_panel(7,  "Step 7: ICA 1, first visible divergence")
p_s12 <- make_step_panel(12, "Step 12: ICA 2, large accumulated divergence")
p_s15 <- make_step_panel(15, "Step 15: End-result")

if (!is.null(p_s3) && !is.null(p_s7) && !is.null(p_s12) && !is.null(p_s15)) {

  # Arrange panels in a 2x2 grid with aligned axes
  p_examples <- plot_grid(p_s3, p_s7, p_s12, p_s15, ncol = 2, align = "hv")

  # -------------------------------------------------------------------------
  # Shared legend (extracted from a dummy plot to avoid repeating in panels)
  # -------------------------------------------------------------------------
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
    theme(
      legend.position   = "bottom",
      legend.title      = element_blank(),
      legend.text       = element_text(size = 11),
      legend.key.size   = unit(1, "cm")
    ) +
    guides(colour = guide_legend(override.aes = list(linewidth = 1.2))) +
    labs(colour = "Pipeline", linetype = "Pipeline")

  legend_only <- cowplot::get_legend(p_legend)

  # Combine grid + legend with 92:8 height ratio
  p_final <- plot_grid(p_examples, legend_only, ncol = 1, rel_heights = c(1, 0.08))

  ggsave(file.path(IMG_DIR, "r_step_examples.png"), plot = p_final,
         width = 12, height = 9.5, dpi = 300, bg = "white")
  cat("Figure saved to", file.path(IMG_DIR, "r_step_examples.png"), "\n")
}
