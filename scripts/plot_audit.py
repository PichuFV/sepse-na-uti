"""Create English audit figures from generated summaries, without reading raw data.

Run after audit_data.py: python scripts/plot_audit.py
Outputs PNG and SVG files under reports/figures by default.
"""

from __future__ import annotations

import argparse
import atexit
import csv
import json
import os
from pathlib import Path
import tempfile

# Keep Matplotlib's disposable font cache out of the user's home directory.
if "MPLCONFIGDIR" not in os.environ:
    _font_cache = tempfile.TemporaryDirectory(prefix="sepsis-plot-")
    os.environ["MPLCONFIGDIR"] = _font_cache.name
    atexit.register(_font_cache.cleanup)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter
import numpy as np


NAVY = "#203E60"
TEAL = "#16817E"
INK = "#172A3B"
MUTED = "#51616D"
GRID = "#DDE5EA"
COLORS = (NAVY, TEAL)


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save(fig, output, stem):
    for extension in ("png", "svg"):
        path = output / f"{stem}.{extension}"
        fig.savefig(path, dpi=180, facecolor="white", bbox_inches="tight")
        print(path)
    plt.close(fig)


def clean_axis(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="both", length=0, pad=8)
    ax.set_axisbelow(True)


def prevalence(summary, output):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 5.9))
    fig.subplots_adjust(left=0.075, right=0.975, top=0.73, bottom=0.22, wspace=0.27)
    fig.text(0.055, 0.94, "Label prevalence depends on the unit counted", fontsize=22, weight="bold", color=INK)
    fig.text(0.055, 0.875, "All local records, including all recorded hours", fontsize=13, color=MUTED)
    configs = [
        ("Patient records ever label-positive", "ever_positive_patients", "patients"),
        ("Hourly rows with a positive label", "positive_hours", "hours"),
    ]
    for ax, (title, numerator, denominator) in zip(axes, configs):
        groups = [summary["by_source"][s] for s in ("A", "B")]
        percentages = [100 * g[numerator] / g[denominator] for g in groups]
        bars = ax.bar([0, 1], percentages, color=COLORS, width=0.52)
        maximum = max(percentages)
        ax.set_ylim(0, maximum * 1.42)
        ax.set_xticks([0, 1], ["Source A", "Source B"])
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=1 if denominator == "hours" else 0))
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=18)
        ax.grid(axis="y", color=GRID, linewidth=0.7)
        clean_axis(ax)
        for bar, percentage, g in zip(bars, percentages, groups):
            ax.text(bar.get_x() + bar.get_width() / 2, percentage + maximum * 0.05,
                    f"{percentage:.2f}%", ha="center", fontsize=17, weight="bold", color=INK)
            ax.text(bar.get_x() + bar.get_width() / 2, percentage + maximum * 0.17,
                    f"{g[numerator]:,} / {g[denominator]:,}", ha="center", fontsize=10, color=MUTED)
    fig.text(0.055, 0.09, "Patient denominator: one file per record. Hourly denominator: one data row per hour.", fontsize=10.5, color=MUTED)
    fig.text(0.055, 0.045, "A positive challenge label is an early labeling reference; it is not the clinical onset time.", fontsize=10.5, color=MUTED)
    save(fig, output, "label_prevalence")


def indexed(rows, status_column):
    groups = {}
    for row in rows:
        if row["source"] in ("A", "B") and row[status_column] == "all":
            key = (row["source"], row["variable"])
            if key in groups:
                raise ValueError(f"Duplicate summary row: {key}")
            groups[key] = row
    return groups


def missingness(summary, rows, output):
    variables = summary["columns"][:34]
    groups = indexed(rows, "ever_positive_status")
    values = np.array([[100 * float(groups[(source, v)]["missing_hour_fraction"])
                        for source in ("A", "B")] for v in variables])
    fig, ax = plt.subplots(figsize=(7.8, 13.8))
    fig.subplots_adjust(left=0.285, right=0.78, bottom=0.1, top=0.865)
    cmap = LinearSegmentedColormap.from_list("missingness", ["#F0F6FA", "#8FB6CD", NAVY])
    image = ax.imshow(values, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks([0, 1], ["Source A", "Source B"])
    ax.xaxis.tick_top()
    ax.tick_params(top=False, bottom=False, left=False, labelsize=11, pad=9)
    ax.set_yticks(np.arange(len(variables)), variables)
    for spine in ax.spines.values():
        spine.set_visible(False)
    for i in range(len(variables)):
        for j in range(2):
            ax.text(j, i, f"{values[i, j]:.1f}%", ha="center", va="center", fontsize=10.5,
                    color="white" if values[i, j] > 67 else INK)
    ax.axhline(7.5, color="white", linewidth=5)
    ax.text(1.7, 3.5, "Vital\nsigns", ha="left", va="center", fontsize=11, color=MUTED)
    ax.text(1.7, 20.5, "Laboratory\nvariables", ha="left", va="center", fontsize=11, color=MUTED)
    fig.text(0.055, 0.955, "Missing measurements across all hours", fontsize=20, weight="bold", color=INK)
    fig.text(0.055, 0.918, "Percentage of hourly cells recorded as NaN", fontsize=12, color=MUTED)
    cax = fig.add_axes([0.285, 0.066, 0.495, 0.012])
    colorbar = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=[0, 25, 50, 75, 100])
    colorbar.ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    colorbar.ax.tick_params(length=0, labelsize=9)
    colorbar.outline.set_visible(False)
    a, b = (summary["by_source"][s]["hours"] for s in ("A", "B"))
    fig.text(0.055, 0.025, f"Denominators: A = {a:,} hourly rows; B = {b:,}. No imputation or value filtering.", fontsize=9, color=MUTED)
    save(fig, output, "hourly_missingness")


def baseline_coverage(summary, rows, output):
    variables = summary["columns"][:34]
    groups = indexed(rows, "ever_positive_status")
    fig, ax = plt.subplots(figsize=(11.3, 14.8))
    fig.subplots_adjust(left=0.19, right=0.965, top=0.825, bottom=0.12)
    y = np.arange(len(variables))
    for source, color, offset in zip(("A", "B"), COLORS, (-0.19, 0.19)):
        percentages = [100 * float(groups[(source, v)]["patient_finite_coverage_fraction"]) for v in variables]
        count = int(groups[(source, variables[0])]["patients_denominator"])
        ax.barh(y + offset, percentages, height=0.34, color=color, label=f"Source {source} (n = {count:,})")
        for position, value in zip(y + offset, percentages):
            ax.text(value + 0.8, position, f"{value:.0f}%", va="center", fontsize=8.2, color=color)
    ax.set_yticks(y, variables)
    ax.invert_yaxis()
    ax.set_ylim(len(variables) - 0.4, -0.7)
    ax.set_xlim(0, 108)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.set_xlabel("Patient records with at least one finite measurement in hours 1–24", labelpad=12, fontsize=11)
    ax.grid(axis="x", color=GRID, linewidth=0.7)
    ax.axvline(70, color="#9D7131", linestyle=(0, (4, 4)), linewidth=1.5, zorder=1)
    ax.axhline(7.5, color=GRID, linewidth=1.2)
    clean_axis(ax)
    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, loc="center left", bbox_to_anchor=(0.19, 0.855), ncol=2, fontsize=10.5)
    fig.text(0.055, 0.955, "First-day measurement coverage", fontsize=22, weight="bold", color=INK)
    fig.text(0.055, 0.918, "Records with observed ICU hours 1–24 and no positive label during that window", fontsize=12, color=MUTED)
    fig.text(0.055, 0.887, "The dashed line marks a proposed 70% patient-coverage threshold in each source", fontsize=11, color="#856126")
    fig.text(0.055, 0.05, "Coverage counts any observed measurement during the baseline window, not 24 complete hourly values.", fontsize=10, color=MUTED)
    fig.text(0.055, 0.025, "These full-cohort summaries inform feasibility. Final feature selection will use discovery patients only.", fontsize=10, color=MUTED)
    save(fig, output, "baseline_patient_coverage")


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, default=root / "reports" / "audit")
    parser.add_argument("--output-dir", type=Path, default=root / "reports" / "figures")
    args = parser.parse_args()
    summary = json.loads((args.audit_dir / "summary.json").read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": INK,
                         "svg.fonttype": "none", "savefig.transparent": False})
    prevalence(summary, args.output_dir)
    missingness(summary, csv_rows(args.audit_dir / "variable_summary.csv"), args.output_dir)
    baseline_coverage(summary, csv_rows(args.audit_dir / "first24_variable_coverage.csv"), args.output_dir)


if __name__ == "__main__":
    main()
