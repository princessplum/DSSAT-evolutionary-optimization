"""Make slide-sized application-count versus yield and yield-per-N figures.

Reads a completed maize_multiyear.py threshold experiment; never runs DSSAT.
Usage: python plot_threshold_slides.py --experiment-dir output/multiyear/threshold_35yr
"""

import argparse
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

COLORS = ["#087e8b", "#db6a35", "#6256a8", "#a13b67", "#607e32"]
MARKERS = ["o", "^", "s", "D", "v"]


def read_experiment(root):
    with (root / "threshold_summary.csv").open(newline="", encoding="utf-8-sig") as f:
        summary = list(csv.DictReader(f))
    if not summary:
        raise ValueError("No rows in threshold_summary.csv")
    groups = {}
    for selected in summary:
        pct, seed = float(selected["yield_loss_pct"]), int(selected["seed"])
        run_glob = (
            f"loss_{pct:g}pct/"
            f"optimize_threshold_loss{pct:g}pct_seed{seed}_*/candidate_results.csv"
        )
        matches = list(root.glob(run_glob))
        if len(matches) != 1:
            # Older experiments can refer to a run elsewhere on disk.
            fallback = Path(selected["run_directory"]) / "candidate_results.csv"
            if len(matches) > 1 or not fallback.is_file():
                raise FileNotFoundError(
                    f"Expected one candidate CSV for {pct:g}%, seed {seed}: {run_glob}"
                )
            source = fallback
        else:
            source = matches[0]
        with source.open(newline="", encoding="utf-8-sig") as f:
            candidates = list(csv.DictReader(f))
        parsed = []
        for row in candidates:
            if row.get("verification_rerun", "").lower() == "true":
                continue
            n = float(row["total_n"])
            y = float(row["mean_yield"])
            apps = int(row["num_applications"])
            if not (n > 0 and math.isfinite(n) and math.isfinite(y) and apps >= 1):
                raise ValueError(f"Invalid candidate in {source}")
            parsed.append((apps, y, y / n))
        if not parsed:
            raise ValueError(f"No candidates in {source}")
        key = (pct, seed)
        if key in groups:
            raise ValueError(f"Duplicate threshold/seed: {key}")
        groups[key] = {"rows": np.asarray(parsed), "selected": selected}
    return groups


def draw(root, dest):
    groups = read_experiment(root)
    dest.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.titlesize": 17,
            "axes.labelsize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
        }
    )
    for pct in sorted({key[0] for key in groups}):
        entries = [
            (seed, groups[(pct, seed)]) for p, seed in sorted(groups) if p == pct
        ]
        limits = [
            float(item["selected"]["required_mean_yield_kg_ha"]) for _, item in entries
        ]
        if max(limits) - min(limits) > 1e-4:
            raise ValueError(f"Seeds at {pct:g}% have different yield requirements")
        counts = np.concatenate([item["rows"][:, 0] for _, item in entries])
        npoints = sum(len(item["rows"]) for _, item in entries)
        for index, name, ylabel in (
            (1, "yield", "Mean grain yield (kg/ha)"),
            (2, "nue", "Mean yield / planned N (kg grain/kg N)"),
        ):
            if name == "nue":
                fig = plt.figure(figsize=(13.3, 7.4), facecolor="white")
                grid = fig.add_gridspec(
                    2,
                    1,
                    height_ratios=[1, 4],
                    hspace=0.035,
                    left=0.095,
                    right=0.975,
                    top=0.84,
                    bottom=0.16,
                )
                high = fig.add_subplot(grid[0])
                low = fig.add_subplot(grid[1], sharex=high)
                axes = [low, high]
                all_y = np.concatenate([item["rows"][:, index] for _, item in entries])
                split = max(90.0, math.ceil(float(np.percentile(all_y, 99)) / 10) * 10)
                if float(all_y.max()) <= split:
                    fig.delaxes(high)
                    low.set_position([0.095, 0.16, 0.88, 0.68])
                    axes = [low]
                else:
                    low.set_ylim(0, split)
                    high.set_ylim(split, float(all_y.max()) * 1.045)
                    high.spines["bottom"].set_visible(False)
                    low.spines["top"].set_visible(False)
                    high.tick_params(axis="x", bottom=False, labelbottom=False)
                    for ax, y0 in ((low, 1), (high, 0)):
                        ax.plot(
                            (-0.006, 0.006),
                            (y0 - 0.012, y0 + 0.012),
                            transform=ax.transAxes,
                            color="#333",
                            clip_on=False,
                            linewidth=1,
                        )
                        ax.plot(
                            (0.994, 1.006),
                            (y0 - 0.012, y0 + 0.012),
                            transform=ax.transAxes,
                            color="#333",
                            clip_on=False,
                            linewidth=1,
                        )
            else:
                fig, low = plt.subplots(figsize=(13.3, 7.4), facecolor="white")
                fig.subplots_adjust(left=0.095, right=0.975, top=0.84, bottom=0.16)
                axes = [low]
            for j, (seed, item) in enumerate(entries):
                rows = item["rows"]
                offset = (j - (len(entries) - 1) / 2) * min(
                    0.14, 0.65 / max(1, len(entries))
                )
                rng = np.random.default_rng(
                    int(seed) + (1000 if name == "yield" else 2000)
                )
                jitter = rng.uniform(-0.11, 0.11, len(rows))
                x = rows[:, 0] + offset + jitter
                color, marker = COLORS[j % len(COLORS)], MARKERS[j % len(MARKERS)]
                for ax in axes:
                    ax.scatter(
                        x,
                        rows[:, index],
                        s=12,
                        alpha=0.14,
                        color=color,
                        marker=marker,
                        linewidths=0,
                        rasterized=True,
                    )
                    # The median remains legible when hundreds of candidates overlap.
                    app_values = sorted(set(rows[:, 0].astype(int)))
                    mx = np.asarray(app_values, dtype=float) + offset
                    med = [np.median(rows[rows[:, 0] == a, index]) for a in app_values]
                    ax.scatter(
                        mx, med, s=65, marker="_", linewidths=2.7, color=color, zorder=5
                    )
                selected = item["selected"]
                app = int(selected["applications"])
                y = float(selected["mean_yield_kg_ha"])
                if name == "nue":
                    y /= float(selected["total_n_kg_ha"])
                for ax in axes:
                    ax.scatter(
                        [app + offset],
                        [y],
                        s=180,
                        marker="*",
                        color=color,
                        edgecolors="#18262d",
                        linewidths=0.8,
                        zorder=7,
                    )
            if name == "yield":
                low.axhline(
                    limits[0],
                    color="#18262d",
                    linewidth=1.7,
                    linestyle=(0, (5, 4)),
                    label="Required mean yield",
                )
                all_y = np.concatenate([item["rows"][:, index] for _, item in entries])
                spread = max(1.0, float(all_y.max() - all_y.min()))
                low.set_ylim(
                    max(0, float(all_y.min()) - 0.09 * spread),
                    float(all_y.max()) + 0.09 * spread,
                )
            for ax in axes:
                ax.set_xlim(int(counts.min()) - 0.55, int(counts.max()) + 0.55)
                ax.set_xticks(range(int(counts.min()), int(counts.max()) + 1))
                ax.grid(axis="y", color="#d6dde1", alpha=0.7, linewidth=0.8)
                ax.set_axisbelow(True)
                ax.spines["right"].set_visible(False)
                if ax is low:
                    ax.set_xlabel("Number of fertilizer applications", labelpad=7)
            label = "Yield per planned N" if name == "nue" else "Mean grain yield"
            fig.suptitle(
                f"{pct:g}% allowed yield loss  |  {label}",
                x=0.095,
                ha="left",
                y=0.965,
                fontsize=19,
            )
            low.set_ylabel(ylabel)
            legends = [
                Line2D(
                    [],
                    [],
                    marker=MARKERS[j % len(MARKERS)],
                    color=COLORS[j % len(COLORS)],
                    linestyle="none",
                    markersize=8,
                    label=f"Seed {seed}",
                )
                for j, (seed, _) in enumerate(entries)
            ]
            legends += [
                Line2D(
                    [],
                    [],
                    marker="_",
                    color="#29333a",
                    linestyle="none",
                    markersize=14,
                    markeredgewidth=3,
                    label="Candidate median",
                ),
                Line2D(
                    [],
                    [],
                    marker="*",
                    markerfacecolor="white",
                    markeredgecolor="#29333a",
                    color="none",
                    linestyle="none",
                    markersize=12,
                    label="Selected schedule",
                ),
            ]
            if name == "yield":
                legends.append(
                    Line2D(
                        [],
                        [],
                        color="#18262d",
                        linestyle="--",
                        label="Yield requirement",
                    )
                )
            fig.legend(
                handles=legends,
                loc="upper right",
                bbox_to_anchor=(0.975, 0.915),
                ncol=len(legends),
                fontsize=10,
                frameon=False,
                columnspacing=1.4,
            )
            if name == "nue":
                note = (
                    "Each faint dot is an evaluated schedule; bars show medians. The split axis keeps high ratios visible. "
                    "Total N differs across candidates. This ratio is not fertilizer-N recovery."
                )
            else:
                note = (
                    "Each faint dot is an evaluated schedule; bars show medians. "
                    "Dashed line is the shared mean-yield requirement. Total N differs across candidates."
                )
            fig.text(
                0.095,
                0.055,
                f"{len(entries)} seeds · {npoints:,} candidate evaluations. {note}",
                color="#45545c",
                fontsize=10,
                ha="left",
                wrap=True,
            )
            path = dest / f"loss{pct:g}_combined_{name}_slides.png"
            fig.savefig(path, dpi=200, facecolor="white")
            plt.close(fig)
            print(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    draw(
        args.experiment_dir.resolve(),
        (
            args.output_dir.resolve()
            if args.output_dir
            else args.experiment_dir.resolve() / "meeting_plots"
        ),
    )
