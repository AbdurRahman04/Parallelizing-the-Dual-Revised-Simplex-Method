"""Animate the published and recorded performance profiles on the 30 LPs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from archive_data import CONFIGURATIONS, D

BACKGROUND = "#101c2b"
PANEL = "#15273a"
GRID = "#30475d"
TEXT = "#ebf4ff"
MUTED = "#aabece"
COLORS = ["#76d9ff", "#ffbc73", "#85e0b1", "#d6a9ff"]
SOLVERS = ["HSOL", "PAMI 1", "PAMI 8", "SIP 8"]
STYLES = ["-", "--", "-.", ":"]
MAX_RATIO = 5


def performance_ratios(prefix):
    times = D[[prefix + key for key in CONFIGURATIONS]].to_numpy(float).T
    times[~np.isfinite(times) | (times <= 0)] = np.inf
    fastest = times.min(axis=0)
    return np.divide(times, fastest, out=np.full_like(times, np.inf), where=np.isfinite(fastest))


def counts(ratios, cutoffs):
    return (ratios[:, :, None] <= cutoffs).sum(axis=1)


def main():
    panels = (
        ("Published benchmark", performance_ratios("p_")),
        ("Recorded HSOL runs", performance_ratios("a_")),
    )
    total = len(D)
    figure, axes = plt.subplots(1, 2, figsize=(9.2, 4.3), dpi=92, facecolor=BACKGROUND, sharey=True)
    figure.subplots_adjust(left=.085, right=.965, bottom=.282, top=.742, wspace=.15)
    figure.text(.085, .94, "Parallel dual simplex benchmark", color=TEXT, fontsize=19, weight="bold")
    figure.text(.085, .87, f"Performance profiles across {total} linear programs", color=MUTED, fontsize=11)
    cutoff_label = figure.text(.965, .87, "", color="#ffe1a3", ha="right", fontsize=11, weight="bold")
    figure.text(.525, .114, "Time relative to the fastest solver on each problem",
                color=MUTED, ha="center", fontsize=10)
    figure.text(.525, .046, "Counts show problems solved within the moving time cutoff.",
                color=MUTED, ha="center", fontsize=9)
    axes[0].set_ylabel("Problems solved (%)", color=TEXT)
    animated = []

    for ax, (title, ratios) in zip(axes, panels):
        ax.set_facecolor(PANEL)
        ax.set_title(title, loc="left", color=TEXT, pad=10, weight="bold")
        ax.set(xlim=(1, MAX_RATIO), ylim=(0, 102), xticks=range(1, MAX_RATIO + 1),
               yticks=[0, 25, 50, 75, 100])
        ax.set_xticks(range(1, MAX_RATIO + 1), [f"{n}×" for n in range(1, MAX_RATIO + 1)])
        ax.tick_params(colors=MUTED, labelsize=9, length=0, pad=6)
        ax.grid(color=GRID, linewidth=.65, zorder=0)
        for spine in ax.spines.values():
            spine.set_visible(False)
        events = np.unique(np.r_[1, ratios[(ratios > 1) & (ratios < MAX_RATIO)], MAX_RATIO])
        profiles = counts(ratios, events) * 100 / total
        lines, labels = [], []
        for index, (name, color, style) in enumerate(zip(SOLVERS, COLORS, STYLES)):
            ax.step(events, profiles[index], where="post", color=color, linestyle=style,
                    alpha=.29, lw=1.6)
            line, = ax.step([], [], where="post", color=color, linestyle=style, lw=2.25)
            lines.append(line)
            labels.append(ax.text((index + .5) / len(SOLVERS), -.284, "", transform=ax.transAxes,
                                  ha="center", color=color, fontsize=9, weight="bold"))
        cursor = ax.axvline(1, color="#ffe1a3", lw=1, alpha=.8, zorder=4)
        animated.append((ratios, events, lines, labels, cursor))

    images = []
    for threshold in np.linspace(1, MAX_RATIO, 37):
        cutoff_label.set_text(f"Time cutoff  {threshold:.2f}×")
        for ratios, events, lines, labels, cursor in animated:
            x = np.unique(np.r_[events[events <= threshold], threshold])
            n = counts(ratios, x)
            for index, (line, label) in enumerate(zip(lines, labels)):
                line.set_data(x, n[index] * 100 / total)
                label.set_text(f"{SOLVERS[index]}\n{n[index, -1]}/{total}")
            cursor.set_xdata([threshold, threshold])
        figure.canvas.draw()
        image = Image.fromarray(np.asarray(figure.canvas.buffer_rgba())).convert("RGB")
        images.append(image)

    palette = images[-1].quantize(colors=128)
    frames = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    output = Path(__file__).resolve().parents[1] / "figures" / "solver_profiles.gif"
    output.parent.mkdir(parents=True, exist_ok=True)
    durations = [1100] + [130] * (len(frames) - 2) + [1900]
    frames[0].save(output, save_all=True, append_images=frames[1:], duration=durations,
                   optimize=True, loop=0)
    plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
