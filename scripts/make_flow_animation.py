"""Animate selected dependencies in the serial, SIP, and PAMI simplex flows."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
from PIL import Image

BACKGROUND = "#101c2b"
PANEL = "#17283c"
OUTLINE = "#425a72"
TEXT = "#ecf4ff"
MUTED = "#b6c8d9"
ACCENTS = ("#76d9ff", "#ffbc73", "#85e0b1")
MODES = ("HSOL", "SIP", "PAMI")
SUBTITLES = (
    "Serial dual revised simplex",
    "Parallel work within one pivot",
    "Parallel work across a group of pivots",
)
STEPS = (
    (
        ("Choose a leaving row", "Select a basic variable that violates its bounds."),
        ("Find the entering variable", "A transpose solve provides the pivot row. The ratio test selects the entering variable."),
        ("Compute the forward solves", "Apply the current basis factors to obtain the vectors needed for the pivot."),
        ("Complete one pivot", "Update the solution and basis factors before starting the next iteration."),
    ),
    (
        ("Start one pivot", "Choose the leaving row and perform the transpose basis solve."),
        ("Overlap pricing with the weight solve", "Pricing and the ratio test can proceed while another task computes the weight vector."),
        ("Overlap the remaining pivot tasks", "The column solve and the dual update can proceed while the weight solve runs."),
        ("Finish the pivot", "The inputs come together for the solution and basis updates."),
    ),
    (
        ("Select a batch of candidates", "Choose several promising leaving rows from the current basis."),
        ("Compute candidate rows in parallel", "Independent transpose basis solves prepare several candidate pivot rows."),
        ("Accept pivots in order", "Each minor pivot changes the data used to evaluate later candidates."),
        ("Group the forward solves", "The accepted pivots supply a batch of forward solves for the major update."),
        ("Update the basis factors", "Apply the accepted pivots through a collective basis update."),
    ),
)


def text(ax, x, y, value, *, size=11, color=TEXT, weight="normal", align="left"):
    ax.text(x, y, value, fontsize=size, color=color, weight=weight,
            ha=align, va="center", zorder=5)


def box(ax, x, y, w, h, title, accent, active=False, detail=None):
    fill = "#243e51" if active else PANEL
    border = accent if active else OUTLINE
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.012",
                                facecolor=fill, edgecolor=border, linewidth=1.6 if active else 1))
    text(ax, x + w / 2, y + h * (.62 if detail else .5), title,
         size=10.5, color=TEXT, weight="bold", align="center")
    if detail:
        text(ax, x + w / 2, y + h * .26, detail, size=8.5, color=MUTED, align="center")


def arrow(ax, start, end, accent, active):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=11,
                                linewidth=1.5, color=accent if active else OUTLINE,
                                shrinkA=1, shrinkB=2, zorder=2))


def linear_flow(ax, labels, details, current, accent):
    n = len(labels)
    left, gap = .065, .029
    width = (1 - 2 * left - (n - 1) * gap) / n
    y, height = .45, .22
    for i, (name, detail) in enumerate(zip(labels, details)):
        x = left + i * (width + gap)
        box(ax, x, y, width, height, name, accent, i == current, detail)
        if i < n - 1:
            arrow(ax, (x + width, y + height / 2),
                  (x + width + gap, y + height / 2), accent, i + 1 == current)


def sip_flow(ax, current, accent):
    box(ax, .065, .469, .172, .168, "Choose row\nBTRAN", accent, current == 0)
    box(ax, .282, .602, .436, .127, "Forward solve for the weight update",
        accent, current in (1, 2))
    box(ax, .282, .38, .192, .132, "Price and\nchoose column", accent, current == 1)
    box(ax, .52, .38, .198, .132, "Column solve\nand dual update", accent, current == 2)
    box(ax, .763, .469, .172, .168, "Update solution\nand basis", accent, current == 3)
    arrow(ax, (.237, .586), (.282, .664), accent, current == 1)
    arrow(ax, (.237, .525), (.282, .445), accent, current == 1)
    arrow(ax, (.474, .445), (.52, .445), accent, current == 2)
    arrow(ax, (.718, .664), (.763, .586), accent, current == 3)
    arrow(ax, (.718, .445), (.763, .525), accent, current == 3)


def draw(mode, step, fraction):
    accent = ACCENTS[mode]
    figure, ax = plt.subplots(figsize=(10, 4.25), dpi=90, facecolor=BACKGROUND)
    figure.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    text(ax, .065, .923, "Inside the dual simplex iteration", size=21, weight="bold")
    for index, name in enumerate(MODES):
        x = .065 + index * .103
        box(ax, x, .785, .086, .076, name, ACCENTS[index], mode == index)
    text(ax, .935, .823, SUBTITLES[mode], size=11, color=accent, weight="bold", align="right")

    if mode == 0:
        linear_flow(ax, ("Choose\nleaving row", "BTRAN and\nratio test", "Forward\nsolves", "Update solution\nand basis"),
                     ("Row selection", "Entering column", "Pivot vectors", "One pivot"), step, accent)
    elif mode == 1:
        sip_flow(ax, step, accent)
    else:
        linear_flow(ax, ("Select\ncandidates", "Batch\nBTRAN", "Minor\npivots", "Batch\nFTRAN", "Update\nbasis factors"),
                     ("Leaving rows", "Parallel solves", "Ordered pivots", "Parallel solves", "Major update"), step, accent)

    title, explanation = STEPS[mode][step]
    ax.add_patch(FancyBboxPatch((.065, .142), .87, .157, boxstyle="round,pad=0,rounding_size=.014",
                                facecolor=PANEL, edgecolor=OUTLINE))
    text(ax, .085, .252, title, size=12, weight="bold")
    text(ax, .085, .19, explanation, color=MUTED, size=10)
    text(ax, .915, .252, f"{step + 1} / {len(STEPS[mode])}", size=10, color=accent, align="right")
    ax.plot([.065, .935], [.09, .09], color=OUTLINE, linewidth=3, solid_capstyle="round")
    x = .065 + .87 * (step + fraction) / len(STEPS[mode])
    ax.plot([.065, x], [.09, .09], color=accent, linewidth=3, solid_capstyle="round")
    text(ax, .065, .034, "Algorithm schematic", size=8.5, color=MUTED)
    text(ax, .935, .034, "BTRAN  Transpose basis solve     FTRAN  Forward basis solve",
         size=8.5, color=MUTED, align="right")
    figure.canvas.draw()
    image = Image.fromarray(np.asarray(figure.canvas.buffer_rgba())).convert("RGB")
    plt.close(figure)
    return image


def main():
    images, durations = [], []
    for mode, steps in enumerate(STEPS):
        for step in range(len(steps)):
            for fraction in (.12, .42, .72, 1):
                images.append(draw(mode, step, fraction))
                durations.append(750 if fraction == 1 else 160)
        durations[-1] += 1150
    palette_sheet = Image.new("RGB", (images[0].width, images[0].height * 3))
    for row, index in enumerate((0, len(STEPS[0]) * 4, (len(STEPS[0]) + len(STEPS[1])) * 4)):
        palette_sheet.paste(images[index], (0, row * images[0].height))
    palette = palette_sheet.quantize(colors=128)
    frames = [image.quantize(palette=palette, dither=Image.Dither.NONE) for image in images]
    path = Path(__file__).resolve().parents[1] / "figures" / "dual_simplex_flow.gif"
    path.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=durations,
                   optimize=True, loop=0)
    print(path)


if __name__ == "__main__":
    main()
