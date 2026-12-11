"""Draw the worked example in the README using Matplotlib."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Polygon


INK = "#202B39"
MUTED = "#4C5868"
RULE = "#D2D9E2"
BLUE = "#225D8B"
PALE_BLUE = "#E7F0F8"
EXAMPLE_PUBLISHED = (10, 8, 12, 9)
EXAMPLE_POPULATION = (100_000, 100_000, 100_000, 100_000, 25_000, 50_000)
EXAMPLE_TOTAL = 44


def gini(rates):
    differences = sum(abs(a - b) for a in rates for b in rates)
    return differences / (2 * len(rates) * sum(rates))


def draw_areas(fig):
    ax = fig.add_axes([0.741, 0.788, 0.231, 0.195], aspect="equal", xlim=(0, 6.65), ylim=(0, 2.8))
    ax.set_axis_off()
    # Six fictional areas arranged along a Japan-like island arc.
    tiles = (
        ([(5.21, 1.95), (5.24, 2.64), (5.77, 2.77), (6.22, 2.40), (6.55, 2.31),
          (6.22, 1.96), (5.56, 1.77)], (5.88, 2.30)),
        ([(4.72, 1.40), (5.02, 1.86), (5.21, 1.78), (5.53, 1.63), (5.44, 1.15),
          (5.12, 0.96)], (5.17, 1.44)),
        ([(3.66, 0.91), (4.14, 1.27), (4.72, 1.40), (5.12, 0.96), (4.76, 0.64),
          (4.19, 0.50)], (4.42, 0.94)),
        ([(2.61, 0.60), (3.07, 0.84), (3.66, 0.91), (4.19, 0.50), (3.53, 0.24),
          (2.97, 0.21)], (3.41, 0.57)),
        ([(1.35, 0.46), (1.91, 0.66), (2.61, 0.60), (2.97, 0.21), (2.25, 0.09),
          (1.68, 0.13)], (2.12, 0.37)),
        ([(0.14, 0.55), (0.73, 0.71), (1.17, 0.47), (1.27, 0.18), (0.98, 0.04),
          (0.36, 0.13)], (0.72, 0.36)),
    )
    for label, (vertices, center) in zip("ABCDEF", tiles):
        suppressed = label in "EF"
        ax.add_patch(Polygon(vertices, facecolor=BLUE if suppressed else PALE_BLUE,
                             edgecolor="white", linewidth=0.6))
        ax.text(*center, label, ha="center", va="center", fontsize=5.5,
                color="white" if suppressed else INK, weight="bold")


def configure_plotting():
    font_dir = Path("/System/Library/Fonts/Supplemental")
    for filename in ("Arial.ttf", "Arial Bold.ttf"):
        font_path = font_dir / filename
        if font_path.is_file():
            font_manager.fontManager.addfont(font_path)
    plt.rcParams.update({"font.family": "Arial", "font.size": 7.5, "text.color": INK})


def main():
    total = EXAMPLE_TOTAL
    populations = EXAMPLE_POPULATION
    published = EXAMPLE_PUBLISHED
    remaining = total - sum(published)
    splits = [(count_e, remaining - count_e) for count_e in range(1, remaining)]
    values = [
        gini([count / pop * 100_000 for count, pop in zip(published + split, populations)])
        for split in splits
    ]
    lower, upper = min(values), max(values)
    configure_plotting()

    fig = plt.figure(figsize=(145 / 25.4, 58 / 25.4), facecolor="white")
    fig.text(0.028, 0.902, "Figure 1. Gini from suppressed tabular data", fontsize=12, weight="bold")
    fig.text(0.028, 0.825, "Six fictional areas. Counts of 1–5 are suppressed.", color=MUTED)
    draw_areas(fig)
    fig.add_artist(plt.Line2D([0.028, 0.972], [0.779, 0.779], color=RULE, linewidth=0.65))

    source = fig.add_axes([0.028, 0.078, 0.31, 0.65], xlim=(0, 1), ylim=(0, 1))
    cases = fig.add_axes([0.373, 0.078, 0.27, 0.65], xlim=(0, 1), ylim=(0, 1))
    result = fig.add_axes([0.680, 0.078, 0.292, 0.65], xlim=(0, 1), ylim=(0, 1))
    for ax in (source, cases, result):
        ax.set_axis_off()

    source.text(0, 1, "1  Published counts", fontsize=9, weight="bold", va="top")
    cases.text(0, 1, "2  Possible cases", fontsize=9, weight="bold", va="top")
    result.text(0, 1, "3  Gini by case", fontsize=9, weight="bold", va="top")

    for x, label in zip((0, 0.57, 0.97), ("Area", "Population", "Count")):
        source.text(x, 0.76, label, color=MUTED, ha="left" if x == 0 else "right")
    source.hlines(0.72, 0, 1, color=RULE, linewidth=0.65)
    rows = (0.63, 0.51, 0.39, 0.27)
    source_rows = (0.654, 0.573, 0.492, 0.411, 0.330, 0.249)
    for region, population, count, y in zip("ABCDEF", populations, (*published, None, None), source_rows):
        source.text(0, y, region, va="center")
        source.text(0.57, y, f"{population:,}", ha="right", va="center")
        source.text(0.97, y, str(count) if count is not None else "Suppressed",
                    color=INK if count is not None else BLUE, ha="right", va="center")
    source.hlines(0.20, 0, 1, color=RULE, linewidth=0.65)
    source.text(0, 0.135, "National total", weight="bold", va="center")
    source.text(0.97, 0.135, str(total), weight="bold", ha="right", va="center")
    source.text(0, 0.025, f"{total} − (10 + 8 + 12 + 9) = {remaining}", weight="bold", va="center")
    source.text(0, -0.065, "Count in suppressed cells", color=MUTED, fontsize=6.5, va="center")

    for x, label in zip((0, 0.55, 0.85), ("Case", "E count", "F count")):
        cases.text(x, 0.76, label, color=MUTED, ha="left" if x == 0 else "center")
    cases.hlines(0.72, 0, 1, color=RULE, linewidth=0.65)
    for index, ((count_e, count_f), y) in enumerate(zip(splits, rows), start=1):
        cases.text(0, y, str(index), va="center")
        cases.text(0.55, y, str(count_e), ha="center", va="center", color=BLUE)
        cases.text(0.85, y, str(count_f), ha="center", va="center", color=BLUE)
    cases.hlines(0.20, 0, 1, color=RULE, linewidth=0.65)
    cases.text(0, 0.085, "E + F = 5", weight="bold", va="center")
    cases.text(0, -0.025, "Rate = count ÷ population", color=MUTED, fontsize=6.5, va="center")

    plot_left, plot_width, plot_limit = 0.02, 0.74, 0.26
    result.text(0.99, 0.76, "Gini", color=MUTED, ha="right")
    result.hlines(0.72, 0, 1, color=RULE, linewidth=0.65)
    for value, y in zip(values, rows):
        x = plot_left + plot_width * value / plot_limit
        endpoint = value in (lower, upper)
        result.hlines(y, plot_left, x, color=PALE_BLUE, linewidth=2.5)
        result.scatter(x, y, s=16, facecolors=BLUE if endpoint else "white",
                       edgecolors=BLUE, linewidth=0.9, zorder=3)
        result.text(0.99, y, f"{value:.3f}", ha="right", va="center",
                    weight="bold" if endpoint else "normal", color=BLUE if endpoint else INK)
    result.hlines(0.20, 0, 1, color=RULE, linewidth=0.65)
    x_min, x_max = [plot_left + plot_width * bound / plot_limit for bound in (lower, upper)]
    result.hlines(0.115, x_min, x_max, color=BLUE, linewidth=1.05)
    result.vlines((x_min, x_max), 0.087, 0.143, color=BLUE, linewidth=1.05)
    result.text(0, -0.025, f"Bounds  {lower:.3f}–{upper:.3f}", color=BLUE, weight="bold", va="center")

    for left, right in ((0.341, 0.370), (0.647, 0.676)):
        source.annotate("", xy=(right, 0.403), xytext=(left, 0.403), xycoords=fig.transFigure,
                        arrowprops={"arrowstyle": "->", "color": MUTED, "lw": 0.95})

    target = Path(__file__).with_name("suppressed-rate-bounds.png")
    fig.savefig(target, dpi=300, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
