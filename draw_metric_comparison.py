"""Show four measures for the same four cases of suppressed counts."""

from pathlib import Path

import numpy as np

from figures.draw_suppressed_rate_bounds import (
    BLUE,
    EXAMPLE_POPULATION,
    EXAMPLE_PUBLISHED,
    EXAMPLE_TOTAL,
    INK,
    MUTED,
    PALE_BLUE,
    RULE,
    configure_plotting,
    plt,
)
from suppressed_table_bounds import rate_metrics


def main():
    remaining = EXAMPLE_TOTAL - sum(EXAMPLE_PUBLISHED)
    splits = [(count, remaining - count) for count in range(1, remaining)]
    counts = np.array([EXAMPLE_PUBLISHED + split for split in splits])
    metrics = rate_metrics(counts / np.array(EXAMPLE_POPULATION))

    configure_plotting()
    fig = plt.figure(figsize=(145 / 25.4, 94 / 25.4), facecolor="white")
    fig.text(
        0.028,
        0.94,
        "Figure 2. The same cases for four measures",
        fontsize=12,
        weight="bold",
    )
    fig.text(
        0.028,
        0.89,
        "Each pair (E, F) sums to 5. Each panel has its own scale.",
        color=MUTED,
    )
    fig.add_artist(
        plt.Line2D([0.028, 0.972], [0.856, 0.856], color=RULE, linewidth=0.65)
    )

    panels = {
        "gini": ("Gini coefficient", (0, 0.30), 3),
        "p90_p10": ("P90/P10", (1, 3.2), 2),
        "cv": ("Coefficient of variation", (0, 0.55), 3),
        "s80_s20": ("Upper-to-lower quintile ratio", (1, 9), 2),
    }
    for (measure, (title, (left, right), digits)), (x0, y0) in zip(
        panels.items(), [(0.028, 0.485), (0.525, 0.485), (0.028, 0.095), (0.525, 0.095)]
    ):
        ax = fig.add_axes([x0, y0, 0.447, 0.326], xlim=(0, 1), ylim=(0, 1))
        ax.set_axis_off()
        ax.text(0, 1, title, fontsize=9, weight="bold", va="top")
        ax.hlines(0.82, 0, 1, color=RULE, linewidth=0.65)
        values = metrics[measure]
        lower, upper = values.min(), values.max()
        positions = 0.24 + 0.60 * (values - left) / (right - left)
        for (count_e, count_f), value, x, y in zip(
            splits, values, positions, (0.72, 0.57, 0.42, 0.27)
        ):
            endpoint = value in (lower, upper)
            ax.text(0, y, f"({count_e}, {count_f})", va="center", color=MUTED)
            ax.hlines(y, 0.24, x, color=PALE_BLUE, linewidth=2.6)
            ax.scatter(
                x,
                y,
                s=18,
                facecolors=BLUE if endpoint else "white",
                edgecolors=BLUE,
                linewidth=0.85,
                zorder=3,
            )
            ax.text(
                1,
                y,
                f"{value:.{digits}f}",
                ha="right",
                va="center",
                color=BLUE if endpoint else INK,
                weight="bold" if endpoint else "normal",
            )
        ax.hlines(0.15, 0, 1, color=RULE, linewidth=0.65)
        ax.text(
            0,
            0.025,
            f"Bounds  {lower:.{digits}f}–{upper:.{digits}f}",
            color=BLUE,
            weight="bold",
        )

    fig.savefig(Path(__file__).with_name("figures") / "metric-comparison.png", dpi=300)
    plt.close(fig)


if __name__ == "__main__":
    main()
