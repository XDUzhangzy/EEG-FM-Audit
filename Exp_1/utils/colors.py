"""Shared color definitions and preview utilities for Exp_1 visualizations."""

from __future__ import annotations

from pathlib import Path
import sys

# When this file is run by path, Python prepends utils/ to sys.path. That directory
# contains signal.py, which would otherwise shadow the standard-library signal module
# while Matplotlib imports subprocess.
if __name__ == "__main__":
    _UTILS_DIR = Path(__file__).resolve().parent
    sys.path[:] = [
        entry
        for entry in sys.path
        if Path(entry or ".").resolve() != _UTILS_DIR
    ]

# Original user-specified palette; keep the ID-to-color order stable.
COLORS = [
    "#1F77B4", "#FF7F0E", "#2CA02C", "#D62728", "#9467BD",
    "#8C564B", "#E377C2", "#7F7F7F", "#BCBD22", "#17BECF",
    "#8DD3C7", "#FFED6F", "#BEBADA", "#FB8072", "#56B4E9",
    "#FDB462", "#B3DE69", "#FCCDE5", "#BC80BD", "#CCEBC5",
    "#FBB4AE", "#B3CDE3", "#DECBE4", "#FED9A6", "#FFFFCC",
    "#E5D8BD", "#FDDAEC", "#F2F2F2", "#B3E2CD", "#FDCDAC",
    "#CBD5E8", "#F4CAE4", "#E6F5C9", "#FFF2AE", "#D6EAF8",
    "#D5F5E3", "#FADBD8", "#E8DAEF", "#FCF3CF", "#D4EFDF",
]

if len(COLORS) != 40 or len(set(COLORS)) != 40:
    raise RuntimeError("COLORS must contain exactly forty unique colors.")


def configure_plot_font() -> str:
    """Use a locally installed serif font without bundling a font file."""
    from matplotlib import font_manager, rcParams

    try:
        font_manager.findfont("Times New Roman", fallback_to_default=False)
        font_name = "Times New Roman"
    except ValueError:
        font_name = "DejaVu Serif"
    rcParams.update(
        {
            "font.family": font_name,
            "mathtext.fontset": "stix",
        }
    )
    return font_name


def visualize_colors(
    output_path: str | Path | None = None,
    *,
    show: bool = True,
):
    """Render the original 40-color palette at t-SNE alpha 0.75.

    Args:
        output_path: Optional image path to save the preview.
        show: Display the figure. Set False when calling from batch code.

    Returns:
        The Matplotlib figure, allowing callers to further customize it.
    """
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    configure_plot_font()
    figure, axes = plt.subplots(8, 5, figsize=(8, 12), constrained_layout=True)
    for index, (axis, color) in enumerate(zip(axes.flat, COLORS)):
        axis.add_patch(Rectangle((0, 0), 1, 1, facecolor=color, alpha=.75, edgecolor="#333333", linewidth=0.8))
        axis.text(
            0.5,
            1.08,
            f"{index + 1:02d}  {color}",
            transform=axis.transAxes,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="medium",
        )
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_aspect("equal")
        axis.axis("off")

    if output_path is not None:
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output, dpi=300, bbox_inches="tight")

    if show:
        backend = plt.get_backend().lower()
        if backend != "agg":
            plt.show()
    return figure


if __name__ == "__main__":
    preview_path = Path(__file__).resolve().parents[1] / "Results" / "draw" / "colors.png"
    visualize_colors(output_path=preview_path, show=True)
    print(f"Saved color-palette preview to: {preview_path}")
