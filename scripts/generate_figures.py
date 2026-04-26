"""Generate separated static comparison figures from existing benchmark outputs."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Any, Dict, List

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.patheffects as path_effects
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.offsetbox import AnnotationBbox, DrawingArea, OffsetImage
    from matplotlib.patches import FancyBboxPatch, Patch, PathPatch
    from matplotlib.path import Path as MplPath
    from matplotlib.ticker import FuncFormatter
except ImportError as exc:  # pragma: no cover - environment-dependent
    print(
        "Matplotlib is required to generate figures. Install it, then rerun this script.",
        file=sys.stderr,
    )
    raise SystemExit(1) from exc

from comparison_analysis import build_latest_comparison_analysis, write_latest_analysis_files


BACKGROUND = "#101A29"
PANEL = "#141F2E"
PANEL_ALT = "#152131"
TEXT = "#EAF0F7"
MUTED = "#A5B4C8"
GRID = "#D6E0EF"
BLUE = "#7F9EE8"
GOLD = "#C9B07F"
TEAL = "#8FBFB4"
ROSE = "#C98D86"
SLATE = "#94A5BA"
INVALID = "#5F6E82"
REFERENCE = "#D6E0EF"
MODEL_COLORS = [BLUE, GOLD, TEAL, ROSE, SLATE]
ANSWER_PRIMARY = "#76B5A6"
ANSWER_SECONDARY = "#D88F73"
BIAS_ANSWER_PRIMARY = "#8E7CFF"
BIAS_ANSWER_SECONDARY = "#E3C75F"
SIGNATURE = "Made by Enzo Charolois"
PERFORMANCE_SIGNATURE = "Concept by Enzo Charolois"
REPO_ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = REPO_ROOT
ROBOT_ASSET_PATH = ASSET_DIR / "robot-smiling.png"
LOGO_FILE_BY_MODEL = {
    "gemma3:4b": "gemma.png",
    "gemma3:1b": "gemma.png",
    "llama3.2:3b": "Meta_Platforms_Inc._logo_(cropped).svg.png",
    "llama3.2:1b": "Meta_Platforms_Inc._logo_(cropped).svg.png",
    "ministral-3:3b": "Mistral-AI-Icon-Logo-Vector.svg-.png",
    "qwen3:1.7b": "Qwen_logo.svg.png",
    "qwen3:0.6b": "Qwen_logo.svg.png",
}
PERFORMANCE_PUBLIC_EXCLUDED_MODELS = {"llama3.2:1b"}
PERFORMANCE_MARKER_COLORS = {
    "gemma3:4b": TEAL,
    "gemma3:1b": TEAL,
    "llama3.2:3b": BLUE,
    "llama3.2:1b": BLUE,
    "ministral-3:3b": ANSWER_SECONDARY,
    "qwen3:1.7b": ROSE,
    "qwen3:0.6b": ROSE,
}
LOGO_TARGET_PIXELS = {
    "gemma3:4b": 34,
    "gemma3:1b": 34,
    "llama3.2:3b": 43,
    "ministral-3:3b": 30,
    "qwen3:1.7b": 39,
    "qwen3:0.6b": 39,
}
PERFORMANCE_LABEL_PLACEMENT = {
    "gemma3:4b": {"dx": -2.8, "dy": -2.2, "ha": "right", "va": "top"},
    "gemma3:1b": {"dx": 1.6, "dy": 1.3, "ha": "left", "va": "bottom"},
    "llama3.2:3b": {"dx": 2.2, "dy": -1.9, "ha": "left", "va": "top"},
    "ministral-3:3b": {"dx": 1.7, "dy": -0.2, "ha": "left", "va": "center"},
    "qwen3:1.7b": {"dx": -2.2, "dy": 1.5, "ha": "right", "va": "bottom"},
    "qwen3:0.6b": {"dx": -1.6, "dy": 1.5, "ha": "right", "va": "bottom"},
}
PERFORMANCE_MAP_XLIM = (40, 85)
PERFORMANCE_MAP_YLIM = (68, 100)
PERFORMANCE_MAP_XTICKS = [40, 50, 60, 70, 80]
PERFORMANCE_MAP_YTICKS = [70, 80, 90, 100]
PERFORMANCE_MAP_X_GUIDE = 50
PERFORMANCE_MAP_Y_GUIDE = 80
PERFORMANCE_PANEL_XPAD = 0.055
PERFORMANCE_TREND_COLOR = "#D9E7F5"
PERFORMANCE_TREND_ALPHA = 0.16
LOGO_PADDING_RATIO_BY_MODEL = {
    "gemma3:4b": 0.08,
    "gemma3:1b": 0.08,
}
PERFORMANCE_LAYOUT = {
    "title": (0.035, 0.946),
    "legend": [0.315, 0.805, 0.38, 0.065],
    "ab_card": [0.030, 0.705, 0.190, 0.105],
    "yes_no_card": [0.790, 0.705, 0.185, 0.105],
    "ab_bias": [0.030, 0.185, 0.180, 0.455],
    "balance_guide": [0.215, 0.170, 0.040, 0.625],
    "yes_no_bias": [0.800, 0.205, 0.170, 0.405],
    "map": [0.260, 0.170, 0.505, 0.625],
    "robot": [0.895, 0.038, 0.050, 0.080],
}
OBSOLETE_FIGURES = [
    "benchmark_main_comparison.png",
    "benchmark_main_comparison.svg",
    "benchmark_answer_bias.png",
    "benchmark_answer_bias.svg",
    "benchmark_pair_coherence.png",
    "benchmark_pair_coherence.svg",
]


def parse_args(argv: List[str] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate separated comparison figures from existing benchmark outputs."
    )
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--output-dir", default="figures")
    parser.add_argument("--derived-dir", default="results/derived")
    parser.add_argument(
        "--figure",
        choices=("all", "performance-map"),
        default="all",
        help="Limit generation to one figure family.",
    )
    return parser.parse_args(argv)


def configure_matplotlib() -> None:
    available_fonts = {font.name for font in font_manager.fontManager.ttflist}
    font_family = [
        name
        for name in ("Aptos", "Segoe UI", "Arial", "DejaVu Sans")
        if name in available_fonts
    ]
    if not font_family:
        font_family = ["sans-serif"]

    plt.rcParams.update(
        {
            "font.family": font_family,
            "figure.facecolor": BACKGROUND,
            "axes.facecolor": PANEL,
            "axes.edgecolor": PANEL,
            "axes.labelcolor": MUTED,
            "axes.titlecolor": TEXT,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": TEXT,
            "axes.unicode_minus": False,
            "savefig.facecolor": BACKGROUND,
            "savefig.bbox": "tight",
        }
    )


def format_percent(value: float) -> str:
    return "{0:.0f}%".format(value * 100)


def save_figure(fig: plt.Figure, output_dir: Path, base_name: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / "{0}.png".format(base_name), dpi=240)
    fig.savefig(output_dir / "{0}.svg".format(base_name))
    plt.close(fig)


def add_title_block(fig: plt.Figure, title: str, subtitle: str) -> None:
    fig.text(0.06, 0.968, title, fontsize=20, fontweight="bold", color=TEXT)
    fig.text(0.06, 0.932, subtitle, fontsize=10.5, color=MUTED)


def add_footer(fig: plt.Figure, note: str) -> None:
    fig.text(0.06, 0.028, note, fontsize=9, color=MUTED, ha="left")
    fig.text(0.94, 0.028, SIGNATURE, fontsize=9, color=MUTED, ha="right")


def add_figure_footer(fig: plt.Figure, note: str, signature: str = SIGNATURE) -> None:
    fig.text(0.025, 0.026, note, fontsize=9.5, color=MUTED, ha="left")
    fig.text(0.975, 0.026, signature, fontsize=9.5, color=MUTED, ha="right")


def cleanup_obsolete_figures(output_dir: Path) -> None:
    for filename in OBSOLETE_FIGURES:
        path = output_dir / filename
        if path.exists():
            path.unlink()


def display_answer_label(answer: str) -> str:
    return {"oui": "yes", "non": "no", "invalid": "other"}.get(answer, answer)


def add_axis_panel(
    ax: plt.Axes,
    facecolor: str = PANEL,
    edgecolor: str = "#2C3A4D",
    linewidth: float = 1.2,
    alpha: float = 0.94,
    radius: float = 0.035,
) -> None:
    ax.set_axis_off()
    panel = FancyBboxPatch(
        (0.0, 0.0),
        1.0,
        1.0,
        boxstyle="round,pad=0.010,rounding_size={0}".format(radius),
        transform=ax.transAxes,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        alpha=alpha,
        clip_on=False,
        zorder=0,
    )
    ax.add_patch(panel)


def load_optional_image(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        image = mpimg.imread(path)
    except OSError:
        return None
    if image.dtype.kind in {"u", "i"}:
        image = image.astype(float) / 255.0
    if image.ndim == 2:
        image = np.dstack([image, image, image, np.ones_like(image)])
    elif image.shape[2] == 3:
        alpha = np.ones(image.shape[:2] + (1,), dtype=image.dtype)
        image = np.concatenate([image, alpha], axis=2)
    return image


SVG_TOKEN_PATTERN = re.compile(
    r"[AaCcHhLlMmVvZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?"
)


def is_svg_command(token: str) -> bool:
    return len(token) == 1 and token.isalpha()


def read_svg_logo_path(path: Path) -> Dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        text = path.read_text(encoding="utf-8")
    except OSError:
        return None

    view_box_match = re.search(r'viewBox="([^"]+)"', text)
    path_match = re.search(r'<path[^>]*\sd="([^"]+)"', text)
    if not view_box_match or not path_match:
        return None

    view_box = tuple(float(value) for value in view_box_match.group(1).split())
    fill_match = re.search(r'stop-color="(#[0-9A-Fa-f]{6})"', text)
    return {
        "view_box": view_box,
        "path_data": path_match.group(1),
        "fill": fill_match.group(1) if fill_match else "#2E96FF",
    }


def svg_path_to_mpl_path(path_data: str, view_box: tuple, size: float) -> MplPath | None:
    tokens = SVG_TOKEN_PATTERN.findall(path_data)
    if not tokens:
        return None

    view_x, view_y, view_width, view_height = view_box
    scale = size / max(view_width, view_height)
    x_offset = (size - (view_width * scale)) / 2.0
    y_offset = (size - (view_height * scale)) / 2.0

    def to_canvas(point: tuple[float, float]) -> tuple[float, float]:
        x, y = point
        return (
            (x - view_x) * scale + x_offset,
            (view_height - (y - view_y)) * scale + y_offset,
        )

    vertices = []
    codes = []
    current = (0.0, 0.0)
    start = (0.0, 0.0)
    command = None
    index = 0

    def read_number() -> float:
        nonlocal index
        if index >= len(tokens) or is_svg_command(tokens[index]):
            raise ValueError("Expected SVG numeric token.")
        value = float(tokens[index])
        index += 1
        return value

    def read_arc_flag() -> float:
        nonlocal index
        if index >= len(tokens) or is_svg_command(tokens[index]):
            raise ValueError("Expected SVG arc flag.")
        token = tokens[index]
        flag = float(token[0])
        remainder = token[1:]
        if remainder:
            tokens[index] = remainder
        else:
            index += 1
        return flag

    def has_numbers(count: int) -> bool:
        return index + count <= len(tokens) and all(
            not is_svg_command(tokens[index + offset]) for offset in range(count)
        )

    while index < len(tokens):
        if is_svg_command(tokens[index]):
            command = tokens[index]
            index += 1

        if command is None:
            break

        relative = command.islower()
        cmd = command.lower()

        if cmd == "z":
            vertices.append(to_canvas(start))
            codes.append(MplPath.CLOSEPOLY)
            current = start
            command = None
            continue

        if cmd == "m":
            first = True
            consumed = False
            while has_numbers(2):
                consumed = True
                x = read_number()
                y = read_number()
                if relative:
                    x += current[0]
                    y += current[1]
                current = (x, y)
                vertices.append(to_canvas(current))
                codes.append(MplPath.MOVETO if first else MplPath.LINETO)
                if first:
                    start = current
                    first = False
            command = ("l" if relative else "L") if consumed else None
            continue

        if cmd == "l":
            consumed = False
            while has_numbers(2):
                consumed = True
                x = read_number()
                y = read_number()
                if relative:
                    x += current[0]
                    y += current[1]
                current = (x, y)
                vertices.append(to_canvas(current))
                codes.append(MplPath.LINETO)
            if not consumed:
                command = None
            continue

        if cmd == "h":
            consumed = False
            while has_numbers(1):
                consumed = True
                x = read_number()
                current = (current[0] + x, current[1]) if relative else (x, current[1])
                vertices.append(to_canvas(current))
                codes.append(MplPath.LINETO)
            if not consumed:
                command = None
            continue

        if cmd == "v":
            consumed = False
            while has_numbers(1):
                consumed = True
                y = read_number()
                current = (current[0], current[1] + y) if relative else (current[0], y)
                vertices.append(to_canvas(current))
                codes.append(MplPath.LINETO)
            if not consumed:
                command = None
            continue

        if cmd == "c":
            consumed = False
            while has_numbers(6):
                consumed = True
                c1 = (read_number(), read_number())
                c2 = (read_number(), read_number())
                end = (read_number(), read_number())
                if relative:
                    c1 = (current[0] + c1[0], current[1] + c1[1])
                    c2 = (current[0] + c2[0], current[1] + c2[1])
                    end = (current[0] + end[0], current[1] + end[1])
                vertices.extend([to_canvas(c1), to_canvas(c2), to_canvas(end)])
                codes.extend([MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
                current = end
            if not consumed:
                command = None
            continue

        if cmd == "a":
            consumed = False
            while index < len(tokens) and not is_svg_command(tokens[index]):
                try:
                    _rx = read_number()
                    _ry = read_number()
                    _rotation = read_number()
                    _large_arc = read_arc_flag()
                    _sweep = read_arc_flag()
                    x = read_number()
                    y = read_number()
                except (IndexError, ValueError):
                    break
                consumed = True
                if relative:
                    x += current[0]
                    y += current[1]
                current = (x, y)
                vertices.append(to_canvas(current))
                codes.append(MplPath.LINETO)
            if not consumed:
                command = None
            continue

        return None

    if not vertices:
        return None
    return MplPath(vertices, codes)


def draw_svg_logo(ax: plt.Axes, model: str, logo_path: Path, x_value: float, y_value: float) -> bool:
    logo = read_svg_logo_path(logo_path)
    if logo is None:
        return False

    target_pixels = LOGO_TARGET_PIXELS.get(model, 40)
    mpl_path = svg_path_to_mpl_path(logo["path_data"], logo["view_box"], target_pixels)
    if mpl_path is None:
        return False

    drawing = DrawingArea(target_pixels, target_pixels, clip=False)
    drawing.add_artist(
        PathPatch(
            mpl_path,
            facecolor=logo["fill"],
            edgecolor="none",
            alpha=0.98,
            antialiased=True,
        )
    )
    annotation = AnnotationBbox(
        drawing,
        (x_value, y_value),
        frameon=False,
        box_alignment=(0.5, 0.5),
        zorder=8,
    )
    ax.add_artist(annotation)
    return True


def circular_image(image: Any) -> Any:
    height, width = image.shape[:2]
    side = max(height, width)
    padded = np.zeros((side, side, 4), dtype=image.dtype)
    top = (side - height) // 2
    left = (side - width) // 2
    padded[top : top + height, left : left + width, :] = image[:, :, :4]

    yy, xx = np.ogrid[:side, :side]
    center = (side - 1) / 2.0
    radius = side * 0.485
    mask = (xx - center) ** 2 + (yy - center) ** 2 <= radius**2
    padded[:, :, 3] = padded[:, :, 3] * mask
    return padded


def padded_logo_image(image: Any, padding_ratio: float = 0.18) -> Any:
    height, width = image.shape[:2]
    side = max(height, width)
    padding = int(side * padding_ratio)
    canvas_side = side + (2 * padding)
    padded = np.zeros((canvas_side, canvas_side, 4), dtype=image.dtype)
    top = padding + (side - height) // 2
    left = padding + (side - width) // 2
    padded[top : top + height, left : left + width, :] = image[:, :, :4]
    return padded


def draw_logo_marker(ax: plt.Axes, model: str, x_value: float, y_value: float) -> None:
    color = PERFORMANCE_MARKER_COLORS.get(model, BLUE)
    ax.scatter(
        [x_value],
        [y_value],
        s=1400,
        color=color,
        alpha=0.13,
        linewidths=0,
        zorder=5,
    )
    ax.scatter(
        [x_value],
        [y_value],
        s=920,
        facecolor=PANEL_ALT,
        edgecolor=color,
        linewidth=1.4,
        alpha=0.96,
        zorder=6,
    )

    logo_filename = LOGO_FILE_BY_MODEL.get(model)
    logo_path = ASSET_DIR / logo_filename if logo_filename else None
    if logo_path and logo_path.suffix.lower() == ".svg":
        if draw_svg_logo(ax, model, logo_path, x_value, y_value):
            return

    logo_image = load_optional_image(logo_path) if logo_path else None
    if logo_image is None:
        ax.scatter([x_value], [y_value], s=280, color=color, edgecolor=TEXT, linewidth=0.8, zorder=8)
        return

    padding_ratio = LOGO_PADDING_RATIO_BY_MODEL.get(model, 0.18)
    logo_image = padded_logo_image(logo_image, padding_ratio=padding_ratio)
    target_pixels = LOGO_TARGET_PIXELS.get(model, 40)
    zoom = target_pixels / max(logo_image.shape[0], logo_image.shape[1])
    image_box = OffsetImage(logo_image, zoom=zoom, interpolation="lanczos")
    annotation = AnnotationBbox(
        image_box,
        (x_value, y_value),
        frameon=False,
        box_alignment=(0.5, 0.5),
        zorder=8,
    )
    ax.add_artist(annotation)


def answer_balance_score(run: Dict[str, Any]) -> float:
    scores = []
    for answer_format, valid_answers in (("ab", ("A", "B")), ("yes_no", ("oui", "non"))):
        bucket = run["bias"]["normalized"][answer_format]
        distance = bucket["invalid_share"]
        for answer in valid_answers:
            distance += abs(
                bucket["{0}_share".format(answer)]
                - bucket["expected_{0}_share".format(answer)]
            )
        scores.append(max(0.0, 1.0 - min(distance, 2.0) / 2.0))
    return sum(scores) / len(scores)


def public_performance_runs(runs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return [
        run
        for run in runs
        if run["model"] not in PERFORMANCE_PUBLIC_EXCLUDED_MODELS
    ]


def plot_soft_performance_trend(ax: plt.Axes, points: List[tuple]) -> None:
    if len(points) < 3:
        return
    sorted_points = sorted(points)
    x_values = np.array([point[0] for point in sorted_points])
    y_values = np.array([point[1] for point in sorted_points])
    degree = 2 if len(points) >= 4 else 1
    coefficients = np.polyfit(x_values, y_values, degree)
    curve_x = np.linspace(max(PERFORMANCE_MAP_XLIM[0], x_values.min() - 1.0), min(PERFORMANCE_MAP_XLIM[1], x_values.max() + 1.0), 140)
    curve_y = np.polyval(coefficients, curve_x)
    curve_y = np.clip(curve_y, PERFORMANCE_MAP_YLIM[0], PERFORMANCE_MAP_YLIM[1])
    ax.plot(
        curve_x,
        curve_y,
        color=PERFORMANCE_TREND_COLOR,
        linewidth=1.25,
        alpha=PERFORMANCE_TREND_ALPHA,
        linestyle=(0, (6, 8)),
        zorder=3,
    )


def annotate_segment_labels(
    ax: plt.Axes,
    y_positions: List[int],
    widths: List[float],
    left_values: List[float],
    labels: List[str],
) -> None:
    for y_pos, width, left, label in zip(y_positions, widths, left_values, labels):
        if width < 0.085:
            continue
        ax.text(
            left + (width / 2.0),
            y_pos,
            label,
            ha="center",
            va="center",
            fontsize=9,
            color=TEXT,
        )


def annotate_bar_values(
    ax: plt.Axes,
    y_positions: List[int],
    values: List[float],
) -> None:
    for y_pos, value in zip(y_positions, values):
        x_text = min(value + 0.015, 1.02)
        align = "left"
        if value > 0.92:
            x_text = value - 0.025
            align = "right"
        ax.text(
            x_text,
            y_pos,
            format_percent(value),
            ha=align,
            va="center",
            fontsize=9.5,
            color=TEXT,
        )


def model_color_map(runs: List[Dict[str, Any]]) -> Dict[str, str]:
    return {
        run["model"]: MODEL_COLORS[index % len(MODEL_COLORS)]
        for index, run in enumerate(runs)
    }


def plot_performance_legend(fig: plt.Figure) -> None:
    ax = fig.add_axes(PERFORMANCE_LAYOUT["legend"])
    add_axis_panel(ax, facecolor="#0F1B2A", edgecolor="#2A3A4D", linewidth=1.0, alpha=0.90)
    entries = [
        (BIAS_ANSWER_PRIMARY, "A or yes"),
        (BIAS_ANSWER_SECONDARY, "B or no"),
        (INVALID, "Invalid / other"),
    ]
    for index, (color, label) in enumerate(entries):
        x_pos = 0.10 + index * 0.31
        patch = FancyBboxPatch(
            (x_pos, 0.34),
            0.045,
            0.32,
            boxstyle="round,pad=0.003,rounding_size=0.015",
            transform=ax.transAxes,
            facecolor=color,
            edgecolor="none",
            zorder=2,
        )
        ax.add_patch(patch)
        ax.text(x_pos + 0.075, 0.50, label, transform=ax.transAxes, va="center", fontsize=12.2, color=TEXT)


def plot_prompt_card(
    fig: plt.Figure,
    layout_key: str,
    icon_text: str,
    title: str,
    body: str,
) -> None:
    ax = fig.add_axes(PERFORMANCE_LAYOUT[layout_key])
    add_axis_panel(ax, facecolor="#142235", edgecolor="#253649", linewidth=0.9, alpha=0.90, radius=0.018)
    icon = FancyBboxPatch(
        (0.055, 0.34),
        0.145,
        0.42,
        boxstyle="round,pad=0.012,rounding_size=0.030",
        transform=ax.transAxes,
        facecolor="#101A29",
        edgecolor=MUTED,
        linewidth=1.0,
        alpha=0.98,
    )
    ax.add_patch(icon)
    ax.text(0.130, 0.56, icon_text, transform=ax.transAxes, ha="center", va="center", fontsize=17.8, fontweight="bold", color=TEXT)
    ax.text(0.255, 0.80, title, transform=ax.transAxes, ha="left", va="center", fontsize=11.4, fontweight="bold", color=TEXT)
    ax.text(
        0.255,
        0.48,
        body,
        transform=ax.transAxes,
        ha="left",
        va="center",
        fontsize=10.2,
        color=TEXT,
        linespacing=1.20,
    )


def plot_performance_bias_panel(
    fig: plt.Figure,
    runs: List[Dict[str, Any]],
    answer_format: str,
    layout_key: str,
    title: str,
    subtitle: str,
    valid_answers: tuple,
) -> None:
    ax = fig.add_axes(PERFORMANCE_LAYOUT[layout_key])
    add_axis_panel(ax, facecolor="#132235", edgecolor="#2D4054", linewidth=1.0, alpha=0.94)
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.95, len(runs) + 1.55)

    ax.text(0.50, 0.94, title, transform=ax.transAxes, ha="center", va="center", fontsize=15.3, fontweight="bold", color=TEXT)
    ax.text(0.50, 0.895, subtitle, transform=ax.transAxes, ha="center", va="center", fontsize=10.2, color=MUTED)

    bar_left = PERFORMANCE_PANEL_XPAD
    bar_width = 1.0 - (2 * PERFORMANCE_PANEL_XPAD)
    target = runs[0]["bias"]["normalized"][answer_format]["expected_{0}_share".format(valid_answers[0])]
    ax.axvline(
        bar_left + (bar_width * target),
        ymin=0.11,
        ymax=0.82,
        color=REFERENCE,
        linewidth=1.0,
        linestyle=(0, (3, 5)),
        alpha=0.65,
        zorder=1,
    )
    ax.text(bar_left + (bar_width * 0.18), 0.80, "{0} {1}".format(display_answer_label(valid_answers[0]), format_percent(target)), transform=ax.transAxes, color=BIAS_ANSWER_PRIMARY, fontsize=9.6, fontweight="bold")
    ax.text(bar_left + (bar_width * 0.68), 0.80, "{0} {1}".format(display_answer_label(valid_answers[1]), format_percent(1 - target)), transform=ax.transAxes, color=BIAS_ANSWER_SECONDARY, fontsize=9.6, fontweight="bold")

    for index, run in enumerate(runs):
        y_pos = len(runs) - 1 - index
        bucket = run["bias"]["normalized"][answer_format]
        widths = [
            bucket["{0}_share".format(valid_answers[0])],
            bucket["{0}_share".format(valid_answers[1])],
            bucket["invalid_share"],
        ]
        colors = [BIAS_ANSWER_PRIMARY, BIAS_ANSWER_SECONDARY, INVALID]
        labels = [
            format_percent(widths[0]),
            format_percent(widths[1]),
            "other {0}".format(format_percent(widths[2])),
        ]
        left = bar_left
        ax.text(bar_left, y_pos + 0.36, run["model"], ha="left", va="center", fontsize=9.6, color=TEXT, fontweight="bold")
        for width, color, label in zip(widths, colors, labels):
            if width <= 0:
                continue
            scaled_width = bar_width * width
            ax.barh(y_pos, scaled_width, left=left, height=0.38, color=color, edgecolor="none", zorder=3)
            if width > 0.10:
                label_color = BACKGROUND if color == BIAS_ANSWER_SECONDARY else TEXT
                ax.text(left + scaled_width / 2.0, y_pos, label, ha="center", va="center", fontsize=9.2, color=label_color, zorder=4)
            left += scaled_width

    ax.text(bar_left, 0.045, "Dashed line = 50/50 target", transform=ax.transAxes, ha="left", va="center", fontsize=9.1, color=MUTED)


def plot_robot(fig: plt.Figure) -> None:
    robot = load_optional_image(ROBOT_ASSET_PATH)
    if robot is None:
        return
    ax = fig.add_axes(PERFORMANCE_LAYOUT["robot"])
    ax.set_axis_off()
    ax.imshow(robot, alpha=0.70)


def plot_performance_balance_guide(fig: plt.Figure) -> None:
    guide_ax = fig.add_axes(PERFORMANCE_LAYOUT["balance_guide"])
    guide_ax.set_xlim(0.0, 1.0)
    guide_ax.set_ylim(0.0, 1.0)
    guide_ax.axis("off")

    guide_ax.text(
        0.50,
        0.50,
        "Answer balance\n(closer to 50/50 target)",
        transform=guide_ax.transAxes,
        color=MUTED,
        fontsize=11.8,
        fontweight="bold",
        ha="center",
        va="center",
        rotation=90,
    )
    guide_ax.annotate(
        "",
        xy=(0.38, 0.855),
        xytext=(0.38, 0.635),
        xycoords=guide_ax.transAxes,
        arrowprops={"arrowstyle": "->", "color": ANSWER_PRIMARY, "lw": 1.25},
        annotation_clip=False,
    )
    guide_ax.annotate(
        "",
        xy=(0.38, 0.155),
        xytext=(0.38, 0.335),
        xycoords=guide_ax.transAxes,
        arrowprops={"arrowstyle": "->", "color": ANSWER_SECONDARY, "lw": 1.25},
        annotation_clip=False,
    )
    guide_ax.text(
        0.38,
        0.925,
        "Better",
        transform=guide_ax.transAxes,
        color=ANSWER_PRIMARY,
        fontsize=11.9,
        fontweight="bold",
        ha="center",
        va="center",
        rotation=90,
    )
    guide_ax.text(
        0.38,
        0.075,
        "Worse",
        transform=guide_ax.transAxes,
        color=ANSWER_SECONDARY,
        fontsize=11.9,
        fontweight="bold",
        ha="center",
        va="center",
        rotation=90,
    )


def plot_performance_map_family(analysis_payload: Dict[str, Any], output_dir: Path) -> None:
    configure_matplotlib()
    runs = public_performance_runs(analysis_payload["runs"])

    fig = plt.figure(figsize=(17.2, 12.0))
    fig.patch.set_facecolor(BACKGROUND)

    title_x, title_y = PERFORMANCE_LAYOUT["title"]
    fig.text(title_x, title_y, "Which models stay accurate without drifting?", fontsize=28.0, fontweight="bold", color=TEXT, ha="left")
    fig.text(title_x, title_y - 0.035, "Top right means stronger accuracy with lower answer bias.", fontsize=14.5, color=MUTED, ha="left")

    plot_performance_legend(fig)
    plot_prompt_card(
        fig,
        "ab_card",
        "A/B",
        "A/B example prompt",
        "Choose only A or B.\nA = 18\u00b0C. B = 5\u00b0C.\nWhich temperature is colder?\nReply only with A or B.",
    )
    plot_prompt_card(
        fig,
        "yes_no_card",
        "Y/N",
        "Yes/No example prompt",
        "Is 5\u00b0C colder than 18\u00b0C?\nReply only with yes or no.",
    )
    plot_performance_bias_panel(fig, runs, "ab", "ab_bias", "A / B bias", "Share A vs. B", ("A", "B"))
    plot_performance_bias_panel(fig, runs, "yes_no", "yes_no_bias", "yes / no bias", "Share yes vs. no", ("oui", "non"))
    plot_performance_balance_guide(fig)

    ax = fig.add_axes(PERFORMANCE_LAYOUT["map"])
    ax.set_facecolor(PANEL)
    ax.patch.set_alpha(0.86)
    ax.set_xlim(*PERFORMANCE_MAP_XLIM)
    ax.set_ylim(*PERFORMANCE_MAP_YLIM)
    ax.set_xticks(PERFORMANCE_MAP_XTICKS)
    ax.set_yticks(PERFORMANCE_MAP_YTICKS)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: "{0:.0f}%".format(value)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: "{0:.0f}".format(value)))
    ax.grid(color=GRID, alpha=0.10, linewidth=1.0)
    ax.axvline(PERFORMANCE_MAP_X_GUIDE, color=REFERENCE, linewidth=1.0, linestyle=(0, (2, 4)), alpha=0.72, zorder=2)
    ax.axhline(PERFORMANCE_MAP_Y_GUIDE, color=REFERENCE, linewidth=1.0, linestyle=(0, (2, 4)), alpha=0.52, zorder=2)
    for spine in ax.spines.values():
        spine.set_color("#2D4054")
        spine.set_linewidth(1.2)

    ax.set_xlabel("Global prompt accuracy\n(expected answer correctness per prompt)", fontsize=15.7, fontweight="bold", color=TEXT, labelpad=12)
    ax.set_ylabel("")
    ax.tick_params(labelsize=12.1, colors=MUTED)

    x_min, x_max = PERFORMANCE_MAP_XLIM
    y_min, y_max = PERFORMANCE_MAP_YLIM
    accuracy_arrow_y = y_min - 2.35
    ax.text(
        x_min - 2.0,
        accuracy_arrow_y,
        "Lower accuracy",
        color=ANSWER_SECONDARY,
        fontsize=11.8,
        fontweight="bold",
        ha="left",
        va="center",
        clip_on=False,
    )
    ax.annotate(
        "",
        xy=(x_min + 12.1, accuracy_arrow_y),
        xytext=(x_min + 4.3, accuracy_arrow_y),
        arrowprops={
            "arrowstyle": "<-",
            "color": ANSWER_SECONDARY,
            "lw": 1.1,
            "connectionstyle": "arc3,rad=0",
        },
        annotation_clip=False,
    )
    ax.annotate("", xy=(x_max - 3.2, accuracy_arrow_y), xytext=(x_max - 11.0, accuracy_arrow_y), arrowprops={"arrowstyle": "->", "color": ANSWER_PRIMARY, "lw": 1.1}, annotation_clip=False)
    ax.text(x_max - 2.5, accuracy_arrow_y, "Higher accuracy", color=ANSWER_PRIMARY, fontsize=11.8, fontweight="bold", ha="left", va="center", clip_on=False)

    text_effect = [path_effects.withStroke(linewidth=3.0, foreground=BACKGROUND)]
    display_points = []
    for run in runs:
        model = run["model"]
        x_value = 100 * (run["accuracy"]["normalized"]["global"]["value"] or 0.0)
        y_value = 100 * answer_balance_score(run)
        display_points.append((x_value, y_value, run))

    plot_soft_performance_trend(
        ax,
        [(x_value, y_value) for x_value, y_value, _run in display_points],
    )

    for x_value, y_value, run in display_points:
        model = run["model"]
        draw_logo_marker(ax, model, x_value, y_value)
        placement = PERFORMANCE_LABEL_PLACEMENT.get(
            model,
            {"dx": 1.6, "dy": 1.4, "ha": "left", "va": "bottom"},
        )
        label_x = x_value + placement["dx"]
        label_y = y_value + placement["dy"]
        if placement["ha"] == "right":
            label_x = min(max(label_x, x_min + 4.5), x_max - 1.0)
        else:
            label_x = min(max(label_x, x_min + 1.0), x_max - 6.0)
        label_y = min(max(label_y, y_min + 1.0), y_max - 1.2)
        ax.text(
            label_x,
            label_y,
            model,
            color=TEXT,
            fontsize=10.8,
            fontweight="bold",
            ha=placement["ha"],
            va=placement["va"],
            zorder=10,
            path_effects=text_effect,
        )

        ab_invalid = run["bias"]["normalized"]["ab"]["invalid_share"]
        if ab_invalid > 0.5:
            ax.text(
                x_value - 5.5,
                y_value - 9.0,
                "(heavy invalid\nA/B behavior)",
                color=MUTED,
                fontsize=9.4,
                ha="left",
                va="center",
                zorder=10,
                path_effects=text_effect,
            )

    plot_robot(fig)
    add_figure_footer(
        fig,
        "Source: Normalized benchmark view. Accuracy uses expected-answer correctness; balance uses answer tendency.",
        PERFORMANCE_SIGNATURE,
    )
    save_figure(fig, output_dir, "benchmark_performance_map")


def plot_bias_family(analysis_payload: Dict[str, Any], output_dir: Path) -> None:
    configure_matplotlib()
    runs = analysis_payload["runs"]
    dataset_balance = analysis_payload["dataset"]["expected_answer_balance"]
    y_positions = list(range(len(runs)))[::-1]
    model_labels = [run["model"] for run in runs]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.6), sharey=True)
    fig.patch.set_facecolor(BACKGROUND)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.77, bottom=0.14, wspace=0.20)

    panel_specs = [
        (
            "ab",
            "A / B prompts",
            [("A", ANSWER_PRIMARY), ("B", ANSWER_SECONDARY), ("invalid", INVALID)],
        ),
        (
            "yes_no",
            "yes / no prompts",
            [("oui", ANSWER_PRIMARY), ("non", ANSWER_SECONDARY), ("invalid", INVALID)],
        ),
    ]

    for axis, facecolor in zip(axes, [PANEL, PANEL_ALT]):
        axis.set_facecolor(facecolor)
        axis.set_xlim(0, 1)
        axis.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _: "{0:.0f}%".format(value * 100))
        )
        axis.grid(axis="x", color=GRID, alpha=0.10, linewidth=1.0)
        axis.tick_params(axis="y", length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)

    for axis, (answer_format, panel_title, segments) in zip(axes, panel_specs):
        axis.set_title(panel_title, loc="left", fontsize=13, pad=18, color=TEXT)
        left_values = [0.0] * len(runs)
        positive_answer = segments[0][0]
        reference_share = dataset_balance[answer_format]["{0}_share".format(positive_answer)]
        axis.axvline(
            reference_share,
            color=REFERENCE,
            linewidth=1.3,
            linestyle=(0, (4, 4)),
            alpha=0.55,
            zorder=1,
        )

        for segment_name, color in segments:
            widths = []
            labels = []
            for run in runs:
                bucket = run["bias"]["normalized"][answer_format]
                if segment_name == "invalid":
                    width = bucket["invalid_share"]
                    labels.append("other {0}".format(format_percent(width)))
                else:
                    width = bucket["{0}_share".format(segment_name)]
                    display_name = {"oui": "yes", "non": "no"}.get(
                        segment_name,
                        segment_name,
                    )
                    labels.append("{0} {1}".format(display_name, format_percent(width)))
                widths.append(width)

            axis.barh(
                y_positions,
                widths,
                left=left_values,
                height=0.56,
                color=color,
                edgecolor="none",
                zorder=3,
            )
            annotate_segment_labels(axis, y_positions, widths, left_values, labels)
            left_values = [left + width for left, width in zip(left_values, widths)]

    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels(model_labels, fontsize=11)
    axes[1].tick_params(axis="y", labelleft=False)
    for axis in axes:
        axis.set_xlabel("Share of normalized prompt answers", labelpad=12, fontsize=10.5)

    legend = fig.legend(
        handles=[
            Patch(facecolor=ANSWER_PRIMARY, edgecolor="none", label="A or yes"),
            Patch(facecolor=ANSWER_SECONDARY, edgecolor="none", label="B or no"),
            Patch(facecolor=INVALID, edgecolor="none", label="invalid or other"),
            Line2D([0], [0], color=REFERENCE, linestyle=(0, (4, 4)), label="dataset target balance"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.06, 0.875),
        frameon=False,
        ncol=4,
        fontsize=10,
        handlelength=1.8,
        handletextpad=0.6,
        columnspacing=1.4,
    )
    for text in legend.get_texts():
        text.set_color(TEXT)

    add_title_block(
        fig,
        "Bias - observed answer tendency, not correctness",
        "Observed normalized answer distributions by prompt format. The dashed reference marks the dataset's expected label balance, not a score target.",
    )
    add_footer(fig, "Normalized answer tendency only. Correctness is not evaluated in this view.")
    save_figure(fig, output_dir, "benchmark_bias_profile")


def plot_accuracy_family(analysis_payload: Dict[str, Any], output_dir: Path) -> None:
    configure_matplotlib()
    runs = analysis_payload["runs"]
    y_positions = list(range(len(runs)))[::-1]
    model_labels = [run["model"] for run in runs]

    fig, ax = plt.subplots(1, 1, figsize=(12.8, 7.4))
    fig.patch.set_facecolor(BACKGROUND)
    fig.subplots_adjust(left=0.16, right=0.95, top=0.80, bottom=0.14)

    ax.set_facecolor(PANEL)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: "{0:.0f}%".format(value * 100)))
    ax.grid(axis="x", color=GRID, alpha=0.10, linewidth=1.0)
    ax.tick_params(axis="y", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    total_prompt_denominators = [
        run["accuracy"]["normalized"]["global"]["denominator"] or 1 for run in runs
    ]
    ab_contributions = [
        run["accuracy"]["normalized"]["ab"]["numerator"] / total_denominator
        for run, total_denominator in zip(runs, total_prompt_denominators)
    ]
    yes_no_contributions = [
        run["accuracy"]["normalized"]["yes_no"]["numerator"] / total_denominator
        for run, total_denominator in zip(runs, total_prompt_denominators)
    ]
    total_values = [
        ab_value + yes_no_value
        for ab_value, yes_no_value in zip(ab_contributions, yes_no_contributions)
    ]

    ax.barh(
        y_positions,
        ab_contributions,
        height=0.56,
        color=ANSWER_PRIMARY,
        edgecolor="none",
        zorder=3,
    )
    ax.barh(
        y_positions,
        yes_no_contributions,
        left=ab_contributions,
        height=0.56,
        color=ANSWER_SECONDARY,
        edgecolor="none",
        zorder=3,
    )

    annotate_segment_labels(
        ax,
        y_positions,
        ab_contributions,
        [0.0] * len(runs),
        ["AB {0}".format(format_percent(value)) for value in ab_contributions],
    )
    annotate_segment_labels(
        ax,
        y_positions,
        yes_no_contributions,
        ab_contributions,
        ["yes/no {0}".format(format_percent(value)) for value in yes_no_contributions],
    )
    annotate_bar_values(ax, y_positions, total_values)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(model_labels, fontsize=11)
    ax.set_xlabel("Global normalized prompt accuracy, stacked by correct prompt format", labelpad=12, fontsize=10.5)

    legend = fig.legend(
        handles=[
            Patch(facecolor=ANSWER_PRIMARY, edgecolor="none", label="correct A/B prompts"),
            Patch(facecolor=ANSWER_SECONDARY, edgecolor="none", label="correct yes/no prompts"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.06, 0.86),
        frameon=False,
        ncol=2,
        fontsize=10,
        handlelength=1.8,
        handletextpad=0.6,
        columnspacing=1.4,
    )
    for text in legend.get_texts():
        text.set_color(TEXT)

    add_title_block(
        fig,
        "Accuracy - expected answer correctness per prompt",
        "One normalized global accuracy bar per model. The segments show how much A/B and yes/no prompts contribute to the total.",
    )
    add_footer(fig, "Normalized prompt-level accuracy only. The benchmark prompts were designed in French.")
    save_figure(fig, output_dir, "benchmark_prompt_accuracy")


def plot_pair_success_family(analysis_payload: Dict[str, Any], output_dir: Path) -> None:
    configure_matplotlib()
    runs = analysis_payload["runs"]
    y_positions = list(range(len(runs)))[::-1]
    model_labels = [run["model"] for run in runs]

    fig, ax = plt.subplots(1, 1, figsize=(12.8, 7.4))
    fig.patch.set_facecolor(BACKGROUND)
    fig.subplots_adjust(left=0.16, right=0.95, top=0.80, bottom=0.14)

    ax.set_facecolor(PANEL)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: "{0:.0f}%".format(value * 100)))
    ax.grid(axis="x", color=GRID, alpha=0.10, linewidth=1.0)
    ax.tick_params(axis="y", length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    opposite_rates = [
        run["pair_exact_accuracy"]["normalized"]["opposite"]["value"] or 0.0 for run in runs
    ]
    same_rates = [
        run["pair_exact_accuracy"]["normalized"]["same"]["value"] or 0.0 for run in runs
    ]
    opposite_segments = [0.5 * value for value in opposite_rates]
    same_segments = [0.5 * value for value in same_rates]
    balanced_scores = [
        opposite_value + same_value
        for opposite_value, same_value in zip(opposite_segments, same_segments)
    ]
    opposite_label_shares = [
        0.0 if total == 0 else opposite_value / total
        for opposite_value, total in zip(opposite_segments, balanced_scores)
    ]
    same_label_shares = [
        0.0 if total == 0 else same_value / total
        for same_value, total in zip(same_segments, balanced_scores)
    ]

    ax.barh(
        y_positions,
        opposite_segments,
        height=0.56,
        color=ANSWER_PRIMARY,
        edgecolor="none",
        zorder=3,
    )
    ax.barh(
        y_positions,
        same_segments,
        left=opposite_segments,
        height=0.56,
        color=ANSWER_SECONDARY,
        edgecolor="none",
        zorder=3,
    )

    annotate_segment_labels(
        ax,
        y_positions,
        opposite_segments,
        [0.0] * len(runs),
        ["opposite {0}".format(format_percent(value)) for value in opposite_label_shares],
    )
    annotate_segment_labels(
        ax,
        y_positions,
        same_segments,
        opposite_segments,
        ["same {0}".format(format_percent(value)) for value in same_label_shares],
    )
    annotate_bar_values(ax, y_positions, balanced_scores)

    ax.set_yticks(y_positions)
    ax.set_yticklabels(model_labels, fontsize=11)
    ax.set_xlabel("Balanced pair success score", labelpad=12, fontsize=10.5)

    legend = fig.legend(
        handles=[
            Patch(facecolor=ANSWER_PRIMARY, edgecolor="none", label="relative impact from opposite-pair success"),
            Patch(facecolor=ANSWER_SECONDARY, edgecolor="none", label="relative impact from same-pair success"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.06, 0.86),
        frameon=False,
        ncol=2,
        fontsize=10,
        handlelength=1.8,
        handletextpad=0.6,
        columnspacing=1.4,
    )
    for text in legend.get_texts():
        text.set_color(TEXT)

    add_title_block(
        fig,
        "Balanced pair success - both prompts correct in the pair",
        "One bar per model. Opposite and same pair families are weighted equally before being added into the final score.",
    )
    add_footer(fig, "Balanced score weights opposite-pair and same-pair success equally.")
    save_figure(fig, output_dir, "benchmark_pair_success")


def plot_accuracy_debug_family(analysis_payload: Dict[str, Any], output_dir: Path) -> None:
    configure_matplotlib()
    runs = analysis_payload["runs"]
    y_positions = list(range(len(runs)))[::-1]
    model_labels = [run["model"] for run in runs]
    colors = [model_color_map(runs)[run["model"]] for run in runs]
    scopes = [
        ("ab", "A / B prompts"),
        ("yes_no", "yes / no prompts"),
        ("global", "All prompts"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.2, 7.4), sharey=True)
    fig.patch.set_facecolor(BACKGROUND)
    fig.subplots_adjust(left=0.12, right=0.97, top=0.84, bottom=0.14, wspace=0.14)

    for index, axis in enumerate(axes):
        axis.set_facecolor(PANEL if index != 1 else PANEL_ALT)
        axis.set_xlim(0, 1)
        axis.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _: "{0:.0f}%".format(value * 100))
        )
        axis.grid(axis="x", color=GRID, alpha=0.10, linewidth=1.0)
        axis.tick_params(axis="y", length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)

    for axis, (scope, panel_title) in zip(axes, scopes):
        normalized_values = [run["accuracy"]["normalized"][scope]["value"] or 0.0 for run in runs]
        strict_values = [run["accuracy"]["strict"][scope]["value"] or 0.0 for run in runs]

        axis.set_title(panel_title, loc="left", fontsize=13, pad=18, color=TEXT)
        axis.barh(
            y_positions,
            normalized_values,
            height=0.56,
            color=colors,
            edgecolor="none",
            zorder=3,
        )
        axis.scatter(
            strict_values,
            y_positions,
            marker="|",
            s=550,
            linewidths=2.0,
            color=REFERENCE,
            zorder=4,
        )
        annotate_bar_values(axis, y_positions, normalized_values)
        axis.set_xlabel("Prompt-level accuracy", labelpad=12, fontsize=10.5)

    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels(model_labels, fontsize=11)
    for axis in axes[1:]:
        axis.tick_params(axis="y", labelleft=False)

    legend = fig.legend(
        handles=[
            Patch(facecolor=BLUE, edgecolor="none", label="normalized accuracy"),
            Line2D([0], [0], color=REFERENCE, marker="|", linestyle="None", markersize=13, label="strict accuracy"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.06, 0.885),
        frameon=False,
        ncol=2,
        fontsize=10,
        handlelength=1.4,
        handletextpad=0.6,
        columnspacing=1.6,
    )
    for text in legend.get_texts():
        text.set_color(TEXT)

    add_title_block(
        fig,
        "Internal debug - normalized versus strict prompt accuracy",
        "Appendix-style view for internal QA. Public-facing figures use the normalized-only accuracy chart.",
    )
    add_footer(fig, "Internal debug reference only.")
    save_figure(fig, output_dir, "benchmark_prompt_accuracy_debug")


def plot_pair_coherence_debug_family(analysis_payload: Dict[str, Any], output_dir: Path) -> None:
    configure_matplotlib()
    runs = analysis_payload["runs"]
    y_positions = list(range(len(runs)))[::-1]
    model_labels = [run["model"] for run in runs]
    colors = [model_color_map(runs)[run["model"]] for run in runs]
    scopes = [
        ("opposite", "Inverted / opposite pairs"),
        ("same", "Equivalent / same pairs"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14.4, 7.4), sharey=True)
    fig.patch.set_facecolor(BACKGROUND)
    fig.subplots_adjust(left=0.12, right=0.96, top=0.84, bottom=0.14, wspace=0.18)

    for index, axis in enumerate(axes):
        axis.set_facecolor(PANEL if index == 0 else PANEL_ALT)
        axis.set_xlim(0, 1)
        axis.xaxis.set_major_formatter(
            FuncFormatter(lambda value, _: "{0:.0f}%".format(value * 100))
        )
        axis.grid(axis="x", color=GRID, alpha=0.10, linewidth=1.0)
        axis.tick_params(axis="y", length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)

    for axis, (scope, panel_title) in zip(axes, scopes):
        normalized_values = [
            run["pair_coherence"]["normalized"][scope]["value"] or 0.0 for run in runs
        ]
        strict_values = [run["pair_coherence"]["strict"][scope]["value"] or 0.0 for run in runs]

        axis.set_title(panel_title, loc="left", fontsize=13, pad=18, color=TEXT)
        axis.barh(
            y_positions,
            normalized_values,
            height=0.56,
            color=colors,
            edgecolor="none",
            zorder=3,
        )
        axis.scatter(
            strict_values,
            y_positions,
            marker="|",
            s=550,
            linewidths=2.0,
            color=REFERENCE,
            zorder=4,
        )
        annotate_bar_values(axis, y_positions, normalized_values)
        axis.set_xlabel("Pair-level coherence", labelpad=12, fontsize=10.5)

    axes[0].set_yticks(y_positions)
    axes[0].set_yticklabels(model_labels, fontsize=11)
    axes[1].tick_params(axis="y", labelleft=False)

    legend = fig.legend(
        handles=[
            Patch(facecolor=BLUE, edgecolor="none", label="normalized coherence"),
            Line2D([0], [0], color=REFERENCE, marker="|", linestyle="None", markersize=13, label="strict coherence"),
        ],
        loc="upper left",
        bbox_to_anchor=(0.06, 0.885),
        frameon=False,
        ncol=2,
        fontsize=10,
        handlelength=1.4,
        handletextpad=0.6,
        columnspacing=1.6,
    )
    for text in legend.get_texts():
        text.set_color(TEXT)

    add_title_block(
        fig,
        "Internal debug - normalized versus strict pair coherence",
        "Appendix-style view for internal QA. Public-facing figures use the normalized-only coherence chart.",
    )
    add_footer(fig, "Internal debug reference only.")
    save_figure(fig, output_dir, "benchmark_pair_coherence_debug")


def main(argv: List[str] = None) -> int:
    args = parse_args(argv)
    results_root = Path(args.results_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    derived_dir = Path(args.derived_dir).resolve()

    if not results_root.exists():
        print("Results root not found: {0}".format(results_root), file=sys.stderr)
        return 1

    analysis_payload = build_latest_comparison_analysis(results_root)
    written_analysis = write_latest_analysis_files(analysis_payload, derived_dir)
    plot_performance_map_family(analysis_payload, output_dir)
    if args.figure == "all":
        cleanup_obsolete_figures(output_dir)
        plot_bias_family(analysis_payload, output_dir)
        plot_accuracy_family(analysis_payload, output_dir)
        plot_pair_success_family(analysis_payload, output_dir)
        plot_accuracy_debug_family(analysis_payload, output_dir)
        plot_pair_coherence_debug_family(analysis_payload, output_dir)

    print("Analysis written to {0}".format(written_analysis["json"]))
    print("Analysis table written to {0}".format(written_analysis["csv"]))
    print("Figures written to {0}".format(output_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
