"""Plot styles, rendering primitives, and pending figure output."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import (
    FuncFormatter,
    LogLocator,
    MaxNLocator,
    NullFormatter,
    ScalarFormatter,
)
import io
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable


@dataclass
class DataSeries:
    data_points: list[tuple[float, float]]
    label: str = ""
    line_style: str = "-"
    marker: str | None = None
    color: str | None = None
    marker_on_point_only: bool = False


@dataclass
class AxisOptions:
    title: str | None = None
    xlabel: str | None = None
    ylabel: str | None = None
    xscale: str | None = None
    yscale: str | None = None
    xlim: tuple[float, float] | None = None
    ylim: tuple[float, float] | None = None
    invert_yaxis: bool = False
    aspect: str | float | None = None


def _plot_on_axis(axes, series_collection: Iterable[DataSeries]):
    lines = []
    for series in series_collection:
        if not series.data_points:
            continue
        marker = series.marker
        markevery = None
        if series.marker_on_point_only:
            is_point = all(
                point == series.data_points[0] for point in series.data_points[1:]
            )
            marker = (marker or "o") if is_point else None
            markevery = [0] if is_point else None
        lines.extend(
            axes.plot(
                *zip(*series.data_points),
                label=series.label,
                linestyle=series.line_style,
                marker=marker,
                markevery=markevery,
                color=series.color,
            )
        )
    axes.grid()
    axes.grid(which="minor", color="0.9")
    return lines


def _apply_axis_options(axes, options: AxisOptions):
    if options.xscale:
        axes.set_xscale(options.xscale)
    if options.yscale:
        axes.set_yscale(options.yscale, nonpositive="mask")
    for axis in (axes.xaxis, axes.yaxis):
        if axis.get_scale() == "log":
            axis.set_major_locator(LogLocator(subs=(1.0, 2.0, 5.0)))
            axis.set_major_formatter(FuncFormatter(lambda value, position: f"{value:g}"))
            axis.set_minor_formatter(NullFormatter())
    if options.xlim is not None:
        axes.set_xlim(options.xlim)
    if options.ylim is not None:
        axes.set_ylim(options.ylim)
    elif axes.yaxis.get_scale() == "linear":
        y_min, y_max = axes.dataLim.intervaly
        if math.isfinite(y_min) and math.isfinite(y_max) and max(abs(y_min), abs(y_max)) < 1e-3:
            axes.set_ylim(-1e-3, 1e-3)
    for axis in (axes.xaxis, axes.yaxis):
        if axis.get_scale() == "linear":
            formatter = ScalarFormatter(useOffset=False)
            formatter.set_scientific(False)
            axis.set_major_formatter(formatter)
    if axes.xaxis.get_scale() == "linear":
        x_min, x_max = sorted(axes.get_xlim())
        magnitude_sum = abs(x_min) + abs(x_max)
        relative_range = (
            2 * (x_max - x_min) / magnitude_sum if magnitude_sum else None
        )
        nbins = 2 if relative_range is not None and relative_range < 0.01 else 6
        axes.xaxis.set_major_locator(MaxNLocator(nbins=nbins))
    if options.title:
        axes.set_title(options.title)
    if options.xlabel:
        axes.set_xlabel(options.xlabel)
    if options.ylabel:
        axes.set_ylabel(options.ylabel)
    if options.aspect is not None:
        axes.set_aspect(options.aspect, adjustable="box")
    axes.yaxis.set_inverted(options.invert_yaxis)


def _unique_label_handles(lines):
    handles, seen = [], set()
    for line in lines:
        label = line.get_label()
        if label not in seen:
            handles.append(line)
            seen.add(label)
    return handles


@dataclass
class PendingFigure:
    figure: Any
    path: Path
    preview: Any


# When not None, figures are collected for the viewer instead of being written.
_pending_figures: list[PendingFigure] | None = None


def _write(figure, plot_file_path: Path):
    plot_file_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving plot to {plot_file_path.resolve()}")
    if plot_file_path.suffix.lower() == ".svg":
        with plt.rc_context(
            {
                "path.simplify": True,
                "path.simplify_threshold": 1.0,
                "svg.fonttype": "none",
            }
        ):
            figure.savefig(plot_file_path, bbox_inches="tight")
    else:
        figure.savefig(plot_file_path, bbox_inches="tight")


def _render_preview(figure):
    buffer = io.BytesIO()
    figure.savefig(buffer, format="png", dpi=80, bbox_inches="tight")
    buffer.seek(0)
    return plt.imread(buffer)


def _save(figure, plot_file_path: Path):
    if _pending_figures is not None:
        _pending_figures.append(
            PendingFigure(figure, plot_file_path, _render_preview(figure))
        )
    else:
        _write(figure, plot_file_path)
    plt.close(figure)


def make_single_plot(
    series_collection: list[DataSeries],
    plot_file_path: Path,
    options: AxisOptions,
    annotation: str | None = None,
):
    figure, axes = plt.subplots(layout="constrained")
    _plot_on_axis(axes, series_collection)
    _apply_axis_options(axes, options)
    if annotation:
        axes.text(
            0.98,
            0.02,
            annotation,
            transform=axes.transAxes,
            va="bottom",
            ha="right",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8},
        )
    figure.legend(loc="outside center right")
    _save(figure, plot_file_path)


def make_sub_plots(
    series_collections: list[list[DataSeries]],
    plot_file_path: Path,
    options_per_subplot: list[AxisOptions],
    max_plots_per_row: int = 5,
    figsize: tuple[float, float] = (20.0, 6.0),
    share_ylabel_on_first_column: bool = True,
):
    num_rows = max(1, math.ceil(len(series_collections) / max_plots_per_row))
    num_cols = max(1, math.ceil(len(series_collections) / num_rows))
    figure, axes = plt.subplots(
        num_rows, num_cols, figsize=figsize, layout="constrained", squeeze=False
    )
    flat_axes = [ax for row in axes for ax in row]

    lines = []
    for index, (ax, collection, axis_options) in enumerate(
        zip(flat_axes, series_collections, options_per_subplot)
    ):
        lines.extend(_plot_on_axis(ax, collection))
        if share_ylabel_on_first_column and index % num_cols != 0:
            axis_options = AxisOptions(**{**vars(axis_options), "ylabel": None})
        _apply_axis_options(ax, axis_options)

    for ax in flat_axes[len(series_collections) :]:
        ax.set_axis_off()

    figure.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        handles=_unique_label_handles(lines),
    )
    _save(figure, plot_file_path)
