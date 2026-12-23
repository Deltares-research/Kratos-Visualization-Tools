"""GiD contour and domain-boundary drawing primitives."""

from __future__ import annotations

from collections import defaultdict
import math
from numbers import Real
from typing import Optional

import numpy as np
import matplotlib.tri as mtri
from matplotlib.colors import Normalize, SymLogNorm

from .calculations import line_element_node_path


def color_normalization(scale: str, linthresh: Optional[float], vmin, vmax):
    if scale not in ("linear", "symlog"):
        raise ValueError("Color scale must be 'linear' or 'symlog'.")
    if linthresh is not None and (
        isinstance(linthresh, bool) or not isinstance(linthresh, Real)
        or not math.isfinite(linthresh) or linthresh <= 0
    ):
        raise ValueError("Color linear threshold must be a positive finite number.")
    if scale == "linear":
        return Normalize(vmin=vmin, vmax=vmax)
    if linthresh is None:
        magnitude = max(abs(vmin or 0.0), abs(vmax or 0.0))
        linthresh = max(magnitude * 0.01, np.finfo(float).tiny) if magnitude else 1.0
    return SymLogNorm(linthresh=linthresh, vmin=vmin, vmax=vmax)


def draw_element_mesh(ax, elements, id_to_pos, xy, *, section=False, **style):
    """Draw element perimeters, not the triangles used for interpolation."""
    indices = []
    for _, nodes in elements:
        if section or len(nodes) in (3, 4):
            boundary = nodes
        elif len(nodes) == 6:
            boundary = [nodes[i] for i in (0, 3, 1, 4, 2, 5)]
        elif len(nodes) in (8, 9):
            boundary = [nodes[i] for i in (0, 4, 1, 5, 2, 6, 3, 7)]
        elif len(nodes) in (10, 15):
            boundary = nodes[:3]
        else:
            continue
        if len(boundary) < 3 or any(node not in id_to_pos for node in boundary):
            continue
        indices.extend(id_to_pos[node] for node in boundary)
        indices.extend((id_to_pos[boundary[0]], -1))

    if not indices:
        return []
    coordinates = np.vstack((xy, [np.nan, np.nan]))[indices]
    return ax.plot(coordinates[:, 0], coordinates[:, 1], **style)


def draw_wall_lines(ax, line_meshes, nodes, *, axes=(0, 1)):
    """Overlay original line-element geometry, independent of result availability."""
    coordinates = []
    for _, _, elements in line_meshes:
        for element_id, node_ids, _ in elements:
            path = line_element_node_path(node_ids)
            if any(node not in nodes for node in path):
                raise ValueError(f"Wall element {element_id} contains nodes missing from the mesh.")
            points = np.asarray([[nodes[node][axis] for axis in axes] for node in path], dtype=float)
            if not np.all(np.isfinite(points)):
                raise ValueError(f"Wall element {element_id} has nonfinite coordinates.")
            coordinates.extend(points)
            coordinates.append((np.nan, np.nan))
    if not coordinates:
        return []
    points = np.asarray(coordinates)
    return ax.plot(points[:, 0], points[:, 1], color="black", linewidth=2.5,
                   zorder=4, solid_capstyle="round")


def draw_scalar_isolines(
    ax,
    tri: Optional[mtri.Triangulation],
    scalar: np.ndarray,
    vmin: Optional[float],
    vmax: Optional[float],
    color: str = "black",
    count: int = 12,
    show_labels: bool = False,
    linestyle: str = "solid",
):
    """Draw isolines over a scalar triangulation."""
    if tri is None or count < 2:
        return None
    valid = np.isfinite(scalar)
    if np.count_nonzero(valid) < 3:
        return None

    triangles = np.asarray(tri.triangles, dtype=int)
    finite_triangles = np.all(valid[triangles], axis=1)
    if not np.any(finite_triangles):
        return None
    finite_tri = mtri.Triangulation(tri.x, tri.y, triangles[finite_triangles])

    lower = float(np.nanmin(scalar[valid])) if vmin is None else float(vmin)
    upper = float(np.nanmax(scalar[valid])) if vmax is None else float(vmax)
    if lower == upper:
        return None
    levels = np.linspace(lower, upper, count)
    contour_scalar = np.asarray(scalar, dtype=float).copy()
    contour_scalar[~valid] = 0.0
    contours = ax.tricontour(
        finite_tri,
        contour_scalar,
        levels=levels,
        colors=color,
        linewidths=0.8,
        linestyles=linestyle,
    )
    if show_labels:
        ax.clabel(contours, inline=True, inline_spacing=3, fontsize=7, fmt="%g")
    return contours


def draw_triangulation_boundary(
    ax,
    tri: Optional[mtri.Triangulation],
    color: str = "dimgray",
    linewidth: float = 1.2,
    linestyle: str = "-",
):
    """Draw edges belonging to only one triangle, i.e. the domain boundary."""
    if tri is None or tri.triangles.size == 0:
        return []

    edge_counts = defaultdict(int)
    for triangle in np.asarray(tri.triangles, dtype=int):
        for first, second in ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0])):
            edge_counts[tuple(sorted((int(first), int(second))))] += 1

    artists = []
    for first, second in (edge for edge, count in edge_counts.items() if count == 1):
        artists.extend(
            ax.plot(
                [tri.x[first], tri.x[second]],
                [tri.y[first], tri.y[second]],
                color=color,
                linewidth=linewidth,
                linestyle=linestyle,
            )
        )
    return artists


