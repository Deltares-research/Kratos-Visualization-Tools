"""GiD visualization settings and profile-path configuration."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


def parse_profile_path(value) -> Optional[List[Tuple[float, float]]]:
    if value is None or value == "":
        return None

    raw_points = value.split(";") if isinstance(value, str) else value
    points = []
    try:
        for raw_point in raw_points:
            if isinstance(raw_point, str):
                coordinates = raw_point.split(",")
            else:
                coordinates = raw_point
            if len(coordinates) != 2:
                raise ValueError
            points.append((float(coordinates[0]), float(coordinates[1])))
    except (TypeError, ValueError):
        raise ValueError("Profile path must contain points formatted as x,y;x,y;...")

    if len(points) < 2:
        raise ValueError("Profile path must contain at least two x,y points.")
    return points


def parse_axis_limits(value, name: str) -> Optional[Tuple[float, float]]:
    if value is None:
        return None
    message = f"{name} must contain two distinct finite numbers."
    if (not isinstance(value, (list, tuple)) or len(value) != 2 or
            any(isinstance(number, bool) or not isinstance(number, (int, float))
                for number in value)):
        raise ValueError(message)
    try:
        lower, upper = float(value[0]), float(value[1])
    except OverflowError as error:
        raise ValueError(message) from error
    if not math.isfinite(lower) or not math.isfinite(upper) or lower == upper:
        raise ValueError(message)
    return lower, upper


def load_visualization_settings(settings_path: Path) -> Dict[str, object]:
    try:
        settings = json.loads(settings_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid settings JSON in {settings_path}: {exc}") from exc

    if not isinstance(settings, dict):
        raise ValueError(f"Settings file must contain a JSON object: {settings_path}")
    mode = settings.get("mode")
    if mode not in ("single", "comparison"):
        raise ValueError("Settings mode must be 'single' or 'comparison'.")
    return settings


def apply_visualization_settings(args, settings: Dict[str, object]):
    for argument, setting in (
        ("result", "result"),
        ("step", "step"),
        ("location", "location"),
        ("component", "component"),
        ("tensor_component", "tensor_component"),
        ("profile_x", "profile_x"),
        ("profile_path", "profile_path"),
        ("x_tol", "x_tol"),
        ("active", "active_submodelpart"),
        ("isolines", "show_isolines"),
        ("isoline_labels", "show_isoline_labels"),
        ("profile", "show_profile"),
        ("colormap", "colormap"),
        ("color_scale", "color_scale"),
        ("color_linthresh", "color_linthresh"),
        ("contour_levels", "contour_levels"),
        ("comparison_style", "style"),
        ("vmin", "vmin"),
        ("vmax", "vmax"),
        ("inspection_method", "inspection_method"),
    ):
        if setting in settings and settings[setting] is not None:
            setattr(args, argument, settings[setting])

    if "show_domain_edge" in settings:
        args.no_domain_edge = not bool(settings["show_domain_edge"])
    args.initial_show_gradient = bool(settings.get("show_gradient", False))
    args.initial_show_mesh = bool(settings.get("show_mesh", False))
    args.initial_show_walls = bool(settings.get("show_walls", False))
    args.initial_colormap = settings.get("colormap")
    args.initial_show_deformation = bool(settings.get("show_deformation", False))
    args.initial_deformation_scale = float(settings.get("deformation_scale", 1.0))
    args.plot_title = settings.get("plot_title", "")
    if not isinstance(args.plot_title, str):
        raise ValueError("Plot title must be text.")
    args.xlim = parse_axis_limits(settings.get("xlim"), "xlim")
    args.ylim = parse_axis_limits(settings.get("ylim"), "ylim")
    definitions = settings.get("calculated_fields", {})
    if not isinstance(definitions, dict) or not all(
            isinstance(name, str) and isinstance(formula, str)
            for name, formula in definitions.items()):
        raise ValueError("calculated_fields must map field names to formula strings.")
    args.calculated_fields = definitions
