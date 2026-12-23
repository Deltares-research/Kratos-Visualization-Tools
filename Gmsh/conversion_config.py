"""Load, validate, and resolve converter configuration."""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Any, Optional

from .msh_parser import ElemRecord
from .orientation import _AUTOMATIC_ORIENTATION, _parse_orientation


def _configured_line_tags(
    config: dict[str, Any],
    physical_names: dict[int, tuple[int, str]],
    section_name: str,
) -> set[int]:
    """Return line groups named in the given config section's by_physical_name."""
    section = _config_section(config, section_name)
    by_name = section.get("by_physical_name", {})
    if not isinstance(by_name, dict):
        return set()

    return {
        tag
        for tag, (dim, name) in physical_names.items()
        if dim == 1 and name in by_name
    }


def _line3_input_order(config: dict[str, Any]) -> str:
    line3_input_order = str(_config_section(config, "conditions").get("line3_input_order", "ccm")).lower()
    if line3_input_order not in ("ccm", "cmc"):
        raise ValueError("Config 'conditions.line3_input_order' must be 'corner-corner-mid' or 'corner-mid-corner'")
    return line3_input_order


def _entry_name(entry: Any) -> Any:
    """Return the Kratos name of a by_physical_name entry (plain string or {name, orientation})."""
    if isinstance(entry, dict):
        return entry.get("name")
    return entry


def _declared_node_count(kratos_name: str) -> Optional[int]:
    """Return the node count declared by a Kratos element name, e.g. 2 for '...2D2N'."""
    match = re.search(r"(\d+)N$", kratos_name)
    return int(match.group(1)) if match else None


def _load_conversion_config(config_path: Optional[Path]) -> dict[str, Any]:
    if config_path is None:
        return {}
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Config JSON root must be an object")
    return raw


def _render_name(template: str, dim_token: str, node_count: int) -> str:
    # Support both explicit format templates and simple base names.
    if "{" in template and "}" in template:
        return template.format(dim=dim_token, nn=node_count)
    if template.endswith("Element") or template.endswith("Condition"):
        return f"{template}{dim_token}{node_count}N"
    return template


def _pick_name_override(
    rec: ElemRecord,
    physical_names: dict[int, tuple[int, str]],
    by_name: dict[str, Any],
) -> Optional[str]:
    if not rec.physical_ids:
        return None

    for ptag in rec.physical_ids:
        p_name = physical_names.get(ptag, (None, ""))[1]
        if p_name in by_name:
            return _entry_name(by_name[p_name])

    return None


def _resolve_element_name_from_config(
    rec: ElemRecord,
    node_count: int,
    model_dimension: int,
    physical_names: dict[int, tuple[int, str]],
    elem_by_name: dict[str, str],
    elem_default_template: Any,
) -> Optional[str]:
    """Resolve an element name from config overrides/default templates.

    Returns None when no config-based name is available.
    """
    dim_token = f"{model_dimension}D" if rec.entity_dim == 1 else f"{rec.entity_dim}D"
    override = _pick_name_override(rec, physical_names, elem_by_name)
    if override is not None:
        return _render_name(override, dim_token, node_count)
    if isinstance(elem_default_template, str):
        return _render_name(elem_default_template, dim_token, node_count)
    return None


def _config_section(config: dict[str, Any], section_name: str) -> dict[str, Any]:
    sec = config.get(section_name, {})
    if not isinstance(sec, dict):
        raise ValueError(f"Config section '{section_name}' must be an object")
    return sec


def _get_expected_model_dimension(config: dict[str, Any]) -> Optional[int]:
    value = config.get("dimension")
    if value is None:
        return None
    if value not in (2, 3):
        raise ValueError("Config key 'dimension' must be 2 or 3")
    return int(value)


def _get_node_only_boundary_tags(
    config: dict[str, Any],
    physical_names: dict[int, tuple[int, str]],
) -> set[int]:
    section = _config_section(config, "boundaries_nodes_only")
    names = section.get("physical_names", [])

    if names and not isinstance(names, list):
        raise ValueError("Config 'boundaries_nodes_only.physical_names' must be a list")

    out: set[int] = set()

    requested_names = {str(n) for n in names}
    if requested_names:
        for ptag, (dim, name) in physical_names.items():
            if dim in (1, 2, 3) and name in requested_names:
                out.add(ptag)

    return out


def _validate_config_physical_name_references(
    config: dict[str, Any],
    physical_names: dict[int, tuple[int, str]],
    model_dimension: int,
) -> None:
    """Validate config references and reject legacy numeric-tag mappings."""
    for section_name in ("elements", "conditions", "boundaries_nodes_only"):
        section = _config_section(config, section_name)
        if "by_physical_tag" in section:
            raise ValueError(
                f"Config '{section_name}.by_physical_tag' is no longer supported. "
                f"Use '{section_name}.by_physical_name' instead."
            )

    available_names = sorted({name for _dim, name in physical_names.values()})
    available_set = set(available_names)

    missing_refs: list[tuple[str, str]] = []

    elem_cfg = _config_section(config, "elements")
    elem_by_name = elem_cfg.get("by_physical_name", {})
    if elem_by_name and not isinstance(elem_by_name, dict):
        raise ValueError("Config 'elements.by_physical_name' must be an object")
    if isinstance(elem_by_name, dict):
        for name, entry in elem_by_name.items():
            _parse_orientation(entry, f"elements.by_physical_name.{name}", model_dimension)
            if str(name) not in available_set:
                missing_refs.append(("elements.by_physical_name", str(name)))

    cond_cfg = _config_section(config, "conditions")
    cond_by_name = cond_cfg.get("by_physical_name", {})
    if cond_by_name and not isinstance(cond_by_name, dict):
        raise ValueError("Config 'conditions.by_physical_name' must be an object")
    if isinstance(cond_by_name, dict):
        for name, entry in cond_by_name.items():
            _parse_orientation(entry, f"conditions.by_physical_name.{name}", model_dimension)
            if str(name) not in available_set:
                missing_refs.append(("conditions.by_physical_name", str(name)))

    boundaries_cfg = _config_section(config, "boundaries_nodes_only")
    boundary_names = boundaries_cfg.get("physical_names", [])
    if boundary_names and not isinstance(boundary_names, list):
        raise ValueError("Config 'boundaries_nodes_only.physical_names' must be a list")
    if isinstance(boundary_names, list):
        for i, name in enumerate(boundary_names):
            name_str = str(name)
            if name_str not in available_set:
                missing_refs.append((f"boundaries_nodes_only.physical_names[{i}]", name_str))

    detached_cfg = _config_section(config, "detached_lines")
    for name in detached_cfg:
        if str(name) not in available_set:
            missing_refs.append(("detached_lines", str(name)))

    reverse_orientation_names = cond_cfg.get("reverse_orientation_by_physical_name", [])
    if reverse_orientation_names and not isinstance(reverse_orientation_names, list):
        raise ValueError("Config 'conditions.reverse_orientation_by_physical_name' must be a list")
    if isinstance(reverse_orientation_names, list):
        for name in reverse_orientation_names:
            name_str = str(name)
            if name_str not in available_set:
                missing_refs.append(("conditions.reverse_orientation_by_physical_name", str(name)))

            location = f"conditions.by_physical_name.{name_str}"
            if isinstance(cond_by_name, dict) and str(name) in cond_by_name:
                if (
                    _parse_orientation(
                        cond_by_name[str(name)], location, model_dimension
                    )
                    != _AUTOMATIC_ORIENTATION
                ):
                    raise ValueError(
                        f"Physical name '{name}' has both an explicit orientation and "
                        "'conditions.reverse_orientation_by_physical_name'; use only one"
                    )

    if missing_refs:
        lines = ["Config references physical names that are not present in the mesh:"]
        for location, missing_name in missing_refs:
            suggestions = difflib.get_close_matches(missing_name, available_names, n=3, cutoff=0.5)
            if suggestions:
                lines.append(
                    f" - {location}: '{missing_name}' (did you mean: {', '.join(repr(s) for s in suggestions)})"
                )
            else:
                lines.append(f" - {location}: '{missing_name}'")

        lines.append("Available physical names:")
        lines.append(" - " + ", ".join(available_names))
        raise ValueError("\n".join(lines))
