"""Write converted mesh records in Kratos MDPA format."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .conversion_config import (
    _config_section,
    _declared_node_count,
    _line3_input_order,
    _pick_name_override,
    _render_name,
    _resolve_element_name_from_config,
)
from .msh_parser import ElemRecord
from .orientation import _orient_elements_for_output


def _safe_name(name: str, tag: int) -> str:
    s = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)
    s = s.strip("_")
    if not s:
        s = f"Group_{tag}"
    if s[0].isdigit():
        s = f"G_{s}"
    return s


def _soil_element_name(entity_dim: int, node_count: int, family: str) -> str:
    if entity_dim == 2:
        dim_tag = "2D"
    elif entity_dim == 3:
        dim_tag = "3D"
    else:
        raise ValueError(f"Unsupported soil element entity dimension: {entity_dim}")

    if family == "small_strain_diff_order":
        return f"SmallStrainUPwDiffOrderElement{dim_tag}{node_count}N"
    if family == "upw_small_strain":
        return f"UPwSmallStrainElement{dim_tag}{node_count}N"
    raise ValueError(f"Unsupported soil element family: {family}")


def _write_mdpa(
    out_path: Path,
    nodes: dict[int, tuple[float, float, float]],
    conditions: list[ElemRecord],
    elements: list[ElemRecord],
    physical_names: dict[int, tuple[int, str]],
    soil_element_family: str,
    config: dict[str, Any],
    model_dimension: int,
    node_only_boundary_nodes_by_phys: dict[int, set[int]],
    line_element_physical_tags: set[int],
) -> None:
    def _format_coord(value: float) -> str:
        if float(value).is_integer():
            text = f"{value:.1f}"
        else:
            text = f"{value:.16g}"
        if "." not in text and "e" not in text and "E" not in text:
            text += ".0"
        return text

    # Build physical groups from element/condition assignments
    phys_to_elements: dict[int, list[int]] = {}
    phys_to_conditions: dict[int, list[int]] = {}
    phys_to_nodes: dict[int, set[int]] = {}

    for rec in elements:
        for p in rec.physical_ids:
            if p not in node_only_boundary_nodes_by_phys:
                phys_to_elements.setdefault(p, []).append(rec.eid)
            phys_to_nodes.setdefault(p, set()).update(rec.conn)

    for rec in conditions:
        for p in rec.physical_ids:
            phys_to_conditions.setdefault(p, []).append(rec.eid)
            phys_to_nodes.setdefault(p, set()).update(rec.conn)

    for ptag, node_ids in node_only_boundary_nodes_by_phys.items():
        phys_to_nodes.setdefault(ptag, set()).update(node_ids)

    lines: list[str] = []

    # Keep a default Properties block for downstream compatibility.
    lines.append("Begin Properties 0")
    lines.append("End Properties")
    lines.append("")

    lines.append("Begin Nodes")
    for nid in sorted(nodes):
        x, y, z = nodes[nid]
        lines.append(f"  {nid} {_format_coord(x)} {_format_coord(y)} {_format_coord(z)}")
    lines.append("End Nodes")
    lines.append("")

    elem_cfg = _config_section(config, "elements")
    cond_cfg = _config_section(config, "conditions")
    elem_default_template = elem_cfg.get("default")
    cond_default_template = cond_cfg.get("default", f"LineCondition{model_dimension}D{{nn}}N")
    elem_by_name = elem_cfg.get("by_physical_name", {})
    cond_by_name = cond_cfg.get("by_physical_name", {})

    if elem_by_name and not isinstance(elem_by_name, dict):
        raise ValueError("Config 'elements.by_physical_name' must be an object")
    if cond_by_name and not isinstance(cond_by_name, dict):
        raise ValueError("Config 'conditions.by_physical_name' must be an object")

    # Group parsed records by output block name.
    elem_groups: dict[str, list[ElemRecord]] = {}
    for e in elements:
        nn = len(e.conn)
        if e.entity_dim in (2, 3):
            kr_name = _resolve_element_name_from_config(
                e,
                nn,
                model_dimension,
                physical_names,
                elem_by_name,
                elem_default_template,
            )
            if kr_name is None:
                kr_name = _soil_element_name(e.entity_dim, nn, soil_element_family)
            declared_nodes = _declared_node_count(kr_name)
            if e.entity_dim == 2 and nn == 9 and declared_nodes is not None and declared_nodes != nn:
                raise ValueError(
                    f"Element {e.eid} has 9 nodes but configured type '{kr_name}' "
                    f"declares {declared_nodes}"
                )
        elif e.entity_dim == 1:
            kr_name = _resolve_element_name_from_config(
                e,
                nn,
                model_dimension,
                physical_names,
                elem_by_name,
                elem_default_template,
            )
            if kr_name is None:
                # Backward-compatible fallback when no element naming is provided.
                kr_name = f"LinearTimoshenkoCurvedBeamElement{model_dimension}D{nn}N"
        else:
            continue
        elem_groups.setdefault(kr_name, []).append(e)

    # Compute the finalized connectivity for every element first. This
    # guarantees that the same ordering is used when emitting Elements and
    # when building Condition face mappings.
    oriented_elements = _orient_elements_for_output(nodes, elements)
    final_conn_by_eid: dict[int, list[int]] = {rec.eid: list(rec.conn) for rec in oriented_elements}

    for kr_name in sorted(elem_groups):
        lines.append(f"Begin Elements {kr_name}")
        for rec in sorted(elem_groups[kr_name], key=lambda r: r.eid):
            out_conn = final_conn_by_eid.get(rec.eid, list(rec.conn))
            lines.append(f"  {rec.eid} {rec.prop_id} {' '.join(map(str, out_conn))}")
        lines.append("End Elements")
        lines.append("")

    cond_groups: dict[tuple[int, int], list[ElemRecord]] = {}
    for c in conditions:
        key = (c.entity_dim, len(c.conn))
        cond_groups.setdefault(key, []).append(c)

    _line3_input_order(config)

    for (dim, nn) in sorted(cond_groups):
        if dim != 1:
            continue
        dim_token = f"{model_dimension}D"
        # Apply per-physical overrides at record level.
        condition_name_groups: dict[str, list[ElemRecord]] = {}
        for rec in cond_groups[(dim, nn)]:
            override = _pick_name_override(rec, physical_names, cond_by_name)
            name_template = override if override is not None else cond_default_template
            if not isinstance(name_template, str):
                raise ValueError("Config 'conditions.default' and overrides must be strings")
            cond_name = _render_name(name_template, dim_token, nn)
            condition_name_groups.setdefault(cond_name, []).append(rec)

        for kr_name in sorted(condition_name_groups):
            lines.append(f"Begin Conditions {kr_name}")
            for rec in sorted(condition_name_groups[kr_name], key=lambda r: r.eid):
                lines.append(f"  {rec.eid} {rec.prop_id} {' '.join(map(str, rec.conn))}")
            lines.append("End Conditions")
            lines.append("")

    # SubModelParts from physical names
    all_phys = sorted(set(phys_to_elements) | set(phys_to_conditions) | set(phys_to_nodes))
    used_names = set()
    for ptag in all_phys:
        dim_name = physical_names.get(ptag)
        raw_name = dim_name[1] if dim_name else f"Physical_{ptag}"
        name = _safe_name(raw_name, ptag)
        if name in used_names:
            name = f"{name}_{ptag}"
        used_names.add(name)

        cond_ids = sorted(set(phys_to_conditions.get(ptag, [])))
        elem_ids = sorted(set(phys_to_elements.get(ptag, [])))

        # A line can belong to both a structural group (sheet pile) and a load group
        # (wetted wall face), so the same connectivity is emitted as an Element and a
        # Condition. Each SubModelPart must then list only the kind it represents.
        if ptag in line_element_physical_tags:
            cond_ids = []
        elif cond_ids:
            elem_ids = []

        node_ids = set(phys_to_nodes.get(ptag, set()))
        elem_map = {e.eid: e for e in elements}
        cond_map = {c.eid: c for c in conditions}
        for eid in elem_ids:
            node_ids.update(elem_map[eid].conn)
        for cid in cond_ids:
            node_ids.update(cond_map[cid].conn)

        lines.append(f"Begin SubModelPart {name}")

        lines.append("  Begin SubModelPartNodes")
        for nid in sorted(node_ids):
            lines.append(f"    {nid}")
        lines.append("  End SubModelPartNodes")

        # Only write SubModelPartElements if there are elements
        if elem_ids:
            lines.append("  Begin SubModelPartElements")
            for eid in elem_ids:
                lines.append(f"    {eid}")
            lines.append("  End SubModelPartElements")

        if cond_ids:
            lines.append("  Begin SubModelPartConditions")
            for cid in cond_ids:
                lines.append(f"    {cid}")
            lines.append("  End SubModelPartConditions")

        lines.append("End SubModelPart")
        lines.append("")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
