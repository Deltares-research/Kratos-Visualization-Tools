#!/usr/bin/env python3
"""
====================================================================

⚠️  AI-ASSISTED PROTOTYPE — PROVENANCE & VALIDATION NOTICE

====================================================================

Author: Gennady Markelov

This contribution (scripts and documentation) was generated with AI assistance and reviewed on selected internal test cases. It is provided as a prototype and should not be considered production-ready.
Please perform independent review, validation, and testing before use.
 
====================================================================

Convert a Gmsh v4.x ASCII .msh file to a Kratos .mdpa file.

see msh_to_mdpa.md for detailes. 
"""

from __future__ import annotations

import argparse
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Optional

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "Gmsh"

from .conversion_config import (
    _config_section as _config_section,
    _configured_line_tags as _configured_line_tags,
    _declared_node_count as _declared_node_count,
    _entry_name as _entry_name,
    _get_expected_model_dimension as _get_expected_model_dimension,
    _get_node_only_boundary_tags as _get_node_only_boundary_tags,
    _line3_input_order as _line3_input_order,
    _load_conversion_config as _load_conversion_config,
    _pick_name_override as _pick_name_override,
    _render_name as _render_name,
    _resolve_element_name_from_config as _resolve_element_name_from_config,
    _validate_config_physical_name_references as _validate_config_physical_name_references,
)
from .mdpa_writer import (
    _safe_name as _safe_name,
    _soil_element_name as _soil_element_name,
    _write_mdpa as _write_mdpa,
)
from .msh_parser import (
    ElemRecord as ElemRecord,
    _collect_floats as _collect_floats,
    _collect_ints as _collect_ints,
    _parse_elements as _parse_elements,
    _parse_entities as _parse_entities,
    _parse_mesh_format as _parse_mesh_format,
    _parse_nodes as _parse_nodes,
    _parse_physical_names as _parse_physical_names,
    _read_sections as _read_sections,
)
from .orientation import (
    OrientationSpec as OrientationSpec,
    _AUTOMATIC_ORIENTATION as _AUTOMATIC_ORIENTATION,
    _apply_line_orientations as _apply_line_orientations,
    _build_oriented_edge_map as _build_oriented_edge_map,
    _chain_requires_flip as _chain_requires_flip,
    _check_and_optionally_fix_condition_orientation as _check_and_optionally_fix_condition_orientation,
    _consistent_chains as _consistent_chains,
    _element_corner_nodes as _element_corner_nodes,
    _element_oriented_edges as _element_oriented_edges,
    _flip_condition_conn as _flip_condition_conn,
    _flip_record as _flip_record,
    _map_quad_conn_to_ccw as _map_quad_conn_to_ccw,
    _orient_elements_for_output as _orient_elements_for_output,
    _orient_group as _orient_group,
    _parse_orientation as _parse_orientation,
    _print_orientation_summary as _print_orientation_summary,
    _signed_area as _signed_area,
)


def _reverse_configured_condition_orientations(
    conditions: list[ElemRecord],
    physical_names: dict[int, tuple[int, str]],
    config: dict[str, Any],
) -> list[ElemRecord]:
    """Reverse line conditions, including interior nodes, in configured physical groups.

    Lets a config override force a specific node order for a named boundary
    (e.g. to match an externally supplied reference `.mdpa`'s convention),
    even when the connectivity already matches its adjacent domain element
    edge (so `--fix-condition-orientation` would leave it untouched).
    """
    condition_cfg = _config_section(config, "conditions")
    names = condition_cfg.get("reverse_orientation_by_physical_name", [])
    if not names:
        return conditions
    if not isinstance(names, list):
        raise ValueError("Config 'conditions.reverse_orientation_by_physical_name' must be a list")
    configured_names = {str(n) for n in names}

    reversed_conditions: list[ElemRecord] = []
    for rec in conditions:
        rec_names = {physical_names.get(p, (None, ""))[1] for p in rec.physical_ids}
        if rec.entity_dim == 1 and len(rec.conn) >= 2 and rec_names & configured_names:
            reversed_conditions.append(
                ElemRecord(
                    eid=rec.eid,
                    prop_id=rec.prop_id,
                    conn=_flip_condition_conn(rec.conn),
                    physical_ids=rec.physical_ids,
                    elem_type=rec.elem_type,
                    entity_dim=rec.entity_dim,
                )
            )
        else:
            reversed_conditions.append(rec)
    return reversed_conditions


def _normalize_condition_line3_order(
    conditions: list[ElemRecord],
    config: dict[str, Any],
) -> list[ElemRecord]:
    """Convert configured CMC condition connectivity to canonical CCM order."""
    if _line3_input_order(config) != "cmc":
        return conditions

    normalized: list[ElemRecord] = []
    for rec in conditions:
        if rec.entity_dim == 1 and len(rec.conn) == 3:
            normalized.append(
                ElemRecord(
                    eid=rec.eid,
                    prop_id=rec.prop_id,
                    conn=(rec.conn[0], rec.conn[2], rec.conn[1]),
                    physical_ids=rec.physical_ids,
                    elem_type=rec.elem_type,
                    entity_dim=rec.entity_dim,
                )
            )
        else:
            normalized.append(rec)
    return normalized


def _promote_line_conditions_to_elements(
    conditions: list[ElemRecord],
    elements: list[ElemRecord],
    promote_tags: set[int],
    retain_condition_tags: set[int],
) -> tuple[list[ElemRecord], list[ElemRecord]]:
    """Promote structural lines to elements, retaining overlapping conditions.

    A line can belong to both a structural physical group (for example, the
    sheet pile) and a load physical group (for example, a wetted wall face).
    In that case the same connectivity must be emitted as both an Element and
    a Condition so both model parts can use the shared nodes.
    """
    if not promote_tags:
        return conditions, elements

    kept_conditions: list[ElemRecord] = []
    promoted_elements: list[ElemRecord] = []

    for rec in conditions:
        if set(rec.physical_ids).intersection(promote_tags):
            promoted_elements.append(
                ElemRecord(
                    eid=rec.eid,
                    prop_id=rec.prop_id,
                    conn=rec.conn,
                    physical_ids=rec.physical_ids,
                    elem_type=rec.elem_type,
                    entity_dim=1,
                )
            )
            if not set(rec.physical_ids).intersection(retain_condition_tags):
                continue
            kept_conditions.append(rec)
        else:
            kept_conditions.append(rec)

    return kept_conditions, elements + promoted_elements


def _reduce_line_elements_to_declared_node_count(
    elements: list[ElemRecord],
    physical_names: dict[int, tuple[int, str]],
    config: dict[str, Any],
) -> list[ElemRecord]:
    """Drop mid-side nodes of line elements whose configured name declares fewer nodes.

    Lets a node-to-node member (e.g. a 2-node truss anchor) be requested inside an
    otherwise second-order mesh. Gmsh writes second-order lines corner-corner-midside,
    so the leading nodes are the corners.
    """
    elem_cfg = _config_section(config, "elements")
    by_name = elem_cfg.get("by_physical_name", {})
    if not isinstance(by_name, dict):
        return elements

    reduced: list[ElemRecord] = []
    for rec in elements:
        element_name_override = _pick_name_override(rec, physical_names, by_name) if rec.entity_dim == 1 else None
        declared_node_count = _declared_node_count(element_name_override) if isinstance(element_name_override, str) else None
        if declared_node_count  is not None and 0 < declared_node_count  < len(rec.conn):
            reduced.append(
                ElemRecord(
                    eid=rec.eid,
                    prop_id=rec.prop_id,
                    conn=tuple(rec.conn[:declared_node_count ]),
                    physical_ids=rec.physical_ids,
                    elem_type=rec.elem_type,
                    entity_dim=rec.entity_dim,
                )
            )
        else:
            reduced.append(rec)

    return reduced


def _detach_line_elements_from_domain(
    nodes: dict[int, tuple[float, float, float]],
    elements: list[ElemRecord],
    physical_names: dict[int, tuple[int, str]],
    config: dict[str, Any],
) -> tuple[dict[int, tuple[float, float, float]], list[ElemRecord], dict[int, set[int]]]:
    """Detach configured line elements from the domain mesh they were embedded in.

    Models a node-to-node anchor: the member transfers force only through its end
    nodes, so every node it shares with the domain mesh is replaced by a coincident
    duplicate. Nodes shared with another structural line (a sheet pile, say) are
    kept, since that is a genuine structural connection. The duplicated (now free)
    nodes are returned per synthetic physical tag, to be written as a node-only
    support SubModelPart.
    """
    detached_cfg = config.get("detached_lines", {})
    if not detached_cfg:
        return nodes, elements, {}
    if not isinstance(detached_cfg, dict):
        raise ValueError("Config section 'detached_lines' must be an object")

    detached_tags = {
        tag: str(detached_cfg[name])
        for tag, (dim, name) in physical_names.items()
        if dim == 1 and name in detached_cfg
    }
    if not detached_tags:
        return nodes, elements, {}

    domain_node_ids: set[int] = set()
    structural_node_ids: set[int] = set()
    for rec in elements:
        if rec.entity_dim in (2, 3):
            domain_node_ids.update(rec.conn)
        elif rec.entity_dim == 1 and not set(rec.physical_ids).intersection(detached_tags):
            structural_node_ids.update(rec.conn)

    nodes = dict(nodes)
    next_free_node_id = max(nodes) + 1
    support_nodes_by_phys: dict[int, set[int]] = {}
    detached_elements: list[ElemRecord] = []

    for rec in elements:
        tags = set(rec.physical_ids).intersection(detached_tags)
        if rec.entity_dim != 1 or not tags:
            detached_elements.append(rec)
            continue

        new_conn: list[int] = []
        for nid in rec.conn:
            # Keep structural connections and nodes the domain never touches; duplicate the rest.
            if nid in structural_node_ids or nid not in domain_node_ids:
                new_conn.append(nid)
                continue
            nodes[next_free_node_id] = nodes[nid]
            new_conn.append(next_free_node_id)
            for tag in tags:
                support_nodes_by_phys.setdefault(tag, set()).add(next_free_node_id)
            next_free_node_id += 1

        detached_elements.append(
            ElemRecord(
                eid=rec.eid,
                prop_id=rec.prop_id,
                conn=tuple(new_conn),
                physical_ids=rec.physical_ids,
                elem_type=rec.elem_type,
                entity_dim=rec.entity_dim,
            )
        )

    # Re-key the free nodes onto synthetic physical tags so they are written as
    # their own node-only SubModelPart (the mesh has no group for them).
    support_tag = max(physical_names) + 1 if physical_names else 1
    renamed: dict[int, set[int]] = {}
    for tag, node_ids in support_nodes_by_phys.items():
        physical_names[support_tag] = (0, detached_tags[tag])
        renamed[support_tag] = node_ids
        support_tag += 1

    return nodes, detached_elements, renamed


def _convert_quad9_to_quad8(elements: list[ElemRecord]) -> tuple[list[ElemRecord], set[int]]:
    """Convert 2D 9-node quads (CCCCMMMMC) to 8-node quads (CCCCMMMM)."""
    converted: list[ElemRecord] = []
    removed_center_nodes: set[int] = set()

    for rec in elements:
        if rec.entity_dim == 2 and len(rec.conn) == 9:
            removed_center_nodes.add(rec.conn[8])
            converted.append(
                ElemRecord(
                    eid=rec.eid,
                    prop_id=rec.prop_id,
                    conn=tuple(rec.conn[:8]),
                    physical_ids=rec.physical_ids,
                    elem_type=rec.elem_type,
                    entity_dim=rec.entity_dim,
                )
            )
        else:
            converted.append(rec)

    return converted, removed_center_nodes


def _prune_unused_nodes(
    nodes: dict[int, tuple[float, float, float]],
    conditions: list[ElemRecord],
    elements: list[ElemRecord],
    node_only_boundary_nodes_by_phys: dict[int, set[int]],
) -> tuple[dict[int, tuple[float, float, float]], set[int]]:
    """Drop nodes that are no longer referenced by elements/conditions/submodelpart-node sets."""
    used_nodes: set[int] = set()

    for rec in elements:
        used_nodes.update(rec.conn)
    for rec in conditions:
        used_nodes.update(rec.conn)
    for node_ids in node_only_boundary_nodes_by_phys.values():
        used_nodes.update(node_ids)

    pruned_nodes = {nid: xyz for nid, xyz in nodes.items() if nid in used_nodes}
    removed_nodes = set(nodes.keys()) - set(pruned_nodes.keys())
    return pruned_nodes, removed_nodes


def _print_element_sizes(
    nodes: dict[int, tuple[float, float, float]],
    elements: list[ElemRecord],
) -> None:
    sizes: dict[str, list[float]] = {"Triangles": [], "Quadrilaterals": []}
    unsupported = 0
    for rec in elements:
        if rec.entity_dim == 1:
            continue
        if rec.entity_dim == 2 and rec.elem_type in (2, 9, 21, 23):
            a, b, c = (nodes[nid] for nid in rec.conn[:3])
            area = abs(_signed_area(a, b, c))
            sizes["Triangles"].append(math.sqrt(4.0 * area / math.sqrt(3.0)))
        elif rec.entity_dim == 2 and rec.elem_type in (3, 10, 16):
            a, b, c, d = (nodes[nid] for nid in rec.conn[:4])
            area = abs(_signed_area(a, b, c) + _signed_area(a, c, d))
            sizes["Quadrilaterals"].append(math.sqrt(area))
        else:
            unsupported += 1

    for shape, values in sizes.items():
        if values:
            print(f"{shape} area-equivalent size: minimum {min(values):.6g}, median {statistics.median(values):.6g}")
    if unsupported:
        print(f"Size statistics unavailable for {unsupported:,} unsupported domain elements")
    elif not any(sizes.values()):
        print("Size statistics unavailable: no 2D domain elements")


def convert(
    msh_path: Path,
    mdpa_path: Path,
    soil_element_family: str = "small_strain_diff_order",
    config_path: Optional[Path] = None,
    check_condition_orientation: bool = False,
    fix_condition_orientation: bool = False,
    fail_on_orientation_issues: bool = False,
    max_orientation_report: int = 50,
    keep_quad9: bool = False,
) -> None:
    config = _load_conversion_config(config_path)
    sections = _read_sections(msh_path)
    _parse_mesh_format(sections.get("MeshFormat", []))
    physical_names = _parse_physical_names(sections.get("PhysicalNames", []))
    entities = _parse_entities(sections.get("Entities", []))
    nodes = _parse_nodes(sections.get("Nodes", []))
    conditions, elements = _parse_elements(sections.get("Elements", []), entities)

    expected_dim = _get_expected_model_dimension(config)
    domain_dims = sorted({e.entity_dim for e in elements if e.entity_dim in (2, 3)})
    if len(domain_dims) > 1:
        raise ValueError(f"Mixed domain element dimensions found in mesh: {domain_dims}")
    inferred_dim = domain_dims[0] if domain_dims else 2
    if expected_dim is not None and domain_dims and expected_dim != inferred_dim:
        raise ValueError(
            f"Config dimension ({expected_dim}) does not match mesh domain element dimension ({inferred_dim})"
        )
    model_dimension = expected_dim if expected_dim is not None else inferred_dim

    _validate_config_physical_name_references(config, physical_names, model_dimension)
    conditions = _normalize_condition_line3_order(conditions, config)

    if not keep_quad9:
        elements, _removed_center_nodes = _convert_quad9_to_quad8(elements)

    node_only_boundary_tags = _get_node_only_boundary_tags(config, physical_names)
    node_only_boundary_nodes_by_phys: dict[int, set[int]] = {}
    if node_only_boundary_tags:
        kept_conditions: list[ElemRecord] = []
        for rec in conditions:
            if set(rec.physical_ids).intersection(node_only_boundary_tags):
                for ptag in rec.physical_ids:
                    if ptag in node_only_boundary_tags:
                        node_only_boundary_nodes_by_phys.setdefault(ptag, set()).update(rec.conn)
                continue
            kept_conditions.append(rec)
        conditions = kept_conditions

        for rec in elements:
            for ptag in rec.physical_ids:
                if ptag in node_only_boundary_tags:
                    node_only_boundary_nodes_by_phys.setdefault(ptag, set()).update(rec.conn)

    line_element_physical_tags = _configured_line_tags(config, physical_names, "elements")
    conditions, elements = _promote_line_conditions_to_elements(
        conditions,
        elements,
        line_element_physical_tags,
        _configured_line_tags(config, physical_names, "conditions"),
    )
    elements = _reduce_line_elements_to_declared_node_count(elements, physical_names, config)
    nodes, elements, support_nodes_by_phys = _detach_line_elements_from_domain(
        nodes, elements, physical_names, config
    )
    for ptag, node_ids in support_nodes_by_phys.items():
        node_only_boundary_nodes_by_phys.setdefault(ptag, set()).update(node_ids)

    # Match the MDPA writer's element reorientation before validating or fixing
    # condition edge directions. Otherwise the converter compares against raw
    # mesh connectivity while the written MDPA uses oriented elements.
    elements = _orient_elements_for_output(nodes, elements)

    conditions, orientation_summary = _check_and_optionally_fix_condition_orientation(
        conditions,
        elements,
        apply_fix=fix_condition_orientation,
    )
    has_issues = bool(
        orientation_summary["flipped"]
        or orientation_summary["no_adjacent"]
        or orientation_summary["unresolved"]
    )
    if check_condition_orientation or fix_condition_orientation or has_issues:
        _print_orientation_summary(
            orientation_summary,
            max_report=max_orientation_report,
            apply_fix=fix_condition_orientation,
        )
        if fail_on_orientation_issues and has_issues:
            raise ValueError(
                "Condition orientation issues found (see summary above). "
                "Use --fix-condition-orientation to auto-flip reversed conditions."
            )

    conditions = _reverse_configured_condition_orientations(conditions, physical_names, config)

    conditions = _apply_line_orientations(
        conditions,
        nodes,
        physical_names,
        _config_section(config, "conditions").get("by_physical_name", {}),
        "conditions",
        model_dimension,
    )
    elements = _apply_line_orientations(
        elements,
        nodes,
        physical_names,
        _config_section(config, "elements").get("by_physical_name", {}),
        "elements",
        model_dimension,
    )

    nodes, _removed_unused_nodes = _prune_unused_nodes(
        nodes,
        conditions,
        elements,
        node_only_boundary_nodes_by_phys,
    )

    _write_mdpa(
        mdpa_path,
        nodes,
        conditions,
        elements,
        physical_names,
        soil_element_family,
        config,
        model_dimension,
        node_only_boundary_nodes_by_phys,
        line_element_physical_tags,
    )

    domain_elements = sum(rec.entity_dim in (2, 3) for rec in elements)
    line_elements = sum(rec.entity_dim == 1 for rec in elements)
    print(f"Nodes: {len(nodes):,}")
    print(f"Elements: {len(elements):,} (domain: {domain_elements:,}, structural lines: {line_elements:,})")
    print(f"Conditions: {len(conditions):,}")
    _print_element_sizes(nodes, elements)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert Gmsh v4 ASCII .msh to Kratos .mdpa")
    parser.add_argument("input_msh", nargs="?", default="input.msh", help="Input .msh file")
    parser.add_argument("output_mdpa", nargs="?", default="output.mdpa", help="Output .mdpa file")
    parser.add_argument(
        "--soil-element-family",
        choices=("small_strain_diff_order", "upw_small_strain"),
        default="small_strain_diff_order",
        help=(
            "Soil element family for domain elements (2D/3D): "
            "small_strain_diff_order -> SmallStrainUPwDiffOrderElement(2D|3D)*N, "
            "upw_small_strain -> UPwSmallStrainElement(2D|3D)*N"
        ),
    )
    parser.add_argument(
        "--config-json",
        default=None,
        help=(
            "Optional JSON config file with keys: dimension, elements(default/by_physical_name), "
            "conditions(default/by_physical_name), "
            "boundaries_nodes_only(physical_names)."
        ),
    )
    parser.add_argument(
        "--keep-quad9",
        action="store_true",
        help="Keep 9-node quadrilaterals instead of converting them to 8-node quadrilaterals.",
    )
    parser.add_argument(
        "--check-condition-orientation",
        action="store_true",
        help=(
            "Validate line-condition orientation against adjacent 2D element edges and print a summary."
        ),
    )
    parser.add_argument(
        "--fix-condition-orientation",
        action="store_true",
        help=(
            "Auto-flip reversed line conditions (swap first two node IDs) when only reversed adjacent edge is found."
        ),
    )
    parser.add_argument(
        "--fail-on-orientation-issues",
        action="store_true",
        help=(
            "Return an error if flipped/no-adjacent/unresolved orientation issues are detected "
            "during condition-orientation validation."
        ),
    )
    parser.add_argument(
        "--max-orientation-report",
        type=int,
        default=50,
        help="Maximum number of condition IDs shown per orientation category.",
    )
    args = parser.parse_args()

    in_path = Path(args.input_msh).expanduser().resolve()
    out_path = Path(args.output_mdpa).expanduser().resolve()

    if not in_path.exists():
        raise FileNotFoundError(f"Input mesh not found: {in_path}")

    cfg_path = Path(args.config_json).expanduser().resolve() if args.config_json else None
    if cfg_path and not cfg_path.exists():
        raise FileNotFoundError(f"Config JSON not found: {cfg_path}")

    convert(
        in_path,
        out_path,
        args.soil_element_family,
        cfg_path,
        check_condition_orientation=args.check_condition_orientation,
        fix_condition_orientation=args.fix_condition_orientation,
        fail_on_orientation_issues=args.fail_on_orientation_issues,
        max_orientation_report=args.max_orientation_report,
        keep_quad9=args.keep_quad9,
    )
    print(f"Wrote: {out_path}")


if __name__ == "__main__":
    main()
