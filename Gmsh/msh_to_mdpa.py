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
import difflib
import json
import math
import re
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional


@dataclass
class ElemRecord:
    eid: int
    prop_id: int
    conn: tuple[int, ...]
    physical_ids: tuple[int, ...]
    elem_type: int = 0
    entity_dim: int = 0


def _element_corner_nodes(conn: tuple[int, ...]) -> list[int]:
    nn = len(conn)
    if nn in (3, 6, 10):
        return list(conn[:3])
    if nn in (4, 8, 9):
        return list(conn[:4])
    return []


def _element_oriented_edges(conn: tuple[int, ...]) -> list[tuple[int, int]]:
    corners = _element_corner_nodes(conn)
    if len(corners) == 3:
        n0, n1, n2 = corners
        return [(n0, n1), (n1, n2), (n2, n0)]
    if len(corners) == 4:
        n0, n1, n2, n3 = corners
        return [(n0, n1), (n1, n2), (n2, n3), (n3, n0)]
    return []


def _build_oriented_edge_map(elements: Iterable[ElemRecord]) -> dict[tuple[int, int], set[int]]:
    edge_map: dict[tuple[int, int], set[int]] = {}
    for e in elements:
        if e.entity_dim != 2:
            continue
        for edge in _element_oriented_edges(e.conn):
            edge_map.setdefault(edge, set()).add(e.eid)
    return edge_map


def _flip_condition_conn(conn: tuple[int, ...]) -> tuple[int, ...]:
    if len(conn) < 2:
        return tuple(conn)
    out = list(conn)
    out[0], out[1] = out[1], out[0]
    return tuple(out)


def _check_and_optionally_fix_condition_orientation(
    conditions: list[ElemRecord],
    elements: list[ElemRecord],
    apply_fix: bool,
) -> tuple[list[ElemRecord], dict[str, list[int]]]:
    """Compare line-condition orientation against adjacent 2D element edges.

    Returns possibly-updated conditions and category buckets keyed by:
    ok, flipped, no_adjacent, unresolved.
    """
    edge_map = _build_oriented_edge_map(elements)

    ok: list[int] = []
    flipped: list[int] = []
    no_adjacent: list[int] = []
    unresolved: list[int] = []

    updated: list[ElemRecord] = []
    for rec in conditions:
        if rec.entity_dim != 1 or len(rec.conn) < 2:
            unresolved.append(rec.eid)
            updated.append(rec)
            continue

        edge = (rec.conn[0], rec.conn[1])
        same = edge_map.get(edge, set())
        rev = edge_map.get((edge[1], edge[0]), set())

        if same:
            ok.append(rec.eid)
            updated.append(rec)
            continue

        if rev:
            flipped.append(rec.eid)
            if apply_fix:
                updated.append(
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
                updated.append(rec)
            continue

        no_adjacent.append(rec.eid)
        updated.append(rec)

    summary = {
        "ok": ok,
        "flipped": flipped,
        "no_adjacent": no_adjacent,
        "unresolved": unresolved,
    }
    return updated, summary


def _print_orientation_summary(
    summary: dict[str, list[int]],
    max_report: int,
    apply_fix: bool,
) -> None:
    def show(label: str, ids: list[int]) -> None:
        if not ids:
            print(f"{label}: 0")
            return
        head = ids[:max_report]
        suffix = "" if len(ids) <= max_report else f" ... (+{len(ids) - max_report} more)"
        print(f"{label}: {len(ids)} -> {head}{suffix}")

    print("Condition orientation check:")
    show("  OK (orientation matches element edge)", summary["ok"])
    if apply_fix:
        show("  FLIPPED (auto-fixed reversed edge)", summary["flipped"])
    else:
        show("  FLIPPED (reversed edge found)", summary["flipped"])
    show("  NO_ADJACENT (no matching element edge in either direction)", summary["no_adjacent"])
    show("  UNRESOLVED (invalid/non-line conditions)", summary["unresolved"])


def _read_sections(file_path: Path) -> dict[str, list[str]]:
    sections: dict[str, list[str]] = {}
    current = None
    for raw in file_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("$"):
            if line.startswith("$End"):
                current = None
            else:
                current = line[1:]
                sections[current] = []
            continue
        if current is not None:
            sections[current].append(line)
    return sections


def _parse_mesh_format(lines: list[str]) -> None:
    if not lines:
        raise ValueError("Missing $MeshFormat section")
    parts = lines[0].split()
    if len(parts) < 3:
        raise ValueError("Invalid $MeshFormat header")
    version = parts[0]
    file_type = int(parts[1])
    if file_type != 0:
        raise ValueError("Only ASCII .msh files are supported")
    if not version.startswith("4."):
        raise ValueError(f"Only Gmsh 4.x is supported, found {version}")


def _parse_physical_names(lines: list[str]) -> dict[int, tuple[int, str]]:
    if not lines:
        return {}
    n = int(lines[0])
    out: dict[int, tuple[int, str]] = {}
    for i in range(1, 1 + n):
        parts = lines[i].split(maxsplit=2)
        dim = int(parts[0])
        tag = int(parts[1])
        name = parts[2].strip().strip('"')
        out[tag] = (dim, name)
    return out


def _parse_entities(lines: list[str]) -> dict[tuple[int, int], tuple[int, ...]]:
    if not lines:
        raise ValueError("Missing $Entities section")
    n_points, n_curves, n_surfaces, n_volumes = map(int, lines[0].split())
    idx = 1
    out: dict[tuple[int, int], tuple[int, ...]] = {}

    # Points: tag x y z numPhysicalTags phys...
    for _ in range(n_points):
        parts = lines[idx].split()
        idx += 1
        tag = int(parts[0])
        n_phys = int(parts[4])
        phys = tuple(int(v) for v in parts[5 : 5 + n_phys])
        out[(0, tag)] = phys

    # Curves: tag minX minY minZ maxX maxY maxZ numPhysicalTags phys... numBoundingPoints ...
    for _ in range(n_curves):
        parts = lines[idx].split()
        idx += 1
        tag = int(parts[0])
        n_phys = int(parts[7])
        phys = tuple(int(v) for v in parts[8 : 8 + n_phys])
        out[(1, tag)] = phys

    # Surfaces: same prefix layout for numPhysicalTags at index 7
    for _ in range(n_surfaces):
        parts = lines[idx].split()
        idx += 1
        tag = int(parts[0])
        n_phys = int(parts[7])
        phys = tuple(int(v) for v in parts[8 : 8 + n_phys])
        out[(2, tag)] = phys

    # Volumes: same idea, ignore if not needed
    for _ in range(n_volumes):
        parts = lines[idx].split()
        idx += 1
        tag = int(parts[0])
        n_phys = int(parts[7])
        phys = tuple(int(v) for v in parts[8 : 8 + n_phys])
        out[(3, tag)] = phys

    return out


def _collect_ints(lines: list[str], idx: int, count: int) -> tuple[list[int], int]:
    vals: list[int] = []
    while len(vals) < count:
        vals.extend(int(v) for v in lines[idx].split())
        idx += 1
    return vals[:count], idx


def _collect_floats(lines: list[str], idx: int, count: int) -> tuple[list[float], int]:
    vals: list[float] = []
    while len(vals) < count:
        vals.extend(float(v) for v in lines[idx].split())
        idx += 1
    return vals[:count], idx


def _parse_nodes(lines: list[str]) -> dict[int, tuple[float, float, float]]:
    if not lines:
        raise ValueError("Missing $Nodes section")
    n_blocks, _total_nodes, _min_tag, _max_tag = map(int, lines[0].split())
    idx = 1
    nodes: dict[int, tuple[float, float, float]] = {}

    for _ in range(n_blocks):
        entity_dim, _entity_tag, parametric, n_in_block = map(int, lines[idx].split())
        idx += 1

        tags, idx = _collect_ints(lines, idx, n_in_block)

        vals_per_node = 3 + (entity_dim if parametric else 0)
        coords, idx = _collect_floats(lines, idx, n_in_block * vals_per_node)

        for i, nid in enumerate(tags):
            base = i * vals_per_node
            x, y, z = coords[base], coords[base + 1], coords[base + 2]
            nodes[nid] = (x, y, z)

    return nodes


def _parse_elements(
    lines: list[str],
    entity_physical: dict[tuple[int, int], tuple[int, ...]],
) -> tuple[list[ElemRecord], list[ElemRecord]]:
    if not lines:
        raise ValueError("Missing $Elements section")

    n_blocks, _total_elems, _min_tag, _max_tag = map(int, lines[0].split())
    idx = 1

    # We no longer hard-code node counts. Parse each element line and
    # infer the connectivity length (number of nodes). Store the
    # element's entity dimension so the writer can decide whether this
    # is a Condition (dim==1) or Element (dim==2 or dim==3).
    conditions: list[ElemRecord] = []
    elements: list[ElemRecord] = []

    for _ in range(n_blocks):
        entity_dim, entity_tag, elem_type, n_in_block = map(int, lines[idx].split())
        idx += 1

        phys = entity_physical.get((entity_dim, entity_tag), tuple())
        prop_id = 0

        for _k in range(n_in_block):
            data = [int(v) for v in lines[idx].split()]
            idx += 1
            eid = data[0]
            conn = tuple(data[1:])
            rec = ElemRecord(
                eid=eid,
                prop_id=prop_id,
                conn=conn,
                physical_ids=phys,
                elem_type=elem_type,
                entity_dim=entity_dim,
            )

            if entity_dim == 1:
                conditions.append(rec)
            elif entity_dim in (2, 3):
                elements.append(rec)
            else:
                # ignore elements of other dimensions for now
                pass

    return conditions, elements


def _safe_name(name: str, tag: int) -> str:
    s = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)
    s = s.strip("_")
    if not s:
        s = f"Group_{tag}"
    if s[0].isdigit():
        s = f"G_{s}"
    return s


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


def _reverse_configured_condition_orientations(
    conditions: list[ElemRecord],
    physical_names: dict[int, tuple[int, str]],
    config: dict[str, Any],
) -> list[ElemRecord]:
    """Swap the first two node IDs of line conditions in configured physical groups.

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


def _line3_input_order(config: dict[str, Any]) -> str:
    line3_input_order = str(_config_section(config, "conditions").get("line3_input_order", "ccm")).lower()
    if line3_input_order not in ("ccm", "cmc"):
        raise ValueError("Config 'conditions.line3_input_order' must be 'corner-corner-mid' or 'corner-mid-corner'")
    return line3_input_order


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


OrientationSpec = tuple[str, Optional[tuple[float, float, float]]]
_AUTOMATIC_ORIENTATION: OrientationSpec = ("automatic", None)


def _entry_name(entry: Any) -> Any:
    """Return the Kratos name of a by_physical_name entry (plain string or {name, orientation})."""
    if isinstance(entry, dict):
        return entry.get("name")
    return entry


def _parse_orientation(
    entry: Any,
    location: str,
    model_dimension: int,
) -> OrientationSpec:
    """Return (type, value) of a by_physical_name entry's orientation; automatic when omitted."""
    if isinstance(entry, str):
        return _AUTOMATIC_ORIENTATION
    if not isinstance(entry, dict):
        raise ValueError(f"Config '{location}' must be a string or an object")
    if not isinstance(entry.get("name"), str):
        raise ValueError(f"Config '{location}' must have a string 'name'")
    orientation = entry.get("orientation")
    if orientation is None:
        return _AUTOMATIC_ORIENTATION
    if not isinstance(orientation, dict):
        raise ValueError(f"Config '{location}.orientation' must be an object")

    kind = orientation.get("type")
    if kind == "automatic":
        return _AUTOMATIC_ORIENTATION
    if kind not in ("reference_normal_direction", "normal_guide_point"):
        raise ValueError(
            f"Config '{location}.orientation.type' must be 'reference_normal_direction', 'normal_guide_point' or 'automatic'"
        )

    value = orientation.get("value")
    if (
        not isinstance(value, list)
        or len(value) not in (2, 3)
        or not all(isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) for v in value)
    ):
        raise ValueError(f"Config '{location}.orientation.value' must be a list of 2 or 3 numbers")
    vec = (
        float(value[0]),
        float(value[1]),
        float(value[2]) if len(value) == 3 and model_dimension == 3 else 0.0,
    )
    if kind == "reference_normal_direction" and not any(vec):
        raise ValueError(f"Config '{location}.orientation.value' must not be a zero direction")
    return kind, vec


def _flip_record(rec: ElemRecord) -> ElemRecord:
    return ElemRecord(
        eid=rec.eid,
        prop_id=rec.prop_id,
        conn=_flip_condition_conn(rec.conn),
        physical_ids=rec.physical_ids,
        elem_type=rec.elem_type,
        entity_dim=rec.entity_dim,
    )


def _consistent_chains(
    group: list[ElemRecord],
    fixed_indices: Optional[set[int]] = None,
    group_label: str = "<unnamed>",
) -> tuple[list[list[int]], set[int], set[int]]:
    """Split line records into connected chains and decide which to flip for head-to-tail order.

    Each chain keeps the orientation of its lowest-ID segment. Returns the chains (as
    indices into `group`), the indices to flip, and the branch node IDs (degree > 2).
    """
    fixed_indices = fixed_indices or set()
    node_to_idx: dict[int, list[int]] = {}
    for i, rec in enumerate(group):
        for nid in rec.conn[:2]:
            node_to_idx.setdefault(nid, []).append(i)
    record_tags = [set(rec.physical_ids) for rec in group]
    branch_nodes: set[int] = set()
    for nid, indices in node_to_idx.items():
        tag_counts: dict[int, set[int]] = {}
        for i in indices:
            for tag in record_tags[i]:
                tag_counts.setdefault(tag, set()).add(i)
        if any(len(incident) > 2 for incident in tag_counts.values()):
            branch_nodes.add(nid)

    flipped: set[int] = set()
    visited: set[int] = set()
    chains: list[list[int]] = []

    def oriented(i: int) -> tuple[int, int]:
        a, b = group[i].conn[0], group[i].conn[1]
        return (b, a) if i in flipped else (a, b)

    for seed in sorted(
        range(len(group)), key=lambda i: (i not in fixed_indices, group[i].eid)
    ):
        if seed in visited:
            continue
        visited.add(seed)
        chain = [seed]
        queue = deque([seed])
        while queue:
            i = queue.popleft()
            start, end = oriented(i)
            # A neighbour at `end` must start there; a neighbour at `start` must end there.
            for shared, must_be_start in ((end, True), (start, False)):
                for j in node_to_idx[shared]:
                    if j == i or j in visited:
                        continue
                    # Entity memberships can differ; adjacency requires any shared physical tag.
                    if not record_tags[i].intersection(record_tags[j]):
                        continue
                    j_start, j_end = oriented(j)
                    if (j_start == shared) != must_be_start:
                        if j in fixed_indices:
                            shared_tags = sorted(record_tags[i].intersection(record_tags[j]))
                            raise ValueError(
                                f"Fixed-orientation conflict in physical group '{group_label}' at "
                                f"node {shared}: records {group[i].eid} and {group[j].eid} "
                                f"cannot be head-to-tail without flipping a fixed record "
                                f"(shared tags {shared_tags})"
                            )
                        flipped.add(j)
                    visited.add(j)
                    chain.append(j)
                    queue.append(j)
        chains.append(chain)

    return chains, flipped, branch_nodes


def _chain_requires_flip(
    chain: list[ElemRecord],
    nodes: dict[int, tuple[float, float, float]],
    spec: OrientationSpec,
    group_label: str,
) -> bool:
    """Compare the chain's length-weighted average normal (-t_y, t_x) with the requested orientation.
    2D case only
    """
    kind, value = spec
    assert value is not None
    normal_x = normal_y = 0.0
    total_length = 0.0
    raw_centroid_x = raw_centroid_y = 0.0
    for rec in chain:
        x0, y0, _ = nodes[rec.conn[0]]
        x1, y1, _ = nodes[rec.conn[1]]
        tx, ty = x1 - x0, y1 - y0
        length = math.hypot(tx, ty)
        normal_x -= ty
        normal_y += tx
        total_length += length
        raw_centroid_x += length * 0.5 * (x0 + x1)
        raw_centroid_y += length * 0.5 * (y0 + y1)

    tolerance = 1e-12
    normal_norm = math.hypot(normal_x, normal_y)
    if total_length <= 0.0 or normal_norm <= tolerance * total_length:
        raise ValueError(
            f"Cannot orient line group '{group_label}': its average normal is zero "
            "(e.g. a closed loop); use orientation type 'automatic'"
        )

    if kind == "reference_normal_direction":
        ref_x, ref_y = value[0], value[1]
    else:
        ref_x = value[0] - raw_centroid_x / total_length
        ref_y = value[1] - raw_centroid_y / total_length
    ref_norm = math.hypot(ref_x, ref_y)
    if ref_norm <= tolerance:
        raise ValueError(
            f"Cannot orient line group '{group_label}': requested {kind} has near-zero magnitude"
        )
    dot = normal_x * ref_x + normal_y * ref_y
    if abs(dot) <= tolerance * normal_norm * ref_norm:
        raise ValueError(
            f"Cannot orient line group '{group_label}': the requested {kind} is perpendicular "
            "to its average normal"
        )
    return dot < 0.0


def _orient_group(
    group: list[ElemRecord],
    nodes: dict[int, tuple[float, float, float]],
    spec: OrientationSpec,
    group_label: str,
    fixed_indices: Optional[set[int]] = None,
) -> list[ElemRecord]:
    """Make each chain of the group head-to-tail consistent, then apply an explicit orientation."""
    fixed_indices = fixed_indices or set()
    chains, flipped, branch_nodes = _consistent_chains(
        group, fixed_indices=fixed_indices, group_label=group_label
    )
    if branch_nodes:
        print(
            f"Warning: line group '{group_label}' branches at nodes {sorted(branch_nodes)}; "
            "its orientation depends on the lowest segment ID"
        )
    oriented = [
        _flip_record(rec) if k in flipped and k not in fixed_indices else rec
        for k, rec in enumerate(group)
    ]

    if spec != _AUTOMATIC_ORIENTATION:
        for chain in chains:
            if _chain_requires_flip([oriented[k] for k in chain], nodes, spec, group_label):
                for k in chain:
                    oriented[k] = _flip_record(oriented[k])

    node_tag_records: dict[tuple[int, int], list[int]] = {}
    for i, rec in enumerate(oriented):
        for nid in rec.conn[:2]:
            for tag in set(rec.physical_ids):
                node_tag_records.setdefault((nid, tag), []).append(i)
    for (nid, _tag), indices in node_tag_records.items():
        if len(indices) == 2 and (oriented[indices[0]].conn[0] == nid) == (
            oriented[indices[1]].conn[0] == nid
        ):
            raise ValueError(
                f"Line group '{group_label}' has inconsistent node order at node {nid}"
            )
    return oriented


def _apply_line_orientations(
    records: list[ElemRecord],
    nodes: dict[int, tuple[float, float, float]],
    physical_names: dict[int, tuple[int, str]],
    by_name: dict[str, Any],
    section_name: str,
    model_dimension: int,
) -> list[ElemRecord]:
    """Make 1D records consistently oriented and apply configured orientations.

    Each physical group with an explicit orientation is oriented over all its records.
    A record shared by such groups must end up with the same node order in each of them.
    The remaining records are grouped by their physical-group membership and use
    'automatic' (head-to-tail consistency only).
    """
    line_indices = [
        i for i, rec in enumerate(records) if rec.entity_dim == 1 and len(rec.conn) >= 2
    ]
    out = list(records)

    decided: dict[int, str] = {}
    conflicts: dict[tuple[str, str], list[int]] = {}
    for tag, (_dim, name) in sorted(physical_names.items(), key=lambda item: item[1][1]):
        if name not in by_name:
            continue
        spec = _parse_orientation(
            by_name[name], f"{section_name}.by_physical_name.{name}", model_dimension
        )
        if spec == _AUTOMATIC_ORIENTATION:
            continue
        indices = [i for i in line_indices if tag in records[i].physical_ids]
        if not indices:
            continue
        if model_dimension != 2:
            raise ValueError(
                f"Orientation type '{spec[0]}' for line group '{name}' is only supported in 2D"
            )

        oriented = _orient_group([records[i] for i in indices], nodes, spec, name)
        for i, rec in zip(indices, oriented):
            if i not in decided:
                decided[i] = name
                out[i] = rec
            elif out[i].conn != rec.conn:
                conflicts.setdefault((decided[i], name), []).append(rec.eid)

    if conflicts:
        lines = ["Conflicting orientations configured for overlapping line groups:"]
        for (first, second), eids in conflicts.items():
            lines.append(f" - '{first}' and '{second}' disagree on {section_name} {sorted(eids)}")
        raise ValueError("\n".join(lines))

    automatic_indices = [i for i in line_indices if i not in decided]
    if automatic_indices:
        automatic_tags = sorted(
            {
                tag
                for i in automatic_indices
                for tag in records[i].physical_ids
            },
            key=lambda tag: (physical_names.get(tag, (None, f"Physical_{tag}"))[1], tag),
        )
        automatic_tag_set = set(automatic_tags)
        anchor_indices = [
            i
            for i in decided
            if automatic_tag_set.intersection(records[i].physical_ids)
        ]
        traversal_indices = sorted(set(automatic_indices + anchor_indices))
        local_fixed_indices = {
            local_i
            for local_i, record_i in enumerate(traversal_indices)
            if record_i in decided
        }
        names = [
            physical_names.get(tag, (None, f"Physical_{tag}"))[1]
            for tag in automatic_tags
        ]
        group_label = ", ".join(names) if names else "<unnamed>"
        traversal_records = [
            out[i] if i in decided else records[i] for i in traversal_indices
        ]
        oriented = _orient_group(
            traversal_records,
            nodes,
            _AUTOMATIC_ORIENTATION,
            group_label,
            fixed_indices=local_fixed_indices,
        )
        for local_i, record_i in enumerate(traversal_indices):
            if record_i not in decided:
                out[record_i] = oriented[local_i]
    return out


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


def _declared_node_count(kratos_name: str) -> Optional[int]:
    """Return the node count declared by a Kratos element name, e.g. 2 for '...2D2N'."""
    match = re.search(r"(\d+)N$", kratos_name)
    return int(match.group(1)) if match else None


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


def _map_quad_conn_to_ccw(conn: list[int]) -> list[int]:
    """Flip a quad connectivity to CCW while preserving edge and center nodes."""
    if len(conn) == 4:
        n0, n1, n2, n3 = conn
        return [n0, n3, n2, n1]
    if len(conn) == 8:
        n0, n1, n2, n3, m01, m12, m23, m30 = conn
        return [n0, n3, n2, n1, m30, m23, m12, m01]
    if len(conn) == 9:
        n0, n1, n2, n3, m01, m12, m23, m30, center = conn
        return [n0, n3, n2, n1, m30, m23, m12, m01, center]
    return list(conn)


def _signed_area(a: tuple[float, float, float], b: tuple[float, float, float], c: tuple[float, float, float]) -> float:
    # 2D signed area (positive for ccw ordering)
    x1, y1, _ = a
    x2, y2, _ = b
    x3, y3, _ = c
    return 0.5 * ((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1))


def _orient_elements_for_output(
    nodes: dict[int, tuple[float, float, float]],
    elements: list[ElemRecord],
) -> list[ElemRecord]:
    """Orient 2D element connectivity the same way the MDPA writer does."""
    oriented: list[ElemRecord] = []

    for rec in elements:
        rec_conn = list(rec.conn)
        out_conn = list(rec_conn)
        try:
            if rec.entity_dim == 2 and len(rec_conn) >= 3 and all(n in nodes for n in rec_conn[:3]):
                a = nodes[rec_conn[0]]
                b = nodes[rec_conn[1]]
                c = nodes[rec_conn[2]]
                area = _signed_area(a, b, c)
                if area < 0:
                    if len(rec_conn) == 3:
                        out_conn = [rec_conn[0], rec_conn[2], rec_conn[1]]
                    elif len(rec_conn) == 6:
                        n0, n1, n2, m0, m1, m2 = rec_conn[0:6]
                        out_conn = [n0, n2, n1, m2, m1, m0]
                    elif len(rec_conn) in (4, 8, 9):
                        out_conn = _map_quad_conn_to_ccw(rec_conn)
        except Exception:
            out_conn = list(rec_conn)

        if out_conn == rec_conn:
            oriented.append(rec)
        else:
            oriented.append(
                ElemRecord(
                    eid=rec.eid,
                    prop_id=rec.prop_id,
                    conn=tuple(out_conn),
                    physical_ids=rec.physical_ids,
                    elem_type=rec.elem_type,
                    entity_dim=rec.entity_dim,
                )
            )

    return oriented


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
            if dim == 1 and name in requested_names:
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
