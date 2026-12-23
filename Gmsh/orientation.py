"""Orient mesh elements, conditions, and configured line groups."""

from __future__ import annotations

import math
from collections import deque
from typing import Any, Iterable, Optional

from .msh_parser import ElemRecord


def _element_corner_nodes(conn: tuple[int, ...]) -> list[int]:
    nn = len(conn)
    if nn in (3, 6, 10, 15):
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
    out[2:] = reversed(out[2:])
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


OrientationSpec = tuple[str, Optional[tuple[float, float, float]]]


_AUTOMATIC_ORIENTATION: OrientationSpec = ("automatic", None)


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
                    elif len(rec_conn) == 10:
                        out_conn = [rec_conn[i] for i in (0, 2, 1, 8, 7, 6, 5, 4, 3, 9)]
                    elif len(rec_conn) == 15:
                        out_conn = [
                            rec_conn[i]
                            for i in (0, 2, 1, 11, 10, 9, 8, 7, 6, 5, 4, 3, 12, 14, 13)
                        ]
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
