"""Read Gmsh mesh sections and records."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class ElemRecord:
    eid: int
    prop_id: int
    conn: tuple[int, ...]
    physical_ids: tuple[int, ...]
    elem_type: int = 0
    entity_dim: int = 0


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
