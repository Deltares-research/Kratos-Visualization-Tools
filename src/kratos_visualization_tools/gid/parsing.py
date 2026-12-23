"""GiD mesh/result readers and active-submodelpart parsing."""

from __future__ import annotations

import re
from collections import OrderedDict
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
import numpy as np
from scipy.spatial import cKDTree
from .models import ActiveSubmodelPart, MESH_HEADER_RE, MeshBlock, RESULT_HEADER_RE, RESULT_LOCATION_ON_GAUSS_POINTS, ResultHeader, TRIANGLE_NODE_COUNTS, parse_result_step, triangle_lattice, triangle_subdivision
from .sections import tetrahedral_section


# Kratos writes 10- and 15-node triangles to GiD as their 3- and 6-node subsets; the
# remaining nodes stay in Coordinates without being referenced by any element.
_HIDDEN_TRIANGLE_ORDERS = {3: 3, 6: 4}
_LATTICE_MATCH_FRACTION = 0.1


def _recover_high_order_triangles(
    blocks: List[MeshBlock],
    all_nodes: Dict[int, Tuple[float, float, float]],
) -> None:
    """Restore T10/T15 connectivity from unreferenced nodes on the element lattice."""
    referenced = {node for blk in blocks for _, nodes, _ in blk.elements for node in nodes}
    orphan_ids = [node for node in all_nodes if node not in referenced]
    if not orphan_ids:
        return

    orphan_points = np.asarray([all_nodes[node] for node in orphan_ids], dtype=float)
    tree = cKDTree(orphan_points)
    for blk in blocks:
        order = _HIDDEN_TRIANGLE_ORDERS.get(blk.nnode)
        if blk.elem_type.lower() != "triangle" or order is None:
            continue
        lattice = triangle_lattice(order)
        known = {(0, 0): 0, (order, 0): 1, (0, order): 2}
        if blk.nnode == 6:
            known.update({(order // 2, 0): 3, (order // 2, order // 2): 4, (0, order // 2): 5})
        missing = [point for point in lattice if point not in known]
        natural = np.asarray(missing, dtype=float) / order
        recovered = []
        for eid, nodes, prop in blk.elements:
            if len(nodes) != blk.nnode or any(node not in all_nodes for node in nodes[:3]):
                recovered.append((eid, nodes, prop))
                continue
            corners = np.asarray([all_nodes[node] for node in nodes[:3]], dtype=float)
            first, second = corners[1] - corners[0], corners[2] - corners[0]
            longest = max(np.linalg.norm(first), np.linalg.norm(second), np.linalg.norm(corners[2] - corners[1]))
            # GiD coordinates are rounded, so accept a fraction of the smallest lattice spacing.
            tolerance = _LATTICE_MATCH_FRACTION * np.linalg.norm(np.cross(first, second)) / longest / order if longest > 0 else 0.0
            targets = corners[0] + natural[:, :1] * first + natural[:, 1:] * second
            distances, found = tree.query(targets)
            if tolerance <= 0 or np.any(distances > tolerance) or len(set(found)) != len(found):
                recovered.append((eid, nodes, prop))
                continue
            by_point = {point: nodes[k] for point, k in known.items()}
            by_point.update((point, orphan_ids[k]) for point, k in zip(missing, found))
            recovered.append((eid, [by_point[point] for point in lattice], prop))
        blk.elements = recovered


def parse_post_msh(msh_path: Path, section_z: Optional[float] = None):
    blocks: List[MeshBlock] = []
    all_nodes: Dict[int, Tuple[float, float, float]] = {}

    current: Optional[MeshBlock] = None
    mode = None

    with msh_path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue

            header = MESH_HEADER_RE.match(line)
            if header:
                if current is not None:
                    blocks.append(current)
                current = MeshBlock(
                    name=header.group("name"),
                    elem_type=header.group("etype"),
                    nnode=int(header.group("nnode")),
                    coordinates={},
                    elements=[],
                )
                mode = None
                continue

            if current is None:
                continue

            if line == "Coordinates":
                mode = "coords"
                continue
            if line == "End Coordinates":
                mode = None
                continue
            if line == "Elements":
                mode = "elems"
                continue
            if line == "End Elements":
                mode = None
                continue

            if mode == "coords":
                parts = line.split()
                if len(parts) < 4:
                    continue
                nid = int(parts[0])
                x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
                current.coordinates[nid] = (x, y, z)
                all_nodes[nid] = (x, y, z)
            elif mode == "elems":
                parts = line.split()
                if len(parts) < 2 + current.nnode:
                    continue
                eid = int(parts[0])
                nodes = [int(v) for v in parts[1 : 1 + current.nnode]]
                prop = int(parts[1 + current.nnode]) if len(parts) > 1 + current.nnode else -1
                current.elements.append((eid, nodes, prop))

    if current is not None:
        blocks.append(current)

    _recover_high_order_triangles(blocks, all_nodes)

    triangles = []
    surface_elements: List[Tuple[int, List[int]]] = []
    line_meshes = []
    tetrahedra = []
    mesh_block_nodes: Dict[str, Set[int]] = {}
    for blk in blocks:
        block_nodes = set(blk.coordinates.keys())
        if not block_nodes:
            for _, nodes, _ in blk.elements:
                block_nodes.update(nodes)
        mesh_block_nodes[blk.name] = block_nodes

        elem_type = blk.elem_type.lower()
        if elem_type in ("triangle", "quadrilateral"):
            for eid, nodes, _ in blk.elements:
                if len(nodes) >= 3:
                    surface_elements.append((eid, list(nodes)))

                    if elem_type == "triangle" and len(nodes) in (10, 15):
                        triangles.extend(
                            tuple(nodes[k] for k in local)
                            for local in triangle_subdivision(TRIANGLE_NODE_COUNTS[len(nodes)])
                        )
                    elif len(nodes) in (3, 6):
                        n0, n1, n2 = nodes[0], nodes[1], nodes[2]
                        triangles.append((n0, n1, n2))
                    elif elem_type == "quadrilateral" and len(nodes) == 8:
                        triangles.extend(
                            (nodes[i], nodes[4 + i], nodes[4 + (i - 1) % 4])
                            for i in range(4)
                        )
                        triangles.extend(((nodes[4], nodes[5], nodes[6]),
                                          (nodes[4], nodes[6], nodes[7])))
                    elif elem_type == "quadrilateral" and len(nodes) == 9:
                        boundary = (nodes[0], nodes[4], nodes[1], nodes[5],
                                    nodes[2], nodes[6], nodes[3], nodes[7])
                        triangles.extend(
                            (boundary[i], boundary[(i + 1) % len(boundary)], nodes[8])
                            for i in range(len(boundary))
                        )
                    elif len(nodes) in (4, 8, 9):
                        n0, n1, n2, n3 = nodes[0], nodes[1], nodes[2], nodes[3]
                        triangles.append((n0, n1, n2))
                        triangles.append((n0, n2, n3))
        elif blk.elem_type.lower() == "linear":
            node_set = set()
            for _, nodes, _ in blk.elements:
                node_set.update(nodes)
            line_meshes.append((blk.name, node_set, blk.elements))
        elif elem_type == "tetrahedra" and blk.nnode == 4:
            tetrahedra.extend((eid, nodes) for eid, nodes, _ in blk.elements)

    if tetrahedra and not triangles:
        all_nodes, triangles, surface_elements = tetrahedral_section(all_nodes, tetrahedra, section_z)
        line_meshes = []
    return all_nodes, triangles, surface_elements, line_meshes, mesh_block_nodes


def resolve_active_nodes(
    mesh_block_nodes: Dict[str, Set[int]],
    active_submodelpart: Optional[str],
) -> Optional[Set[int]]:
    if not active_submodelpart:
        return None

    requested = [p.strip() for p in active_submodelpart.split(",") if p.strip()]
    if not requested:
        return None

    selected: Set[int] = set()
    missing: List[str] = []
    for name in requested:
        if name in mesh_block_nodes:
            selected.update(mesh_block_nodes[name])
        else:
            missing.append(name)

    if missing:
        known = sorted(mesh_block_nodes.keys())
        preview = ", ".join(known[:20])
        more = "" if len(known) <= 20 else f" ... (+{len(known) - 20} more)"
        raise ValueError(
            f"Unknown --active submodelpart(s): {', '.join(missing)}. "
            f"Available mesh block names: {preview}{more}"
        )

    return selected


# Bytes outside printable ASCII that str.split() or float() could treat differently from bytes.
_UNSAFE_VALUE_BYTES_RE = re.compile(rb"[^\t\n\r\x20-\x7e]")


@dataclass(frozen=True)
class _IndexedResult:
    header: ResultHeader
    start: int
    end: int


@dataclass(frozen=True)
class _ResultIndex:
    results: Tuple[_IndexedResult, ...]
    gauss_point_counts: Dict[str, int]


_RESULT_INDEX_CACHE: "OrderedDict[Tuple[str, int, int], Optional[_ResultIndex]]" = OrderedDict()
_RESULT_INDEX_CACHE_SIZE = 8


def _lines_containing(data: bytes, token: bytes):
    """Yield (line start offset, decoded line) for each line containing `token`, in file order."""
    position = data.find(token)
    while position >= 0:
        start = data.rfind(b"\n", 0, position) + 1
        end = data.find(b"\n", position)
        if end < 0:
            end = len(data)
        yield start, data[start:end].decode("utf-8")
        position = data.find(token, end)


def _gauss_point_counts_from_bytes(data: bytes) -> Dict[str, int]:
    # Same state machine as _scan_gauss_point_counts_by_lines; lines without "Gauss" never affect it.
    counts = {}
    current_name = None
    for _, raw in _lines_containing(data, b"Gauss"):
        line = raw.strip()
        if line.startswith("GaussPoints "):
            match = re.match(r'^GaussPoints\s+"([^"]+)"', line)
            current_name = match.group(1) if match else None
        elif current_name is not None and line == "End GaussPoints":
            current_name = None
        elif current_name is not None:
            match = re.match(r"^Number Of Gauss Points:\s*(\d+)", line)
            if match:
                counts[current_name] = int(match.group(1))
    return counts


def _build_result_index(data: bytes) -> Optional[_ResultIndex]:
    # Text-mode line numbering also splits on a lone carriage return; leave such files to the line readers.
    if data.count(b"\r") != data.count(b"\r\n"):
        return None
    found = [
        (start, line.strip())
        for start, line in _lines_containing(data, b"Result ")
        if line.strip().startswith("Result ")
    ]
    boundaries = [start for start, _ in found] + [len(data)]
    results = []
    line_no = 1
    previous = 0
    for position, (start, line) in enumerate(found):
        line_no += data.count(b"\n", previous, start)
        previous = start
        header = RESULT_HEADER_RE.match(line)
        if not header:
            continue
        try:
            step = parse_result_step(header.group("step"))
        except ValueError:
            continue
        results.append(_IndexedResult(
            ResultHeader(
                name=header.group("name"),
                step=step,
                result_type=header.group("rtype"),
                location=header.group("loc"),
                gauss_points=header.group("gp"),
                header_line=line_no,
            ),
            start,
            boundaries[position + 1],
        ))
    return _ResultIndex(tuple(results), _gauss_point_counts_from_bytes(data))


def _result_index(res_path: Path) -> Optional[_ResultIndex]:
    """Byte offsets of the Result blocks and Gauss-point counts, cached per file version."""
    path = Path(res_path)
    stat = path.stat()
    key = (str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    if key in _RESULT_INDEX_CACHE:
        _RESULT_INDEX_CACHE.move_to_end(key)
        return _RESULT_INDEX_CACHE[key]
    index = _build_result_index(path.read_bytes())
    _RESULT_INDEX_CACHE[key] = index
    while len(_RESULT_INDEX_CACHE) > _RESULT_INDEX_CACHE_SIZE:
        _RESULT_INDEX_CACHE.popitem(last=False)
    return index


def scan_result_headers(res_path: Path) -> List[ResultHeader]:
    index = _result_index(res_path)
    if index is None:
        return _scan_result_headers_by_lines(res_path)
    return [ResultHeader(**vars(result.header)) for result in index.results]


def _scan_result_headers_by_lines(res_path: Path) -> List[ResultHeader]:
    headers: List[ResultHeader] = []

    with res_path.open("r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, start=1):
            line = raw.strip()
            if not line.startswith("Result "):
                continue

            m = RESULT_HEADER_RE.match(line)
            if not m:
                continue

            try:
                step = parse_result_step(m.group("step"))
            except ValueError:
                continue

            headers.append(
                ResultHeader(
                    name=m.group("name"),
                    step=step,
                    result_type=m.group("rtype"),
                    location=m.group("loc"),
                    gauss_points=m.group("gp"),
                    header_line=line_no,
                )
            )

    return headers


def scan_gauss_point_counts(res_path: Path) -> Dict[str, int]:
    index = _result_index(res_path)
    if index is None:
        return _scan_gauss_point_counts_by_lines(res_path)
    return dict(index.gauss_point_counts)


def _scan_gauss_point_counts_by_lines(res_path: Path) -> Dict[str, int]:
    counts = {}
    current_name = None

    with res_path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if line.startswith("GaussPoints "):
                match = re.match(r'^GaussPoints\s+"([^"]+)"', line)
                current_name = match.group(1) if match else None
            elif current_name is not None and line == "End GaussPoints":
                current_name = None
            elif current_name is not None:
                match = re.match(r"^Number Of Gauss Points:\s*(\d+)", line)
                if match:
                    counts[current_name] = int(match.group(1))

    return counts


def _find_line(data: bytes, texts: Tuple[bytes, ...], start: int) -> Optional[Tuple[int, int, bytes]]:
    """First line at or after `start` equal to one of `texts` apart from surrounding blanks.

    Returns (line start, line end, matched text); line end is the newline offset.
    """
    position = start
    while True:
        found = [(data.find(text, position), text) for text in texts]
        found = [(offset, text) for offset, text in found if offset >= 0]
        if not found:
            return None
        offset = min(offset for offset, _ in found)
        line_start = data.rfind(b"\n", 0, offset) + 1
        line_end = data.find(b"\n", offset)
        if line_end < 0:
            line_end = len(data)
        line = data[line_start:line_end].strip(b" \t\r")
        if line in texts and line_start >= start:
            return line_start, line_end, line
        position = line_end


def _parse_values_block(text: bytes, count: int) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Parse a regular Values block as (ids, values[entities, count, components]).

    Returns None unless every entity has `count` lines, the first one starting with its unique
    id and all of them holding the same number of values; other blocks use the line reader.
    """
    if count < 1 or _UNSAFE_VALUE_BYTES_RE.search(text):
        return None
    lines = list(filter(None, map(bytes.split, text.split(b"\n"))))
    if not lines or len(lines) % count:
        return None
    lengths = np.fromiter(map(len, lines), dtype=np.int64, count=len(lines)).reshape(-1, count)
    width = int(lengths[0, 0]) - 1
    if width < 1 or np.any(lengths[:, 0] != width + 1) or np.any(lengths[:, 1:] != width):
        return None
    entities = len(lengths)
    try:
        numbers = np.array(list(map(float, chain.from_iterable(lines))), dtype=float)
    except (ValueError, OverflowError):
        return None
    numbers = numbers.reshape(entities, 1 + width * count)
    id_tokens = [line[0] for line in lines[::count]]
    if b"".join(id_tokens).isdigit() and max(map(len, id_tokens)) <= 15:
        # Plain decimal ids below 1e15 are represented exactly by their parsed float value.
        ids = numbers[:, 0].astype(np.int64)
    else:
        try:
            ids = np.fromiter((int(token) for token in id_tokens), dtype=np.int64, count=entities)
        except (ValueError, OverflowError):
            return None
    if np.any(ids[1:] <= ids[:-1]) and len(np.unique(ids)) != entities:
        return None
    return ids, numbers[:, 1:].reshape(entities, count, width)


def _load_indexed_values(
    res_path: Path,
    index: _ResultIndex,
    target_name: str,
    target_step: int | float,
    target_location: str,
) -> Optional[Tuple[str, Dict[int, np.ndarray]]]:
    """Read only the matching Result blocks; None when a block needs the line reader."""
    on_gauss_points = target_location == RESULT_LOCATION_ON_GAUSS_POINTS
    matches = [
        result for result in index.results
        if result.header.name == target_name
        and result.header.step == target_step
        and result.header.location == target_location
    ]
    best_result_type = ""
    best_values: Dict[int, np.ndarray] = {}
    with Path(res_path).open("rb") as stream:
        for result in matches:
            stream.seek(result.start)
            block = stream.read(result.end - result.start)
            header_end = block.find(b"\n")
            if header_end < 0:
                return None
            start = _find_line(block, (b"Values", b"End Values"), header_end)
            if start is None or start[2] != b"Values":
                return None
            end = _find_line(block, (b"End Values",), start[1])
            if end is None:
                return None
            count = index.gauss_point_counts.get(result.header.gauss_points, 1) if on_gauss_points else 1
            body = block[start[1]:end[0]]
            if not body.strip():
                values = {}
            else:
                parsed = _parse_values_block(body, count)
                if parsed is None:
                    return None
                ids, data = parsed
                values = dict(zip(ids.tolist(), data if on_gauss_points else data[:, 0]))
            if on_gauss_points:
                best_result_type = result.header.result_type
                best_values.update(values)
            elif len(values) > len(best_values):
                best_result_type = result.header.result_type
                best_values = values
    return best_result_type, best_values


def load_values(
    res_path: Path,
    target_name: str,
    target_step: int | float,
    target_location: str,
) -> Tuple[str, Dict[int, np.ndarray]]:
    """Load nodal values or per-element Gauss-point arrays from a .post.res file."""
    index = _result_index(res_path)
    if index is not None:
        loaded = _load_indexed_values(res_path, index, target_name, target_step, target_location)
        if loaded is not None:
            return loaded
    return _load_values_by_lines(res_path, target_name, target_step, target_location)


def _load_values_by_lines(
    res_path: Path,
    target_name: str,
    target_step: int | float,
    target_location: str,
) -> Tuple[str, Dict[int, np.ndarray]]:
    gauss_point_counts = scan_gauss_point_counts(res_path)
    in_target = False
    in_values = False
    result_type = ""
    values: Dict[int, np.ndarray] = {}
    best_result_type = ""
    best_values: Dict[int, np.ndarray] = {}
    gauss_point_count = 1
    current_element_id = None
    current_element_values = []

    def store_pending_gauss_values():
        nonlocal current_element_id, current_element_values
        if current_element_id is not None and current_element_values:
            values[current_element_id] = np.asarray(current_element_values, dtype=float)
        current_element_id = None
        current_element_values = []

    with res_path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue

            if line.startswith("Result "):
                in_values = False
                in_target = False

                m = RESULT_HEADER_RE.match(line)
                if not m:
                    continue

                name = m.group("name")
                try:
                    step = parse_result_step(m.group("step"))
                except ValueError:
                    continue
                loc = m.group("loc")

                if name == target_name and step == target_step and loc == target_location:
                    in_target = True
                    result_type = m.group("rtype")
                    values = {}
                    current_element_id = None
                    current_element_values = []
                    gauss_point_count = gauss_point_counts.get(m.group("gp"), 1)
                continue

            if in_target and line == "Values":
                in_values = True
                continue

            if in_target and line == "End Values":
                if target_location == RESULT_LOCATION_ON_GAUSS_POINTS:
                    store_pending_gauss_values()
                    best_result_type = result_type
                    best_values.update(values)
                elif len(values) > len(best_values):
                    best_result_type = result_type
                    best_values = values.copy()
                in_target = False
                in_values = False
                continue

            if in_target and in_values:
                parts = line.split()
                if not parts or (
                    target_location != RESULT_LOCATION_ON_GAUSS_POINTS and len(parts) < 2
                ):
                    continue
                if target_location == RESULT_LOCATION_ON_GAUSS_POINTS:
                    try:
                        if current_element_id is None:
                            current_element_id = int(parts[0])
                            data = [float(v) for v in parts[1:]]
                        else:
                            data = [float(v) for v in parts]
                    except ValueError:
                        store_pending_gauss_values()
                        continue
                    current_element_values.append(data)
                    if len(current_element_values) >= gauss_point_count:
                        store_pending_gauss_values()
                else:
                    try:
                        idx = int(parts[0])
                        data = np.array([float(v) for v in parts[1:]], dtype=float)
                    except ValueError:
                        continue
                    values[idx] = data

    if in_target and target_location == RESULT_LOCATION_ON_GAUSS_POINTS:
        store_pending_gauss_values()
        best_result_type = result_type
        best_values.update(values)
    elif len(values) > len(best_values):
        best_result_type = result_type
        best_values = values.copy()

    return best_result_type, best_values


def detect_profile_nodes(
    all_nodes: Dict[int, Tuple[float, float, float]],
    line_meshes: Sequence[Tuple[str, set, list]],
    profile_x: Optional[float],
    x_tol: float,
) -> set:
    # First gather vertical line meshes (small x-span, large y-span).
    vertical_candidates: List[Tuple[float, set]] = []
    for _, node_set, _ in line_meshes:
        pts = [all_nodes[nid] for nid in node_set if nid in all_nodes]
        if len(pts) < 3:
            continue
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        x_span = max(xs) - min(xs)
        y_span = max(ys) - min(ys)
        if x_span < x_tol and y_span > 2.0:
            mean_x = float(sum(xs) / len(xs))
            vertical_candidates.append((mean_x, node_set))

    # If a profile x-coordinate is explicitly requested, prefer vertical
    # candidates close to that x. This avoids selecting unrelated line meshes.
    if profile_x is not None and vertical_candidates:
        selected = set()
        for mean_x, node_set in vertical_candidates:
            if abs(mean_x - profile_x) <= 2.0 * x_tol:
                selected.update(node_set)
        if selected:
            return selected

    # Without an explicit profile x-coordinate, use all vertical candidates.
    if profile_x is None and vertical_candidates:
        selected = set()
        for _, node_set in vertical_candidates:
            selected.update(node_set)
        return selected

    # Fallback: geometric slice by x value.
    if profile_x is None:
        return set()

    selected = set()
    for nid, (x, _, _) in all_nodes.items():
        if abs(x - profile_x) <= x_tol:
            selected.add(nid)

    return selected


def parse_submodelpart_entities(mdpa_path: Path, target_submodelpart: str) -> ActiveSubmodelPart:
    node_ids: set = set()
    elem_ids: set = set()
    cond_ids: set = set()

    in_target = False
    mode: Optional[str] = None

    with mdpa_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue

            if line.startswith("Begin SubModelPart "):
                current_name = line[len("Begin SubModelPart ") :].strip()
                in_target = current_name == target_submodelpart
                mode = None
                continue

            if line == "End SubModelPart":
                in_target = False
                mode = None
                continue

            if not in_target:
                continue

            if line == "Begin SubModelPartNodes":
                mode = "nodes"
                continue
            if line == "End SubModelPartNodes" and mode == "nodes":
                mode = None
                continue

            if line == "Begin SubModelPartElements":
                mode = "elems"
                continue
            if line == "End SubModelPartElements" and mode == "elems":
                mode = None
                continue

            if line == "Begin SubModelPartConditions":
                mode = "conds"
                continue
            if line == "End SubModelPartConditions" and mode == "conds":
                mode = None
                continue

            try:
                idx = int(line.split()[0])
            except (ValueError, IndexError):
                continue

            if mode == "nodes":
                node_ids.add(idx)
            elif mode == "elems":
                elem_ids.add(idx)
            elif mode == "conds":
                cond_ids.add(idx)

    return ActiveSubmodelPart(
        name=target_submodelpart,
        node_ids=node_ids,
        entity_ids=elem_ids | cond_ids,
    )
