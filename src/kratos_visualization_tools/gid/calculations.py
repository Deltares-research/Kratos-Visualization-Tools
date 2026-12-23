"""Scalar reductions, projection, gradients, and profile interpolation."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
import numpy as np
import matplotlib.tri as mtri
from scipy.spatial import cKDTree

from .models import TRIANGLE_NODE_COUNTS, triangle_lattice

def cycle_sequence(values: Sequence[str], current: Optional[str], step: int = 1) -> str:
    """Return the next value in a sequence, wrapping around at the ends."""
    if not values:
        raise ValueError("Cannot cycle an empty sequence.")
    if current not in values:
        return values[0]
    index = values.index(current)
    return values[(index + step) % len(values)]


def validate_component(component: str, allowed: Sequence[str], name: str = "component") -> str:
    """Validate a user-selected component and raise a clear error on invalid input."""
    if component not in allowed:
        allowed_values = ", ".join(allowed)
        raise ValueError(f"Unsupported {name} '{component}'. Allowed values: {allowed_values}.")
    return component


def calculate_shared_scale(
    fields: Sequence[np.ndarray],
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
) -> Tuple[float, float]:
    """Calculate one color scale from all finite values in both solutions."""
    finite_values = [values[np.isfinite(values)] for values in fields if np.any(np.isfinite(values))]
    if not finite_values:
        return (0.0, 1.0) if vmin is None or vmax is None else (vmin, vmax)

    combined = np.concatenate(finite_values)
    lower = float(np.nanmin(combined)) if vmin is None else float(vmin)
    upper = float(np.nanmax(combined)) if vmax is None else float(vmax)
    if lower == upper:
        upper = lower + 1e-12
    if lower > upper:
        raise ValueError("Shared scale minimum must not exceed its maximum.")
    return lower, upper


def interpolate_scalar_field(source_field: Dict[str, object], target_points: np.ndarray) -> np.ndarray:
    """Interpolate a scalar field onto target points with inverse-distance weighting."""
    source_points = np.asarray(source_field["points"], dtype=float)
    source_values = np.asarray(source_field["scalar"], dtype=float)
    result = np.full(len(target_points), np.nan, dtype=float)
    valid = np.isfinite(source_values)
    if not np.any(valid):
        return result

    source_points = source_points[valid, :2]
    source_values = source_values[valid]
    points = np.asarray(target_points, dtype=float)[:, :2]
    if not np.all(np.isfinite(source_points)) or not np.all(np.isfinite(points)):
        raise ValueError("Interpolation coordinates must be finite.")
    if not len(points):
        return result
    tree = cKDTree(source_points)
    count = min(8, len(source_values))
    query_count = min(count + 1, len(source_values))
    for start in range(0, len(points), 65536):
        batch = points[start:start + 65536]
        _, selected = tree.query(batch, k=query_count)
        if query_count == 1:
            selected = selected[:, None]
        if np.any(selected >= len(source_values)):
            raise ValueError("Interpolation distances are too large to represent.")
        distances_squared = np.sum((source_points[selected] - batch[:, None, :]) ** 2, axis=2)
        nearest = distances_squared[:, 0] < 1e-16
        ambiguous_nearest = nearest & (query_count > 1)
        if query_count > 1:
            ambiguous_nearest &= np.isclose(
                distances_squared[:, 0], distances_squared[:, 1], rtol=1e-14, atol=0
            )
        tied_boundary = np.zeros(len(batch), dtype=bool)
        if query_count > count:
            tied_boundary = np.isclose(
                distances_squared[:, count - 1], distances_squared[:, count], rtol=1e-14, atol=0
            )
        weights = 1.0 / (distances_squared[:, :count] + 1e-12)
        interpolated = np.sum(weights * source_values[selected[:, :count]], axis=1) / np.sum(weights, axis=1)
        interpolated[nearest] = source_values[selected[nearest, 0]]
        for i in np.flatnonzero(ambiguous_nearest | (~nearest & tied_boundary)):
            distances = np.sum((source_points - batch[i]) ** 2, axis=1)
            closest = int(np.argmin(distances))
            if distances[closest] < 1e-16:
                interpolated[i] = source_values[closest]
            else:
                indices = np.argpartition(distances, count - 1)[:count]
                local_weights = 1.0 / (distances[indices] + 1e-12)
                interpolated[i] = np.sum(local_weights * source_values[indices]) / np.sum(local_weights)
        result[start:start + len(batch)] = interpolated
    return result


def calculate_symmetric_scale(values: np.ndarray) -> Tuple[float, float]:
    """Return a color scale centered on zero for signed difference values."""
    finite_values = np.asarray(values, dtype=float)
    finite_values = finite_values[np.isfinite(finite_values)]
    if finite_values.size == 0:
        return -1.0, 1.0
    limit = float(np.max(np.abs(finite_values)))
    if limit == 0.0:
        limit = 1e-12
    return -limit, limit


_GAUSS_OFFSET = 1.0 / math.sqrt(3.0)
_EXTRAPOLATION_MATRICES = {
    (2, 2): np.array([
        [(1.0 + _GAUSS_OFFSET) / 2.0, (1.0 - _GAUSS_OFFSET) / 2.0],
        [(1.0 - _GAUSS_OFFSET) / 2.0, (1.0 + _GAUSS_OFFSET) / 2.0],
    ]),
    (3, 3): np.array([
        [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
        [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
        [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
    ]),
    (4, 4): np.array([
        [
            (1.0 - x) * (1.0 - y) / 4.0,
            (1.0 + x) * (1.0 - y) / 4.0,
            (1.0 + x) * (1.0 + y) / 4.0,
            (1.0 - x) * (1.0 + y) / 4.0,
        ]
        for x, y in (
            (-_GAUSS_OFFSET, -_GAUSS_OFFSET),
            (_GAUSS_OFFSET, -_GAUSS_OFFSET),
            (_GAUSS_OFFSET, _GAUSS_OFFSET),
            (-_GAUSS_OFFSET, _GAUSS_OFFSET),
        )
    ]),
}
_LINE_EXTRAPOLATION_MATRICES = {
    (3, 3): np.array([
        [xi * (xi - 1.0) / 2.0, xi * (xi + 1.0) / 2.0, 1.0 - xi * xi]
        for xi in (-math.sqrt(3.0 / 5.0), 0.0, math.sqrt(3.0 / 5.0))
    ]),
}


def _extrapolate_t6_three_points(values: np.ndarray) -> np.ndarray:
    corners = np.linalg.solve(_EXTRAPOLATION_MATRICES[(3, 3)], values)
    # GiD T6 order: corners 0,1,2 followed by edges 0-1,1-2,2-0.
    midsides = (corners + corners[..., [1, 2, 0], :]) / 2.0
    return np.concatenate((corners, midsides), axis=-2)


# Kratos triangle Gauss-Legendre rules, local coordinates (xi, eta) with N1 = xi, N2 = eta.
_TRIANGLE_GAUSS_POINTS = {
    1: [(1 / 3, 1 / 3)],
    3: [(1 / 6, 1 / 6), (2 / 3, 1 / 6), (1 / 6, 2 / 3)],
    4: [(0.2, 0.2), (0.6, 0.2), (0.2, 0.6), (1 / 3, 1 / 3)],
    6: [
        (0.091576213509771, 0.091576213509771), (0.816847572980459, 0.091576213509771),
        (0.091576213509771, 0.816847572980459), (0.445948490915965, 0.445948490915965),
        (0.108103018168070, 0.445948490915965), (0.445948490915965, 0.108103018168070),
    ],
    12: [
        (0.87382197101699554332, 0.063089014491502228340), (0.063089014491502228340, 0.87382197101699554332),
        (0.063089014491502228340, 0.063089014491502228340), (0.50142650965817915742, 0.24928674517091042129),
        (0.24928674517091042129, 0.50142650965817915742), (0.24928674517091042129, 0.24928674517091042129),
        (0.053145049844816947353, 0.31035245103378440542), (0.31035245103378440542, 0.053145049844816947353),
        (0.053145049844816947353, 0.63650249912139864723), (0.31035245103378440542, 0.63650249912139864723),
        (0.63650249912139864723, 0.053145049844816947353), (0.63650249912139864723, 0.31035245103378440542),
    ],
}
_TRIANGLE_EXTRAPOLATION_CACHE: Dict[Tuple[int, int], Optional[np.ndarray]] = {}


def _monomials(points: np.ndarray, degree: int) -> np.ndarray:
    return np.column_stack([points[:, 0] ** (total - k) * points[:, 1] ** k
                            for total in range(degree + 1) for k in range(total + 1)])


def _triangle_extrapolation_matrix(node_count: int, point_count: int) -> Optional[np.ndarray]:
    """Map triangle Gauss values to nodes via the highest complete polynomial the points determine."""
    key = (node_count, point_count)
    if key not in _TRIANGLE_EXTRAPOLATION_CACHE:
        matrix = None
        order = TRIANGLE_NODE_COUNTS.get(node_count)
        if order is not None and point_count in _TRIANGLE_GAUSS_POINTS:
            degree = 0
            while degree < order and (degree + 2) * (degree + 3) // 2 <= point_count:
                degree += 1
            gauss = np.asarray(_TRIANGLE_GAUSS_POINTS[point_count])
            nodes = np.asarray(triangle_lattice(order), dtype=float) / order
            matrix = _monomials(nodes, degree) @ np.linalg.pinv(_monomials(gauss, degree))
        _TRIANGLE_EXTRAPOLATION_CACHE[key] = matrix
    return _TRIANGLE_EXTRAPOLATION_CACHE[key]


def project_element_to_nodes(
    gp_values: Dict[int, np.ndarray],
    surface_elements: Sequence[Tuple[int, List[int]]],
    line_elements: Optional[List[Tuple[int, List[int], int]]],
) -> Dict[int, np.ndarray]:
    """Extrapolate Gauss-point values to element nodes and average shared nodes.

    Elements are processed in batches; nodal sums are accumulated in element order so the
    averages equal the element-by-element computation. Mixed value shapes use that path.
    """
    contributions = [
        (nodes, gp_values[element_id], False) for element_id, nodes in surface_elements if element_id in gp_values
    ]
    contributions += [
        (nodes if len(nodes) == 3 else nodes[:2], gp_values[element_id], True)
        for element_id, nodes, _ in (line_elements or ())
        if element_id in gp_values and len(nodes) >= 2
    ]
    arrays = [np.asarray(values, dtype=float) for _, values, _ in contributions]
    row_shapes = {array.shape[-1:] if array.ndim in (1, 2) else None for array in arrays}
    if len(row_shapes) > 1 or None in row_shapes:
        return _project_element_to_nodes_by_element(gp_values, surface_elements, line_elements)
    if not contributions:
        return {}
    width = row_shapes.pop()[0]

    groups = defaultdict(list)
    for order, ((nodes, _, is_line), array) in enumerate(zip(contributions, arrays)):
        groups[(len(nodes), array.shape, is_line)].append(order)
    max_nodes = max(1, max(len(nodes) for nodes, _, _ in contributions))
    keys, node_ids, nodal_values = [], [], []
    for (node_count, shape, is_line), orders in groups.items():
        if node_count == 0:
            continue
        values = np.stack([arrays[order] for order in orders])
        if len(shape) == 1:
            nodal = np.repeat(values[:, np.newaxis, :], node_count, axis=1)
        elif not is_line and node_count == 6 and shape[0] == 3:
            nodal = _extrapolate_t6_three_points(values)
        elif is_line and node_count == 3 and shape[0] == 2:
            endpoints = np.linalg.solve(_EXTRAPOLATION_MATRICES[(2, 2)], values)
            nodal = np.concatenate((endpoints, np.nanmean(values, axis=1)[:, np.newaxis, :]), axis=1)
        elif is_line and (node_count, shape[0]) in _LINE_EXTRAPOLATION_MATRICES:
            nodal = np.linalg.solve(_LINE_EXTRAPOLATION_MATRICES[(node_count, shape[0])], values)
        elif (node_count, shape[0]) in _EXTRAPOLATION_MATRICES:
            nodal = np.linalg.solve(_EXTRAPOLATION_MATRICES[(node_count, shape[0])], values)
        elif not is_line and _triangle_extrapolation_matrix(node_count, shape[0]) is not None:
            nodal = np.einsum("np,epc->enc", _triangle_extrapolation_matrix(node_count, shape[0]), values)
        else:
            nodal = np.repeat(np.nanmean(values, axis=1)[:, np.newaxis, :], node_count, axis=1)
        orders = np.asarray(orders, dtype=np.int64)
        keys.append((orders[:, np.newaxis] * max_nodes + np.arange(node_count)).ravel())
        node_ids.append(np.asarray([contributions[order][0] for order in orders], dtype=np.int64).ravel())
        nodal_values.append(nodal.reshape(-1, width))
    if not keys:
        return {}
    sequence = np.argsort(np.concatenate(keys), kind="stable")
    node_ids = np.concatenate(node_ids)[sequence]
    nodal_values = np.concatenate(nodal_values)[sequence]
    ids, inverse = np.unique(node_ids, return_inverse=True)
    counts = np.bincount(inverse, minlength=len(ids))
    totals = np.zeros((len(ids), width))
    negative_zeros = np.zeros((len(ids), width), dtype=np.int64)
    for component in range(width):
        column = nodal_values[:, component]
        totals[:, component] = np.bincount(inverse, column, minlength=len(ids))
        negative_zeros[:, component] = np.bincount(
            inverse, (column == 0.0) & np.signbit(column), minlength=len(ids)
        )
    # Summation from the first contribution keeps -0.0 when every contribution is -0.0.
    totals[negative_zeros == counts[:, np.newaxis]] = -0.0
    averages = totals / counts[:, np.newaxis]
    return dict(zip(ids.tolist(), averages))


def _project_element_to_nodes_by_element(
    gp_values: Dict[int, np.ndarray],
    surface_elements: Sequence[Tuple[int, List[int]]],
    line_elements: Optional[List[Tuple[int, List[int], int]]],
) -> Dict[int, np.ndarray]:
    node_accum = defaultdict(lambda: [np.array([]), 0])  # [sum_array, count]

    def extrapolate(values: np.ndarray, number_of_nodes: int, is_line: bool = False) -> np.ndarray:
        values = np.asarray(values, dtype=float)
        if values.ndim == 1:
            return np.repeat(values[np.newaxis, :], number_of_nodes, axis=0)

        number_of_points = values.shape[0]
        if not is_line and number_of_nodes == 6 and number_of_points == 3:
            return _extrapolate_t6_three_points(values)
        if is_line and number_of_nodes == 3 and number_of_points == 2:
            endpoints = np.linalg.solve(_EXTRAPOLATION_MATRICES[(2, 2)], values)
            return np.concatenate((endpoints, np.nanmean(values, axis=0)[np.newaxis, :]), axis=0)
        key = (number_of_nodes, number_of_points)
        shape_matrix = (_LINE_EXTRAPOLATION_MATRICES.get(key)
                        if is_line and number_of_nodes == 3 else _EXTRAPOLATION_MATRICES.get(key))
        if shape_matrix is not None:
            return np.linalg.solve(shape_matrix, values)
        if not is_line:
            triangle_matrix = _triangle_extrapolation_matrix(number_of_nodes, number_of_points)
            if triangle_matrix is not None:
                return triangle_matrix @ values

        mean_value = np.nanmean(values, axis=0)
        return np.repeat(mean_value[np.newaxis, :], number_of_nodes, axis=0)

    for elem_id, elem_nodes in surface_elements:
        if elem_id not in gp_values:
            continue
        nodal_values = extrapolate(gp_values[elem_id], len(elem_nodes))
        for nid, val in zip(elem_nodes, nodal_values):
            prev_sum, count = node_accum[nid]
            if count == 0:
                node_accum[nid] = [val.copy(), 1]
            elif prev_sum.shape == val.shape:
                node_accum[nid] = [prev_sum + val, count + 1]

    if line_elements:
        for elem_id, nodes, _ in line_elements:
            if elem_id not in gp_values or len(nodes) < 2:
                continue
            line_nodes = nodes if len(nodes) == 3 else nodes[:2]
            nodal_values = extrapolate(gp_values[elem_id], len(line_nodes), is_line=True)
            for nid, val in zip(line_nodes, nodal_values):
                prev_sum, count = node_accum[nid]
                if count == 0:
                    node_accum[nid] = [val.copy(), 1]
                elif prev_sum.shape == val.shape:
                    node_accum[nid] = [prev_sum + val, count + 1]

    result = {}
    for nid, (total, count) in node_accum.items():
        if count > 0:
            result[nid] = total / count

    return result


def vector_component(arr: np.ndarray, component: str) -> float:
    if arr.size == 0:
        return float("nan")

    comp = component.lower()
    if comp == "x":
        return arr[0] if arr.size > 0 else float("nan")
    if comp == "y":
        return arr[1] if arr.size > 1 else float("nan")
    if comp == "z":
        return arr[2] if arr.size > 2 else float("nan")
    if comp == "magnitude":
        return float(np.linalg.norm(arr[: min(3, arr.size)]))

    raise ValueError(f"Unsupported component '{component}'.")


def tensor_component(arr: np.ndarray, component: str) -> float:
    if arr.size == 0:
        return float("nan")

    comp = component.lower()
    flat = np.asarray(arr, dtype=float).ravel()
    if flat.size == 6:
        xx, yy, zz, xy, yz, xz = flat
        if comp == "xx":
            return float(xx)
        if comp in ("xy", "yx"):
            return float(xy)
        if comp == "yy":
            return float(yy)
        if comp == "zz":
            return float(zz)
        if comp in ("yz", "zy"):
            return float(yz)
        if comp in ("xz", "zx"):
            return float(xz)
        if comp == "trace":
            return float(xx + yy + zz)
        if comp == "magnitude":
            return float(np.linalg.norm(flat))

    dim = int(round(math.sqrt(float(flat.size))))
    matrix = flat.reshape((dim, dim)) if dim > 0 and dim * dim == flat.size else flat

    if comp == "xx":
        return float(matrix[0, 0]) if matrix.ndim == 2 else float(flat[0])
    if comp == "xy":
        return float(matrix[0, 1]) if matrix.ndim == 2 and matrix.shape[1] > 1 else float(flat[1]) if flat.size > 1 else float("nan")
    if comp == "yx":
        return float(matrix[1, 0]) if matrix.ndim == 2 and matrix.shape[0] > 1 else float(flat[2]) if flat.size > 2 else float("nan")
    if comp == "yy":
        if matrix.ndim == 2 and matrix.shape[0] > 1 and matrix.shape[1] > 1:
            return float(matrix[1, 1])
        return float(flat[3]) if flat.size > 3 else float("nan")
    if comp == "zz":
        if matrix.ndim == 2 and matrix.shape[0] > 2 and matrix.shape[1] > 2:
            return float(matrix[2, 2])
        return float(flat[2]) if flat.size > 2 else float("nan")
    if comp == "trace":
        if matrix.ndim == 2 and matrix.shape[0] > 1 and matrix.shape[1] > 1:
            return float(np.trace(matrix))
        if flat.size >= 4:
            return float(flat[0] + flat[3])
        if flat.size >= 3:
            return float(np.sum(flat[:3]))
        return float("nan")
    if comp == "magnitude":
        return float(np.linalg.norm(flat))

    raise ValueError(f"Unsupported tensor component '{component}'.")


def field_scalar_value(arr: np.ndarray, result_type: str, component: str, tensor_component_mode: str) -> float:
    rtype = result_type.lower()
    if rtype == "vector":
        return vector_component(arr, component)
    if rtype == "matrix":
        return tensor_component(arr, tensor_component_mode)
    if arr.size == 0:
        return float("nan")
    return float(arr[0])


def reduce_result_value(arr: np.ndarray, result_type: str, component: str, tensor_component_mode: str) -> float:
    """Convert a raw result array to a scalar value used for plotting or export."""
    rtype = result_type.lower()
    if rtype == "vector":
        return vector_component(arr, component)
    if rtype == "matrix":
        return field_scalar_value(arr, result_type, component, tensor_component_mode)
    if arr.size == 0:
        return float("nan")
    return float(arr[0])


def build_scalar_field_from_values(
    values: Dict[int, np.ndarray],
    node_ids: Sequence[int],
    id_to_pos: Dict[int, int],
    result_type: str,
    component: str,
    tensor_component_mode: str,
) -> np.ndarray:
    """Create a nodal scalar field from raw result arrays without any plotting concerns."""
    scalar = np.full(len(node_ids), np.nan, dtype=float)
    for node_id, arr in values.items():
        pos = id_to_pos.get(node_id)
        if pos is None:
            continue
        scalar[pos] = reduce_result_value(arr, result_type, component, tensor_component_mode)
    return scalar


def line_element_node_path(node_ids: Sequence[int]) -> Sequence[int]:
    if len(node_ids) not in (2, 3):
        raise ValueError("Wall geometry supports two- and three-node line elements.")
    return node_ids if len(node_ids) == 2 else [node_ids[0], node_ids[2], node_ids[1]]


def ordered_line_components(
    elements: Sequence[Tuple[int, List[int], int]],
    nodes: Dict[int, Tuple[float, float, float]],
) -> List[List[int]]:
    """Split a line mesh by node ID and order each connected wall."""
    if not elements:
        raise ValueError("The selected wall mesh contains no line elements.")
    incident: Dict[int, Set[int]] = defaultdict(set)
    for index, (_, node_ids, _) in enumerate(elements):
        for node in node_ids:
            incident[node].add(index)
    remaining = set(range(len(elements)))
    components = []
    while remaining:
        pending = [min(remaining)]
        component = set()
        while pending:
            index = pending.pop()
            if index not in remaining:
                continue
            remaining.remove(index)
            component.add(index)
            for node in elements[index][1]:
                pending.extend(incident[node] & remaining)
        components.append(ordered_line_nodes([elements[index] for index in sorted(component)], nodes))
    components.sort(key=lambda ids: (min(nodes[node][0] for node in ids),
                                    min(nodes[node][1] for node in ids), min(ids)))
    return components


def ordered_line_nodes(
    elements: Sequence[Tuple[int, List[int], int]],
    nodes: Dict[int, Tuple[float, float, float]],
) -> List[int]:
    """Order a single open line mesh by node connectivity, including midside nodes."""
    adjacency: Dict[int, Set[int]] = defaultdict(set)
    for _, node_ids, _ in elements:
        path = line_element_node_path(node_ids)
        for first, second in zip(path, path[1:]):
            if first not in nodes or second not in nodes:
                raise ValueError("The selected wall contains nodes missing from the mesh.")
            if first == second:
                raise ValueError("The selected wall contains a degenerate line element.")
            adjacency[first].add(second)
            adjacency[second].add(first)
    ends = [node for node, neighbours in adjacency.items() if len(neighbours) == 1]
    if len(ends) != 2 or any(len(neighbours) > 2 for neighbours in adjacency.values()):
        raise ValueError("Select a wall line mesh forming one open, unbranched chain.")
    start = min(ends, key=lambda node: (nodes[node][1], nodes[node][0], nodes[node][2], node))
    ordered = [start]
    previous = None
    while True:
        following = adjacency[ordered[-1]] - {previous}
        if not following:
            break
        previous = ordered[-1]
        ordered.append(next(iter(following)))
    if len(ordered) != len(adjacency):
        raise ValueError("The selected wall contains disconnected lines.")
    return ordered


def finite_difference_gradient(coords: Sequence[float], values: Sequence[float]) -> np.ndarray:
    coords_arr = np.asarray(coords, dtype=float)
    values_arr = np.asarray(values, dtype=float)

    if coords_arr.shape != values_arr.shape:
        raise ValueError("Coordinate and value arrays must have the same shape.")

    gradients = np.full(values_arr.shape, np.nan, dtype=float)
    finite_mask = np.isfinite(coords_arr) & np.isfinite(values_arr)
    if np.count_nonzero(finite_mask) < 2:
        return gradients

    finite_indices = np.flatnonzero(finite_mask)
    split_points = np.where(np.diff(finite_indices) != 1)[0] + 1
    contiguous_runs = np.split(finite_indices, split_points)

    for run in contiguous_runs:
        if run.size < 2:
            continue

        run_coords = coords_arr[run]
        run_values = values_arr[run]

        order = np.argsort(run_coords)
        sorted_coords = run_coords[order]
        sorted_values = run_values[order]

        unique_coords, inverse = np.unique(sorted_coords, return_inverse=True)
        if unique_coords.size < 2:
            continue

        unique_values = np.zeros(unique_coords.shape, dtype=float)
        counts = np.zeros(unique_coords.shape, dtype=int)
        for idx, group_idx in enumerate(inverse):
            unique_values[group_idx] += sorted_values[idx]
            counts[group_idx] += 1
        unique_values /= counts

        if unique_coords.size == 2:
            delta = unique_coords[1] - unique_coords[0]
            if delta == 0.0:
                continue
            unique_gradients = np.array([
                (unique_values[1] - unique_values[0]) / delta,
                (unique_values[1] - unique_values[0]) / delta,
            ], dtype=float)
        else:
            unique_gradients = np.gradient(unique_values, unique_coords, edge_order=1)

        sorted_gradients = unique_gradients[inverse]
        run_gradients = np.empty_like(sorted_gradients)
        run_gradients[order] = sorted_gradients
        gradients[run] = run_gradients

    return gradients


def compute_nodal_gradient(
    tri: Optional[mtri.Triangulation],
    nodal_scalar: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    if tri is None or tri.triangles.size == 0:
        return np.full_like(nodal_scalar, np.nan, dtype=float), np.full_like(nodal_scalar, np.nan, dtype=float)

    grad_x = np.full_like(nodal_scalar, np.nan, dtype=float)
    grad_y = np.full_like(nodal_scalar, np.nan, dtype=float)
    weight = np.zeros_like(nodal_scalar, dtype=float)
    totals = np.zeros((len(weight), 2), dtype=float)
    scalar = np.asarray(nodal_scalar, dtype=float)

    points = np.column_stack((np.asarray(tri.x, dtype=float), np.asarray(tri.y, dtype=float)))
    triangles = np.asarray(tri.triangles, dtype=int)

    # Batched form of a per-triangle loop; np.add.at keeps the triangle order of the sums.
    for start in range(0, len(triangles), 32768):
        tri_nodes = triangles[start:start + 32768]
        vals = scalar[tri_nodes]
        pts = points[tri_nodes]
        edge_1 = pts[:, 1] - pts[:, 0]
        edge_2 = pts[:, 2] - pts[:, 0]
        area = 0.5 * np.abs(edge_1[:, 0] * edge_2[:, 1] - edge_2[:, 0] * edge_1[:, 1])
        selected = np.all(np.isfinite(vals), axis=1) & np.isfinite(area) & (area > 0.0)
        tri_nodes, vals, pts, area = tri_nodes[selected], vals[selected], pts[selected], area[selected]
        if not len(tri_nodes):
            continue

        matrices = np.ones((len(tri_nodes), 3, 3), dtype=float)
        matrices[:, :, :2] = pts
        solved = np.ones(len(tri_nodes), dtype=bool)
        try:
            coeffs = np.linalg.solve(matrices, vals[:, :, np.newaxis])[:, :, 0]
        except np.linalg.LinAlgError:
            coeffs = np.zeros((len(tri_nodes), 3), dtype=float)
            for i, (mat, tri_vals) in enumerate(zip(matrices, vals)):
                try:
                    coeffs[i] = np.linalg.solve(mat, tri_vals)
                except np.linalg.LinAlgError:
                    solved[i] = False
        tri_nodes, coeffs, area = tri_nodes[solved], coeffs[solved], area[solved]

        node_order = tri_nodes.ravel()
        np.add.at(totals, node_order, np.repeat(coeffs[:, :2] * area[:, np.newaxis], 3, axis=0))
        np.add.at(weight, node_order, np.repeat(area, 3))

    valid = weight > 0.0
    grad_x[valid] = totals[valid, 0] / weight[valid]
    grad_y[valid] = totals[valid, 1] / weight[valid]
    return grad_x, grad_y


def build_node_arrays(all_nodes: Dict[int, Tuple[float, float, float]]):
    sorted_ids = sorted(all_nodes.keys())
    id_to_pos = {nid: i for i, nid in enumerate(sorted_ids)}
    pts = np.array([all_nodes[nid] for nid in sorted_ids], dtype=float)
    return sorted_ids, id_to_pos, pts


def finite_result_triangulation(
    tri: Optional[mtri.Triangulation],
    nodal_scalar: np.ndarray,
) -> Optional[mtri.Triangulation]:
    """Mask triangles with missing results without changing the source mesh."""
    if tri is None:
        return None
    mask = ~np.all(np.isfinite(nodal_scalar)[tri.triangles], axis=1)
    if tri.mask is not None:
        mask |= tri.mask
    if np.all(mask):
        return None
    return mtri.Triangulation(tri.x, tri.y, tri.triangles, mask=mask)


def sample_scalar_at_points(
    tri: Optional[mtri.Triangulation],
    nodal_scalar: np.ndarray,
    points_xy: np.ndarray,
) -> np.ndarray:
    """Interpolate the field at coordinates, leaving missing/outside regions empty."""
    result = np.full(len(points_xy), np.nan)
    tri = finite_result_triangulation(tri, nodal_scalar)
    if tri is None:
        return result
    indices = tri.get_masked_triangles()
    vertices = np.column_stack((tri.x, tri.y))[indices]
    first = vertices[:, 1] - vertices[:, 0]
    second = vertices[:, 2] - vertices[:, 0]
    areas = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
    valid = np.isfinite(areas) & (areas != 0)
    vertices, first, second, areas, indices = (
        array[valid] for array in (vertices, first, second, areas, indices))
    if len(indices) == 0:
        return result
    centers = vertices.mean(axis=1)
    radius = float(np.max(np.linalg.norm(vertices - centers[:, None, :], axis=2)))
    tree = cKDTree(centers)
    for position, point in enumerate(points_xy):
        candidates = np.array(sorted(tree.query_ball_point(point, radius)), dtype=int)
        if candidates.size == 0:
            continue
        offset = point - vertices[candidates, 0]
        a, b = first[candidates], second[candidates]
        u = (offset[:, 0] * b[:, 1] - offset[:, 1] * b[:, 0]) / areas[candidates]
        v = (a[:, 0] * offset[:, 1] - a[:, 1] * offset[:, 0]) / areas[candidates]
        weights = np.column_stack((1 - u - v, u, v))
        inside = np.flatnonzero(np.all(weights >= -1e-10, axis=1))
        if inside.size:
            # Discontinuous interfaces may have several containing triangles; keep mesh order.
            selected = inside[0]
            result[position] = weights[selected] @ nodal_scalar[indices[candidates[selected]]]
    return result


def sample_vertical_profile_from_triangulation(
    tri: mtri.Triangulation,
    nodal_scalar: np.ndarray,
    profile_x: float,
    y_min: float,
    y_max: float,
    n_samples: int = 1200,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample a vertical profile from triangulated nodal data.

    Values outside the triangulated domain (void area) are set to NaN.
    """
    ys = np.linspace(float(y_min), float(y_max), int(n_samples))
    xs = np.full_like(ys, float(profile_x), dtype=float)

    values = sample_scalar_at_points(tri, nodal_scalar, np.column_stack((xs, ys)))
    return ys, values


def sample_profile_path_from_triangulation(
    tri: mtri.Triangulation,
    nodal_scalar: np.ndarray,
    path_points: Sequence[Tuple[float, float]],
    n_samples: int = 1200,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Sample nodal data along a line segment or connected polyline."""
    points = np.asarray(path_points, dtype=float)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 2:
        raise ValueError("A profile path must contain at least two x,y points.")

    segment_vectors = np.diff(points, axis=0)
    segment_lengths = np.linalg.norm(segment_vectors, axis=1)
    total_length = float(np.sum(segment_lengths))
    if total_length <= 0.0:
        raise ValueError("A profile path must have non-zero length.")

    distances = np.linspace(0.0, total_length, int(n_samples))
    cumulative_lengths = np.concatenate(([0.0], np.cumsum(segment_lengths)))
    segment_indices = np.searchsorted(cumulative_lengths, distances, side="right") - 1
    segment_indices = np.clip(segment_indices, 0, len(segment_lengths) - 1)
    local_lengths = distances - cumulative_lengths[segment_indices]
    fractions = local_lengths / segment_lengths[segment_indices]
    sampled_points = points[segment_indices] + (
        segment_vectors[segment_indices] * fractions[:, None]
    )

    values = sample_scalar_at_points(tri, nodal_scalar, sampled_points)
    return distances, values, sampled_points


def triangulation_from_connectivity(
    triangles: Sequence[Tuple[int, int, int]],
    id_to_pos: Dict[int, int],
    points_xy: np.ndarray,
):
    tri_idx = []
    for n1, n2, n3 in triangles:
        if n1 in id_to_pos and n2 in id_to_pos and n3 in id_to_pos:
            tri_idx.append((id_to_pos[n1], id_to_pos[n2], id_to_pos[n3]))

    if not tri_idx:
        return None

    tri_arr = np.array(tri_idx, dtype=int)
    return mtri.Triangulation(points_xy[:, 0], points_xy[:, 1], tri_arr)
