"""Sections through linear tetrahedral GiD meshes."""

from itertools import combinations
import math

import numpy as np


class SectionNodes(dict):
    def __init__(self, source_nodes, tetrahedra, coordinate, axis):
        super().__init__()
        self.source_nodes = source_nodes
        self.tetrahedra = tetrahedra
        self.axis = axis
        self.coordinate = coordinate
        self.plot_axes = tuple(i for i in range(3) if i != "xyz".index(axis))
        self.weights = {}

    @property
    def z(self):
        return self.coordinate


def tetrahedral_section(source_nodes, tetrahedra, z=None, *, axis="z"):
    if axis not in ("x", "y", "z"):
        raise ValueError("Section axis must be x, y or z.")
    normal = "xyz".index(axis)
    plot_axes = tuple(i for i in range(3) if i != normal)
    used = {node for _, nodes in tetrahedra for node in nodes}
    if not used or not used.issubset(source_nodes):
        raise ValueError("Tetrahedral mesh has missing node coordinates.")
    coordinates = [source_nodes[node][normal] for node in used]
    minimum, maximum = min(coordinates), max(coordinates)
    if z is None:
        z = minimum
    z = float(z)
    if not math.isfinite(z) or not minimum <= z <= maximum:
        raise ValueError(f"Section {axis} must be between {minimum:g} and {maximum:g}.")
    tolerance = max(1.0, abs(minimum), abs(maximum), maximum - minimum) * 1.0e-10
    section = SectionNodes(source_nodes, tetrahedra, z, axis)
    first_virtual_id = min(0, min(source_nodes)) - 1
    vertices = {}
    triangles = []
    seen_triangles = set()
    elements = []

    def vertex(first, second=None):
        key = (first, first) if second is None else tuple(sorted((first, second)))
        if key in vertices:
            return vertices[key]
        if key[0] == key[1]:
            node_id = first
            coordinates = source_nodes[first]
            weights = ((first, 1.0),)
        else:
            a, b = key
            pa, pb = source_nodes[a], source_nodes[b]
            fraction = (z - pa[normal]) / (pb[normal] - pa[normal])
            coordinates = tuple(pa[i] + fraction * (pb[i] - pa[i]) for i in range(3))
            node_id = first_virtual_id - len(vertices)
            weights = ((a, 1.0 - fraction), (b, fraction))
        vertices[key] = node_id
        coordinates = list(coordinates)
        coordinates[normal] = z
        section[node_id] = tuple(coordinates)
        section.weights[node_id] = weights
        return node_id

    for element_id, nodes in tetrahedra:
        distance = {node: source_nodes[node][normal] - z for node in nodes}
        on_plane = [node for node in nodes if abs(distance[node]) <= tolerance]
        polygon = [vertex(node) for node in on_plane]
        for a, b in combinations(nodes, 2):
            if distance[a] < -tolerance and distance[b] > tolerance or \
                    distance[b] < -tolerance and distance[a] > tolerance:
                polygon.append(vertex(a, b))
        if len(polygon) < 3:
            continue
        horizontal, vertical = plot_axes
        center_x = sum(section[node][horizontal] for node in polygon) / len(polygon)
        center_y = sum(section[node][vertical] for node in polygon) / len(polygon)
        polygon.sort(key=lambda node: math.atan2(
            section[node][vertical] - center_y, section[node][horizontal] - center_x))
        elements.append((element_id, polygon))
        for index in range(1, len(polygon) - 1):
            triangle = (polygon[0], polygon[index], polygon[index + 1])
            key = tuple(sorted(triangle))
            if key not in seen_triangles:
                seen_triangles.add(key)
                triangles.append(triangle)

    if not triangles:
        raise ValueError(f"The plane {axis}={z:g} does not intersect tetrahedral faces.")
    used_section_nodes = {node for triangle in triangles for node in triangle}
    for node in set(section) - used_section_nodes:
        del section[node]
        del section.weights[node]
    return section, triangles, elements


def section_nodal_values(section, values):
    result = {}
    for node, weights in section.weights.items():
        if all(source in values for source, _ in weights):
            result[node] = sum(values[source] * weight for source, weight in weights)
    return result


def section_gauss_values(section_elements, values):
    sums = {}
    counts = {}
    for element_id, nodes in section_elements:
        if element_id not in values:
            continue
        data = np.asarray(values[element_id], dtype=float)
        mean = np.mean(data, axis=0) if data.ndim > 1 else data
        for node in nodes:
            if node in sums:
                sums[node] += mean
                counts[node] += 1
            else:
                sums[node] = mean.copy()
                counts[node] = 1
    return {node: total / counts[node] for node, total in sums.items()}
