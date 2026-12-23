"""Element quality measures used by the GiD mesh display."""

from itertools import combinations

import numpy as np


QUALITY_METRICS = (
    "Element size", "Aspect ratio", "Skewness", "Scaled Jacobian", "Warpage",
    "Minimum angle", "Maximum angle", "Element quality", "Orthogonality",
    "Smoothness", "Alignment",
)


def _alignment(points):
    centered = points - np.mean(points, axis=0)
    eigenvalues = np.linalg.eigvalsh(np.cov(centered.T))[::-1]
    eigenvalues = eigenvalues[eigenvalues > 1e-12]
    if len(eigenvalues) < 2:
        return 0.5
    return float(eigenvalues[1] / (eigenvalues[0] + 1e-12))


def _scaled_jacobian(points, lengths):
    normal = np.cross(points[1] - points[0], points[2] - points[0])
    if np.linalg.norm(normal) < 1e-12:
        return 0.0
    projected = np.delete(points, np.argmax(np.abs(normal)), axis=1)
    if len(points) == 3:
        first, second = projected[1] - projected[0], projected[2] - projected[0]
        determinant = first[0] * second[1] - first[1] * second[0]
        denominator = lengths[0] * np.linalg.norm(points[2] - points[0])
        return float(np.clip(determinant / denominator, -1, 1))
    denominator = np.mean(lengths) ** 2
    g = 1 / np.sqrt(3)
    values = []
    for xi, eta in ((-g, -g), (g, -g), (g, g), (-g, g)):
        dxi = 0.25 * np.array([-(1 - eta), 1 - eta, 1 + eta, -(1 + eta)])
        deta = 0.25 * np.array([-(1 - xi), -(1 + xi), 1 + xi, 1 - xi])
        first, second = dxi @ projected, deta @ projected
        values.append((first[0] * second[1] - first[1] * second[0]) / denominator)
    return float(np.clip(min(values), -1, 1))


def _polygon_metrics(points):
    points = np.asarray(points, dtype=float)
    if not np.all(np.isfinite(points)):
        raise ValueError("Mesh contains non-finite element coordinates.")
    edges = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(edges, axis=1)
    distances = [np.linalg.norm(points[a] - points[b])
                 for a, b in combinations(range(len(points)), 2)]
    area = sum(
        np.linalg.norm(np.cross(points[i] - points[0], points[i + 1] - points[0])) / 2
        for i in range(1, len(points) - 1)
    )
    if min(distances) <= 1e-12:
        return {
            "Element size": float(np.sqrt(area)), "Aspect ratio": np.nan,
            "Skewness": 1.0, "Scaled Jacobian": 0.0, "Warpage": np.nan,
            "Minimum angle": np.nan, "Maximum angle": np.nan,
            "Element quality": np.nan, "Orthogonality": 0.0, "Smoothness": 0.0,
            "Alignment": _alignment(points),
        }
    previous = -np.roll(edges, 1, axis=0)
    cosines = np.sum(previous * edges, axis=1) / (
        np.linalg.norm(previous, axis=1) * lengths)
    angles = np.degrees(np.arccos(np.clip(cosines, -1, 1)))
    aspect = max(distances) / min(distances)
    if len(points) == 3:
        skew = 1.0 - np.clip(4 * np.sqrt(3) * area / np.sum(lengths ** 2), 0, 1)
        ideal_angle = 60.0
    else:
        skew = max(abs(angles - 90.0)) / 90.0
        ideal_angle = 90.0
    warpage = 0.0
    if len(points) == 4:
        normal1 = np.cross(edges[0], edges[1])
        normal2 = np.cross(edges[1], edges[2])
        norm = np.linalg.norm(normal1) * np.linalg.norm(normal2)
        warpage = (float(np.arccos(np.clip(np.dot(normal1, normal2) / norm, -1, 1)) / np.pi)
                   if norm > 1e-24 else 1.0)
    return {
        "Element size": float(np.sqrt(area)),
        "Aspect ratio": float(aspect),
        "Skewness": float(skew),
        "Scaled Jacobian": _scaled_jacobian(points, lengths),
        "Warpage": warpage,
        "Minimum angle": float(min(angles)),
        "Maximum angle": float(max(angles)),
        "Element quality": float(1 / (1 + aspect + skew)),
        "Orthogonality": float(max(0.0, 1 - max(abs(angles - ideal_angle)) / ideal_angle)),
        "Smoothness": float(max(0.0, 1 - np.std(lengths) / np.mean(lengths))),
        "Alignment": _alignment(points),
    }


def element_quality(nodes, connected):
    """Return analyzer-compatible values for supported 2D element topologies."""
    count = len(connected)
    if count in (3, 6, 10, 15):
        corners = 3
    elif count in (4, 8, 9):
        corners = 4
    else:
        raise ValueError(f"Unsupported surface element with {count} nodes.")
    missing = [node for node in connected if node not in nodes]
    if missing:
        raise ValueError(f"Element references missing nodes: {missing}.")
    points = np.asarray([nodes[node] for node in connected], dtype=float)
    if not np.all(np.isfinite(points)):
        raise ValueError("Mesh contains non-finite element coordinates.")
    if count != 9:
        return _polygon_metrics(points[:corners])

    boundary = (0, 4, 1, 5, 2, 6, 3, 7)
    triangles = [points[[boundary[i], boundary[(i + 1) % 8], 8]]
                 for i in range(8)]
    values = [_polygon_metrics(triangle) for triangle in triangles]
    warpage = []
    for i in range(4):
        edge = points[(i + 1) % 4] - points[i]
        length = np.linalg.norm(edge)
        if length > 1e-12:
            warpage.append(np.linalg.norm(np.cross(points[4 + i] - points[i], edge)) / length ** 2)
    return {
        "Element size": float(np.sqrt(sum(value["Element size"] ** 2 for value in values))),
        "Aspect ratio": float(np.mean([value["Aspect ratio"] for value in values])),
        "Skewness": float(np.mean([value["Skewness"] for value in values])),
        "Scaled Jacobian": float(min(value["Scaled Jacobian"] for value in values)),
        "Warpage": float(max(warpage)) if warpage else np.nan,
        "Minimum angle": float(np.min([value["Minimum angle"] for value in values])),
        "Maximum angle": float(np.max([value["Maximum angle"] for value in values])),
        "Element quality": float(np.mean([value["Element quality"] for value in values])),
        "Orthogonality": float(np.mean([value["Orthogonality"] for value in values])),
        "Smoothness": float(np.mean([value["Smoothness"] for value in values])),
        "Alignment": _alignment(points),
    }


def tetrahedron_quality(nodes, connected):
    """Calculate the analyzer's measures on a tetrahedron, not its section."""
    if len(connected) != 4:
        raise ValueError("Mesh quality requires four-node tetrahedra.")
    missing = [node for node in connected if node not in nodes]
    if missing:
        raise ValueError(f"Element references missing nodes: {missing}.")
    points = np.asarray([nodes[node] for node in connected], dtype=float)
    metrics = _polygon_metrics(points)
    edges = [np.linalg.norm(points[a] - points[b]) for a, b in combinations(range(4), 2)]
    matrix = np.column_stack((points[1] - points[0], points[2] - points[0], points[3] - points[0]))
    determinant = float(np.linalg.det(matrix))
    volume = abs(determinant) / 6
    metrics["Element size"] = float(np.cbrt(volume)) if volume > 1e-12 else 0.0
    denominator = np.linalg.norm(matrix[:, 0]) * np.linalg.norm(matrix[:, 1]) * np.linalg.norm(matrix[:, 2])
    metrics["Scaled Jacobian"] = float(np.clip(determinant / denominator, -1, 1)) if denominator >= 1e-12 else 0.0
    ideal_volume = np.sqrt(2) / 12 * min(edges) ** 3
    metrics["Skewness"] = 1.0 - volume / ideal_volume if ideal_volume >= 1e-12 else 1.0
    quality_denominator = 1 + metrics["Aspect ratio"] + metrics["Skewness"]
    metrics["Element quality"] = (
        float(np.clip(1 / quality_denominator, 0, 1))
        if np.isfinite(quality_denominator) and quality_denominator != 0 else np.nan)
    eigenvalues = np.linalg.eigvalsh(np.cov((points - points.mean(axis=0)).T))[::-1]
    eigenvalues = eigenvalues[eigenvalues > 1e-12]
    metrics["Alignment"] = (float(eigenvalues[-1] / (eigenvalues[0] + 1e-12))
                            if len(eigenvalues) >= 2 else 0.0)
    return metrics
