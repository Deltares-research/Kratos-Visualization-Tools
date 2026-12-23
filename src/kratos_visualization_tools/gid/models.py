"""GiD mesh, result metadata, and viewer state models."""

from __future__ import annotations

import re
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


RESULT_HEADER_RE = re.compile(
    r'^Result\s+"(?P<name>[^"]+)"\s+"(?P<source>[^"]+)"\s+(?P<step>\S+)\s+(?P<rtype>\S+)\s+(?P<loc>\S+)(?:\s+"(?P<gp>[^"]+)")?\s*$'
)


MESH_HEADER_RE = re.compile(
    r'^MESH\s+"(?P<name>[^"]+)"\s+dimension\s+(?P<dim>\d+)\s+ElemType\s+(?P<etype>\S+)\s+Nnode\s+(?P<nnode>\d+)\s*$'
)


RESULT_LOCATION_ON_NODES = "OnNodes"


RESULT_LOCATION_ON_GAUSS_POINTS = "OnGaussPoints"


VECTOR_COMPONENTS = ("x", "y", "z", "magnitude")


TENSOR_COMPONENTS = ("xx", "xy", "yx", "yy", "trace", "magnitude")


TRIANGLE_NODE_COUNTS = {3: 1, 6: 2, 10: 3, 15: 4}


def triangle_lattice(order: int) -> List[Tuple[int, int]]:
    """Lattice indices (i, j) of a Lagrange triangle in GiD/Kratos node order.

    Node k lies at local coordinates (xi, eta) = (i / order, j / order): corners first,
    then the edges 0-1, 1-2 and 2-0 in their direction, then the interior nodes.
    """
    points = [(0, 0), (order, 0), (0, order)]
    points += [(k, 0) for k in range(1, order)]
    points += [(order - k, k) for k in range(1, order)]
    points += [(0, order - k) for k in range(1, order)]
    points += [(i, j) for j in range(1, order) for i in range(1, order - j)]
    return points


def triangle_subdivision(order: int) -> List[Tuple[int, int, int]]:
    """Local node indices of the order**2 linear sub-triangles of a Lagrange triangle."""
    index = {point: k for k, point in enumerate(triangle_lattice(order))}
    triangles = []
    for j in range(order):
        for i in range(order - j):
            triangles.append((index[(i, j)], index[(i + 1, j)], index[(i, j + 1)]))
            if i + j <= order - 2:
                triangles.append((index[(i + 1, j)], index[(i + 1, j + 1)], index[(i, j + 1)]))
    return triangles


def parse_result_step(value: str) -> int | float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Result time must be finite.")
    return int(number) if number.is_integer() else number


@dataclass
class MeshBlock:
    name: str
    elem_type: str
    nnode: int
    coordinates: Dict[int, Tuple[float, float, float]]
    elements: List[Tuple[int, List[int], int]]


@dataclass
class ResultHeader:
    name: str
    step: int | float
    result_type: str
    location: str
    gauss_points: Optional[str]
    header_line: int


@dataclass
class ActiveSubmodelPart:
    name: str
    node_ids: set
    entity_ids: set


@dataclass
class SolutionData:
    label: str
    msh_path: Path
    res_path: Path
    headers: List[ResultHeader]
    all_nodes: Dict[int, Tuple[float, float, float]]
    triangles: List[Tuple[int, int, int]]
    surface_elements: List[Tuple[int, List[int]]]
    line_meshes: list
    profile_nodes: set


@dataclass
class ViewState:
    result: str
    component: str = "magnitude"
    tensor_component: str = "trace"
    show_gradient: bool = False
    show_mesh: bool = False
    show_isolines: bool = False
    show_isoline_labels: bool = False
    show_profile: bool = False
