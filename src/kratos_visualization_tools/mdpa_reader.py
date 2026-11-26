"""Read editable MDPA meshes using the visualizer's parser."""

from .mdpa_parsing import _parse_mdpa_lines
from .mesh import Mesh


class MdpaReader:
    def __init__(self):
        self.mesh = Mesh()

    def read_mesh(self, lines):
        _parse_mdpa_lines(lines, mesh=self.mesh)
        return self.mesh
