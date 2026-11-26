import unittest

from kratos_visualization_tools.mdpa_writer import MdpaWriter
from kratos_visualization_tools.mesh import Mesh


class MyTestCase(unittest.TestCase):
    def test_write_nodes(self):
        writer = MdpaWriter()
        mesh = Mesh()

        mesh.AddNode(1, 1.0, 2.0, 3.0)
        mesh.AddNode(2, 4.0, 5.0, 6.0)

        lines = writer.write_mesh(mesh)

        expected_lines = [
            "Begin Nodes",
            "  1 1.0 2.0 3.0",
            "  2 4.0 5.0 6.0",
            "End Nodes\n",
        ]

        self.assertEqual(expected_lines, lines)

    def test_write_elements(self):
        writer = MdpaWriter()
        mesh = Mesh()

        mesh.AddElement(1, 1, [1, 2], "ElementType")
        mesh.AddElement(2, 5, [2, 3], "ElementType")

        lines = writer.write_mesh(mesh)

        expected_lines = [
            "Begin Elements ElementType",
            "  1 1 1 2",
            "  2 5 2 3",
            "End Elements\n",
        ]

        self.assertEqual(expected_lines, lines)

    def test_write_multiple_element_types(self):
        writer = MdpaWriter()
        mesh = Mesh()

        mesh.AddElement(1, 1, [1, 2], "ElementType1")
        mesh.AddElement(2, 5, [2, 3], "ElementType1")
        mesh.AddElement(3, 1, [1, 2], "ElementType2")

        lines = writer.write_mesh(mesh)

        expected_lines = [
            "Begin Elements ElementType1",
            "  1 1 1 2",
            "  2 5 2 3",
            "End Elements\n",
            "Begin Elements ElementType2",
            "  3 1 1 2",
            "End Elements\n",
        ]

        self.assertEqual(expected_lines, lines)

    def test_write_sub_modelparts(self):
        writer = MdpaWriter()
        mesh = Mesh()
        mesh.AddSubModelPart("Name", [1, 2], [1, 3, 4], [2], [3])

        lines = writer.write_mesh(mesh)

        expected_lines = [
            "Begin SubModelPart Name",
            "  Begin SubModelPartNodes",
            "    1",
            "    2",
            "  End SubModelPartNodes",
            "  Begin SubModelPartElements",
            "    1",
            "    3",
            "    4",
            "  End SubModelPartElements",
            "  Begin SubModelPartConditions",
            "    2",
            "  End SubModelPartConditions",
            "  Begin SubModelPartTables",
            "    3",
            "  End SubModelPartTables",
            "End SubModelPart\n",
        ]

        self.assertEqual(expected_lines, lines)

    def test_write_conditions(self):
        writer = MdpaWriter()
        mesh = Mesh()

        mesh.AddCondition(1, 1, [1, 2], "ConditionType")
        mesh.AddCondition(2, 5, [2, 3], "ConditionType")

        lines = writer.write_mesh(mesh)

        expected_lines = [
            "Begin Conditions ConditionType",
            "  1 1 1 2",
            "  2 5 2 3",
            "End Conditions\n",
        ]

        self.assertEqual(expected_lines, lines)

    def test_write_tables(self):
        writer = MdpaWriter()
        mesh = Mesh()

        mesh.AddTable(1, "Variable1", "Variable2", [[1, 2], [3, 4]])

        lines = writer.write_mesh(mesh)

        expected_lines = [
            "Begin Table 1 Variable1 Variable2",
            "  1 2",
            "  3 4",
            "End Table\n",
        ]

        self.assertEqual(expected_lines, lines)

    def test_write_properties(self):
        writer = MdpaWriter()
        mesh = Mesh()

        mesh.AddProperties(1)

        lines = writer.write_mesh(mesh)

        expected_lines = ["Begin Properties 1", "End Properties\n"]

        self.assertEqual(expected_lines, lines)


if __name__ == "__main__":
    unittest.main()
