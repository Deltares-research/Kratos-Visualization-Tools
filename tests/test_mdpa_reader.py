import unittest
from unittest.mock import mock_open, patch
from kratos_visualization_tools.mdpa import parse_mdpa
from kratos_visualization_tools.mdpa_reader import MdpaReader
from kratos_visualization_tools.mdpa_writer import MdpaWriter
from kratos_visualization_tools.mesh import Node, Element, SubModelPart, Condition, Table


class MyTestCase(unittest.TestCase):
    def test_editable_and_visualizer_parsers_share_mesh_data(self):
        source = """Begin Properties 3
  YOUNG_MODULUS 123.0
End Properties
Begin Table 4 TIME PRESSURE
  0.0 5.0
End Table
Begin Nodes
  1 0 0 0
  2 1 0 0
End Nodes
Begin Elements Element2D2N
  7 3 1 2
End Elements
Begin Conditions LineCondition2D2N
  8 3 1 2
End Conditions
Begin SubModelPart Boundary
  Begin SubModelPartNodes
    1
    2
  End SubModelPartNodes
  Begin SubModelPartElements
    7
  End SubModelPartElements
  Begin SubModelPartConditions
    8
  End SubModelPartConditions
  Begin SubModelPartTables
    4
  End SubModelPartTables
End SubModelPart
"""
        mesh = MdpaReader().read_mesh(source.splitlines())
        with patch("builtins.open", mock_open(read_data=source)):
            nodes, parts, _, memberships, records = parse_mdpa(
                "mesh.mdpa", include_connections=True
            )
        self.assertEqual(nodes[1], (mesh.GetNode(1).x, mesh.GetNode(1).y, mesh.GetNode(1).z))
        self.assertEqual(parts["Boundary"], set(mesh.GetSubModelPart("Boundary").nodes))
        self.assertEqual(memberships[("Elements", 7)], {"Boundary"})
        self.assertIn(("Conditions", "LineCondition2D2N", 8, (1, 2)), records)
        self.assertEqual(mesh.GetElement(7).property_id, 3)
        self.assertEqual(mesh.GetSubModelPart("Boundary").tables, [4])

        output = "\n".join(MdpaWriter().write_mesh(mesh))
        reread = MdpaReader().read_mesh(output.splitlines())
        self.assertEqual(reread.GetProperties()[0].data, ["YOUNG_MODULUS 123.0"])
        self.assertEqual(reread.GetTables()[0].entries, [[0.0, 5.0]])
        self.assertEqual(reread.GetSubModelPart("Boundary").tables, [4])

    def test_nested_submodelparts_are_rejected_for_editing(self):
        with self.assertRaisesRegex(ValueError, "Nested SubModelParts"):
            MdpaReader().read_mesh([
                "Begin SubModelPart Parent",
                "Begin SubModelPart Child",
                "End SubModelPart",
                "End SubModelPart",
            ])

    def test_reads_single_node_condition(self):
        mesh = MdpaReader().read_mesh([
            "Begin Conditions PointCondition2D1N",
            "1 2 3",
            "End Conditions",
        ])
        self.assertEqual(mesh.GetConditions("PointCondition2D1N")[0].nodes, [3])

    def test_nonempty_unsupported_data_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "unsupported MDPA block 'NodalData'"):
            MdpaReader().read_mesh([
                "Begin NodalData TEMPERATURE",
                "1 0 25.0",
                "End NodalData",
            ])

    def test_read_nodes(self):
        reader = MdpaReader()
        mesh = reader.read_mesh(
            ["Begin Nodes", "1 1.0 2.0 3.0", "2 4.0 5.0 6.0", "End Nodes"]
        )

        nodes = mesh.GetNodes()

        expected_nodes = [Node(1, 1.0, 2.0, 3.0), Node(2, 4.0, 5.0, 6.0)]
        self.assert_nodes_equal(expected_nodes, nodes)

    def assert_nodes_equal(self, expected, actual):
        self.assertEqual(len(expected), len(actual))
        for expected_node, actual_node in zip(expected, actual):
            self.assertEqual(expected_node.id, actual_node.id)
            self.assertAlmostEqual(expected_node.x, actual_node.x)
            self.assertAlmostEqual(expected_node.y, actual_node.y)
            self.assertAlmostEqual(expected_node.z, actual_node.z)

    def test_read_elements(self):
        reader = MdpaReader()
        mesh = reader.read_mesh(
            ["Begin Elements ElementType", "1 1 1 2", "2 5 2 3", "End Elements"]
        )

        elements = mesh.GetElements("ElementType")

        expected_elements = [Element(1, 1, [1, 2]), Element(2, 5, [2, 3])]
        self.assert_equal_conditions_or_elements(expected_elements, elements)

    def assert_equal_conditions_or_elements(self, expected, actual):
        self.assertEqual(len(expected), len(actual))
        for expected_element, actual_element in zip(expected, actual):
            self.assertEqual(expected_element.id, actual_element.id)
            self.assertEqual(expected_element.property_id, actual_element.property_id)
            self.assertEqual(expected_element.nodes, actual_element.nodes)

    def test_read_multiple_element_types(self):
        reader = MdpaReader()
        mesh = reader.read_mesh(
            [
                "Begin Elements ElementType1",
                "1 1 1 2",
                "2 5 2 3",
                "End Elements",
                "Begin Elements ElementType2",
                "3 1 1 2",
                "End Elements",
            ]
        )

        elements1 = mesh.GetElements("ElementType1")
        self.assertEqual(2, len(elements1))

        elements2 = mesh.GetElements("ElementType2")
        self.assertEqual(1, len(elements2))

    def test_read_sub_modelparts(self):
        input = [
            "Begin SubModelPart Name",
            "Begin SubModelPartNodes",
            "1",
            "2",
            "End SubModelPartNodes",
            "Begin SubModelPartElements",
            "1",
            "3",
            "4",
            "End SubModelPartElements",
            "Begin SubModelPartConditions",
            "2",
            "End SubModelPartConditions",
            "Begin SubModelPartTables",
            "3",
            "End SubModelPartTables",
            "End SubModelPart",
        ]

        mesh = MdpaReader().read_mesh(input)
        sub_modelparts = mesh.GetSubModelParts()

        expected_sub_modelparts = [SubModelPart("Name", [1, 2], [1, 3, 4], [2], [3])]
        self.assert_equal_sub_modelparts(expected_sub_modelparts, sub_modelparts)

    def assert_equal_sub_modelparts(self, expected, actual):
        self.assertEqual(len(expected), len(actual))
        for expected_sub_modelpart, actual_sub_modelpart in zip(expected, actual):
            self.assertEqual(expected_sub_modelpart.name, actual_sub_modelpart.name)
            self.assertEqual(expected_sub_modelpart.nodes, actual_sub_modelpart.nodes)
            self.assertEqual(
                expected_sub_modelpart.elements, actual_sub_modelpart.elements
            )
            self.assertEqual(
                expected_sub_modelpart.conditions, actual_sub_modelpart.conditions
            )
            self.assertEqual(expected_sub_modelpart.tables, actual_sub_modelpart.tables)

    def test_read_conditions(self):
        input = [
            "Begin Conditions ConditionType",
            "1 1 1 2",
            "2 5 2 3",
            "End Conditions",
        ]

        mesh = MdpaReader().read_mesh(input)
        conditions = mesh.GetConditions("ConditionType")

        expected_conditions = [Condition(1, 1, [1, 2]), Condition(2, 5, [2, 3])]
        self.assert_equal_conditions_or_elements(expected_conditions, conditions)

    def test_read_tables(self):
        input = [
            "Begin Table 1 TIME TANGENTIAL_LOAD",
            "0.0  0.0",
            "1.0  667.0",
            "End Table",
            "Begin Table 2 TIME NORMAL_LOAD",
            "0.0  0.0",
            "End Table",
        ]

        mesh = MdpaReader().read_mesh(input)
        tables = mesh.GetTables()

        expected_tables = [
            Table(1, "TIME", "TANGENTIAL_LOAD", [[0.0, 0.0], [1.0, 667.0]]),
            Table(2, "TIME", "NORMAL_LOAD", [[0.0, 0.0]]),
        ]
        self.assert_tables_equal(expected_tables, tables)

    def assert_tables_equal(self, expected_tables, actual_tables):
        self.assertEqual(len(expected_tables), len(actual_tables))
        for expected_table, actual_table in zip(expected_tables, actual_tables):
            self.assertEqual(expected_table.id, actual_table.id)
            self.assertEqual(
                expected_table.first_variable_name, actual_table.first_variable_name
            )
            self.assertEqual(
                expected_table.second_variable_name, actual_table.second_variable_name
            )
            self.assertAlmostEqual(expected_table.entries, actual_table.entries)

    def test_read_properties(self):
        input = [
            "Begin Properties 1",
            "End Properties",
            "Begin Properties 2",
            "End Properties",
        ]

        mesh = MdpaReader().read_mesh(input)

        properties = mesh.GetProperties()
        self.assertEqual(2, len(properties))
        self.assertEqual(1, properties[0].id)
        self.assertEqual(2, properties[1].id)

    def test_initialize_element_geometries(self):

        mesh = MdpaReader().read_mesh(
            [
                "Begin Elements SmallStrainUPwDiffOrderElement2D6N",
                "1 1 1 2 3 4 5 6",
                "2 5 7 8 9 10 11 12",
                "End Elements",
                "Begin Elements Geo_ULineInterfacePlaneStrainElement3Plus3N",
                "3 1 1 2 3",
                "End Elements",
                "Begin Elements LinearTimoshenkoCurvedBeamElement2D3N",
                "4 1 1 2 3",
                "End Elements",
            ]
        )

        self.assertEqual(mesh.GetElement(1).geometry_type, "Triangle")
        self.assertEqual(mesh.GetElement(2).geometry_type, "Triangle")
        self.assertEqual(mesh.GetElement(3).geometry_type, "Line")
        self.assertEqual(mesh.GetElement(4).geometry_type, "Line")

    def test_comments_are_ignored(self):
        mesh = MdpaReader().read_mesh(
            [
                "Begin Nodes",
                "1 1.0 2.0 3.0//Comment",
                "2 4.0 5.0 6.0",
                "End Nodes",
                "//This is a comment",
                "Begin Elements ElementType//Comment",
                "1 1 1 2",
                "2 5 2 3",
                "End Elements",
            ]
        )

        nodes = mesh.GetNodes()
        self.assertEqual(2, len(nodes))

        elements = mesh.GetElements("ElementType")
        self.assertEqual(2, len(elements))


if __name__ == "__main__":
    unittest.main()
