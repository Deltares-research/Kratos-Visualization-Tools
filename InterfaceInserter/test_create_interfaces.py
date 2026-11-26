import json
import unittest

from create_interfaces import (
    _create_2plus2_interface_elements_from_wall,
    _create_3plus3_interface_elements_from_wall,
    _partition_shared_nodes_for_duplication,
    insert_interfaces,
)
from kratos_visualization_tools.mesh import Element, Mesh, Node


class TestCreateInterfaces(unittest.TestCase):
    def test_interface_order_follows_wall_direction(self):
        cases = [
            (2.0, [1, 2], True, [1, 2]),
            (2.0, [2, 1], True, [1, 2]),
            (2.0, [1, 2], False, [2, 1]),
            (2.0, [2, 1], False, [2, 1]),
            (0.0, [1, 2], True, [1, 2]),
            (0.0, [1, 2], False, [2, 1]),
        ]
        for quadratic in (False, True):
            for y2, endpoints, ascending, expected_endpoints in cases:
                with self.subTest(quadratic=quadratic, endpoints=endpoints,
                                  ascending=ascending, y2=y2):
                    mesh = Mesh()
                    mesh.AddNode(1, 0.0, 0.0, 0.0)
                    mesh.AddNode(2, 2.0, y2, 0.0)
                    mesh.AddNode(3, 1.0, y2 / 2, 0.0)
                    pairs = {node: mesh.CopyNode(node) for node in (1, 2, 3)}
                    wall_nodes = endpoints + ([3] if quadratic else [])
                    mesh.AddElement(1, 7, wall_nodes, "Wall", "Line")
                    create = (_create_3plus3_interface_elements_from_wall if quadratic
                              else _create_2plus2_interface_elements_from_wall)
                    self.assertEqual(create(mesh, [1], pairs, 2, ascending), [2])
                    ordered = expected_endpoints + ([3] if quadratic else [])
                    self.assertEqual(
                        mesh.GetElement(2).nodes,
                        ordered + [pairs[node] for node in ordered],
                    )
                    self.assertEqual(mesh.GetElement(1).nodes, wall_nodes)

    def test_element_lookup_follows_group_order_with_duplicate_ids(self):
        mesh = Mesh()
        mesh.AddElement(1, 1, [1, 2], "First", "Line")
        mesh.AddElement(2, 2, [1, 2], "Second", "Line")
        mesh.AddElement(2, 3, [2, 3], "First", "Line")
        mesh.AddElement(2, 4, [3, 4], "First", "Line")

        self.assertIs(mesh.GetElement(2), mesh.GetElements("First")[1])
        self.assertIsNone(mesh.GetElement(99))
        mesh.GetElement(2).nodes = [5, 6]
        self.assertEqual(mesh.GetElements("First")[1].nodes, [5, 6])

    def test_node_allocation_uses_maximum_id_after_out_of_order_insertions(self):
        mesh = Mesh()
        with self.assertRaises(ValueError):
            mesh.GetFirstFreeNodeId()
        mesh.AddNode(8, 1., 2., 3.)
        mesh.AddNode(2, 4., 5., 6.)
        mesh.AddNode(8, 7., 8., 9.)

        self.assertEqual(mesh.CopyNode(2), 9)
        self.assertEqual(mesh.CopyNode(8), 10)
        self.assertEqual(mesh.GetFirstFreeNodeId(), 11)
        copied = mesh.GetNode(10)
        self.assertEqual((copied.x, copied.y, copied.z), (7., 8., 9.))

    @property
    def config_with_soil_left_of_wall(self):
        return """
        {
            "walls":
            {
                "Wall":
                {
                    "left": ["Soil"]
                }
            }
        }
        """

    def test_nodes_are_duplicated(self):
        mesh = self.setup_linear_mesh_with_a_triangle_and_line_element()

        cfg = json.loads(self.config_with_soil_left_of_wall)
        insert_interfaces(mesh, cfg)

        self.assertEqual(5, len(mesh.GetNodes()))

        expected_new_nodes = [Node(4, 1.0, 0.0, 0.0), Node(5, 1.0, 1.0, 0.0)]
        self.assert_nodes_equal(expected_new_nodes, mesh.GetNodes()[3:])

    @staticmethod
    def setup_linear_mesh_with_a_triangle_and_line_element():
        mesh = Mesh()
        mesh.AddNode(1, 0.0, 0.5, 0.0)
        mesh.AddNode(2, 1.0, 0.0, 0.0)
        mesh.AddNode(3, 1.0, 1.0, 0.0)
        mesh.AddElement(1, 1, [2, 3], "CrBeamElement2D2N", "Line")
        mesh.AddElement(2, 2, [1, 2, 3], "UPwSmallStrainElement2D3N", "Triangle")
        mesh.AddSubModelPart("Wall", nodes=[2, 3], elements=[1])
        mesh.AddSubModelPart("Soil", nodes=[1, 2, 3], elements=[2])
        return mesh

    def test_nodes_are_replaced_in_modelpart_and_related_elements(self):
        mesh = self.setup_linear_mesh_with_a_triangle_and_line_element()

        cfg = json.loads(self.config_with_soil_left_of_wall)
        insert_interfaces(mesh, cfg)

        self.assertEqual(mesh.GetSubModelPart("Soil").nodes, [1, 4, 5])
        self.assertEqual(mesh.GetElement(2).nodes, [1, 4, 5])

    def test_new_interface_is_introduced_between_modelparts(self):
        mesh = self.setup_linear_mesh_with_a_triangle_and_line_element()

        cfg = json.loads(self.config_with_soil_left_of_wall)
        insert_interfaces(mesh, cfg)

        self.assertEqual(
            1,
            len(mesh.GetElements("Geo_ULineInterfacePlaneStrainElement2Plus2N")),
        )
        self.assertEqual(
            [2, 3, 4, 5],
            mesh.GetElements("Geo_ULineInterfacePlaneStrainElement2Plus2N")[0].nodes,
        )

    def test_two_interfaces_are_added_for_larger_model(self):
        mesh = self.setup_mesh_with_multiple_solid_and_line_elements(
            nodes_line_1=[3, 4], nodes_line_2=[4, 5]
        )

        cfg = json.loads(self.config_with_soil_left_of_wall)
        insert_interfaces(mesh, cfg)

        self.assertEqual(8, len(mesh.GetNodes()))
        self.assertEqual(
            [1, 6, 7], mesh.GetElements("UPwSmallStrainElement2D3N")[0].nodes
        )
        self.assertEqual(
            [1, 7, 2], mesh.GetElements("UPwSmallStrainElement2D3N")[1].nodes
        )
        self.assertEqual(
            [2, 7, 8], mesh.GetElements("UPwSmallStrainElement2D3N")[2].nodes
        )
        self.assertEqual(
            2,
            len(mesh.GetElements("Geo_ULineInterfacePlaneStrainElement2Plus2N")),
        )
        self.assertEqual(
            [3, 4, 6, 7],
            mesh.GetElements("Geo_ULineInterfacePlaneStrainElement2Plus2N")[0].nodes,
        )
        self.assertEqual(
            [4, 5, 7, 8],
            mesh.GetElements("Geo_ULineInterfacePlaneStrainElement2Plus2N")[1].nodes,
        )

    def setup_mesh_with_multiple_solid_and_line_elements(
        self, nodes_line_1, nodes_line_2
    ):
        mesh = Mesh()
        mesh.AddNode(1, 0.0, 1.0, 0.0)
        mesh.AddNode(2, 0.0, 3.0, 0.0)
        mesh.AddNode(3, 1.0, 0.0, 0.0)
        mesh.AddNode(4, 1.0, 2.0, 0.0)
        mesh.AddNode(5, 1.0, 4.0, 0.0)
        mesh.AddElement(1, 1, nodes_line_1, "CrBeamElement2D2N", "Line")
        mesh.AddElement(2, 1, nodes_line_2, "CrBeamElement2D2N", "Line")
        mesh.AddElement(3, 2, [1, 3, 4], "UPwSmallStrainElement2D3N", "Triangle")
        mesh.AddElement(4, 2, [1, 4, 2], "UPwSmallStrainElement2D3N", "Triangle")
        mesh.AddElement(5, 2, [2, 4, 5], "UPwSmallStrainElement2D3N", "Triangle")
        mesh.AddSubModelPart("Wall", nodes=[3, 4, 5], elements=[1, 2])
        mesh.AddSubModelPart("Soil", nodes=[1, 2, 3, 4, 5], elements=[3, 4, 5])
        return mesh

    def test_two_interfaces_are_added_for_larger_model_inverted_wall(self):
        mesh = self.setup_mesh_with_multiple_solid_and_line_elements(
            nodes_line_1=[5, 4], nodes_line_2=[4, 3]
        )
        cfg = json.loads(self.config_with_soil_left_of_wall)
        insert_interfaces(mesh, cfg)

        self.assertEqual(8, len(mesh.GetNodes()))
        self.assertEqual(
            [1, 6, 7], mesh.GetElements("UPwSmallStrainElement2D3N")[0].nodes
        )
        self.assertEqual(
            [1, 7, 2], mesh.GetElements("UPwSmallStrainElement2D3N")[1].nodes
        )
        self.assertEqual(
            [2, 7, 8], mesh.GetElements("UPwSmallStrainElement2D3N")[2].nodes
        )
        self.assertEqual(
            2,
            len(mesh.GetElements("Geo_ULineInterfacePlaneStrainElement2Plus2N")),
        )
        self.assertEqual(
            [4, 5, 7, 8],
            mesh.GetElements("Geo_ULineInterfacePlaneStrainElement2Plus2N")[0].nodes,
        )
        self.assertEqual(
            [3, 4, 6, 7],
            mesh.GetElements("Geo_ULineInterfacePlaneStrainElement2Plus2N")[1].nodes,
        )

    @staticmethod
    def setup_quadratic_mesh():
        mesh = Mesh()
        mesh.AddNode(1, 0.0, 0.5, 0.0)
        mesh.AddNode(2, 1.0, 0.0, 0.0)
        mesh.AddNode(3, 1.0, 1.0, 0.0)
        mesh.AddNode(4, 0.5, 0.25, 0.0)
        mesh.AddNode(5, 1.0, 0.5, 0.0)
        mesh.AddNode(6, 0.5, 0.75, 0.0)
        mesh.AddElement(1, 1, [2, 3, 5], "CrBeamElement2D3N", "Line")
        mesh.AddElement(
            2, 2, [1, 2, 3, 4, 5, 6], "UPwSmallStrainElement2D6N", "Triangle"
        )
        mesh.AddSubModelPart("Wall", nodes=[2, 3, 5], elements=[1])
        mesh.AddSubModelPart("Soil", nodes=[1, 2, 3, 4, 5, 6], elements=[2])
        return mesh

    def test_new_interface_is_introduced_between_quadratic_line_and_triangle(self):
        mesh = self.setup_quadratic_mesh()

        cfg = json.loads(self.config_with_soil_left_of_wall)
        insert_interfaces(mesh, cfg)

        self.assertEqual(
            1,
            len(
                mesh.GetElements(
                    "Geo_UPwLineInterfacePlaneStrainDiffOrderElement3Plus3N"
                )
            ),
        )
        self.assertEqual(
            [2, 3, 5, 7, 8, 9],
            mesh.GetElements("Geo_UPwLineInterfacePlaneStrainDiffOrderElement3Plus3N")[
                0
            ].nodes,
        )
        self.assertEqual(
            3,
            mesh.GetElements("Geo_UPwLineInterfacePlaneStrainDiffOrderElement3Plus3N")[
                0
            ].id,
        )

    def test_interfaces_are_introduced_on_both_sides_of_linear_structure(self):
        mesh = self.setup_linear_mesh_with_soil_on_two_sides()
        config = """
        {
            "walls":
            {
                "Wall":
                {
                    "left": ["SoilLeft"],
                    "right": ["SoilRight"]
                }
            }
        }
        """
        cfg = json.loads(config)
        insert_interfaces(mesh, cfg)

        self.assertEqual(8, len(mesh.GetNodes()))
        self.assertEqual(
            2,
            len(
                mesh.GetElements(
                    "Geo_ULineInterfacePlaneStrainElement2Plus2N"
                )
            ),
        )
        expected_interface_elements = [
            Element(4, 1, [2, 3, 5, 6], ""),
            Element(5, 1, [3, 2, 8, 7], ""),
        ]

        self.assert_element_equal(
            expected_interface_elements,
            mesh.GetElements("Geo_ULineInterfacePlaneStrainElement2Plus2N"),
        )

    @staticmethod
    def setup_linear_mesh_with_soil_on_two_sides():
        mesh = Mesh()
        mesh.AddNode(1, 0.0, 0.5, 0.0)
        mesh.AddNode(2, 1.0, 0.0, 0.0)
        mesh.AddNode(3, 1.0, 1.0, 0.0)
        mesh.AddNode(4, 2.0, 0.5, 0.0)

        mesh.AddElement(1, 1, [2, 3], "CrBeamElement2D2N", "Line")
        mesh.AddElement(
            2, 2, [1, 2, 3], "UPwSmallStrainElement2D3N", "Triangle"
        )
        mesh.AddElement(
            3, 2, [2, 4, 3], "UPwSmallStrainElement2D3N", "Triangle"
        )
        mesh.AddSubModelPart("Wall", nodes=[2, 3], elements=[1])
        mesh.AddSubModelPart("SoilLeft", nodes=[1, 2, 3], elements=[2])
        mesh.AddSubModelPart("SoilRight", nodes=[2, 3, 4], elements=[3])
        return mesh


    def test_interfaces_are_introduced_on_both_sides_of_structure(self):
        mesh = self.setup_quadratic_mesh_with_soil_on_two_sides()
        config = """
        {
            "walls":
            {
                "Wall":
                {
                    "left": ["SoilLeft"],
                    "right": ["SoilRight"]
                }
            }
        }
        """
        cfg = json.loads(config)
        insert_interfaces(mesh, cfg)

        self.assertEqual(15, len(mesh.GetNodes()))
        self.assertEqual(
            2,
            len(
                mesh.GetElements(
                    "Geo_UPwLineInterfacePlaneStrainDiffOrderElement3Plus3N"
                )
            ),
        )
        expected_interface_elements = [
            Element(4, 1, [2, 3, 5, 10, 11, 12], ""),
            Element(5, 1, [3, 2, 5, 14, 13, 15], ""),
        ]

        self.assert_element_equal(
            expected_interface_elements,
            mesh.GetElements("Geo_UPwLineInterfacePlaneStrainDiffOrderElement3Plus3N"),
        )

    @staticmethod
    def setup_quadratic_mesh_with_soil_on_two_sides():
        mesh = Mesh()
        mesh.AddNode(1, 0.0, 0.5, 0.0)
        mesh.AddNode(2, 1.0, 0.0, 0.0)
        mesh.AddNode(3, 1.0, 1.0, 0.0)
        mesh.AddNode(4, 0.5, 0.25, 0.0)
        mesh.AddNode(5, 1.0, 0.5, 0.0)
        mesh.AddNode(6, 0.5, 0.75, 0.0)
        mesh.AddNode(7, 2.0, 0.5, 0.0)
        mesh.AddNode(8, 1.5, 0.25, 0.0)
        mesh.AddNode(9, 1.5, 0.75, 0.0)

        mesh.AddElement(1, 1, [2, 3, 5], "CrBeamElement2D3N", "Line")
        mesh.AddElement(
            2, 2, [1, 2, 3, 4, 5, 6], "UPwSmallStrainElement2D6N", "Triangle"
        )
        mesh.AddElement(
            3, 2, [2, 7, 3, 8, 9, 5], "UPwSmallStrainElement2D6N", "Triangle"
        )
        mesh.AddSubModelPart("Wall", nodes=[2, 3, 5], elements=[1])
        mesh.AddSubModelPart("SoilLeft", nodes=[1, 2, 3, 4, 5, 6], elements=[2])
        mesh.AddSubModelPart("SoilRight", nodes=[2, 3, 5, 7, 8, 9], elements=[3])
        return mesh

    def test_interfaces_are_correct_with_multiple_soil_layers(self):
        mesh = self.setup_linear_mesh_with_multiple_soil_layers()
        config = """
            {
            "walls":
            {
                "Wall":
                {
                    "left": ["SoilLayer1", "SoilLayer2"]
                }
            }
        }
        """
        cfg = json.loads(config)
        insert_interfaces(mesh, cfg)

        self.assertEqual(
            2,
            len(mesh.GetElements("Geo_ULineInterfacePlaneStrainElement2Plus2N")),
        )
        self.assertEqual(7, len(mesh.GetNodes()))

        expected_elements = [
            Element(5, 1, [2, 3, 5, 6], ""),
            Element(6, 1, [3, 4, 6, 7], ""),
        ]

        expected_nodes = [
            Node(5, 1.0, 0.0, 0.0),
            Node(6, 1.0, 1.0, 0.0),
            Node(7, 1.0, 2.0, 0.0),
        ]

        self.assert_element_equal(
            expected_elements,
            mesh.GetElements("Geo_ULineInterfacePlaneStrainElement2Plus2N"),
        )
        self.assert_nodes_equal(expected_nodes, mesh.GetNodes()[4:])
        self.assertEqual(
            [2, 3, 5, 6], mesh.GetSubModelPart("Interface_SoilLayer1").nodes
        )
        self.assertEqual(
            [3, 4, 6, 7], mesh.GetSubModelPart("Interface_SoilLayer2").nodes
        )

    @staticmethod
    def setup_linear_mesh_with_multiple_soil_layers():
        mesh = Mesh()
        mesh.AddNode(1, 0.0, 1.0, 0.0)
        mesh.AddNode(2, 1.0, 0.0, 0.0)
        mesh.AddNode(3, 1.0, 1.0, 0.0)
        mesh.AddNode(4, 1.0, 2.0, 0.0)

        mesh.AddElement(1, 1, [2, 3], "CrBeamElement2D2N", "Line")
        mesh.AddElement(2, 1, [3, 4], "CrBeamElement2D2N", "Line")

        mesh.AddElement(3, 2, [1, 2, 3], "UPwSmallStrainElement2D3N", "Triangle")
        mesh.AddElement(4, 2, [1, 3, 4], "UPwSmallStrainElement2D3N", "Triangle")

        mesh.AddSubModelPart("Wall", nodes=[2, 3, 4], elements=[1, 2])
        mesh.AddSubModelPart("SoilLayer1", nodes=[1, 2, 3], elements=[3])
        mesh.AddSubModelPart("SoilLayer2", nodes=[1, 3, 4], elements=[4])

        return mesh

    def test_duplicated_nodes_are_added_to_sub_model_part(self):
        mesh = self.setup_linear_mesh_with_a_triangle_and_line_element()

        cfg = json.loads(self.config_with_soil_left_of_wall)
        insert_interfaces(mesh, cfg)

        self.assertEqual([2, 3, 4, 5], mesh.GetSubModelPart("Interface_Soil").nodes)

    def test_protected_endpoints_are_duplicated_once_and_reused_for_left_and_right(self):
        mesh = self.setup_linear_mesh_with_soil_on_two_sides()
        config = """
        {
            "walls":
            {
                "Wall":
                {
                    "left": ["SoilLeft"],
                    "right": ["SoilRight"]
                }
            },
            "duplicate_endpoints_once":
            {
                "SoilLeft": "bottom",
                "SoilRight": ["bottom"],
                "IgnoredLayer": 123
            }
        }
        """
        cfg = json.loads(config)

        insert_interfaces(mesh, cfg)

        self.assertEqual(7, len(mesh.GetNodes()))

        left_interface_nodes = set(mesh.GetSubModelPart("Interface_SoilLeft").nodes)
        right_interface_nodes = set(mesh.GetSubModelPart("Interface_SoilRight").nodes)
        protected_duplicate = left_interface_nodes & right_interface_nodes & {5}
        self.assertEqual(1, len(protected_duplicate))

        self.assertEqual(
            2,
            len(mesh.GetElements("Geo_ULineInterfacePlaneStrainElement2Plus2N")),
        )

    def test_protected_endpoint_is_propagated_to_neighboring_soil_part(self):
        mesh = self.setup_linear_mesh_with_soil_on_two_sides()
        mesh.AddNode(5, 2.0, 0.0, 0.0)
        mesh.AddElement(
            4, 2, [2, 4, 5], "UPwSmallStrainElement2D3N", "Triangle"
        )
        mesh.AddSubModelPart("SoilBottom", nodes=[2, 4, 5], elements=[4])
        config = {
            "walls": {"Wall": {"left": ["SoilLeft"]}},
            "duplicate_endpoints_once": {"SoilLeft": ["bottom"]},
        }

        insert_interfaces(mesh, config)

        self.assertEqual([6, 4, 5], mesh.GetElement(4).nodes)
        self.assertEqual([4, 5, 6], mesh.GetSubModelPart("SoilBottom").nodes)
        self.assertEqual([2, 3], mesh.GetElement(1).nodes)
        self.assertEqual([2, 3, 6, 7], mesh.GetElement(5).nodes)

    def test_shared_nodes_are_partitioned_for_endpoint_protection(self):
        duplicable, protected = _partition_shared_nodes_for_duplication(
            [2, 3], "Soil", {"Soil": {"bottom"}}, {}
        )

        self.assertEqual([2, 3], duplicable)
        self.assertEqual([], protected)

        duplicable, protected = _partition_shared_nodes_for_duplication(
            [2, 3],
            "Soil",
            {"Soil": {"top"}},
            {2: (1.0, 0.0, 0.0), 3: (1.0, 1.0, 0.0)},
        )

        self.assertEqual([2], duplicable)
        self.assertEqual([3], protected)

    def test_insert_interface_elements_with_two_layers(self):
        mesh = self.setup_linear_mesh_with_multiple_soil_layers()

        config = """
        {
            "walls":
            {
                "Wall":
                {
                    "left": ["SoilLayer1", "SoilLayer2"]
                }
            }
        }
        """
        cfg = json.loads(config)
        insert_interfaces(mesh, cfg)

        self.assertEqual(
            [2, 3, 5, 6], mesh.GetSubModelPart("Interface_SoilLayer1").nodes
        )
        self.assertEqual(
            [3, 4, 6, 7], mesh.GetSubModelPart("Interface_SoilLayer2").nodes
        )

    @staticmethod
    def setup_linear_mesh_with_loads_on_both_sides_of_a_wall():
        """A wall at x=1 with soil, and a load face, on either side of it.

        Both load faces are horizontal and run into the wall at its top node 3:
        the surface load (condition 1) to the right of the wall, the water load
        (condition 2) to the left. The water load also covers the wall face
        itself (condition 3), the way a staged excavation's exposed boundary
        does.
        """
        mesh = Mesh()
        mesh.AddNode(1, 0.0, 1.0, 0.0)
        mesh.AddNode(2, 1.0, 0.0, 0.0)
        mesh.AddNode(3, 1.0, 1.0, 0.0)
        mesh.AddNode(4, 2.0, 1.0, 0.0)

        mesh.AddElement(1, 1, [2, 3], "CrBeamElement2D2N", "Line")
        mesh.AddElement(2, 2, [1, 2, 3], "UPwSmallStrainElement2D3N", "Triangle")
        mesh.AddElement(3, 2, [2, 4, 3], "UPwSmallStrainElement2D3N", "Triangle")

        mesh.AddCondition(1, 1, [3, 4], "LineLoadCondition2D2N")
        mesh.AddCondition(2, 1, [1, 3], "LineNormalLoadCondition2D2N")
        mesh.AddCondition(3, 1, [3, 2], "LineNormalLoadCondition2D2N")

        mesh.AddSubModelPart("Wall", nodes=[2, 3], elements=[1])
        mesh.AddSubModelPart("SoilLeft", nodes=[1, 2, 3], elements=[2])
        mesh.AddSubModelPart("SoilRight", nodes=[2, 3, 4], elements=[3])
        mesh.AddSubModelPart("Load", nodes=[3, 4], elements=[], conditions=[1])
        mesh.AddSubModelPart(
            "WaterLoad", nodes=[1, 2, 3], elements=[], conditions=[2, 3]
        )
        return mesh

    @property
    def config_with_soil_on_both_sides_of_wall(self):
        return """
        {
            "walls":
            {
                "Wall":
                {
                    "left": ["SoilLeft"],
                    "right": ["SoilRight"]
                }
            }
        }
        """

    def assert_every_condition_is_owned_by_an_element(self, mesh):
        node_ids_per_element = [
            set(element.nodes)
            for elements in mesh.GetElementGroups().values()
            for element in elements
        ]
        for conditions in mesh.GetConditionGroups().values():
            for condition in conditions:
                self.assertTrue(
                    any(
                        set(condition.nodes).issubset(element_nodes)
                        for element_nodes in node_ids_per_element
                    ),
                    f"No element owns the face of condition {condition.id}",
                )

    def test_condition_on_soil_face_ending_on_wall_follows_its_own_soil(self):
        mesh = self.setup_linear_mesh_with_loads_on_both_sides_of_a_wall()

        cfg = json.loads(self.config_with_soil_on_both_sides_of_wall)
        insert_interfaces(mesh, cfg)

        # Node 3 stays with the wall; the soil on either side got its own copy,
        # node 6 on the left and node 8 on the right.
        self.assertEqual([1, 5, 6], mesh.GetSubModelPart("SoilLeft").nodes)
        self.assertEqual([4, 7, 8], mesh.GetSubModelPart("SoilRight").nodes)

        surface_load = mesh.GetConditions("LineLoadCondition2D2N")[0]
        self.assertEqual([8, 4], surface_load.nodes)

        water_load_on_soil = mesh.GetConditions("LineNormalLoadCondition2D2N")[0]
        self.assertEqual([1, 6], water_load_on_soil.nodes)

    def test_condition_on_the_wall_face_keeps_the_wall_nodes(self):
        mesh = self.setup_linear_mesh_with_loads_on_both_sides_of_a_wall()

        cfg = json.loads(self.config_with_soil_on_both_sides_of_wall)
        insert_interfaces(mesh, cfg)

        water_load_on_wall = mesh.GetConditions("LineNormalLoadCondition2D2N")[1]
        self.assertEqual([3, 2], water_load_on_wall.nodes)

    def test_sub_model_part_nodes_follow_the_reattached_conditions(self):
        mesh = self.setup_linear_mesh_with_loads_on_both_sides_of_a_wall()

        cfg = json.loads(self.config_with_soil_on_both_sides_of_wall)
        insert_interfaces(mesh, cfg)

        # 'Load' has no condition left on node 3, so it drops it for the copy.
        self.assertEqual([4, 8], mesh.GetSubModelPart("Load").nodes)

        # 'WaterLoad' still holds the condition on the wall face, so node 3
        # stays, alongside the copy its face on the soil moved to.
        self.assertEqual([1, 2, 3, 6], mesh.GetSubModelPart("WaterLoad").nodes)

    def test_every_condition_is_owned_by_an_element(self):
        mesh = self.setup_linear_mesh_with_loads_on_both_sides_of_a_wall()

        cfg = json.loads(self.config_with_soil_on_both_sides_of_wall)
        insert_interfaces(mesh, cfg)

        self.assert_every_condition_is_owned_by_an_element(mesh)

    def test_conditions_are_reattached_along_a_wall_that_is_not_vertical(self):
        """The side a face belongs to is read off the mesh, not off the coordinates.

        Here the wall runs horizontally, so 'left' is below it and 'right'
        above, and the two load faces are vertical. A rule comparing x
        coordinates would send both of them to the same side.
        """
        mesh = Mesh()
        mesh.AddNode(1, 0.0, 0.0, 0.0)
        mesh.AddNode(2, 1.0, 0.0, 0.0)
        mesh.AddNode(3, 0.0, 1.0, 0.0)
        mesh.AddNode(4, 0.0, -1.0, 0.0)

        mesh.AddElement(1, 1, [1, 2], "CrBeamElement2D2N", "Line")
        mesh.AddElement(2, 2, [1, 2, 4], "UPwSmallStrainElement2D3N", "Triangle")
        mesh.AddElement(3, 2, [1, 3, 2], "UPwSmallStrainElement2D3N", "Triangle")

        mesh.AddCondition(1, 1, [1, 3], "LineLoadCondition2D2N")
        mesh.AddCondition(2, 1, [1, 4], "LineLoadCondition2D2N")

        mesh.AddSubModelPart("Wall", nodes=[1, 2], elements=[1])
        mesh.AddSubModelPart("SoilBelow", nodes=[1, 2, 4], elements=[2])
        mesh.AddSubModelPart("SoilAbove", nodes=[1, 2, 3], elements=[3])
        mesh.AddSubModelPart("LoadAbove", nodes=[1, 3], elements=[], conditions=[1])
        mesh.AddSubModelPart("LoadBelow", nodes=[1, 4], elements=[], conditions=[2])

        insert_interfaces(
            mesh, {"walls": {"Wall": {"left": ["SoilBelow"], "right": ["SoilAbove"]}}}
        )

        self.assert_every_condition_is_owned_by_an_element(mesh)

        load_above, load_below = mesh.GetConditions("LineLoadCondition2D2N")
        self.assertIn(load_above.nodes[0], mesh.GetSubModelPart("SoilAbove").nodes)
        self.assertIn(load_below.nodes[0], mesh.GetSubModelPart("SoilBelow").nodes)
        self.assertNotEqual(load_above.nodes[0], load_below.nodes[0])

    def test_conditions_unrelated_to_a_wall_split_are_left_alone(self):
        mesh = self.setup_linear_mesh_with_loads_on_both_sides_of_a_wall()
        mesh.AddCondition(4, 1, [1, 4], "LineLoadCondition2D2N")

        cfg = json.loads(self.config_with_soil_on_both_sides_of_wall)
        insert_interfaces(mesh, cfg)

        dangling_condition = mesh.GetConditions("LineLoadCondition2D2N")[1]
        self.assertEqual([1, 4], dangling_condition.nodes)

    def assert_element_equal(
        self, expected_interface_elements, actual_interface_elements
    ):
        self.assertEqual(
            len(expected_interface_elements), len(actual_interface_elements)
        )
        for expected, actual in zip(
            expected_interface_elements, actual_interface_elements
        ):
            self.assertEqual(expected.id, actual.id)
            self.assertEqual(expected.nodes, actual.nodes)

    def assert_nodes_equal(self, expected_nodes, actual_nodes):
        self.assertEqual(len(expected_nodes), len(actual_nodes))
        for expected, actual in zip(expected_nodes, actual_nodes):
            self.assertEqual(expected.id, actual.id)
            self.assertAlmostEqual(expected.x, actual.x)
            self.assertAlmostEqual(expected.y, actual.y)
            self.assertAlmostEqual(expected.z, actual.z)


if __name__ == "__main__":
    unittest.main()
