import json
import os
import random
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from kratos_visualization_tools.mesh import Mesh
from master_slave_inserter import MasterSlaveInserter


class MasterSlaveInserterTest(unittest.TestCase):
    def test_insert_master_slave_for_single_set_of_model_parts(self):
        mesh = Mesh()

        mesh.AddNode(1, 1.0, 2.0, 3.0)
        mesh.AddNode(2, 4.0, 5.0, 6.0)

        # Same nodes, but with a different ID, e.g. after splitting the mesh for interfaces
        mesh.AddNode(3, 1.0, 2.0, 3.0)
        mesh.AddNode(4, 4.0, 5.0, 6.0)

        mesh.AddElement(1, 0, [1, 2], "ElementType")
        mesh.AddElement(2, 0, [3, 4], "ElementType")

        mesh.AddSubModelPart(
            "ModelPart1", nodes=[1, 2], elements=[1], conditions=[], tables=[]
        )
        mesh.AddSubModelPart(
            "ModelPart2", nodes=[3, 4], elements=[2], conditions=[], tables=[]
        )

        inserter = MasterSlaveInserter()
        inserter.create_master_slave_model_parts(mesh, ["ModelPart1"], ["ModelPart2"])

        self.assertEqual(mesh.GetSubModelPart("Master_side_1").nodes, [1, 2])
        self.assertEqual(mesh.GetSubModelPart("Slave_side_1").nodes, [3, 4])

    def test_insert_master_slave_for_multiple_sets_of_model_parts(self):
        mesh = Mesh()

        mesh.AddNode(1, 1.0, 2.0, 3.0)
        mesh.AddNode(2, 4.0, 5.0, 6.0)
        mesh.AddNode(3, 7.0, 8.0, 9.0)

        # Same nodes, but with a different ID, e.g. after splitting the mesh for interfaces
        mesh.AddNode(4, 1.0, 2.0, 3.0)
        mesh.AddNode(5, 4.0, 5.0, 6.0)
        mesh.AddNode(6, 7.0, 8.0, 9.0)

        mesh.AddElement(1, 0, [1, 2], "ElementType")
        mesh.AddElement(2, 0, [2, 3], "ElementType")

        mesh.AddElement(3, 0, [4, 5], "ElementType")
        mesh.AddElement(4, 0, [5, 6], "ElementType")

        mesh.AddSubModelPart("ModelPart1", [1, 2], [1], [], [])
        mesh.AddSubModelPart("ModelPart2", [4, 5], [3], [], [])
        mesh.AddSubModelPart("ModelPart3", [2, 3], [2], [], [])
        mesh.AddSubModelPart("ModelPart4", [5, 6], [4], [], [])

        inserter = MasterSlaveInserter()
        inserter.create_master_slave_model_parts(
            mesh, ["ModelPart1", "ModelPart3"], ["ModelPart2", "ModelPart4"]
        )

        self.assertEqual(mesh.GetSubModelPart("Master_side_1").nodes, [1, 2, 3])
        self.assertEqual(mesh.GetSubModelPart("Slave_side_1").nodes, [4, 5, 6])

    def test_insert_master_slave_does_not_include_identical_nodes(self):
        mesh = Mesh()

        mesh.AddNode(1, 1.0, 2.0, 3.0)
        mesh.AddNode(2, 4.0, 5.0, 6.0)
        mesh.AddNode(3, 7.0, 8.0, 9.0)

        # Same nodes, but with a different ID, e.g. after splitting the mesh for interfaces
        mesh.AddNode(4, 1.0, 2.0, 3.0)
        mesh.AddNode(5, 4.0, 5.0, 6.0)

        # Node 3 overlaps in both model_parts
        mesh.AddElement(1, 0, [1, 2], "ElementType")
        mesh.AddElement(2, 0, [2, 3], "ElementType")

        mesh.AddElement(3, 0, [4, 5], "ElementType")
        mesh.AddElement(4, 0, [5, 3], "ElementType")

        mesh.AddSubModelPart("ModelPart1", [1, 2], [1], [], [])
        mesh.AddSubModelPart("ModelPart2", [4, 5], [3], [], [])
        mesh.AddSubModelPart("ModelPart3", [2, 3], [2], [], [])
        mesh.AddSubModelPart("ModelPart4", [5, 3], [4], [], [])

        inserter = MasterSlaveInserter()
        inserter.create_master_slave_model_parts(
            mesh, ["ModelPart1", "ModelPart3"], ["ModelPart2", "ModelPart4"]
        )

        # Since node 3 is in both modelpart sets, it shouldn't be included in the master-slave modelparts
        self.assertEqual(mesh.GetSubModelPart("Master_side_1").nodes, [1, 2])
        self.assertEqual(mesh.GetSubModelPart("Slave_side_1").nodes, [4, 5])

    def test_insert_master_slave_for_multiple_sets_of_model_parts_in_two_steps(self):
        mesh = Mesh()

        mesh.AddNode(1, 1.0, 2.0, 3.0)
        mesh.AddNode(2, 4.0, 5.0, 6.0)
        mesh.AddNode(3, 7.0, 8.0, 9.0)

        # Same nodes, but with a different ID, e.g. after splitting the mesh for interfaces
        mesh.AddNode(4, 1.0, 2.0, 3.0)
        mesh.AddNode(5, 4.0, 5.0, 6.0)
        mesh.AddNode(6, 7.0, 8.0, 9.0)

        mesh.AddElement(1, 0, [1, 2], "ElementType")
        mesh.AddElement(2, 0, [2, 3], "ElementType")

        mesh.AddElement(3, 0, [4, 5], "ElementType")
        mesh.AddElement(4, 0, [5, 6], "ElementType")

        mesh.AddSubModelPart("ModelPart1", [1, 2], [1], [], [])
        mesh.AddSubModelPart("ModelPart2", [4, 5], [3], [], [])
        mesh.AddSubModelPart("ModelPart3", [2, 3], [2], [], [])
        mesh.AddSubModelPart("ModelPart4", [5, 6], [4], [], [])

        MasterSlaveInserter().create_master_slave_model_parts(
            mesh, ["ModelPart1"], ["ModelPart2"]
        )
        MasterSlaveInserter().create_master_slave_model_parts(
            mesh, ["ModelPart3"], ["ModelPart4"]
        )

        self.assertEqual(mesh.GetSubModelPart("Master_side_1").nodes, [1, 2])
        self.assertEqual(mesh.GetSubModelPart("Slave_side_1").nodes, [4, 5])

        self.assertEqual(mesh.GetSubModelPart("Master_side_2").nodes, [2, 3])
        self.assertEqual(mesh.GetSubModelPart("Slave_side_2").nodes, [5, 6])

    def test_error_is_thrown_when_model_part_does_not_exist(self):
        inserter = MasterSlaveInserter()
        mesh = Mesh()
        with self.assertRaises(RuntimeError) as context:
            inserter.create_master_slave_model_parts(
                mesh, ["DoesNotExist"], ["DoesNotExist"]
            )

        self.assertEqual(str(context.exception), "Unknown model part 'DoesNotExist'")

    def test_error_is_raised_when_the_model_parts_do_not_overlap(self):
        mesh = Mesh()

        mesh.AddNode(1, 1.0, 2.0, 3.0)
        mesh.AddNode(2, 4.0, 5.0, 6.0)

        # Nodes at different locations so they don't overlap
        mesh.AddNode(3, 11.0, 22.0, 33.0)
        mesh.AddNode(4, 44.0, 55.0, 66.0)

        mesh.AddElement(1, 0, [1, 2], "ElementType")
        mesh.AddElement(2, 0, [3, 4], "ElementType")

        mesh.AddSubModelPart(
            "ModelPart1", nodes=[1, 2], elements=[1], conditions=[], tables=[]
        )
        mesh.AddSubModelPart(
            "ModelPart2", nodes=[3, 4], elements=[2], conditions=[], tables=[]
        )

        with self.assertRaises(RuntimeError) as context:
            MasterSlaveInserter().create_master_slave_model_parts(
                mesh, ["ModelPart1"], ["ModelPart2"]
            )

        self.assertEqual(
            str(context.exception), "No overlapping nodes between the model part lists"
        )

    def test_search_radius_limits(self):
        mesh = Mesh()
        search_radius = 0.1

        # Just at the search radius border
        mesh.AddNode(1, 0.0, 0.0, 0.0)
        mesh.AddNode(2, search_radius, 0.0, 0.0)

        # Just within search radius
        mesh.AddNode(3, 0.0, 0.0, 2.0)
        mesh.AddNode(4, search_radius - 1e-12, 0.0, 2.0)

        # Just outside search radius
        mesh.AddNode(5, 0.0, 0.0, 1.0)
        mesh.AddNode(6, search_radius + 1e-12, 0.0, 1.0)

        mesh.AddElement(1, 0, [1, 3, 5], "ElementType")
        mesh.AddElement(2, 0, [2, 4, 6], "ElementType")

        mesh.AddSubModelPart(
            "ModelPart1", nodes=[1, 3, 5], elements=[1], conditions=[], tables=[]
        )
        mesh.AddSubModelPart(
            "ModelPart2", nodes=[2, 4, 6], elements=[2], conditions=[], tables=[]
        )

        MasterSlaveInserter(search_radius).create_master_slave_model_parts(
            mesh, ["ModelPart1"], ["ModelPart2"]
        )

        self.assertEqual(mesh.GetSubModelPart("Master_side_1").nodes, [1, 3])
        self.assertEqual(mesh.GetSubModelPart("Slave_side_1").nodes, [2, 4])

    def test_search_radius_reaches_the_kratos_process(self):
        mesh = Mesh()
        mesh.AddNode(1, 0.0, 0.0, 0.0)
        mesh.AddNode(2, 0.0, 0.0, 0.0)
        mesh.AddSubModelPart(
            "ModelPart1", nodes=[1], elements=[], conditions=[], tables=[]
        )
        mesh.AddSubModelPart(
            "ModelPart2", nodes=[2], elements=[], conditions=[], tables=[]
        )

        inserter = MasterSlaveInserter(0.01)
        inserter.create_master_slave_model_parts(mesh, ["ModelPart1"], ["ModelPart2"])

        parameters = {"processes": {"constraints_process_list": []}}
        inserter.insert_constraints_into_parameters(parameters)

        process = parameters["processes"]["constraints_process_list"][0]
        self.assertEqual(0.01, process["Parameters"]["search_radius"])
        self.assertEqual(
            "PorousDomain.Master_side_1", process["Parameters"]["master_model_part_name"]
        )
        self.assertEqual(
            "PorousDomain.Slave_side_1", process["Parameters"]["slave_model_part_name"]
        )

    def test_spatial_search_matches_brute_force(self):
        rng = random.Random(42)
        mesh = Mesh()
        master_ids = list(range(1, 103))
        slave_ids = list(range(101, 203))
        for node_id in range(1, 203):
            x, y, z = (rng.uniform(-1.0, 1.0) for _ in range(3))
            mesh.AddNode(node_id, x, y, z)
        mesh.AddNode(1, -0.2, 0.0, 0.0)
        mesh.AddNode(103, -0.1, 0.0, 0.0)
        mesh.AddNode(2, 0.2, 0.0, 0.0)
        mesh.AddNode(104, 0.1, 0.0, 0.0)
        mesh.AddNode(3, 0.0, 0.0, 0.0)
        mesh.AddNode(105, 0.0, 0.0, 0.100000000001)
        mesh.AddSubModelPart("master", nodes=master_ids)
        mesh.AddSubModelPart("slave", nodes=slave_ids)

        for radius in (0.1, 0.0, 1e-200):
            with self.subTest(radius=radius):
                expected_master, expected_slave = set(), set()
                for master_id in set(master_ids) - set(slave_ids):
                    master = mesh.GetNode(master_id)
                    for slave_id in set(slave_ids) - set(master_ids):
                        slave = mesh.GetNode(slave_id)
                        distance = (
                            (master.x - slave.x) ** 2
                            + (master.y - slave.y) ** 2
                            + (master.z - slave.z) ** 2
                        )
                        if distance <= radius**2:
                            expected_master.add(master_id)
                            expected_slave.add(slave_id)
                actual = MasterSlaveInserter(radius).find_nodes_for_master_slave_model_parts(
                    mesh, [mesh.GetSubModelPart("master")], [mesh.GetSubModelPart("slave")]
                )
                self.assertEqual((set(actual[0]), set(actual[1])), (expected_master, expected_slave))

    def test_invalid_search_radius_is_rejected(self):
        for radius in (-0.1, float("nan"), float("inf"), True):
            with self.subTest(radius=radius), self.assertRaisesRegex(ValueError, "search_radius"):
                MasterSlaveInserter(radius)

    def test_spatial_search_handles_extreme_coordinates_and_zero_radius(self):
        mesh = Mesh()
        mesh.AddNode(1, 1e15, 0.0, 0.0)
        mesh.AddNode(2, 1e15, 0.0, 0.0)
        mesh.AddNode(3, 0.0, 0.0, 0.0)
        mesh.AddNode(4, 1e-200, 0.0, 0.0)
        mesh.AddSubModelPart("master", nodes=[1, 3])
        mesh.AddSubModelPart("slave", nodes=[2, 4])
        parts = [mesh.GetSubModelPart("master")], [mesh.GetSubModelPart("slave")]
        for radius in (0.05, 0.0):
            with self.subTest(radius=radius):
                actual = MasterSlaveInserter(radius).find_nodes_for_master_slave_model_parts(
                    mesh, *parts
                )
                self.assertEqual((set(actual[0]), set(actual[1])), ({1, 3}, {2, 4}))

    def test_unequal_matched_node_counts_raise(self):
        mesh = Mesh()
        mesh.AddNode(1, 0.0, 0.0, 0.0)
        mesh.AddNode(2, 0.0, 0.0, 0.0)
        mesh.AddNode(3, 0.01, 0.0, 0.0)
        mesh.AddSubModelPart("master", nodes=[1])
        mesh.AddSubModelPart("slave", nodes=[2, 3])

        with self.assertRaisesRegex(RuntimeError, "Unequal length"):
            MasterSlaveInserter().create_master_slave_model_parts(mesh, ["master"], ["slave"])

    def test_only_shared_node_ids_raise_no_overlapping_nodes(self):
        mesh = Mesh()
        mesh.AddNode(1, 0.0, 0.0, 0.0)
        mesh.AddSubModelPart("master", nodes=[1])
        mesh.AddSubModelPart("slave", nodes=[1])

        with self.assertRaisesRegex(RuntimeError, "No overlapping nodes"):
            MasterSlaveInserter().create_master_slave_model_parts(mesh, ["master"], ["slave"])


if __name__ == "__main__":
    unittest.main()
