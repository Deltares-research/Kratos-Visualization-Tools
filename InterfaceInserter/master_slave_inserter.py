import json
import math
import sys
from itertools import chain, product


class MasterSlaveInserter:

    def __init__(self, search_radius=0.05):
        if isinstance(search_radius, bool):
            raise ValueError("search_radius must be a finite non-negative number")
        try:
            search_radius = float(search_radius)
        except (TypeError, ValueError, OverflowError) as error:
            raise ValueError("search_radius must be a finite non-negative number") from error
        if not math.isfinite(search_radius) or search_radius < 0:
            raise ValueError("search_radius must be a finite non-negative number")
        self.search_radius = search_radius

    def create_master_slave_model_parts(
        self, mesh, model_part_names_set_1, model_part_names_set_2
    ):
        submodel_parts_set_1 = [
            mesh.GetSubModelPart(model_part_names_set)
            for model_part_names_set in model_part_names_set_1
        ]
        submodel_parts_set_2 = [
            mesh.GetSubModelPart(model_part_names_set)
            for model_part_names_set in model_part_names_set_2
        ]

        master_nodes, slave_nodes = self.find_nodes_for_master_slave_model_parts(
            mesh, submodel_parts_set_1, submodel_parts_set_2
        )

        if len(master_nodes) == 0 or len(slave_nodes) == 0:
            raise RuntimeError("No overlapping nodes between the model part lists")
        if len(master_nodes) != len(slave_nodes):
            raise RuntimeError("Unequal length of master and slave nodes, try a smaller search_radius!")

        self.set_first_free_model_part_id(mesh)

        mesh.AddSubModelPart(
            f"Master_side_{self.id_of_model_parts}", nodes=master_nodes
        )
        mesh.AddSubModelPart(f"Slave_side_{self.id_of_model_parts}", nodes=slave_nodes)

    def set_first_free_model_part_id(self, mesh):
        first_free_model_part_id = 1
        while True:
            if (
                mesh.GetSubModelPart(
                    f"Master_side_{first_free_model_part_id}", allow_exception=False
                )
                is None
                and mesh.GetSubModelPart(
                    f"Slave_side_{first_free_model_part_id}", allow_exception=False
                )
                is None
            ):
                break
            first_free_model_part_id += 1

        self.id_of_model_parts = first_free_model_part_id

    def find_nodes_for_master_slave_model_parts(
        self, mesh, submodel_parts_set_1, submodel_parts_set_2
    ):
        node_ids_1 = self.get_node_ids_from_submodel_parts(submodel_parts_set_1)
        node_ids_2 = self.get_node_ids_from_submodel_parts(submodel_parts_set_2)

        # Removes duplicates, i.e. removes all nodes from node_ids_1
        # which are also in node_ids_2 and vice versa.
        node_ids_in_both_sets = node_ids_1.intersection(node_ids_2)
        node_ids_1 -= node_ids_in_both_sets
        node_ids_2 -= node_ids_in_both_sets

        if not node_ids_1 or not node_ids_2:
            return [], []

        nodes_1 = {node_id: mesh.GetNode(node_id) for node_id in node_ids_1}
        nodes_2 = {node_id: mesh.GetNode(node_id) for node_id in node_ids_2}
        radius = abs(self.search_radius)
        cell_size = radius * 2
        use_index = (
            radius >= math.sqrt(sys.float_info.min)
            and radius <= math.sqrt(sys.float_info.max) / 2
            and math.isfinite(radius)
        )
        if use_index:
            # Keep cell rounding conservative; fall back for extreme coordinates.
            coordinate_limit = min(cell_size * 2**45, math.sqrt(sys.float_info.max) / 4)
            use_index = all(
                math.isfinite(coordinate) and abs(coordinate) <= coordinate_limit
                for node in chain(nodes_1.values(), nodes_2.values())
                for coordinate in (node.x, node.y, node.z)
            )

        buckets = {}
        if use_index:
            for node_id, node in nodes_2.items():
                cell = tuple(
                    math.floor(value / cell_size) for value in (node.x, node.y, node.z)
                )
                buckets.setdefault(cell, []).append(node_id)

        master_nodes = set()
        slave_nodes = set()
        for node_id_1, node_1 in nodes_1.items():
            if use_index:
                cell = tuple(
                    math.floor(value / cell_size) for value in (node_1.x, node_1.y, node_1.z)
                )
                candidates = (
                    node_id_2
                    for offset in product((-1, 0, 1), repeat=3)
                    for node_id_2 in buckets.get(
                        tuple(index + delta for index, delta in zip(cell, offset)), ()
                    )
                )
            else:
                candidates = iter(nodes_2)
            for node_id_2 in candidates:
                if self.node_position_is_equal(node_1, nodes_2[node_id_2]):
                    master_nodes.add(node_id_1)
                    slave_nodes.add(node_id_2)
        return list(master_nodes), list(slave_nodes)

    def get_node_ids_from_submodel_parts(self, submodel_parts_set_1) -> set:
        result = set()
        for submodel_part in submodel_parts_set_1:
            result.update(submodel_part.nodes)
        return result

    def node_position_is_equal(self, node_1, node_2):
        # fmt: off
        return (node_1.x - node_2.x) ** 2 + \
               (node_1.y - node_2.y) ** 2 + \
               (node_1.z - node_2.z) ** 2 <= self.search_radius**2
        # fmt: on

    def insert_constraints_into_parameters(self, json_object):
        process = json.loads(
            """
            {
                "python_module" : "assign_master_slave_constraints_to_neighbours_process",
                "kratos_module" : "KratosMultiphysics",
                "process_name"  : "AssignMasterSlaveConstraintsToNeighboursUtility",
                "Parameters"    : {
                    "model_part_name" : "PorousDomain.porous_computational_model_part",
                    "variable_names" : ["DISPLACEMENT","WATER_PRESSURE"],
                    "minimum_number_of_neighbouring_nodes": 2,
                    "reform_constraints_at_each_step"     : true
                }
            }
            """
        )
        process["Parameters"][
            "master_model_part_name"
        ] = f"PorousDomain.Master_side_{self.id_of_model_parts}"
        process["Parameters"][
            "slave_model_part_name"
        ] = f"PorousDomain.Slave_side_{self.id_of_model_parts}"
        process["Parameters"]["search_radius"] = self.search_radius

        json_object["processes"]["constraints_process_list"].append(process)