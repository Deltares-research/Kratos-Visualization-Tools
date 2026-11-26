"""
Script to generate interfaces along walls.

Run with command:

    python create_interfaces.py input_mdpa_path interface_config_json --output output_mdpa_path

Where:
    input_mdpa_path             Path to the input MDPA file.
    interface_config_json       Path to the JSON file defining the walls and their adjacent sub model parts.
    output_mdpa_path            Path to the output MDPA file.

Example interface_config_json:
{
    "walls":
    {
        "wall_name":
        {
            "left": ["SubModelPart1", "SubModelPart2"],
            "right": ["SubModelPart3", "SubModelPart4"]
        }
    },
    "duplicate_endpoints_once":
    {
        "SoilLayerA": ["bottom", "top"]
    }
}
"""
import argparse
import itertools
import json
import sys
from dataclasses import dataclass
from pathlib import Path

# Ensure this module's directory is in sys.path for sibling imports
_MODULE_DIR = Path(__file__).resolve().parent
if str(_MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(_MODULE_DIR))
_SRC_DIR = _MODULE_DIR.parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from interface_sorter import (
    sort_interface_element_2_plus_2N,
    sort_interface_element_3_plus_3N,
)
from kratos_visualization_tools.mdpa_reader import MdpaReader
from kratos_visualization_tools.mdpa_writer import MdpaWriter


@dataclass
class WallSpec:
    """Structured representation of a wall configuration."""

    wall: str
    left: list[str]
    right: list[str]


def _ensure_list(v):
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    return list(v)


def _parse_wall_specs(cfg: dict) -> list[WallSpec]:
    "Parse and validate wall configuration from the json file."
    walls_cfg = cfg.get("walls")
    if not isinstance(walls_cfg, dict):
        raise ValueError(
            "'walls' configuration missing or invalid in interface config JSON."
        )

    wall_specs: list[WallSpec] = []
    for wall_name, entry in walls_cfg.items():
        if not wall_name or not isinstance(entry, dict):
            raise ValueError(
                f"Invalid wall entry for wall '{wall_name}' in interface config JSON."
            )
        wall_specs.append(
            WallSpec(
                wall=wall_name,
                left=_ensure_list(
                    entry.get("left")
                    or entry.get("left_elements")
                    or entry.get("left_names")
                ),
                right=_ensure_list(
                    entry.get("right")
                    or entry.get("right_elements")
                    or entry.get("right_names")
                ),
            )
        )

    return wall_specs


def _element_ids(smp):
    """Get sorted, deduplicated element IDs from a submodelpart."""
    return sorted(set(smp.elements or []))


def _all_elements(mesh):
    for _, elements in mesh.GetElementGroups().items():
        for element in elements:
            yield element


def _node_ids_from_element_ids(mesh, element_ids):
    node_ids = set()
    for element_id in element_ids or []:
        element = mesh.GetElement(element_id)
        if not element:
            continue
        node_ids.update(element.nodes or [])
    return sorted(node_ids)


def _first_free_element_id(mesh):
    element_ids = [element.id for element in _all_elements(mesh)]
    if not element_ids:
        raise ValueError("Mesh contains no elements. Cannot create interface elements.")
    return max(element_ids) + 1


def _get_shared_nodes(mesh, elem_ids_1, elem_ids_2):
    """Find nodes that are shared between two sets of elements."""
    nodes_1 = set(_node_ids_from_element_ids(mesh, elem_ids_1))
    nodes_2 = set(_node_ids_from_element_ids(mesh, elem_ids_2))
    return sorted(nodes_1.intersection(nodes_2))


def _normalize_duplicate_endpoints_once_config(cfg):
    """Normalize top-level endpoint protection config.

    Supported format:
        "duplicate_endpoints_once": {
            "soil_layer_name": ["bottom", "top"]
        }

    """
    raw_config = cfg.get("duplicate_endpoints_once", {})
    if not isinstance(raw_config, dict):
        return {}

    normalized = {}
    for layer_name, endpoints in raw_config.items():
        if isinstance(endpoints, str):
            endpoints = [endpoints]
        if not isinstance(endpoints, list):
            continue

        normalized_endpoints = {
            str(endpoint).strip().lower()
            for endpoint in endpoints
            if str(endpoint).strip().lower() in {"top", "bottom"}
        }
        if normalized_endpoints:
            normalized[str(layer_name)] = normalized_endpoints

    return normalized


def _partition_shared_nodes_for_duplication(
    shared_nodes,
    layer_name,
    duplicate_endpoints_once,
    node_coordinates,
    tolerance=1e-12,
):
    """Split shared nodes into duplicable and protected sets by endpoint rules."""
    endpoints = duplicate_endpoints_once.get(layer_name)
    if not endpoints:
        return shared_nodes, []

    node_ids_with_coords = [
        node_id for node_id in shared_nodes if node_id in node_coordinates
    ]
    if not node_ids_with_coords:
        return shared_nodes, []

    y_values = [node_coordinates[node_id][1] for node_id in node_ids_with_coords]
    min_y = min(y_values)
    max_y = max(y_values)

    protected = set()
    for node_id in node_ids_with_coords:
        y = node_coordinates[node_id][1]
        if "bottom" in endpoints and abs(y - min_y) <= tolerance:
            protected.add(node_id)
        if "top" in endpoints and abs(y - max_y) <= tolerance:
            protected.add(node_id)

    duplicable = [node_id for node_id in shared_nodes if node_id not in protected]
    protected_sorted = sorted(protected)
    return duplicable, protected_sorted


def _duplicate_nodes(mesh, node_ids, duplicate_cache=None, *, duplicates_by_original):
    """Duplicate given nodes and return mapping of original -> duplicated.

    If an original node was duplicated before, reuse the existing duplicate.
    """
    cache = duplicate_cache if duplicate_cache is not None else {}
    node_pairs = {}
    created_count = 0
    reused_count = 0

    for node_id in node_ids:
        cached_duplicate = cache.get(node_id)
        if cached_duplicate is not None:
            node_pairs[node_id] = cached_duplicate
            reused_count += 1
            continue

        new_node_id = mesh.CopyNode(node_id)
        cache[node_id] = new_node_id
        duplicates_by_original.setdefault(node_id, []).append(new_node_id)
        node_pairs[node_id] = new_node_id
        created_count += 1

    return node_pairs, created_count, reused_count


def _create_protected_duplicate_pairs(
    mesh, protected_nodes, shared_protected_cache, duplicates_by_original
):
    """Create one duplicated node per protected endpoint and reuse it globally."""
    protected_pairs = {}
    for node_id in protected_nodes:
        if node_id not in shared_protected_cache:
            shared_protected_cache[node_id] = mesh.CopyNode(node_id)
            duplicates_by_original.setdefault(node_id, []).append(
                shared_protected_cache[node_id]
            )
        protected_pairs[node_id] = shared_protected_cache[node_id]
    return protected_pairs


def _replace_nodes_in_elements(mesh, element_ids, node_pairs):
    """Replace node references in elements using node_pairs mapping."""
    for element_id in element_ids:
        element = mesh.GetElement(element_id)
        if element:
            element.nodes = [node_pairs.get(node, node) for node in element.nodes]


def _propagate_protected_node_replacements(
    mesh, node_pairs, excluded_element_ids
):
    """Apply protected endpoint duplicates to non-wall, non-interface elements."""
    if not node_pairs:
        return

    for element_group in mesh.GetElementGroups().values():
        for element in element_group:
            if element.id in excluded_element_ids:
                continue
            element.nodes = [node_pairs.get(node, node) for node in element.nodes]

    for submodelpart in mesh.GetSubModelParts():
        if submodelpart.elements:
             _sync_submodelpart_nodes_from_elements(mesh, submodelpart.name)


def _sync_submodelpart_nodes_from_elements(mesh, submodelpart_name):
    """Rebuild SubModelPart node list from its current element connectivity."""
    smp = mesh.GetSubModelPart(submodelpart_name, allow_exception=False)
    if not smp:
        return

    elem_ids = sorted(set(smp.elements or []))
    smp.nodes = _node_ids_from_element_ids(mesh, elem_ids)


def _build_node_to_element_sets_index(mesh):
    """Build an index from each node ID to the node sets of the elements using it."""
    index = {}
    for element_group in mesh.GetElementGroups().values():
        for element in element_group:
            node_set = set(element.nodes or [])
            for node_id in node_set:
                index.setdefault(node_id, []).append(node_set)
    return index


def _is_face_or_edge_of_element(element_node_sets_by_node, node_ids):
    """Check whether at least one element contains all of the given nodes."""
    node_set = set(node_ids)
    return any(
        node_set.issubset(element_nodes)
        for element_nodes in element_node_sets_by_node.get(min(node_set), ())
    )


def _find_node_replacements_for_condition(
    element_node_sets_by_node, duplicates_by_original, node_ids
):
    """Fewest duplicates to swap in so that one element contains all condition nodes.

    Returns an empty mapping when an element already contains all of the nodes,
    and also when no swap achieves that; such a condition is left unchanged.
    """
    if _is_face_or_edge_of_element(element_node_sets_by_node, node_ids):
        return {}

    candidates_per_node = [
        [node_id] + duplicates_by_original.get(node_id, []) for node_id in node_ids
    ]

    def replacement_count(candidate_nodes):
        return sum(
            1 for original, used in zip(node_ids, candidate_nodes) if used != original
        )

    for candidate_nodes in sorted(
        itertools.product(*candidates_per_node), key=replacement_count
    ):
        if _is_face_or_edge_of_element(element_node_sets_by_node, candidate_nodes):
            return {
                original: used
                for original, used in zip(node_ids, candidate_nodes)
                if used != original
            }

    return {}


def _sync_submodelpart_nodes_from_conditions(mesh, replacements_by_condition_id):
    """Update the SubModelPart node lists after condition nodes have been replaced.

    A SubModelPart, such as a staged water load, can hold conditions on both the
    wall and the soil. A replaced node is therefore only removed when no other
    condition or element of the SubModelPart still uses it, and the new
    duplicates are added.
    """
    nodes_by_condition_id = {
        condition.id: condition.nodes
        for conditions in mesh.GetConditionGroups().values()
        for condition in conditions
    }

    for submodelpart in mesh.GetSubModelParts():
        condition_ids = submodelpart.conditions or []
        updated = [
            condition_id
            for condition_id in condition_ids
            if condition_id in replacements_by_condition_id
        ]
        if not updated:
            continue

        used_nodes = set()
        for condition_id in condition_ids:
            used_nodes.update(nodes_by_condition_id.get(condition_id) or [])
        used_nodes.update(_node_ids_from_element_ids(mesh, submodelpart.elements))

        replaced_nodes = set()
        for condition_id in updated:
            replaced_nodes.update(replacements_by_condition_id[condition_id])

        kept_nodes = [
            node_id
            for node_id in submodelpart.nodes or []
            if node_id not in replaced_nodes or node_id in used_nodes
        ]
        added_nodes = sorted(used_nodes.difference(kept_nodes))
        submodelpart.nodes = kept_nodes + added_nodes


def _update_condition_nodes_after_soil_split(mesh, duplicates_by_original):
    """Replace original wall nodes in soil conditions by their soil duplicates.

    After the soil nodes along a wall are duplicated, the wall keeps the
    original nodes. A soil condition that ends on the wall, such as a ground
    surface or an excavation floor, still uses an original node, so its nodes no
    longer all belong to one element and Kratos rejects it in
    `FindNeighbourElementsOfConditionsProcess`. Its original nodes are replaced
    by duplicates until one soil element contains all of them. Since an element
    lies on only one side of the wall, this selects the correct side for a wall
    of any orientation.

    A condition on the wall itself keeps using the original wall nodes, not the
    duplicates.

    Returns the number of conditions that were updated.
    """
    if not duplicates_by_original:
        return 0

    node_sets_by_node = _build_node_to_element_sets_index(mesh)
    replacements_by_condition_id = {}

    for conditions in mesh.GetConditionGroups().values():
        for condition in conditions:
            replacements = _find_node_replacements_for_condition(
                node_sets_by_node, duplicates_by_original, condition.nodes
            )
            if not replacements:
                continue

            condition.nodes = [
                replacements.get(node_id, node_id) for node_id in condition.nodes
            ]
            replacements_by_condition_id[condition.id] = replacements

    if replacements_by_condition_id:
        _sync_submodelpart_nodes_from_conditions(mesh, replacements_by_condition_id)

    return len(replacements_by_condition_id)


def _sanitize_name(name):
    return str(name).replace(" ", "_")


def _create_3plus3_interface_elements_from_wall(
    mesh,
    wall_elem_ids,
    node_pairs,
    start_element_id,
    ascending=True,
):
    """Create 3+3 interface elements using wall order (side-1 = wall, side-2 = duplicated soil)."""
    interface_element_type = "Geo_UPwLineInterfacePlaneStrainDiffOrderElement3Plus3N"
    iface_elem_ids = []
    for wall_elem_id in wall_elem_ids:
        wall_element = mesh.GetElement(wall_elem_id)
        if not wall_element:
            continue

        wall_nodes = list(wall_element.nodes or [])
        if len(wall_nodes) != 3:
            continue

        # Only create an interface when all wall nodes are part of the duplicated contact set.
        if not all(node_id in node_pairs for node_id in wall_nodes):
            continue

        soil_nodes = [node_pairs[node_id] for node_id in wall_nodes]

        interface_nodes = wall_nodes + soil_nodes

        mesh.AddElement(
            start_element_id,
            wall_element.property_id,
            interface_nodes,
            interface_element_type,
            geometry_type="Line",
        )
        iface_elem_ids.append(start_element_id)
        start_element_id += 1

    # Sort interface elements by y-coordinate
    if iface_elem_ids:
        sort_interface_element_3_plus_3N(
            mesh, interface_element_type, iface_elem_ids, ascending
        )

    return iface_elem_ids


def _create_2plus2_interface_elements_from_wall(
    mesh,
    wall_elem_ids,
    node_pairs,
    start_element_id,
    ascending=True,
):
    """Create 2+2 interface elements using wall order (side-1 = wall, side-2 = duplicated soil)."""
    interface_element_type = "Geo_ULineInterfacePlaneStrainElement2Plus2N"
    iface_elem_ids = []

    for wall_elem_id in wall_elem_ids:
        wall_element = mesh.GetElement(wall_elem_id)
        if not wall_element:
            continue

        wall_nodes = list(wall_element.nodes or [])
        if len(wall_nodes) != 2:
            continue

        # Only create an interface when all wall nodes are part of the duplicated contact set.
        if not all(node_id in node_pairs for node_id in wall_nodes):
            continue

        soil_nodes = [node_pairs[node_id] for node_id in wall_nodes]

        interface_nodes = wall_nodes + soil_nodes

        mesh.AddElement(
            start_element_id,
            wall_element.property_id,
            interface_nodes,
            interface_element_type,
            geometry_type="Line",
        )
        iface_elem_ids.append(start_element_id)
        start_element_id += 1

    # Sort interface elements by y-coordinate
    if iface_elem_ids:
        sort_interface_element_2_plus_2N(
            mesh, interface_element_type, iface_elem_ids, ascending
        )

    return iface_elem_ids


def insert_interfaces(mesh, cfg):
    wall_specs = _parse_wall_specs(cfg)

    node_coordinates = {node.id: (node.x, node.y, node.z) for node in mesh.GetNodes()}
    duplicate_endpoints_once = _normalize_duplicate_endpoints_once_config(cfg)

    inserted = 0
    skipped = 0
    duplicated_node_cache_left = {}
    duplicated_node_cache_right = {}
    shared_protected_cache = {}
    duplicates_by_original = {}
    wall_element_ids = set()
    interface_element_ids = set()
    for spec in wall_specs:
        wall_name = spec.wall
        left_list = spec.left
        right_list = spec.right

        # Ensure wall exists and has elements
        wall_smp = mesh.GetSubModelPart(wall_name, allow_exception=False)
        if not wall_smp:
            print(f"Wall '{wall_name}' not found in MDPA")
            skipped += len(left_list) + len(right_list)
            continue

        wall_elem_ids = _element_ids(wall_smp)
        if not wall_elem_ids:
            print(f"Wall '{wall_name}' has no elements")
            skipped += len(left_list) + len(right_list)
            continue
        wall_element_ids.update(wall_elem_ids)

        # Process left soil layers
        for lname in left_list:
            left_smp = mesh.GetSubModelPart(lname, allow_exception=False)
            if not left_smp:
                print(f"Left soil layer '{lname}' not found")
                skipped += 1
                continue

            left_elem_ids = _element_ids(left_smp)
            if not left_elem_ids:
                print(f"Left soil layer '{lname}' has no elements")
                skipped += 1
                continue

            # Find shared nodes between wall and soil
            shared_nodes = _get_shared_nodes(mesh, wall_elem_ids, left_elem_ids)
            if not shared_nodes:
                print(f"No shared nodes between '{wall_name}' and '{lname}'")
                skipped += 1
                continue

            print(
                f"Processing LEFT '{lname}' vs '{wall_name}': "
                f"{len(shared_nodes)} shared nodes, {len(left_elem_ids)} soil elements"
            )

            # Step 1: Duplicate shared nodes (except protected interface endpoints)
            duplicable_shared_nodes, protected_nodes = (
                _partition_shared_nodes_for_duplication(
                    shared_nodes,
                    lname,
                    duplicate_endpoints_once,
                    node_coordinates,
                )
            )
            if protected_nodes:
                print(
                    f"  Protected shared endpoint nodes (shared duplicate reused) for '{lname}': {protected_nodes}"
                )

            protected_pairs = _create_protected_duplicate_pairs(
                mesh,
                protected_nodes,
                shared_protected_cache,
                duplicates_by_original,
            )
            node_pairs, created_count, reused_count = _duplicate_nodes(
                mesh,
                duplicable_shared_nodes,
                duplicated_node_cache_left,
                duplicates_by_original=duplicates_by_original,
            )
            node_pairs = {**protected_pairs, **node_pairs}
            print(
                f"  Node duplication: created {created_count}, reused {reused_count}, "
                f"protected {len(protected_pairs)}, total mapped {len(node_pairs)}"
            )

            if not node_pairs:
                print(
                    f"No shared nodes could be mapped between '{wall_name}' and '{lname}'"
                )
                skipped += 1
                continue

            # Step 2: Replace soil nodes with duplicated ones
            _replace_nodes_in_elements(mesh, left_elem_ids, node_pairs)
            _sync_submodelpart_nodes_from_elements(mesh, lname)
            print(f"  Replaced nodes in {len(left_elem_ids)} soil elements")

            # Step 3: Create 3+3N or 2+2N interface elements from corresponding 2 or 3-node wall elements and have them pointing downwards
            next_element_id = _first_free_element_id(mesh)
            number_of_nodes_per_wall_element = len(mesh.GetElement(wall_elem_ids[0]).nodes)
            if number_of_nodes_per_wall_element == 3:
                iface_elem_ids = _create_3plus3_interface_elements_from_wall(
                    mesh,
                    wall_elem_ids,
                    node_pairs,
                    next_element_id,
                    ascending=True,
                )
            else:
                iface_elem_ids = _create_2plus2_interface_elements_from_wall(
                    mesh,
                    wall_elem_ids,
                    node_pairs,
                    next_element_id,
                    ascending=True,
                )

            if not iface_elem_ids:
                print(
                    f"No complete {number_of_nodes_per_wall_element}-node wall elements shared between '{wall_name}' and '{lname}'"
                )
                skipped += 1
                continue

            iface_nodes = _node_ids_from_element_ids(mesh, iface_elem_ids)
            interface_element_ids.update(iface_elem_ids)

            # Step 4: Create interface submodelpart
            iface_name = f"Interface_{_sanitize_name(lname)}"
            mesh.AddSubModelPart(
                iface_name,
                nodes=iface_nodes,
                elements=iface_elem_ids,
                conditions=[],
                tables=[],
            )

            print(
                f"  Created interface '{iface_name}' with {len(iface_elem_ids)} elements"
            )
            inserted += 1

        # Process right soil layers
        for rname in right_list:
            right_smp = mesh.GetSubModelPart(rname, allow_exception=False)
            if not right_smp:
                print(f"Right soil layer '{rname}' not found")
                skipped += 1
                continue

            right_elem_ids = _element_ids(right_smp)
            if not right_elem_ids:
                print(f"Right soil layer '{rname}' has no elements")
                skipped += 1
                continue

            # Find shared nodes between wall and soil
            shared_nodes = _get_shared_nodes(mesh, wall_elem_ids, right_elem_ids)
            if not shared_nodes:
                print(f"No shared nodes between '{wall_name}' and '{rname}'")
                skipped += 1
                continue

            print(
                f"Processing RIGHT '{rname}' vs '{wall_name}': "
                f"{len(shared_nodes)} shared nodes, {len(right_elem_ids)} soil elements"
            )

            # Step 1: Duplicate shared nodes (except protected interface endpoints)
            duplicable_shared_nodes, protected_nodes = (
                _partition_shared_nodes_for_duplication(
                    shared_nodes,
                    rname,
                    duplicate_endpoints_once,
                    node_coordinates,
                )
            )
            if protected_nodes:
                print(
                    f"  Protected shared endpoint nodes (shared duplicate reused) for '{rname}': {protected_nodes}"
                )

            protected_pairs = _create_protected_duplicate_pairs(
                mesh,
                protected_nodes,
                shared_protected_cache,
                duplicates_by_original,
            )
            node_pairs, created_count, reused_count = _duplicate_nodes(
                mesh,
                duplicable_shared_nodes,
                duplicated_node_cache_right,
                duplicates_by_original=duplicates_by_original,
            )
            node_pairs = {**protected_pairs, **node_pairs}
            print(
                f"  Node duplication: created {created_count}, reused {reused_count}, "
                f"protected {len(protected_pairs)}, total mapped {len(node_pairs)}"
            )

            if not node_pairs:
                print(
                    f"No shared nodes could be mapped between '{wall_name}' and '{rname}'"
                )
                skipped += 1
                continue

            # Step 2: Replace soil nodes with duplicated ones
            _replace_nodes_in_elements(mesh, right_elem_ids, node_pairs)
            _sync_submodelpart_nodes_from_elements(mesh, rname)
            print(f"  Replaced nodes in {len(right_elem_ids)} soil elements")

            # Step 3: Create 3+3N or 2+2N interface elements from corresponding 2 or 3-node wall elements and have them pointing upwards
            next_element_id = _first_free_element_id(mesh)
            number_of_nodes_per_wall_element = len(mesh.GetElement(wall_elem_ids[0]).nodes)
            if number_of_nodes_per_wall_element == 3:
                iface_elem_ids = _create_3plus3_interface_elements_from_wall(
                    mesh,
                    wall_elem_ids,
                    node_pairs,
                    next_element_id,
                    ascending=False,
                )
            else:
                iface_elem_ids = _create_2plus2_interface_elements_from_wall(
                    mesh,
                    wall_elem_ids,
                    node_pairs,
                    next_element_id,
                    ascending=False,
                )

            if not iface_elem_ids:
                print(
                    f"No complete {number_of_nodes_per_wall_element}-node wall elements shared between '{wall_name}' and '{rname}'"
                )
                skipped += 1
                continue

            iface_nodes = _node_ids_from_element_ids(mesh, iface_elem_ids)
            interface_element_ids.update(iface_elem_ids)

            # Step 4: Create interface submodelpart
            iface_name = f"Interface_{_sanitize_name(rname)}"
            mesh.AddSubModelPart(
                iface_name,
                nodes=iface_nodes,
                elements=iface_elem_ids,
                conditions=[],
                tables=[],
            )

            print(
                f"  Created interface '{iface_name}' with {len(iface_elem_ids)} elements"
            )
            inserted += 1

    _propagate_protected_node_replacements(
        mesh,
        shared_protected_cache,
        wall_element_ids | interface_element_ids,
    )

    updated = _update_condition_nodes_after_soil_split(mesh, duplicates_by_original)
    if updated:
        print(f"Updated the nodes of {updated} condition(s) to the soil side of a wall")

    return inserted, skipped


def main():
    parser = argparse.ArgumentParser(
        description="Create interface elements by duplicating shared nodes between soil and wall"
    )
    parser.add_argument("input_mdpa_path", help="Path to the input MDPA file")
    parser.add_argument(
        "interface_config_json",
        help=(
            "JSON file with 'walls' mapping: "
            '{"walls": {"wall_name": {"left": [...], "right": [...]}, ...}}'
        ),
    )
    parser.add_argument(
        "--output",
        help="Path to the output MDPA file. Defaults to interface_<inputname>.mdpa in the input file directory.",
        default="interface_<inputname>.mdpa",
    )
    args = parser.parse_args()

    mesh_file = Path(args.input_mdpa_path).expanduser().resolve()
    if not mesh_file.exists():
        print(f"[ERROR] Mesh file not found: {mesh_file}")
        sys.exit(1)

    config_path = Path(args.interface_config_json).expanduser().resolve()
    if not config_path.exists():
        print(f"[ERROR] Configuration file not found: {config_path}")
        sys.exit(1)

    cfg = json.loads(config_path.read_text(encoding="utf-8-sig"))

    lines = mesh_file.read_text(encoding="utf-8").splitlines()
    mesh = MdpaReader().read_mesh(lines)
    inserted, skipped = insert_interfaces(mesh, cfg)
    if args.output == "interface_<inputname>.mdpa":
        output_path = mesh_file.with_name(f"interface_{mesh_file.name}")
    else:
        output_path = Path(args.output).expanduser().resolve()

    output_lines = MdpaWriter().write_mesh(mesh)
    output_path.write_text("\n".join(output_lines) + "\n", encoding="utf-8")

    print(f"\nCreated interfaces: {inserted}. Skipped pairs: {skipped}.")
    print(f"Output written to: {output_path}")


if __name__ == "__main__":
    main()
