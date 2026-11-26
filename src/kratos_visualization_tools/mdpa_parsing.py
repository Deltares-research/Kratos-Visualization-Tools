"""Shared MDPA parsing for visualization and editable meshes."""
from collections import defaultdict


def _parse_mdpa_lines(lines, mesh=None):
    """Parse visualization data and, optionally, populate an editable mesh."""
    nodes = {}  # id -> (x,y,z)
    submodel_nodes = defaultdict(set)  # name -> set(node_ids)
    connections = []
    entity_records = []
    entity_submodels = defaultdict(set)

    current_sub = None
    in_nodes = False
    in_sub_nodes = False
    in_sub_entities = None
    current_entity_block = None
    current_entity_type = None
    current_mesh_sub = None
    table = None
    current_properties = None
    unsupported_block = None
    geometry_types = {
        "Geo_ULineInterfacePlaneStrainElement3Plus3N": "Line",
        "Geo_ULineInterfacePlaneStrainElement2Plus2N": "Line",
        "Geo_UPwLineInterfacePlaneStrainDiffOrderElement3Plus3N": "Line",
        "LinearTimoshenkoCurvedBeamElement2D3N": "Line",
        "SmallStrainUPwDiffOrderElement2D6N": "Triangle",
    }

    for raw in lines:
        line = raw.split('//', 1)[0].strip() if mesh is not None else raw.strip()
        if not line or line.startswith('//'):
            continue
        line_lower = line.lower()

        if mesh is not None:
            parts = line.split()
            if unsupported_block is not None:
                if line_lower == f'end {unsupported_block.lower()}':
                    unsupported_block = None
                    continue
                raise ValueError(f"Cannot preserve unsupported MDPA block '{unsupported_block}'")
            if line_lower.startswith('begin table '):
                table = (int(parts[2]), parts[3], parts[4], [])
                continue
            if line_lower == 'end table':
                if table is None:
                    raise ValueError("Unexpected End Table")
                mesh.AddTable(*table)
                table = None
                continue
            if table is not None:
                table[3].append(list(map(float, parts)))
                continue
            if line_lower.startswith('begin properties '):
                mesh.AddProperties(int(parts[2]))
                current_properties = mesh.GetProperties()[-1]
                continue
            if line_lower == 'end properties':
                current_properties = None
                continue
            if current_properties is not None:
                current_properties.data.append(line)
                continue
            
        # Main model nodes block
        if line_lower.startswith('begin nodes'):
            in_nodes = True
            continue
        if line_lower.startswith('end nodes'):
            in_nodes = False
            continue

        if in_nodes:
            if mesh is None:
                parts = line.split()
            if len(parts) >= 4:
                try:
                    nid = int(parts[0])
                    x, y, z = map(float, parts[1:4])
                    if mesh is None:
                        nodes[nid] = (x, y, z)
                    else:
                        mesh.AddNode(nid, x, y, z)
                except ValueError:
                    if mesh is not None:
                        raise
            elif mesh is not None:
                raise ValueError(f"Invalid node record: {line}")
            continue

        if line_lower.startswith('begin elements'):
            current_entity_block = 'Elements'
            current_entity_type = line.split()[2]
            continue
        if line_lower.startswith('begin conditions'):
            current_entity_block = 'Conditions'
            current_entity_type = line.split()[2]
            continue
        if line_lower.startswith('end elements') or line_lower.startswith('end conditions'):
            current_entity_block = None
            current_entity_type = None
            continue

        if current_entity_block:
            if mesh is None:
                parts = line.split()
            if len(parts) >= (3 if mesh is not None else 4):
                try:
                    node_ids = tuple(int(value) for value in parts[2:])
                except ValueError:
                    if mesh is not None:
                        raise
                    node_ids = ()
                if node_ids:
                    if mesh is not None:
                        geometry = geometry_types.get(current_entity_type, "Triangle")
                        add_entity = (mesh.AddElement if current_entity_block == 'Elements'
                                      else mesh.AddCondition)
                        add_entity(int(parts[0]), int(parts[1]), list(node_ids),
                                   current_entity_type, geometry)
                    else:
                        connections.append((current_entity_type, node_ids))
                        entity_records.append(
                            (current_entity_block, current_entity_type,
                             int(parts[0]), node_ids)
                        )
            elif mesh is not None:
                raise ValueError(f"Invalid {current_entity_block} record: {line}")
            continue

        # SubModelPart block - must distinguish from SubModelPartNodes
        if line_lower.startswith('begin submodelpart '):
            if mesh is not None and current_mesh_sub is not None:
                raise ValueError("Nested SubModelParts are not supported for interface creation")
            parts = line.split()
            if len(parts) >= 3:
                current_sub = ' '.join(parts[2:]).split('//', 1)[0].rstrip()
            else:
                current_sub = 'Unnamed'
            in_sub_nodes = False
            in_sub_entities = None
            if mesh is not None:
                mesh.AddSubModelPart(current_sub, [], [], [], [])
                current_mesh_sub = mesh.GetSubModelParts()[-1]
            continue

        # SubModelPartNodes block (within a SubModelPart)
        if current_sub and line_lower.startswith('begin submodelpartnodes'):
            in_sub_nodes = True
            continue
        if line_lower.startswith('end submodelpartnodes'):
            in_sub_nodes = False
            continue

        if current_sub and line_lower.startswith('begin submodelpartelements'):
            in_sub_entities = 'Elements'
            continue
        if current_sub and line_lower.startswith('begin submodelpartconditions'):
            in_sub_entities = 'Conditions'
            continue
        if line_lower.startswith('end submodelpartelements') or line_lower.startswith('end submodelpartconditions'):
            in_sub_entities = None
            continue

        if mesh is not None and current_mesh_sub is not None:
            if line_lower.startswith('begin submodelparttables'):
                in_sub_entities = 'Tables'
                continue
            if line_lower.startswith('end submodelparttables'):
                in_sub_entities = None
                continue

        # Inside SubModelPartNodes: each line is one node ID
        if in_sub_nodes and current_sub:
            try:
                nid = int(line)
                if mesh is None:
                    submodel_nodes[current_sub].add(nid)
                else:
                    current_mesh_sub.nodes.append(nid)
            except ValueError:
                if mesh is not None:
                    raise

        if in_sub_entities and current_sub:
            try:
                entity_id = int(line.split()[0])
                if mesh is None:
                    entity_submodels[(in_sub_entities, entity_id)].add(current_sub)
                else:
                    getattr(current_mesh_sub, in_sub_entities.lower()).append(entity_id)
            except (IndexError, ValueError):
                if mesh is not None:
                    raise

        if line_lower.split('//', 1)[0].strip() == 'end submodelpart':
            current_sub = None
            current_mesh_sub = None
            in_sub_nodes = False
            in_sub_entities = None
            continue
        if mesh is not None and line_lower.startswith('begin '):
            unsupported_block = line.split()[1]

    if mesh is not None and (
        unsupported_block is not None or current_properties is not None or
        table is not None or in_nodes or current_entity_block or in_sub_nodes or
        in_sub_entities or current_mesh_sub is not None
    ):
        raise ValueError("Unclosed MDPA block in input mesh")
    return nodes, submodel_nodes, connections, entity_submodels, entity_records


