class Node:
    def __init__(self, id, x, y, z):
        self.id = id
        self.x = x
        self.y = y
        self.z = z


class Element:
    def __init__(self, id, property_id, node_ids, geometry_type="Triangle"):
        self.id = id
        self.property_id = property_id
        self.nodes = node_ids
        self.geometry_type = geometry_type

    def GetEdges(self):
        edges = []
        if self.geometry_type == "Triangle":
            number_of_vertices = 3
            for i in range(number_of_vertices):
                edges.append((self.nodes[i], self.nodes[(i + 1) % number_of_vertices]))
            if len(self.nodes) == 6:
                # Add mid-side nodes to the edges
                edges = [edge + (self.nodes[i],) for edge, i in zip(edges, [3, 4, 5])]
        if self.geometry_type == "Line":
            edges.append(tuple(self.nodes))
            edges.append(Element.MakeReversedEdge(self.nodes))

        return edges

    @staticmethod
    def MakeReversedEdge(edge):
        return (edge[1], edge[0]) + tuple(edge[2:])


class SubModelPart:
    def __init__(self, name, nodes, elements, conditions, tables):
        self.name = name
        self.nodes = nodes
        self.elements = elements
        self.conditions = conditions
        self.tables = tables


class Condition:
    def __init__(self, id, property_id, node_ids):
        self.id = id
        self.property_id = property_id
        self.nodes = node_ids


class Table:
    def __init__(self, id, first_variable_name, second_variable_name, entries):
        self.id = id
        self.first_variable_name = first_variable_name
        self.second_variable_name = second_variable_name
        self.entries = entries


class Properties:
    def __init__(self, id, data=None):
        self.id = id
        self.data = [] if data is None else data


class Mesh:
    def __init__(self):
        self.nodes_by_id = dict()
        self.element_groups = dict()
        self._element_group_order = dict()
        self._elements_by_id = dict()
        self._max_node_id = None
        self.sub_modelparts = []
        self.condition_groups = dict()
        self.tables = []
        self.properties = []

    def AddNode(self, id, x, y, z):
        self.nodes_by_id[id] = Node(id, x, y, z)
        if self._max_node_id is None or id > self._max_node_id:
            self._max_node_id = id

    def GetNodes(self):
        return list(self.nodes_by_id.values())

    def AddElement(
        self, id, property_id, node_ids, element_type, geometry_type="Triangle"
    ):
        if element_type not in self.element_groups:
            self._element_group_order[element_type] = len(self.element_groups)
            self.element_groups[element_type] = []
        element = Element(id, property_id, node_ids, geometry_type)
        self.element_groups[element_type].append(element)
        group_order = self._element_group_order[element_type]
        previous = self._elements_by_id.get(id)
        if previous is None or group_order < previous[0]:
            self._elements_by_id[id] = (group_order, element)

    def GetElements(self, type):
        return self.element_groups[type]

    def GetElementGroupName(self, id):
        for element_group in self.element_groups:
            for element in self.element_groups[element_group]:
                if element.id == id:
                    return element_group

    def GetElementGroups(self):
        return self.element_groups

    def GetElement(self, id):
        entry = self._elements_by_id.get(id)
        return entry[1] if entry is not None else None

    def CopyNode(self, id):
        node = self.GetNode(id)
        new_node_id = self.GetFirstFreeNodeId()
        self.AddNode(new_node_id, node.x, node.y, node.z)

        return new_node_id

    def AddCondition(
        self, id, property_id, node_ids, condition_type, geometry_type="Unused"
    ):
        if condition_type not in self.condition_groups:
            self.condition_groups[condition_type] = []
        self.condition_groups[condition_type].append(
            Condition(id, property_id, node_ids)
        )

    def GetConditions(self, type):
        return self.condition_groups[type]

    def GetConditionGroups(self):
        return self.condition_groups

    def AddSubModelPart(
        self, name, nodes=None, elements=None, conditions=None, tables=None
    ):
        self.sub_modelparts.append(
            SubModelPart(name, nodes, elements, conditions, tables)
        )

    def GetSubModelParts(self):
        return self.sub_modelparts

    def AddTable(self, id, first_variable_name, second_variable_name, entries):
        self.tables.append(
            Table(id, first_variable_name, second_variable_name, entries)
        )

    def GetTables(self):
        return self.tables

    def AddProperties(self, id, data=None):
        self.properties.append(Properties(id, data))

    def GetProperties(self):
        return self.properties

    def GetNode(self, id):
        return self.nodes_by_id[id]

    def GetSubModelPart(self, name, allow_exception=True):
        sub_model_part = next((x for x in self.sub_modelparts if x.name == name), None)
        if not sub_model_part and allow_exception:
            raise RuntimeError(f"Unknown model part '{name}'")

        return sub_model_part

    def GetFirstFreeNodeId(self):
        if self._max_node_id is None:
            raise ValueError("max() arg is an empty sequence")
        return self._max_node_id + 1

    def RemoveSubModelPart(self, name):
        self.sub_modelparts = [
            model_part for model_part in self.sub_modelparts if model_part.name != name
        ]
