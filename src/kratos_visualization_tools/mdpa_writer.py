class MdpaWriter:
    def __init__(self):
        self.lines = []

    def write_mesh(self, mesh):
        self.lines = []
        self._write_tables(mesh.GetTables())
        self._write_properties(mesh.GetProperties())
        self._write_nodes(mesh.GetNodes())
        self._write_elements(mesh.GetElementGroups())
        self._write_conditions(mesh.GetConditionGroups())
        self._write_sub_modelparts(mesh.GetSubModelParts())

        return self.lines

    def _write_nodes(self, nodes):
        if not nodes:
            return
        self.lines.append("Begin Nodes")
        line_composer = (
            lambda node: f"{self._indentation()}{node.id} {node.x} {node.y} {node.z}"
        )
        self._write_block(nodes, line_composer)
        self.lines.append("End Nodes\n")

    def _write_block(self, container, line_composer):
        self.lines.extend([line_composer(item) for item in container])

    def _write_elements(self, element_groups):
        for element_group_name, elements_in_group in element_groups.items():
            self.lines.append(f"Begin Elements {element_group_name}")
            self._write_block(
                elements_in_group,
                self._line_composer_for_elements_and_conditions,
            )
            self.lines.append("End Elements\n")

    def _write_conditions(self, condition_groups):
        for condition_group_name, conditions_in_group in condition_groups.items():
            self.lines.append(f"Begin Conditions {condition_group_name}")
            self._write_block(
                conditions_in_group,
                self._line_composer_for_elements_and_conditions,
            )
            self.lines.append("End Conditions\n")

    def _line_composer_for_elements_and_conditions(self, entity):
        return f"{self._indentation()}{entity.id} {entity.property_id} {' '.join(map(str, entity.nodes))}"

    def _write_sub_modelparts(self, sub_modelparts):
        for sub_modelpart in sub_modelparts:
            self.lines.append(f"Begin SubModelPart {sub_modelpart.name}")
            self._write_entity_block_for_sub_modelpart(
                "SubModelPartNodes", sub_modelpart.nodes
            )
            self._write_entity_block_for_sub_modelpart(
                "SubModelPartElements", sub_modelpart.elements
            )
            self._write_entity_block_for_sub_modelpart(
                "SubModelPartConditions", sub_modelpart.conditions
            )
            self._write_entity_block_for_sub_modelpart(
                "SubModelPartTables", sub_modelpart.tables
            )
            self.lines.append("End SubModelPart\n")

    @staticmethod
    def _indentation():
        return "  "

    def _write_tables(self, tables):
        for table in tables:
            self.lines.append(
                f"Begin Table {table.id} {table.first_variable_name} {table.second_variable_name}"
            )
            line_composer = lambda entry: f"{self._indentation()}{entry[0]} {entry[1]}"
            self._write_block(table.entries, line_composer)
            self.lines.append("End Table\n")

    def _line_composer_for_sub_modelpart_block(self, item):
        return f"{self._indentation()}{self._indentation()}{item}"

    def _write_entity_block_for_sub_modelpart(self, entity_type, container):
        if not container:
            return

        self.lines.append(f"{self._indentation()}Begin {entity_type}")
        self._write_block(container, self._line_composer_for_sub_modelpart_block)
        self.lines.append(f"{self._indentation()}End {entity_type}")

    def _write_properties(self, properties):
        for prop in properties:
            self.lines.append(f"Begin Properties {prop.id}")
            self.lines.extend(f"{self._indentation()}{line}" for line in prop.data)
            self.lines.append("End Properties\n")
