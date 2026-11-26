def sort_interface_element_2_plus_2N(mesh, element_type, interface_element_ids, ascending=True):
    """
    Sort the interface element such that the nodes of the interface elements ascend when ascending is true.

    Args:
        mesh (Mesh): The mesh object containing nodes and elements.
        element_type (str): The type of elements to sort.
        ascending (bool): Whether to sort the nodes in ascending order based on their y-coordinate.

    Returns:
        None: The sorted mesh.
    """
    supported_element_types = {"Geo_ULineInterfacePlaneStrainElement2Plus2N"}
    if element_type in supported_element_types:
        for element_id in interface_element_ids:
            element = mesh.GetElement(element_id)
            node_ids = element.nodes
            if (mesh.GetNode(node_ids[0]).y > mesh.GetNode(node_ids[1]).y) == ascending:
                element.nodes[0], element.nodes[1] = element.nodes[1], element.nodes[0]
                element.nodes[2], element.nodes[3] = element.nodes[3], element.nodes[2]

    if element_type not in supported_element_types:
        raise ValueError(
            f"Unsupported element type: {element_type} for interface element sorting."
        )


def sort_interface_element_3_plus_3N(mesh, element_type, interface_element_ids, ascending=True):
    """
    Sort the interface element such that the nodes of the interface elements ascend when ascending is true.

    Args:
        mesh (Mesh): The mesh object containing nodes and elements.
        element_type (str): The type of elements to sort.
        ascending (bool): Whether to sort the nodes in ascending order based on their y-coordinate.

    Returns:
        None: The sorted mesh.
    """
    supported_element_types = {"Geo_UPwLineInterfacePlaneStrainDiffOrderElement3Plus3N"}
    if element_type in supported_element_types:
        for element_id in interface_element_ids:
            element = mesh.GetElement(element_id)
            node_ids = element.nodes
            if (mesh.GetNode(node_ids[3]).y > mesh.GetNode(node_ids[4]).y) == ascending:
                element.nodes[0], element.nodes[1] = element.nodes[1], element.nodes[0]
                element.nodes[3], element.nodes[4] = element.nodes[4], element.nodes[3]

    if element_type not in supported_element_types:
        raise ValueError(
            f"Unsupported element type: {element_type} for interface element sorting."
        )
