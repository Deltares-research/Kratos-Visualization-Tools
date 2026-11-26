import unittest
from kratos_visualization_tools.mesh import Mesh
from interface_sorter import sort_interface_element_3_plus_3N


class TestInterfaceSorter(unittest.TestCase):
    def test_directional_sorting_of_3Plus3_noded_element(self):
        # Arrange
        mesh = Mesh()

        mesh.AddNode(1, 0.0, 0.0, 0.0)
        mesh.AddNode(2, 0.0, 1.0, 0.0) # middle node
        mesh.AddNode(3, 0.0, 2.0, 0.0)
        mesh.AddNode(4, 1.0, 0.0, 0.0)
        mesh.AddNode(5, 1.0, 1.0, 0.0) # middle node
        mesh.AddNode(6, 1.0, 2.0, 0.0)

        mesh.AddElement(1, 0, [1, 3, 2, 4, 6, 5], "Geo_UPwLineInterfacePlaneStrainDiffOrderElement3Plus3N")

        # Act
        sort_interface_element_3_plus_3N(mesh, "Geo_UPwLineInterfacePlaneStrainDiffOrderElement3Plus3N", interface_element_ids = [1], ascending=False)
        # Assert
        self.assertEqual(mesh.GetElement(1).nodes, [3, 1, 2, 6, 4, 5])

        sort_interface_element_3_plus_3N(mesh, "Geo_UPwLineInterfacePlaneStrainDiffOrderElement3Plus3N", interface_element_ids = [1], ascending=True)
        # Assert
        self.assertEqual(mesh.GetElement(1).nodes, [1, 3, 2, 4, 6, 5])

if __name__ == "__main__":
    unittest.main()
