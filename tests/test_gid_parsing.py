import numpy as np
import pytest

import visualize_gid_results as viz

from conftest import (
    write_mesh,
    write_results,
    write_second_mesh,
    write_second_results,
    write_tetrahedral_case,
)


def test_parse_mesh_collects_blocks_and_plot_connectivity(tmp_path):
    mesh_path = tmp_path / "model.post.msh"
    write_mesh(mesh_path)

    all_nodes, triangles, surface_elements, line_meshes, block_nodes = viz.parse_post_msh(mesh_path)

    assert all_nodes[2] == (1.0, 0.0, 0.0)
    assert triangles == [(1, 2, 3)]
    assert surface_elements == [(10, [1, 2, 3])]
    assert line_meshes == [("Profile", {1, 3}, [(20, [1, 3], 1)])]
    assert block_nodes == {"Surface": {1, 2, 3}, "Profile": {1, 3}}


@pytest.mark.parametrize("z", [0.0, 0.3, 0.5, 1.0])
def test_tetrahedral_section_interpolates_field_and_covers_plane(tmp_path, z):
    from kratos_visualization_tools.gid.sections import section_nodal_values

    mesh, result = tmp_path / "cube.post.msh", tmp_path / "cube.post.res"
    write_tetrahedral_case(mesh, result)
    nodes, triangles, _, _, _ = viz.parse_post_msh(mesh, z)
    _, values = viz.load_values(result, "PRESSURE", 1, "OnNodes")
    section_values = section_nodal_values(nodes, values)

    assert nodes.z == z
    for node, (x, y, section_z) in nodes.items():
        assert section_z == z
        assert section_values[node][0] == pytest.approx(2 * x + 3 * y + 4 * z)
    area = 0.0
    for a, b, c in triangles:
        ax, ay, _ = nodes[a]
        bx, by, _ = nodes[b]
        cx, cy, _ = nodes[c]
        area += abs((bx - ax) * (cy - ay) - (by - ay) * (cx - ax)) / 2
    assert area == pytest.approx(1.0)


@pytest.mark.parametrize("axis", ["x", "y", "z"])
@pytest.mark.parametrize("coordinate", [0.0, 0.3, 0.5, 1.0])
def test_tetrahedral_sections_all_axes(tmp_path, axis, coordinate):
    from kratos_visualization_tools.gid.sections import section_nodal_values, tetrahedral_section

    mesh, result = tmp_path / "cube.post.msh", tmp_path / "cube.post.res"
    write_tetrahedral_case(mesh, result)
    original, _, _, _, _ = viz.parse_post_msh(mesh)
    nodes, triangles, _ = tetrahedral_section(
        original.source_nodes, original.tetrahedra, coordinate, axis=axis)
    _, values = viz.load_values(result, "PRESSURE", 1, "OnNodes")
    values = section_nodal_values(nodes, values)
    normal = "xyz".index(axis)
    horizontal, vertical = nodes.plot_axes
    assert nodes.axis == axis and nodes.coordinate == coordinate
    for node, point in nodes.items():
        assert point[normal] == coordinate
        assert values[node][0] == pytest.approx(sum(a * b for a, b in zip(point, (2, 3, 4))))
    area = 0.0
    for a, b, c in triangles:
        p, q, r = nodes[a], nodes[b], nodes[c]
        area += abs((q[horizontal] - p[horizontal]) * (r[vertical] - p[vertical])
                    - (q[vertical] - p[vertical]) * (r[horizontal] - p[horizontal])) / 2
    assert area == pytest.approx(1.0)
    with pytest.raises(ValueError, match=f"Section {axis} must be between"):
        tetrahedral_section(original.source_nodes, original.tetrahedra, 2, axis=axis)


def test_tetrahedral_section_defaults_to_front_and_rejects_outside(tmp_path):
    mesh, result = tmp_path / "cube.post.msh", tmp_path / "cube.post.res"
    write_tetrahedral_case(mesh, result)
    nodes, triangles, _, _, _ = viz.parse_post_msh(mesh)
    assert nodes.z == 0
    assert triangles
    with pytest.raises(ValueError, match="between"):
        viz.parse_post_msh(mesh, 1.01)


def test_tetrahedral_section_averages_gauss_values(tmp_path):
    from kratos_visualization_tools.gid.sections import section_gauss_values

    mesh, result = tmp_path / "cube.post.msh", tmp_path / "cube.post.res"
    write_tetrahedral_case(mesh, result)
    nodes, _, elements, _, _ = viz.parse_post_msh(mesh, 0.3)
    values = {element: np.array([[1.0], [3.0], [5.0], [7.0]]) for element, _ in elements}
    projected = section_gauss_values(elements, values)
    assert set(projected) == set(nodes)
    assert all(value == pytest.approx([4.0]) for value in projected.values())


def test_parse_mesh_recovers_nodes_without_coordinates_and_splits_quadrilateral(tmp_path):
    mesh_path = tmp_path / "quadrilateral.post.msh"
    mesh_path.write_text(
        'MESH "Quad" dimension 2 ElemType Quadrilateral Nnode 4\n'
        "Elements\n"
        "20 1 2 3 4 1\n"
        "End Elements\n",
        encoding="utf-8",
    )

    all_nodes, triangles, surface_elements, line_meshes, block_nodes = viz.parse_post_msh(mesh_path)

    assert all_nodes == {}
    assert triangles == [(1, 2, 3), (1, 3, 4)]
    assert surface_elements == [(20, [1, 2, 3, 4])]
    assert line_meshes == []
    assert block_nodes == {"Quad": {1, 2, 3, 4}}


@pytest.mark.parametrize("nnode,order", [(3, 3), (6, 4)])
def test_kratos_high_order_triangles_are_recovered_from_unreferenced_nodes(tmp_path, nnode, order):
    from kratos_visualization_tools.gid.models import triangle_lattice

    # Kratos writes T10/T15 as GiD T3/T6; the other nodes are only in Coordinates (rounded).
    corners = np.array([[1.0, 2.0], [4.0, 2.5], [1.5, 5.0]])
    lattice = triangle_lattice(order)
    ids = [101 + 7 * k for k in range(len(lattice))]
    coordinates = "".join(
        f"{node} {x:.6g} {y:.6g} 0\n"
        for node, (i, j) in zip(ids, lattice)
        for x, y in [corners[0] + i / order * (corners[1] - corners[0]) + j / order * (corners[2] - corners[0])]
    ) + "999 9 9 0\n"
    written = ids[:3] + ([ids[k] for k in (4, 7, 10)] if nnode == 6 else [])
    mesh_path = tmp_path / "high_order.post.msh"
    mesh_path.write_text(
        f'MESH "Kratos_Triangle2D{len(lattice)}_Mesh_1" dimension 2 ElemType Triangle Nnode {nnode}\n'
        f"Coordinates\n{coordinates}End Coordinates\n"
        f"Elements\n41 {' '.join(map(str, written))} 2\nEnd Elements\n",
        encoding="utf-8",
    )

    nodes, triangles, elements, _, _ = viz.parse_post_msh(mesh_path)
    assert elements == [(41, ids)]
    assert len(triangles) == order ** 2
    assert {node for triangle in triangles for node in triangle} == set(ids)
    node_ids, id_to_pos, points = viz.build_node_arrays(nodes)
    tri = viz.triangulation_from_connectivity(triangles, id_to_pos, points[:, :2])
    values = points[:, 0] + 2 * points[:, 1]
    interpolator = viz.mtri.LinearTriInterpolator(tri, values)
    assert float(interpolator(2.0, 3.0)) == pytest.approx(8.0, abs=1e-4)


def test_nine_node_quadrilateral_uses_midside_and_center_values(tmp_path):
    mesh_path = tmp_path / "quadrilateral9.post.msh"
    mesh_path.write_text(
        'MESH "Quad" dimension 2 ElemType Quadrilateral Nnode 9\n'
        "Coordinates\n"
        "1 0 0 0\n2 2 0 0\n3 2 2 0\n4 0 2 0\n"
        "5 1 -0.5 0\n6 2 1 0\n7 1 2 0\n8 0 1 0\n9 1 1 0\n"
        "End Coordinates\n"
        "Elements\n20 1 2 3 4 5 6 7 8 9 1\nEnd Elements\n",
        encoding="utf-8",
    )

    nodes, triangles, elements, _, _ = viz.parse_post_msh(mesh_path)
    node_ids, id_to_pos, points = viz.build_node_arrays(nodes)
    tri = viz.triangulation_from_connectivity(triangles, id_to_pos, points[:, :2])
    assert elements == [(20, list(range(1, 10)))]
    assert len(triangles) == 8
    assert {node for triangle in triangles for node in triangle} == set(node_ids)

    values = np.array([10.0 if node == 9 else 6.0 if node == 5 else 0.0 for node in node_ids])
    interpolator = viz.mtri.LinearTriInterpolator(tri, values)
    assert float(interpolator(1.0, 1.0)) == pytest.approx(10.0)
    assert float(interpolator(0.5, -0.25)) == pytest.approx(3.0)
    assert np.ma.is_masked(interpolator(1.0, -0.75))

    _, profile, _ = viz.sample_profile_path_from_triangulation(
        tri, values, [(1.0, -0.5), (1.0, 2.0)], n_samples=6
    )
    assert profile[0] == pytest.approx(6.0)
    assert profile[3] == pytest.approx(10.0)

    image = tmp_path / "quad9.png"
    viz.render_plot_static(
        nodes, triangles, {node: np.array([values[i]]) for i, node in enumerate(node_ids)},
        "FIELD", 1, "Scalar", "magnitude", "trace", set(), image, None,
    )
    assert image.is_file()


def test_eight_node_quadrilateral_preserves_midsides_next_to_nine_node_element(tmp_path):
    mesh_path = tmp_path / "mixed_quads.post.msh"
    mesh_path.write_text(
        'MESH "Quad8" dimension 2 ElemType Quadrilateral Nnode 8\n'
        "Coordinates\n"
        "1 0 0 0\n2 2 0 0\n3 2 2 0\n4 0 2 0\n"
        "5 1 -0.5 0\n6 2 1 0\n7 1 2 0\n8 0 1 0\n"
        "10 4 0 0\n11 4 2 0\n12 3 0 0\n13 4 1 0\n"
        "14 3 2 0\n15 3 1 0\n"
        "End Coordinates\n"
        "Elements\n20 1 2 3 4 5 6 7 8 1\nEnd Elements\n"
        'MESH "Quad9" dimension 2 ElemType Quadrilateral Nnode 9\n'
        "Elements\n21 2 10 11 3 12 13 14 6 15 1\nEnd Elements\n",
        encoding="utf-8",
    )

    nodes, triangles, elements, _, _ = viz.parse_post_msh(mesh_path)
    node_ids, id_to_pos, points = viz.build_node_arrays(nodes)
    tri = viz.triangulation_from_connectivity(triangles, id_to_pos, points[:, :2])
    assert elements == [
        (20, list(range(1, 9))),
        (21, [2, 10, 11, 3, 12, 13, 14, 6, 15]),
    ]
    assert len(triangles) == 14
    for shared_edge in ({2, 6}, {3, 6}):
        assert sum(shared_edge <= set(triangle) for triangle in triangles) == 2

    values = np.array([6.0 if node == 5 else 0.0 for node in node_ids])
    interpolator = viz.mtri.LinearTriInterpolator(tri, values)
    assert float(interpolator(0.5, -0.25)) == pytest.approx(3.0)
    assert np.ma.is_masked(interpolator(1.0, -0.75))
    _, profile, _ = viz.sample_profile_path_from_triangulation(
        tri, values, [(0.0, 0.0), (1.0, -0.5)], n_samples=3
    )
    assert profile == pytest.approx([0.0, 3.0, 6.0])

    image = tmp_path / "mixed_quads.png"
    viz.render_plot_static(
        nodes, triangles, {node: np.array([values[i]]) for i, node in enumerate(node_ids)},
        "FIELD", 1, "Scalar", "magnitude", "trace", set(), image, None,
    )
    assert image.is_file()


def test_resolve_active_nodes_handles_empty_and_comma_separated_selection():
    mesh_block_nodes = {
        "Surface": {1, 2, 3},
        "Profile": {3, 4},
    }

    assert viz.resolve_active_nodes(mesh_block_nodes, None) is None
    assert viz.resolve_active_nodes(mesh_block_nodes, "  ,  ") is None
    assert viz.resolve_active_nodes(mesh_block_nodes, " Surface, Profile ") == {1, 2, 3, 4}


def test_resolve_active_nodes_reports_unknown_names_and_available_blocks():
    mesh_block_nodes = {
        "Surface": {1, 2, 3},
        "Profile": {3, 4},
    }

    with pytest.raises(ValueError, match=r"Unknown --active submodelpart\(s\): Missing"):
        viz.resolve_active_nodes(mesh_block_nodes, "Surface, Missing")

    many_blocks = {f"Block_{index:02d}": {index} for index in range(25)}
    with pytest.raises(ValueError, match=r"\+5 more"):
        viz.resolve_active_nodes(many_blocks, "Unknown")


def test_discover_solution_paths_finds_matching_pairs(tmp_path):
    write_mesh(tmp_path / "first.post.msh")
    write_results(tmp_path / "first.post.res")
    write_second_mesh(tmp_path / "second.post.msh")
    write_second_results(tmp_path / "second.post.res")

    assert viz.discover_solution_paths(tmp_path) == [
        ((tmp_path / "first.post.msh").resolve(), (tmp_path / "first.post.res").resolve()),
        ((tmp_path / "second.post.msh").resolve(), (tmp_path / "second.post.res").resolve()),
    ]


def test_discover_solution_paths_orders_numeric_stage_then_alpha(tmp_path):
    for name in (
        "10_eemdijk",
        "2_eemdijk",
        "case_stage10",
        "case_stage2",
        "zeta",
        "Alpha",
    ):
        (tmp_path / f"{name}.post.msh").touch()
        (tmp_path / f"{name}.post.res").touch()

    pairs = viz.discover_solution_paths(tmp_path)

    assert [path[0].stem for path in pairs] == [
        "2_eemdijk.post",
        "10_eemdijk.post",
        "case_stage2.post",
        "case_stage10.post",
        "Alpha.post",
        "zeta.post",
    ]


def test_profile_detection_and_mdpa_submodel_part_parsing(tmp_path):
    all_nodes = {
        1: (0.0, 0.0, 0.0),
        2: (0.0, 1.0, 0.0),
        3: (0.0, 3.0, 0.0),
        4: (2.0, 0.0, 0.0),
    }
    profile_nodes = viz.detect_profile_nodes(
        all_nodes,
        [("Profile", {1, 2, 3}, [])],
        profile_x=0.1,
        x_tol=0.2,
    )
    assert profile_nodes == {1, 2, 3}

    automatic_profile_nodes = viz.detect_profile_nodes(
        all_nodes,
        [("Profile", {1, 2, 3}, [])],
        profile_x=None,
        x_tol=0.2,
    )
    assert automatic_profile_nodes == {1, 2, 3}

    sliced_profile_nodes = viz.detect_profile_nodes(
        all_nodes,
        [],
        profile_x=2.0,
        x_tol=0.2,
    )
    assert sliced_profile_nodes == {4}

    mdpa_path = tmp_path / "model.mdpa"
    mdpa_path.write_text(
        "Begin SubModelPart active\n"
        "Begin SubModelPartNodes\n"
        "1\n2\n"
        "End SubModelPartNodes\n"
        "Begin SubModelPartElements\n"
        "10\n"
        "End SubModelPartElements\n"
        "Begin SubModelPartConditions\n"
        "20\n"
        "End SubModelPartConditions\n"
        "End SubModelPart\n",
        encoding="utf-8",
    )

    active = viz.parse_submodelpart_entities(mdpa_path, "active")
    assert active == viz.ActiveSubmodelPart("active", {1, 2}, {10, 20})


GAUSS_HEADER = (
    'GaussPoints "tri3" ElemType Triangle\n'
    "Number Of Gauss Points: 2\n"
    "End GaussPoints\n"
    'GaussPoints "lin2" ElemType Linear\n'
    "Number Of Gauss Points: 2\n"
    "End GaussPoints\n"
)


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize(
    "body",
    [
        # Empty and filled Gauss blocks are merged; the larger nodal block wins.
        'Result "S" "K" 1 Matrix OnGaussPoints "lin2"\nValues\nEnd Values\n'
        'Result "S" "K" 1 Matrix OnGaussPoints "tri3"\nValues\n'
        "  1 1.5 -0 3\n 2 5 6\n2 7 8 9\n 1e-3 2.5E2 -7\nEnd Values\n"
        'Result "U" "K" 1 Vector OnNodes\nValues\n1 1 2\nEnd Values\n'
        'Result "U" "K" 1.0 Scalar OnNodes\nComponentNames "U"\nValues\n1 3\n\n2 4\nEnd Values\n',
        # Irregular blocks use the line reader.
        'Result "S" "K" 1 Matrix OnGaussPoints "tri3"\nValues\n1 1 2\n3 4\n2 5 6\nEnd Values\n'
        'Result "U" "K" 1 Vector OnNodes\nValues\n1 1 2\n1 3 4\n2 5\n3\nbad 1\nEnd Values\n',
        # Missing End Values and duplicate Gauss entities use the line reader.
        'Result "S" "K" 1 Matrix OnGaussPoints "tri3"\nValues\n1 1\n2\n1 3\n4\nEnd Values\n'
        'Result "U" "K" 1 Vector OnNodes\nValues\n1 1 2\n',
    ],
)
def test_indexed_result_reader_matches_line_reader(tmp_path, body, newline):
    from kratos_visualization_tools.gid import parsing

    result_path = tmp_path / "fields.post.res"
    result_path.write_bytes(("GiD Post Results File 1.0\n" + GAUSS_HEADER + body).replace("\n", newline).encode())

    assert parsing.scan_result_headers(result_path) == parsing._scan_result_headers_by_lines(result_path)
    assert parsing.scan_gauss_point_counts(result_path) == parsing._scan_gauss_point_counts_by_lines(result_path)
    for target in (("S", 1, "OnGaussPoints"), ("U", 1, "OnNodes"), ("missing", 1, "OnNodes")):
        result_type, values = parsing.load_values(result_path, *target)
        expected_type, expected = parsing._load_values_by_lines(result_path, *target)
        assert result_type == expected_type
        assert list(values) == list(expected)
        for key, value in expected.items():
            assert values[key].shape == value.shape
            assert values[key].tobytes() == value.tobytes()


def test_result_index_is_refreshed_when_file_changes(tmp_path):
    result_path = tmp_path / "fields.post.res"
    result_path.write_text('Result "U" "K" 1 Scalar OnNodes\nValues\n1 3\nEnd Values\n', encoding="utf-8")
    assert viz.load_values(result_path, "U", 1, "OnNodes")[1][1].tolist() == [3.0]

    result_path.write_text('Result "U" "K" 1 Scalar OnNodes\nValues\n1 4\n2 5\nEnd Values\n', encoding="utf-8")
    values = viz.load_values(result_path, "U", 1, "OnNodes")[1]
    assert {key: value.tolist() for key, value in values.items()} == {1: [4.0], 2: [5.0]}
