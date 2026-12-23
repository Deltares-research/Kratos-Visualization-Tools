import numpy as np
import pytest

import visualize_gid_results as viz
from kratos_visualization_tools.gid.calculations import finite_result_triangulation, ordered_line_components, ordered_line_nodes, sample_scalar_at_points


def test_soil_sampling_handles_duplicate_interface_geometry_without_averaging_sides():
    tri = viz.mtri.Triangulation(
        [0, 1, 0, 0, 1, 0], [0, 0, 1, 0, 0, 1], [[0, 1, 2], [3, 4, 5]])
    scalar = np.array([0, 1, 2, 100, 101, 102])
    sampled = sample_scalar_at_points(tri, scalar, np.array([[0.25, 0.25], [0, 0], [2, 2]]))
    np.testing.assert_allclose(sampled, [0.75, 0, np.nan], equal_nan=True)


def test_missing_result_triangles_are_masked_without_mutating_mesh():
    tri = viz.mtri.Triangulation([0, 1, 0, 1], [0, 0, 1, 1], [[0, 1, 2], [1, 3, 2]])
    scalar = np.array([np.nan, 0, 2, 3])
    filtered = finite_result_triangulation(tri, scalar)
    np.testing.assert_array_equal(filtered.mask, [True, False])
    assert tri.mask is None
    assert finite_result_triangulation(tri, np.full(4, np.nan)) is None
    tri.set_mask([False, True])
    assert finite_result_triangulation(tri, scalar) is None


def test_geometric_profile_leaves_missing_result_region_empty():
    tri = viz.mtri.Triangulation([0, 1, 0, 1], [0, 0, 1, 1], [[0, 1, 2], [1, 3, 2]])
    _, values, points = viz.sample_profile_path_from_triangulation(
        tri, np.array([np.nan, 1, 2, 3]), [(0.2, 0.2), (0.8, 0.8)], n_samples=7)
    assert np.all(np.isnan(values[:3]))
    np.testing.assert_allclose(values[-3:], points[-3:, 0] + 2 * points[-3:, 1])


def test_wall_components_use_node_ids_and_include_midside_nodes():
    nodes = {1: (0, 0, 0), 2: (0, 1, 0), 3: (0, 0.5, 0),
             4: (0, 0, 0), 5: (0, 1, 0)}
    elements = [(20, [5, 4], 0), (10, [2, 1, 3], 0)]
    assert ordered_line_components(elements, nodes) == [[1, 3, 2], [4, 5]]
    assert ordered_line_components(list(reversed(elements)), nodes) == [[1, 3, 2], [4, 5]]


@pytest.mark.parametrize("elements,message", [
    ([(1, [1, 2], 0), (2, [2, 3], 0), (3, [2, 4], 0)], "unbranched"),
    ([(1, [1, 2], 0), (2, [3, 4], 0)], "unbranched"),
    ([(1, [1, 2], 0), (2, [2, 3], 0), (3, [3, 1], 0)], "unbranched"),
])
def test_wall_node_order_rejects_ambiguous_meshes(elements, message):
    nodes = {node: (0, node, 0) for node in range(1, 5)}
    with pytest.raises(ValueError, match=message):
        ordered_line_nodes(elements, nodes)


def test_cycle_sequence_wraps_and_falls_back():
    assert viz.cycle_sequence(("x", "y", "z"), "z") == "x"
    assert viz.cycle_sequence(("x", "y", "z"), "y", -1) == "x"
    assert viz.cycle_sequence(("x", "y", "z"), "missing") == "x"
    assert viz.cycle_sequence(("x", "y"), "x", 1) == "y"


def test_validate_component_accepts_supported_and_rejects_invalid():
    assert viz.validate_component("y", ("x", "y", "z"), "component") == "y"
    with pytest.raises(ValueError, match="Unsupported component 'w'"):
        viz.validate_component("w", ("x", "y"), "component")


def test_shared_scale_uses_values_from_both_solutions():
    assert viz.calculate_shared_scale(
        [np.array([1.0, np.nan]), np.array([-2.0, 4.0])]
    ) == (-2.0, 4.0)
    assert viz.calculate_shared_scale(
        [np.array([1.0, 2.0]), np.array([3.0, 4.0])], vmin=0.0, vmax=5.0
    ) == (0.0, 5.0)

    with pytest.raises(ValueError, match="minimum"):
        viz.calculate_shared_scale([np.array([1.0])], vmin=2.0, vmax=1.0)


def test_difference_interpolation_and_symmetric_scale():
    source_field = {
        "points": np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        "scalar": np.array([10.0, 20.0, 30.0]),
    }
    interpolated = viz.interpolate_scalar_field(
        source_field, np.array([[0.5, 0.5, 0.0], [0.0, 0.0, 0.0]])
    )

    np.testing.assert_allclose(interpolated, [20.0, 10.0])
    assert viz.calculate_symmetric_scale(np.array([-2.0, 5.0])) == (-5.0, 5.0)


def test_indexed_interpolation_matches_original_with_ties_and_missing_values():
    points = np.array([
        [0., 0.], [0., 0.], [1., 0.], [-1., 0.], [0., 1.], [0., -1.],
        [1., 1.], [-1., 1.], [1., -1.], [-1., -1.], [2., 2.], [3., 3.],
    ])
    values = np.array([3., 30., 5., 7., 11., 13., 17., 19., 23., 29., np.nan, 31.])
    targets = np.array([[0., 0.], [0.2, 0.3], [0., 2.], [8., 9.]])
    field = {"points": points, "scalar": values}
    filtered = points[np.isfinite(values)]
    finite_values = values[np.isfinite(values)]
    expected = []
    for point in targets:
        distances = np.sum((filtered - point) ** 2, axis=1)
        closest = int(np.argmin(distances))
        if distances[closest] < 1e-16:
            expected.append(finite_values[closest])
        else:
            indices = np.argpartition(distances, 7)[:8]
            weights = 1.0 / (distances[indices] + 1e-12)
            expected.append(np.sum(weights * finite_values[indices]) / np.sum(weights))
    np.testing.assert_allclose(viz.interpolate_scalar_field(field, targets), expected, rtol=1e-13)
    assert viz.interpolate_scalar_field(field, targets)[0] == 3.


def test_indexed_interpolation_handles_small_empty_and_invalid_inputs():
    targets = np.array([[0., 0.], [1., 0.]])
    field = {"points": np.array([[0., 0.], [2., 0.]]), "scalar": np.array([2., 4.])}
    np.testing.assert_allclose(viz.interpolate_scalar_field(field, targets), [2., 3.])
    np.testing.assert_array_equal(viz.interpolate_scalar_field(field, np.empty((0, 2))), [])
    field["scalar"][:] = np.nan
    assert np.isnan(viz.interpolate_scalar_field(field, targets)).all()
    field["scalar"][0] = 2.
    with pytest.raises(ValueError, match="coordinates must be finite"):
        viz.interpolate_scalar_field(field, np.array([[np.nan, 0.]]))
    with pytest.raises(ValueError, match="distances are too large"):
        viz.interpolate_scalar_field(
            {"points": np.array([[1e308, 0.]]), "scalar": np.array([1.])},
            np.array([[-1e308, 0.]]),
        )


def test_indexed_interpolation_preserves_neighbor_boundary_ties():
    points = np.array([
        [5., 0.], [-5., 0.], [0., 5.], [0., -5.], [3., 4.], [-3., 4.],
        [3., -4.], [-3., -4.], [4., 3.], [-4., 3.], [4., -3.], [-4., -3.],
    ])
    values = np.arange(len(points), dtype=float)
    selected = np.argpartition(np.sum(points**2, axis=1), 7)[:8]
    actual = viz.interpolate_scalar_field(
        {"points": points, "scalar": values}, np.array([[0., 0.]])
    )
    np.testing.assert_allclose(actual, [np.mean(values[selected])])


def test_indexed_interpolation_processes_multiple_batches():
    field = {"points": np.array([[0., 0.]]), "scalar": np.array([4.])}
    targets = np.zeros((65537, 2))
    np.testing.assert_array_equal(viz.interpolate_scalar_field(field, targets), np.full(len(targets), 4.))


def test_project_gauss_values_to_surface_and_line_nodes():
    projected = viz.project_element_to_nodes(
        {
            10: np.array([2.0, 4.0]),
            11: np.array([6.0, 8.0]),
            20: np.array([4.0, 6.0]),
            21: np.array([1.0, 2.0, 3.0]),
            22: np.array([8.0, 10.0]),
            23: np.array([10.0, 12.0]),
        },
        [
            (10, [1, 2, 3]),
            (11, [1, 2, 3]),
            (30, [4, 5]),
        ],
        [
            (30, [1], 1),
            (31, [1], 1),
            (20, [1, 3], 1),
            (21, [2, 3], 1),
            (22, [4, 5], 1),
            (23, [4, 5], 1),
        ],
    )

    np.testing.assert_allclose(projected[1], [4.0, 6.0])
    np.testing.assert_allclose(projected[2], [4.0, 6.0])
    np.testing.assert_allclose(projected[3], [4.0, 6.0])


@pytest.mark.parametrize("point_count", [1, 2, 3])
def test_three_node_line_gauss_projection_includes_midside(point_count):
    xi = np.polynomial.legendre.leggauss(point_count)[0]
    if point_count == 3:
        samples = xi ** 2 + 2 * xi - 1
        expected = [-2, 2, -1]
    elif point_count == 2:
        samples = 2 * xi + 1
        expected = [-1, 3, 1]
    else:
        samples = np.array([4.0])
        expected = [4, 4, 4]
    projected = viz.project_element_to_nodes(
        {20: np.column_stack((samples, 2 * samples))}, [], [(20, [1, 2, 3], 1)])
    assert set(projected) == {1, 2, 3}
    np.testing.assert_allclose([projected[node][0] for node in (1, 2, 3)], expected, atol=1e-14)
    np.testing.assert_allclose([projected[node][1] for node in (1, 2, 3)],
                               2 * np.array(expected), atol=1e-14)


@pytest.mark.parametrize("mixed_width", [False, True])
def test_three_node_line_projection_is_not_triangular_and_averages_shared_nodes(mixed_width):
    xi = np.polynomial.legendre.leggauss(3)[0]
    projected = viz.project_element_to_nodes(
        {10: np.array([[1, 2], [2, 4], [3, 6]]) if mixed_width else np.array([[1], [2], [3]]),
         20: (xi ** 2 + 2 * xi - 1)[:, None],
         21: (xi + 5)[:, None]},
        [(10, [10, 11, 12])], [(20, [1, 2, 3], 1), (21, [2, 4, 5], 1)])
    np.testing.assert_allclose([projected[node][0] for node in (1, 2, 3, 4, 5)],
                               [-2, 3, -1, 6, 5], atol=1e-14)
    np.testing.assert_allclose([projected[node][0] for node in (10, 11, 12)],
                               [0, 2, 4], atol=1e-14)


@pytest.mark.parametrize("mixed_width", [False, True])
def test_t6_three_point_projection_recovers_linear_fields_and_shared_nodes(mixed_width):
    # Standard triangle Gauss coordinates: (1/6,1/6), (2/3,1/6), (1/6,2/3).
    points = np.array([[1/6, 1/6], [2/3, 1/6], [1/6, 2/3]])
    samples = 2 + 6 * points[:, 0] - 3 * points[:, 1]
    components = np.column_stack((samples, -2 * samples))
    values = {10: components, 11: components + [4, -8]}
    elements = [(10, [1, 2, 3, 4, 5, 6]), (11, [2, 7, 8, 9, 10, 5])]
    if mixed_width:
        values[12] = np.array([[1.], [2.], [3.]])
        elements.append((12, [20, 21, 22]))
    projected = viz.project_element_to_nodes(values, elements, None)
    # Element 10: corners [2,8,-1], midsides [5,3.5,0.5].
    # Element 11: corners [6,12,3], midsides [9,7.5,4.5].
    expected = [2, 7, -1, 5, 4, 0.5, 12, 3, 9, 7.5]
    np.testing.assert_allclose([projected[node] for node in range(1, 11)],
                               np.column_stack((expected, -2 * np.array(expected))), atol=1e-14)


def test_t6_single_point_projection_keeps_constant_fallback():
    projected = viz.project_element_to_nodes(
        {10: np.array([[4., -2.]])}, [(10, [1, 2, 3, 4, 5, 6])], None)
    np.testing.assert_allclose(list(projected.values()), np.tile([4., -2.], (6, 1)))


@pytest.mark.parametrize("node_count,order", [(10, 3), (15, 4)])
def test_high_order_triangle_six_point_projection_recovers_quadratic_fields(node_count, order):
    from kratos_visualization_tools.gid.models import triangle_lattice

    field = lambda x, y: 1 + 2 * x - 3 * y + 4 * x * x - 5 * x * y + 6 * y * y
    a, b = 0.091576213509771, 0.816847572980459
    c, d = 0.445948490915965, 0.108103018168070
    points = np.array([[a, a], [b, a], [a, b], [c, c], [d, c], [c, d]])
    samples = field(points[:, 0], points[:, 1])[:, None]
    nodes = np.asarray(triangle_lattice(order)) / order
    expected = field(nodes[:, 0], nodes[:, 1])
    for values, elements in (({10: samples}, [(10, list(range(node_count)))]),
                             ({10: samples, 11: np.array([[1.0, 2.0]])},
                              [(10, list(range(node_count))), (11, [100, 101, 102])])):
        projected = viz.project_element_to_nodes(values, elements, None)
        np.testing.assert_allclose([projected[node][0] for node in range(node_count)], expected, atol=1e-12)


def test_gauss_point_blocks_are_grouped_and_extrapolated_to_linear_element_nodes(tmp_path):
    result_path = tmp_path / "gauss_point_fields.post.res"
    quad_offset = 1.0 / np.sqrt(3.0)
    result_path.write_text(
        'GaussPoints "tri3_gp" ElemType Triangle\n'
        "Number Of Gauss Points: 3\n"
        "Natural Coordinates: Given\n"
        "0.166667 0.166667\n"
        "0.666667 0.166667\n"
        "0.166667 0.666667\n"
        "End GaussPoints\n"
        'GaussPoints "quad4_gp" ElemType Quadrilateral\n'
        "Number Of Gauss Points: 4\n"
        "Natural Coordinates: Given\n"
        f"{-quad_offset} {-quad_offset}\n"
        f"{quad_offset} {-quad_offset}\n"
        f"{quad_offset} {quad_offset}\n"
        f"{-quad_offset} {quad_offset}\n"
        "End GaussPoints\n"
        'Result "LINEAR_FIELD" "Load" 1 Scalar OnGaussPoints "tri3_gp"\n'
        "Values\n"
        "10 0.5\n"
        "1.0\n"
        "1.5\n"
        "End Values\n"
        'Result "LINEAR_FIELD" "Load" 1 Scalar OnGaussPoints "quad4_gp"\n'
        "Values\n"
        f"20 {-quad_offset}\n"
        f"{quad_offset}\n"
        f"{quad_offset}\n"
        f"{-quad_offset}\n"
        "End Values\n",
        encoding="utf-8",
    )

    result_type, gauss_values = viz.load_values(
        result_path, "LINEAR_FIELD", 1, "OnGaussPoints"
    )
    assert result_type == "Scalar"
    np.testing.assert_allclose(gauss_values[10][:, 0], [0.5, 1.0, 1.5])
    np.testing.assert_allclose(
        gauss_values[20][:, 0], [-quad_offset, quad_offset, quad_offset, -quad_offset]
    )

    projected = viz.project_element_to_nodes(
        gauss_values, [(10, [1, 2, 3]), (20, [4, 5, 6, 7])], None
    )
    np.testing.assert_allclose(
        [projected[node_id][0] for node_id in (1, 2, 3)], [0, 1, 2], atol=1e-14
    )
    np.testing.assert_allclose(
        [projected[node_id][0] for node_id in (4, 5, 6, 7)],
        [-1, 1, 1, -1],
        atol=1e-14,
    )


def test_components_and_gradient_handle_supported_data():
    assert viz.vector_component(np.array([3.0, 4.0]), "magnitude") == 5.0
    assert viz.tensor_component(np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), "trace") == 6.0
    assert viz.field_scalar_value(np.array([1.0, 2.0]), "Vector", "y", "trace") == 2.0

    gradient = viz.finite_difference_gradient([2.0, 0.0, 1.0], [4.0, 0.0, 2.0])
    np.testing.assert_allclose(gradient, [2.0, 2.0, 2.0])

    with pytest.raises(ValueError, match="Unsupported component"):
        viz.vector_component(np.array([1.0]), "bad")


def test_tensor_component_maps_six_component_tensor():
    tensor = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])

    assert viz.tensor_component(tensor, "xx") == 1.0
    assert viz.tensor_component(tensor, "yy") == 2.0
    assert viz.tensor_component(tensor, "zz") == 3.0
    assert viz.tensor_component(tensor, "xy") == 4.0
    assert viz.tensor_component(tensor, "yx") == 4.0
    assert viz.tensor_component(tensor, "yz") == 5.0
    assert viz.tensor_component(tensor, "zy") == 5.0
    assert viz.tensor_component(tensor, "xz") == 6.0
    assert viz.tensor_component(tensor, "zx") == 6.0
    assert viz.tensor_component(tensor, "trace") == 6.0
    assert viz.tensor_component(tensor, "magnitude") == pytest.approx(np.linalg.norm(tensor))


def test_tensor_component_maps_flat_square_matrix_and_handles_invalid_input():
    matrix = np.arange(1.0, 10.0)

    assert viz.tensor_component(matrix, "xx") == 1.0
    assert viz.tensor_component(matrix, "xy") == 2.0
    assert viz.tensor_component(matrix, "yx") == 4.0
    assert viz.tensor_component(matrix, "yy") == 5.0
    assert viz.tensor_component(matrix, "zz") == 9.0
    assert viz.tensor_component(matrix, "trace") == 15.0

    assert np.isnan(viz.tensor_component(np.array([]), "xx"))
    with pytest.raises(ValueError, match="Unsupported tensor component"):
        viz.tensor_component(matrix, "bad")


def test_tensor_component_handles_short_flattened_arrays():
    three_values = np.array([1.0, 2.0, 3.0])
    assert viz.tensor_component(three_values, "xx") == 1.0
    assert viz.tensor_component(three_values, "xy") == 2.0
    assert viz.tensor_component(three_values, "yx") == 3.0
    assert np.isnan(viz.tensor_component(three_values, "yy"))
    assert viz.tensor_component(three_values, "zz") == 3.0
    assert viz.tensor_component(three_values, "trace") == 6.0

    two_values = np.array([4.0, 5.0])
    assert viz.tensor_component(two_values, "xx") == 4.0
    assert viz.tensor_component(two_values, "xy") == 5.0
    assert np.isnan(viz.tensor_component(two_values, "yx"))
    assert np.isnan(viz.tensor_component(two_values, "yy"))
    assert np.isnan(viz.tensor_component(two_values, "zz"))
    assert np.isnan(viz.tensor_component(two_values, "trace"))

    two_by_two = np.array([1.0, 2.0, 3.0, 4.0])
    assert viz.tensor_component(two_by_two, "zz") == 3.0
    assert viz.tensor_component(two_by_two, "trace") == 5.0


def test_compute_nodal_gradient_recovers_linear_field_gradient():
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    tri = viz.mtri.Triangulation(points[:, 0], points[:, 1], np.array([[0, 1, 2]]))
    nodal_scalar = 5.0 + 2.0 * points[:, 0] + 3.0 * points[:, 1]

    grad_x, grad_y = viz.compute_nodal_gradient(tri, nodal_scalar)

    np.testing.assert_allclose(grad_x, [2.0, 2.0, 2.0])
    np.testing.assert_allclose(grad_y, [3.0, 3.0, 3.0])


def test_compute_nodal_gradient_skips_invalid_and_degenerate_triangles():
    points = np.array([
        [0.0, 0.0], [1.0, 0.0], [0.0, 1.0],
        [2.0, 0.0], [3.0, 0.0], [4.0, 0.0],
    ])
    tri = viz.mtri.Triangulation(
        points[:, 0], points[:, 1], np.array([[0, 1, 2], [3, 4, 5]])
    )

    invalid_values = np.array([1.0, np.nan, 3.0, 1.0, 2.0, 3.0])
    grad_x, grad_y = viz.compute_nodal_gradient(tri, invalid_values)
    assert np.all(np.isnan(grad_x))
    assert np.all(np.isnan(grad_y))

    valid_values = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
    grad_x, grad_y = viz.compute_nodal_gradient(tri, valid_values)
    np.testing.assert_allclose(grad_x[:3], [1.0, 1.0, 1.0])
    np.testing.assert_allclose(grad_y[:3], [2.0, 2.0, 2.0])
    assert np.all(np.isnan(grad_x[3:]))
    assert np.all(np.isnan(grad_y[3:]))


def test_compute_nodal_gradient_returns_nan_without_triangles():
    nodal_scalar = np.array([1.0, 2.0, 3.0])

    grad_x, grad_y = viz.compute_nodal_gradient(None, nodal_scalar)

    assert np.all(np.isnan(grad_x))
    assert np.all(np.isnan(grad_y))


def test_set_profile_data_stores_arrays_and_computes_gradients():
    viewer = viz.InteractiveViewer.__new__(viz.InteractiveViewer)

    viewer._set_profile_data([0, 1, 2], [1, 3, 5], profile_x_current=0.25)

    np.testing.assert_array_equal(viewer.profile_y_data, [0.0, 1.0, 2.0])
    np.testing.assert_array_equal(viewer.profile_values, [1.0, 3.0, 5.0])
    np.testing.assert_array_equal(viewer.profile_gradients, [2.0, 2.0, 2.0])
    assert viewer.profile_x_current == 0.25


def test_parse_line_spec_accepts_line_points_and_line_samples():
    assert viz._parse_line_spec({
        "line_points": [[1, 2], [3, 4]],
        "line_samples": 5,
    }) == ((1.0, 2.0), (3.0, 4.0), 5)

    with pytest.raises(ValueError, match="line coordinates"):
        viz._parse_line_spec({})


def test_sample_line_values_idw_handles_exact_and_weighted_samples():
    nodes = {
        1: (0.0, 0.0, 0.0),
        2: (1.0, 0.0, 0.0),
        3: (0.0, 1.0, 0.0),
    }
    values = {1: 10.0, 2: 20.0, 3: 30.0}

    samples = viz._sample_line_values_idw(nodes, values, (0.0, 0.0), (0.5, 0.5), 2)

    assert samples[0][-1] == 10.0
    assert samples[1][-1] == pytest.approx(20.0)


def test_sample_vertical_profile_interpolates_values_inside_triangle():
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    tri = viz.mtri.Triangulation(points[:, 0], points[:, 1], np.array([[0, 1, 2]]))
    nodal_scalar = points[:, 0] + 2.0 * points[:, 1]

    ys, values = viz.sample_vertical_profile_from_triangulation(
        tri, nodal_scalar, profile_x=0.25, y_min=0.0, y_max=0.75, n_samples=4
    )

    np.testing.assert_allclose(ys, [0.0, 0.25, 0.5, 0.75])
    np.testing.assert_allclose(values, 0.25 + 2.0 * ys)


def test_sample_vertical_profile_returns_nan_outside_domain_and_for_invalid_data():
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    tri = viz.mtri.Triangulation(points[:, 0], points[:, 1], np.array([[0, 1, 2]]))

    _, outside_values = viz.sample_vertical_profile_from_triangulation(
        tri, np.array([0.0, 1.0, 2.0]), profile_x=2.0, y_min=0.0, y_max=1.0, n_samples=3
    )
    assert np.all(np.isnan(outside_values))

    _, invalid_values = viz.sample_vertical_profile_from_triangulation(
        tri, np.array([0.0, np.nan, 2.0]), profile_x=0.25, y_min=0.0, y_max=0.5, n_samples=3
    )
    assert np.all(np.isnan(invalid_values))

    non_square = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    assert viz.tensor_component(non_square, "trace") == 5.0


def test_parse_profile_path_accepts_segments_and_polylines():
    assert viz.parse_profile_path("0,0;1,0") == [(0.0, 0.0), (1.0, 0.0)]
    assert viz.parse_profile_path([[0, 0], [1, 0], [1, 1]]) == [
        (0.0, 0.0), (1.0, 0.0), (1.0, 1.0)
    ]
    with pytest.raises(ValueError, match="at least two"):
        viz.parse_profile_path("0,0")
    with pytest.raises(ValueError, match="formatted as x,y"):
        viz.parse_profile_path("0,0;invalid")


def test_sample_profile_path_interpolates_segment_and_polyline_values():
    points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    tri = viz.mtri.Triangulation(points[:, 0], points[:, 1], np.array([[0, 1, 2]]))
    nodal_scalar = points[:, 0] + 2.0 * points[:, 1]

    distance, values, sampled_points = viz.sample_profile_path_from_triangulation(
        tri, nodal_scalar, [(0.0, 0.0), (0.5, 0.0)], n_samples=3
    )

    np.testing.assert_allclose(distance, [0.0, 0.25, 0.5])
    np.testing.assert_allclose(sampled_points[:, 1], 0.0)
    np.testing.assert_allclose(values, distance)

    polyline_distance, _, polyline_points = viz.sample_profile_path_from_triangulation(
        tri, nodal_scalar, [(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)], n_samples=5
    )
    assert polyline_distance[-1] == pytest.approx(0.5 + np.sqrt(0.5))
    np.testing.assert_allclose(polyline_points[0], [0.0, 0.0])
    np.testing.assert_allclose(polyline_points[-1], [0.0, 0.5], atol=1e-12)


def test_batched_projection_matches_element_by_element_projection():
    from kratos_visualization_tools.gid import calculations

    rng = np.random.default_rng(3)
    values = {element: rng.normal(size=(3, 4)) for element in range(10, 30)}
    values.update({element: rng.normal(size=(4, 4)) for element in range(30, 35)})
    values.update({element: rng.normal(size=(2, 4)) for element in range(40, 45)})
    values[11] = rng.normal(size=4)
    values[12] = np.full((3, 4), -0.0)
    values[13] = np.full((3, 4), np.nan)
    surface = [(element, list(rng.choice(12, size=3, replace=False))) for element in range(10, 28)]
    surface += [(28, [20, 21, 22, 23, 24, 25]), (29, []), (99, [1, 2, 3])]
    surface += [(element, list(rng.choice(12, size=4, replace=False))) for element in range(30, 35)]
    surface += [(12, [30, 31, 32])]
    lines = [(element, [element, element + 1, 7], 1) for element in range(40, 45)] + [(41, [9], 1)]

    projected = calculations.project_element_to_nodes(values, surface, lines)
    expected = calculations._project_element_to_nodes_by_element(values, surface, lines)

    assert projected.keys() == expected.keys()
    for node, value in expected.items():
        assert projected[node].tobytes() == value.tobytes()
