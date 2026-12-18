import numpy as np
import pytest
from matplotlib.colors import SymLogNorm

import visualize_gid_results as viz
from kratos_visualization_tools.gid.drawing import color_normalization, draw_element_mesh, draw_wall_lines

from conftest import (
    write_mesh,
    write_results,
)


def test_symmetric_log_normalization_supports_signed_and_zero_values():
    norm = color_normalization("symlog", None, -100.0, 100.0)
    assert isinstance(norm, SymLogNorm)
    assert norm.linthresh == 1.0
    np.testing.assert_allclose(norm([-100.0, 0.0, 100.0]), [0.0, 0.5, 1.0])
    assert color_normalization("symlog", None, 0.0, 0.0).linthresh == 1.0


@pytest.mark.parametrize("threshold", [0.0, -1.0, float("nan"), float("inf"), "invalid"])
def test_symmetric_log_rejects_invalid_thresholds(threshold):
    with pytest.raises(ValueError, match="positive finite"):
        color_normalization("symlog", threshold, -1.0, 1.0)


def test_static_symmetric_log_uses_requested_threshold(tmp_path, monkeypatch):
    from matplotlib.axes import Axes

    mesh_path = tmp_path / "model.post.msh"
    write_mesh(mesh_path)
    nodes, triangles, _, _, _ = viz.parse_post_msh(mesh_path)
    norms = []
    original = Axes.tripcolor

    def capture_norm(axis, *args, **kwargs):
        norms.append(kwargs["norm"])
        return original(axis, *args, **kwargs)

    monkeypatch.setattr(Axes, "tripcolor", capture_norm)
    path = tmp_path / "symlog.png"
    viz.render_plot_static(
        nodes, triangles, {1: np.array([-100.0]), 2: np.array([0.0]), 3: np.array([100.0])},
        "PRESSURE", 1, "Scalar", "magnitude", "trace", set(), path, None,
        color_scale="symlog", color_linthresh=0.25,
    )
    assert path.is_file()
    assert isinstance(norms[0], SymLogNorm)
    assert norms[0].linthresh == 0.25
    np.testing.assert_allclose(norms[0]([-100.0, 0.0, 100.0]), [0.0, 0.5, 1.0])


def test_static_plot_uses_saved_view_limits(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    mesh = tmp_path / "model.post.msh"
    write_mesh(mesh)
    nodes, triangles, _, _, _ = viz.parse_post_msh(mesh)
    limits = []
    original = Figure.savefig

    def savefig(figure, *args, **kwargs):
        limits.append((figure.axes[0].get_xlim(), figure.axes[0].get_ylim()))
        return original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", savefig)
    viz.render_plot_static(
        nodes, triangles, {1: np.array([1.]), 2: np.array([2.]), 3: np.array([3.])},
        "PRESSURE", 1, "Scalar", "magnitude", "trace", set(), tmp_path / "view.png", None,
        xlim=(0.1, 0.9), ylim=(0.2, 0.8),
    )
    np.testing.assert_allclose(limits, [[[0.1, 0.9], [0.2, 0.8]]])


def test_wall_overlay_keeps_quadratic_order_and_separates_meshes():
    nodes = {
        101: (0.25, 0, 0), 102: (0.25, 1, 0), 103: (0.45, 0.5, 0),
        201: (0.75, 0, 0), 202: (0.75, 1, 0),
    }
    meshes = [
        ("Left", {101, 102, 103}, [(20, [101, 102, 103], 1)]),
        ("Right", {201, 202}, [(30, [201, 202], 1)]),
    ]
    fig, axis = viz.plt.subplots()
    try:
        line, = draw_wall_lines(axis, meshes, nodes)
        np.testing.assert_allclose(line.get_xydata(), [
            [0.25, 0], [0.45, 0.5], [0.25, 1], [np.nan, np.nan],
            [0.75, 0], [0.75, 1], [np.nan, np.nan],
        ])
        assert line.get_color() == "black"
        assert line.get_linewidth() >= 2
        assert line.get_zorder() > 2
        with pytest.raises(ValueError, match="missing from the mesh"):
            draw_wall_lines(axis, meshes, {101: nodes[101]})
    finally:
        viz.plt.close(fig)


def test_static_wall_overlay_is_included_in_saved_image(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    mesh = tmp_path / "model.post.msh"
    write_mesh(mesh)
    nodes, triangles, _, lines, _ = viz.parse_post_msh(mesh)
    original = Figure.savefig
    captured = []

    def savefig(figure, *args, **kwargs):
        captured.append(figure.axes[0].lines[-1].get_xydata())
        return original(figure, *args, **kwargs)

    monkeypatch.setattr(Figure, "savefig", savefig)
    out = tmp_path / "walls.png"
    viz.render_plot_static(
        nodes, triangles, {1: np.array([1.]), 2: np.array([2.]), 3: np.array([3.])},
        "PRESSURE", 1, "Scalar", "magnitude", "trace", set(), out, None,
        show_walls=True, line_meshes=lines,
    )
    assert out.is_file()
    np.testing.assert_allclose(captured[0], [[0, 0], [0, 1], [np.nan, np.nan]])


def test_legacy_class_patch_reaches_all_rendering_imports(monkeypatch):
    from kratos_visualization_tools.gid import cli, comparison, plotting

    original = viz.ComparisonViewer
    replacement = object()
    with monkeypatch.context() as patch:
        patch.setattr(viz, "ComparisonViewer", replacement)
        assert cli.ComparisonViewer is replacement
        assert plotting.ComparisonViewer is replacement
        assert comparison.ComparisonViewer is replacement
    assert cli.ComparisonViewer is original
    assert plotting.ComparisonViewer is original


def test_render_plot_static_handles_scalar_vector_matrix_and_filters(tmp_path):
    mesh_path = tmp_path / "model.post.msh"
    result_path = tmp_path / "model.post.res"
    write_mesh(mesh_path)
    write_results(result_path)
    all_nodes, triangles, surface_elements, line_meshes, _ = viz.parse_post_msh(mesh_path)
    profile_nodes = {1, 3}

    _, scalar_values = viz.load_values(result_path, "PRESSURE", 2, "OnNodes")
    scalar_path = tmp_path / "scalar.png"
    viz.render_plot_static(
        all_nodes=all_nodes,
        triangles=triangles,
        values=scalar_values,
        result_name="PRESSURE",
        step=2,
        result_type="Scalar",
        component="magnitude",
        tensor_component_mode="trace",
        profile_nodes=profile_nodes,
        out_path=scalar_path,
        active_filter=None,
        show_isolines=True,
        show_profile=True,
    )
    assert scalar_path.is_file()

    vector_type, vector_values = viz.load_values(result_path, "DISPLACEMENT", 2, "OnNodes")
    vector_path = tmp_path / "vector.png"
    viz.render_plot_static(
        all_nodes, triangles, vector_values, "DISPLACEMENT", 2, vector_type,
        "magnitude", "trace", profile_nodes, vector_path, None,
    )
    assert vector_path.is_file()

    matrix_type, matrix_values = viz.load_values(result_path, "STRESS", 2, "OnGaussPoints")
    line_elements = [element for _, _, elements in line_meshes for element in elements]
    matrix_values = viz.project_element_to_nodes(
        matrix_values, surface_elements, line_elements
    )
    matrix_path = tmp_path / "matrix.png"
    viz.render_plot_static(
        all_nodes, triangles, matrix_values, "STRESS", 2, matrix_type,
        "magnitude", "trace", profile_nodes, matrix_path, None,
    )
    assert matrix_path.is_file()

    filtered_path = tmp_path / "filtered.png"
    viz.render_plot_static(
        all_nodes, triangles, scalar_values, "PRESSURE", 2, "Scalar",
        "magnitude", "trace", profile_nodes, filtered_path,
        viz.ActiveSubmodelPart("active", {1, 3}, set()),
    )
    assert filtered_path.is_file()


def test_render_plot_interactive_constructs_viewer_and_shows(monkeypatch):
    captured = {}

    class FakeViewer:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setattr(viz, "InteractiveViewer", FakeViewer)
    shown = []
    monkeypatch.setattr(viz.plt, "show", lambda: shown.append(True))

    viz.render_plot_interactive(
        headers=[],
        res_path=viz.Path("results.post.res"),
        all_nodes={},
        triangles=[],
        surface_elements=[],
        line_meshes=[],
        profile_nodes=set(),
        initial_result="PRESSURE",
        initial_step="latest",
        initial_location=None,
        profile_x=0.0,
        x_tol=0.35,
        initial_tensor_component="trace",
        active_filter=None,
        show_isolines=True,
        show_profile=True,
    )

    assert captured["initial_result"] == "PRESSURE"
    assert captured["show_isolines"]
    assert captured["show_profile"]
    assert shown == [True]


def test_draw_scalar_isolines_returns_solid_contours():
    figure, axis = viz.plt.subplots()
    try:
        points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
        tri = viz.mtri.Triangulation(points[:, 0], points[:, 1], np.array([[0, 1, 2]]))
        contours = viz.draw_scalar_isolines(axis, tri, np.array([0.0, 1.0, 2.0]), 0.0, 2.0)
        assert contours is not None
        assert all(style[1] is None for style in contours.get_linestyles())
    finally:
        viz.plt.close(figure)


def test_draw_scalar_isolines_skips_triangles_with_missing_values():
    figure, axis = viz.plt.subplots()
    try:
        points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        tri = viz.mtri.Triangulation(
            points[:, 0], points[:, 1], np.array([[0, 1, 2], [1, 3, 2]])
        )
        contours = viz.draw_scalar_isolines(
            axis, tri, np.array([0.0, 1.0, 2.0, np.nan]), 0.0, 2.0
        )
        assert contours is not None
    finally:
        viz.plt.close(figure)


def test_draw_triangulation_boundary_excludes_internal_edges():
    figure, axis = viz.plt.subplots()
    try:
        points = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        tri = viz.mtri.Triangulation(
            points[:, 0], points[:, 1], np.array([[0, 1, 2], [1, 3, 2]])
        )
        artists = viz.draw_triangulation_boundary(axis, tri)
        assert len(artists) == 4
        assert all(artist.get_color() == "dimgray" for artist in artists)
    finally:
        viz.plt.close(figure)


def test_element_mesh_outlines_mixed_elements_and_section_polygons():
    figure, axis = viz.plt.subplots()
    try:
        xy = np.column_stack((np.arange(1, 10), np.zeros(9)))
        positions = {node: node - 1 for node in range(1, 10)}
        elements = [(1, [1, 2, 3]), (2, [1, 2, 3, 4]),
                    (3, [1, 2, 3, 4, 5, 6]), (4, list(range(1, 10)))]
        line, = draw_element_mesh(axis, elements, positions, xy)
        expected = [1, 2, 3, 1, np.nan, 1, 2, 3, 4, 1, np.nan,
                    1, 4, 2, 5, 3, 6, 1, np.nan,
                    1, 5, 2, 6, 3, 7, 4, 8, 1, np.nan]
        np.testing.assert_equal(line.get_xdata(), expected)

        section_line, = draw_element_mesh(
            axis, [(5, [1, 2, 3, 4])], positions, xy, section=True
        )
        np.testing.assert_equal(section_line.get_xdata(), [1, 2, 3, 4, 1, np.nan])
    finally:
        viz.plt.close(figure)
