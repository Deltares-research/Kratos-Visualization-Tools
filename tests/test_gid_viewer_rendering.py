from types import SimpleNamespace

import numpy as np
import pytest

import visualize_gid_results as viz
from kratos_visualization_tools.gid.mesh_quality import element_quality, tetrahedron_quality
from kratos_visualization_tools.gid.models import ActiveSubmodelPart

from conftest import (
    close_viewer_figures,
    make_single_viewer,
    write_mesh,
    write_results,
)


def test_interactive_viewer_initializes_single_solution_options(tmp_path):
    mesh_path = tmp_path / "model.post.msh"
    result_path = tmp_path / "model.post.res"
    write_mesh(mesh_path)
    write_results(result_path)
    all_nodes, triangles, surface_elements, line_meshes, _ = viz.parse_post_msh(mesh_path)
    headers = viz.scan_result_headers(result_path)

    viewer = viz.InteractiveViewer(
        headers=headers,
        res_path=result_path,
        all_nodes=all_nodes,
        triangles=triangles,
        surface_elements=surface_elements + [(99, [1, 2, 3, 1])],
        line_meshes=line_meshes,
        profile_nodes={1, 3},
        initial_result="PRESSURE",
        initial_step="latest",
        initial_location=None,
        profile_x=0.0,
        x_tol=0.35,
        initial_tensor_component="trace",
        active_filter=None,
        show_isolines=True,
        show_profile=False,
        contour_levels=7,
    )
    try:
        assert viewer.current_result == "PRESSURE"
        assert viewer.show_isolines
        assert not viewer.show_profile
        assert viewer.contour_levels == 7
        assert viewer.ax1 is None
        assert viewer.gauss_points_by_id[99] == (0.25, 0.25)
    finally:
        close_viewer_figures(viewer)


def test_interactive_viewer_update_plot_refreshes_mesh(tmp_path):
    viewer = make_single_viewer(tmp_path, initial_location=None)
    try:
        viewer.update_plot()
        assert viewer.ax0.get_title() == "PRESSURE @ step 2"

        viewer.show_mesh = True
        viewer.update_plot()
        assert viewer.ax0.lines
    finally:
        close_viewer_figures(viewer)


def test_mesh_quality_matches_analyzer_for_triangles_and_q9():
    triangle = {1: (0, 0, 0), 2: (2, 0, 0), 3: (0, 2, 0)}
    metrics = element_quality(triangle, [1, 2, 3])
    assert metrics["Element size"] == pytest.approx(np.sqrt(2))
    assert metrics["Aspect ratio"] == pytest.approx(np.sqrt(2))
    assert metrics["Skewness"] == pytest.approx(1 - np.sqrt(3) / 2)
    assert metrics["Scaled Jacobian"] == pytest.approx(1)
    assert metrics["Minimum angle"] == pytest.approx(45)
    assert metrics["Maximum angle"] == pytest.approx(90)

    q9 = dict(enumerate([
        (0, 0, 0), (2, 0, 0), (2, 2, 0), (0, 2, 0),
        (1, 0, 0), (2, 1, 0), (1, 2, 0), (0, 1, 0), (1, 1, 0),
    ], start=1))
    assert element_quality(q9, list(q9))["Element size"] == pytest.approx(2)
    q9[9] = (1, 1.5, 0)
    assert element_quality(q9, list(q9))["Minimum angle"] < 45
    with pytest.raises(ValueError, match="missing nodes"):
        element_quality(triangle, [1, 2, 4])
    assert np.isnan(element_quality(triangle, [1, 2, 1])["Aspect ratio"])

    tetrahedron = {**triangle, 4: (0, 0, 2)}
    metrics = tetrahedron_quality(tetrahedron, [1, 2, 3, 4])
    assert metrics["Element size"] == pytest.approx((8 / 6) ** (1 / 3))
    assert metrics["Scaled Jacobian"] == pytest.approx(1)


def test_mesh_quality_display_uses_element_values_and_restores_result(tmp_path):
    viewer = make_single_viewer(
        tmp_path,
        all_nodes={1: (0, 0, 0), 2: (1, 0, 0), 3: (0, 1, 0),
                   4: (3, 0, 0), 5: (1, 2, 0)},
        triangles=[(1, 2, 3), (2, 4, 5)],
        surface_elements=[(1, [1, 2, 3]), (2, [2, 4, 5])],
    )
    try:
        viewer.show_mesh = True
        viewer.mesh_quality_metric = "Element size"
        viewer.update_plot()
        collection = viewer.ax0.collections[0]
        np.testing.assert_allclose(collection.get_array(), [np.sqrt(0.5), np.sqrt(2)])
        assert "median:" in viewer.colorbars[0].ax.get_ylabel()
        assert viewer.ax0.get_title() == "Mesh quality: Element size"
        viewer.active_filter = ActiveSubmodelPart("part", {1, 2, 3}, set())
        viewer.update_plot()
        np.testing.assert_allclose(viewer.ax0.collections[0].get_array(), [np.sqrt(0.5)])
        viewer.active_filter = None
        viewer.mesh_quality_metric = "Result field"
        viewer.update_plot()
        assert viewer.ax0.get_title() == "PRESSURE @ step 2"
        assert viewer.ax0.lines
    finally:
        close_viewer_figures(viewer)


def test_field_plot_masks_missing_results_instead_of_filling_them(tmp_path, monkeypatch):
    viewer = make_single_viewer(
        tmp_path, all_nodes={1: (0, 0, 0), 2: (1, 0, 0), 3: (0, 1, 0), 4: (1, 1, 0)},
        triangles=[(1, 2, 3), (2, 4, 3)])
    captured = []
    original = viewer.ax0.tripcolor

    def tripcolor(tri, values, **options):
        captured.append((tri, values.copy()))
        return original(tri, values, **options)

    monkeypatch.setattr(viewer.ax0, "tripcolor", tripcolor)
    try:
        scalar = np.array([np.nan, 0, 2, 3])
        viewer._render_field_plot(scalar, np.zeros(4), np.zeros(4), viewer.xy,
                                  "Scalar", np.ones(4, dtype=bool), False)
        assert len(captured) == 1
        np.testing.assert_array_equal(captured[0][0].mask, [True, False])
        assert np.isnan(captured[0][1][0])
        assert viewer.tri.mask is None
    finally:
        close_viewer_figures(viewer)


def test_quad8_mesh_and_deformation_draw_element_boundary(tmp_path):
    nodes = {
        1: (0, 0, 0), 2: (2, 0, 0), 3: (2, 2, 0), 4: (0, 2, 0),
        5: (1, -0.5, 0), 6: (2, 1, 0), 7: (1, 2, 0), 8: (0, 1, 0),
    }
    viewer = make_single_viewer(
        tmp_path, all_nodes=nodes, surface_elements=[(10, list(nodes))],
        triangles=[(1, 5, 8), (2, 6, 5), (3, 7, 6), (4, 8, 7),
                   (5, 6, 7), (5, 7, 8)],
        initial_result="DISPLACEMENT", initial_show_mesh=True,
        initial_show_deformation=True, initial_deformation_scale=2,
    )
    try:
        mesh = next(line for line in viewer.ax0.lines if line.get_color() == "black")
        deformed = next(line for line in viewer.ax0.lines if line.get_color() == "tab:red")
        expected = np.array([nodes[n][:2] for n in (1, 5, 2, 6, 3, 7, 4, 8, 1)])
        assert len(mesh.get_xdata()) == len(deformed.get_xdata()) == 10
        assert np.isnan(mesh.get_xdata()[-1]) and np.isnan(deformed.get_xdata()[-1])
        np.testing.assert_allclose(np.column_stack(mesh.get_data())[:9], expected)
        expected[0] += [6, 8]
        expected[2] += [0, 4]
        expected[-1] += [6, 8]
        np.testing.assert_allclose(np.column_stack(deformed.get_data())[:9], expected)
    finally:
        close_viewer_figures(viewer)


def test_interactive_viewer_update_plot_refreshes_gradient(tmp_path):
    viewer = make_single_viewer(tmp_path, initial_location=None)
    try:
        viewer.show_gradient = True
        viewer.update_plot()
        assert viewer.current_field_grad_x is not None
        assert viewer.current_field_grad_y is not None
    finally:
        close_viewer_figures(viewer)


def test_interactive_viewer_update_plot_shows_missing_result_error(tmp_path):
    viewer = make_single_viewer(tmp_path, initial_location=None)
    try:
        viewer.current_result = "MISSING_RESULT"
        viewer.update_plot()
        assert any("Error:" in text.get_text() for text in viewer.ax0.texts)
    finally:
        close_viewer_figures(viewer)


def test_interactive_viewer_gradient_without_triangulation_shows_error(tmp_path):
    viewer = make_single_viewer(tmp_path, triangles=[])
    try:
        viewer.show_gradient = True
        viewer.update_plot()
        assert viewer.ax0.axison is False
        assert any("Gradient visualization requires" in text.get_text() for text in viewer.ax0.texts)
    finally:
        close_viewer_figures(viewer)


def test_interactive_viewer_matrix_gradient_falls_back_to_tensor_magnitude(tmp_path):
    mesh_path = tmp_path / "model.post.msh"
    result_path = tmp_path / "matrix.post.res"
    write_mesh(mesh_path)
    result_path.write_text(
        'Result "STRESS" "Load" 1 Matrix OnNodes\n'
        "Values\n"
        "1 1.0 2.0 3.0 4.0 5.0 6.0\n"
        "2 2.0 3.0 4.0 5.0 6.0 7.0\n"
        "3 3.0 4.0 5.0 6.0 7.0 8.0\n"
        "End Values\n",
        encoding="utf-8",
    )
    all_nodes, triangles, surface_elements, line_meshes, _ = viz.parse_post_msh(mesh_path)
    headers = viz.scan_result_headers(result_path)
    viewer = viz.InteractiveViewer(
        headers=headers,
        res_path=result_path,
        all_nodes=all_nodes,
        triangles=triangles,
        surface_elements=surface_elements,
        line_meshes=line_meshes,
        profile_nodes=set(),
        initial_result="STRESS",
        initial_step="latest",
        initial_location="OnNodes",
        profile_x=0.0,
        x_tol=0.35,
        initial_tensor_component="trace",
        active_filter=viz.ActiveSubmodelPart("empty", set(), set()),
    )
    try:
        viewer.show_gradient = True
        viewer.update_plot()
        assert viewer.current_field_source_values is not None
        assert viewer.current_field_grad_magnitude is not None
    finally:
        close_viewer_figures(viewer)


def test_interactive_viewer_update_plot_handles_node_vector_and_matrix_fields(tmp_path):
    mesh_path = tmp_path / "model.post.msh"
    result_path = tmp_path / "node_fields.post.res"
    write_mesh(mesh_path)
    result_path.write_text(
        'Result "DISPLACEMENT" "Load" 1 Vector OnNodes\n'
        "Values\n"
        "1 1.0 2.0\n"
        "2 3.0 4.0\n"
        "3 5.0 6.0\n"
        "End Values\n"
        'Result "STRESS" "Load" 1 Matrix OnNodes\n'
        "Values\n"
        "1 1.0 2.0 3.0 4.0 5.0 6.0\n"
        "2 2.0 3.0 4.0 5.0 6.0 7.0\n"
        "3 3.0 4.0 5.0 6.0 7.0 8.0\n"
        "End Values\n",
        encoding="utf-8",
    )
    all_nodes, triangles, surface_elements, line_meshes, _ = viz.parse_post_msh(mesh_path)
    headers = viz.scan_result_headers(result_path)
    viewers = []
    try:
        for result_name in ("DISPLACEMENT", "STRESS"):
            viewer = viz.InteractiveViewer(
                headers=headers,
                res_path=result_path,
                all_nodes=all_nodes,
                triangles=triangles,
                surface_elements=surface_elements,
                line_meshes=line_meshes,
                profile_nodes=set(),
                initial_result=result_name,
                initial_step="latest",
                initial_location="OnNodes",
                profile_x=0.0,
                x_tol=0.35,
                initial_tensor_component="trace",
                active_filter=None,
            )
            assert viewer.current_location == "OnNodes"
            viewers.append(viewer)
    finally:
        for viewer in viewers:
            close_viewer_figures(viewer)


def test_interactive_viewer_update_plot_uses_discrete_profile_fallback(tmp_path):
    mesh_path = tmp_path / "model.post.msh"
    result_path = tmp_path / "profile_fields.post.res"
    write_mesh(mesh_path)
    result_path.write_text(
        'Result "PRESSURE" "Load" 1 Scalar OnNodes\n'
        "Values\n"
        "1 10.0\n"
        "2 11.0\n"
        "3 12.0\n"
        "End Values\n"
        'Result "DISPLACEMENT" "Load" 1 Vector OnNodes\n'
        "Values\n"
        "1 1.0 2.0\n"
        "2 3.0 4.0\n"
        "3 5.0 6.0\n"
        "End Values\n"
        'Result "STRESS" "Load" 1 Matrix OnNodes\n'
        "Values\n"
        "1 1.0 2.0 3.0 4.0 5.0 6.0\n"
        "2 2.0 3.0 4.0 5.0 6.0 7.0\n"
        "3 3.0 4.0 5.0 6.0 7.0 8.0\n"
        "End Values\n",
        encoding="utf-8",
    )
    all_nodes, _, surface_elements, line_meshes, _ = viz.parse_post_msh(mesh_path)
    headers = viz.scan_result_headers(result_path)
    viewers = []
    try:
        for result_name in ("PRESSURE", "DISPLACEMENT", "STRESS"):
            viewer = viz.InteractiveViewer(
                headers=headers,
                res_path=result_path,
                all_nodes=all_nodes,
                triangles=[],
                surface_elements=surface_elements,
                line_meshes=line_meshes,
                profile_nodes={1, 3},
                initial_result=result_name,
                initial_step="latest",
                initial_location="OnNodes",
                profile_x=0.0,
                x_tol=0.35,
                initial_tensor_component="trace",
                active_filter=viz.ActiveSubmodelPart("active", {1, 3}, set()),
                show_profile=True,
            )
            assert viewer.ax1 is not None
            assert viewer.profile_values is not None
            viewers.append(viewer)
    finally:
        for viewer in viewers:
            close_viewer_figures(viewer)


def test_interactive_viewer_update_plot_handles_gauss_point_types(tmp_path):
    mesh_path = tmp_path / "model.post.msh"
    result_path = tmp_path / "gauss.post.res"
    write_mesh(mesh_path)
    result_path.write_text(
        'Result "GP_VECTOR" "Load" 1 Vector OnGaussPoints "GP"\n'
        "Values\n"
        "10 1.0 2.0\n"
        "End Values\n"
        'Result "GP_MATRIX" "Load" 1 Matrix OnGaussPoints "GP"\n'
        "Values\n"
        "10 1.0 2.0 3.0 4.0 5.0 6.0\n"
        "End Values\n"
        'Result "GP_SCALAR" "Load" 1 Scalar OnGaussPoints "GP"\n'
        "Values\n"
        "10 7.0\n"
        "End Values\n",
        encoding="utf-8",
    )
    all_nodes, triangles, surface_elements, line_meshes, _ = viz.parse_post_msh(mesh_path)
    headers = viz.scan_result_headers(result_path)

    viewers = []
    try:
        for result_name in ("GP_VECTOR", "GP_MATRIX", "GP_SCALAR"):
            viewer = viz.InteractiveViewer(
                headers=headers,
                res_path=result_path,
                all_nodes=all_nodes,
                triangles=triangles,
                surface_elements=surface_elements,
                line_meshes=line_meshes,
                profile_nodes=set(),
                initial_result=result_name,
                initial_step="latest",
                initial_location="OnGaussPoints",
                profile_x=0.0,
                x_tol=0.35,
                initial_tensor_component="trace",
                active_filter=(
                    None
                    if result_name == "GP_SCALAR"
                    else viz.ActiveSubmodelPart("active", set(), {10})
                ),
            )
            assert viewer.current_location == "OnGaussPoints"
            if result_name == "GP_SCALAR":
                assert viewer.ax0.collections[0].get_array().size == len(all_nodes)
            viewers.append(viewer)
    finally:
        for viewer in viewers:
            close_viewer_figures(viewer)


def test_interactive_viewer_update_plot_renders_profile_with_active_filter(tmp_path):
    viewer = make_single_viewer(
        tmp_path,
        profile_nodes={1, 3},
        active_filter=viz.ActiveSubmodelPart("active", {1, 3}, {10}),
        show_isolines=True,
        show_profile=True,
    )
    try:
        assert viewer.ax1 is not None
        assert viewer.profile_y_data is not None
        assert viewer.profile_values is not None
        viewer.show_gradient = True
        viewer.profile_x = float("nan")
        viewer.update_plot()
        assert viewer.profile_y_data is not None
        assert viewer.profile_values is not None
    finally:
        close_viewer_figures(viewer)


def test_interactive_viewer_renders_deformed_mesh_with_typed_magnification(tmp_path):
    viewer = make_single_viewer(
        tmp_path,
        initial_result="DISPLACEMENT",
        initial_show_deformation=True,
        initial_deformation_scale=2.0,
    )
    try:
        legend_labels = [text.get_text() for text in viewer.ax0.get_legend().get_texts()]
        assert "Deformed mesh (x2)" in legend_labels

        viewer._open_deformation_scale_popup()
        viewer.deformation_textbox._observers.process("submit", "invalid")
        assert "positive finite number" in viewer.deformation_status_artist.get_text()
        viewer.deformation_textbox._observers.process("submit", "3.5")
        assert viewer.deformation_scale == 3.5
        assert viewer.show_deformation
    finally:
        close_viewer_figures(viewer)


def test_interactive_viewer_does_not_deform_reaction_results(tmp_path):
    result_path = tmp_path / "model.post.res"
    write_mesh(tmp_path / "model.post.msh")
    write_results(result_path)
    with result_path.open("a", encoding="utf-8") as result_file:
        result_file.write(
            'Result "REACTION" "Load" 1 Vector OnNodes\n'
            "Values\n"
            "1 3.0 4.0\n"
            "2 0.0 2.0\n"
            "3 1.0 1.0\n"
            "End Values\n"
        )

    all_nodes, triangles, surface_elements, line_meshes, _ = viz.parse_post_msh(
        tmp_path / "model.post.msh"
    )
    viewer = viz.InteractiveViewer(
        headers=viz.scan_result_headers(result_path),
        res_path=result_path,
        all_nodes=all_nodes,
        triangles=triangles,
        surface_elements=surface_elements,
        line_meshes=line_meshes,
        profile_nodes=set(),
        initial_result="REACTION",
        initial_step="latest",
        initial_location="OnNodes",
        profile_x=0.0,
        x_tol=0.35,
        initial_tensor_component="trace",
        active_filter=None,
        initial_show_deformation=True,
    )
    try:
        assert viewer._is_displacement_result() is False
        assert viewer.show_deformation is False
        viewer.on_key(SimpleNamespace(key="u"))
        assert viewer.show_deformation is False
        assert viewer.ax0.get_legend() is None

        viewer._open_deformation_scale_popup()
        viewer.deformation_textbox._observers.process("submit", "2")
        assert "requires a DISPLACEMENT" in viewer.deformation_status_artist.get_text()
    finally:
        close_viewer_figures(viewer)


def test_interactive_viewer_renders_profile_path(tmp_path):
    viewer = make_single_viewer(
        tmp_path,
        show_profile=True,
        profile_path=[(0.0, 0.0), (0.5, 0.0), (0.0, 0.5)],
    )
    try:
        assert viewer.ax1 is not None
        assert viewer.ax1.get_title() == "Profile path"
        assert viewer.profile_y_data is not None
        assert viewer.profile_values is not None
        assert viewer.profile_y_data[-1] == pytest.approx(0.5 + np.sqrt(0.5))
    finally:
        close_viewer_figures(viewer)
