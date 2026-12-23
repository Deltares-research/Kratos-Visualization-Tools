"""Real Qt integration tests; optional dependencies are not needed by other tests."""

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib.pyplot as plt
from matplotlib.colors import SymLogNorm
import numpy as np
import pytest

pytest.importorskip("PySide6")
from PySide6 import QtCore, QtWidgets
from PySide6.QtTest import QTest

from conftest import write_mesh, write_results, write_second_mesh, write_second_results, write_tetrahedral_case
from kratos_visualization_tools.gid.parsing import parse_post_msh, scan_result_headers
from kratos_visualization_tools.gid.qt_viewer import GidMainWindow, render_plot_gui


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def formula_storage(tmp_path, monkeypatch):
    settings_type = QtCore.QSettings
    settings_path = tmp_path / "formula_picker.ini"
    home = tmp_path / "home"

    class IsolatedSettings(settings_type):
        def __init__(self, *args):
            super().__init__(str(settings_path), settings_type.Format.IniFormat)

    monkeypatch.setattr(QtCore, "QSettings", IsolatedSettings)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: home))
    return home / "KratosVisualizationTools" / "formulas"


@pytest.fixture
def options(tmp_path):
    mesh, result = tmp_path / "model.post.msh", tmp_path / "model.post.res"
    write_mesh(mesh)
    write_results(result)
    nodes, triangles, elements, lines, _ = parse_post_msh(mesh)
    return dict(
        headers=scan_result_headers(result), res_path=result, all_nodes=nodes,
        triangles=triangles, surface_elements=elements, line_meshes=lines,
        profile_nodes={1, 3}, initial_result="PRESSURE", initial_step="latest",
        initial_location=None, profile_x=0.0, x_tol=0.35,
        initial_tensor_component="trace", active_filter=None,
    )


@pytest.fixture
def window(app, options):
    before = plt.get_fignums()
    window = GidMainWindow(**options)
    window.show()
    app.processEvents()
    assert plt.get_fignums() == before
    yield window
    window.close()
    app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_model_summary_popup_and_folder_switch(window, tmp_path):
    viewer = window.viewer
    mesh = tmp_path / "second.post.msh"
    result = tmp_path / "second.post.res"
    write_second_mesh(mesh)
    write_second_results(result)
    viewer.solution_paths = (
        (tmp_path / "model.post.msh", viewer.res_path), (mesh, result))
    window.sync_controls()
    assert str(tmp_path) not in window.windowTitle()
    assert viewer.res_path.name in window.windowTitle()
    window.summary_button.click()
    assert window.summary.isVisible() and window.summary.isReadOnly()
    text = window.summary.toPlainText()
    assert f"Mesh file: {tmp_path / 'model.post.msh'}" in text
    assert f"Results file: {viewer.res_path}" in text
    for line in ("Nodes: 3", "Elements: 2", "Surface elements: 1", "Line elements: 1",
                 "Result fields: 3", "DISPLACEMENT, PRESSURE, STRESS",
                 "Locations: OnGaussPoints, OnNodes", "Time steps: 2",
                 "Time range: 1 to 2"):
        assert line in text.splitlines()
    window.solution.setCurrentIndex(1)
    text = window.summary.toPlainText()
    assert f"Mesh file: {mesh}" in text
    assert f"Results file: {result}" in text
    assert "Elements: 1" in text.splitlines()
    assert "Line elements: 0" in text.splitlines()
    assert "Time steps: 1" in text.splitlines()
    assert "DISPLACEMENT, PRESSURE, TEMPERATURE" in text.splitlines()
    window.summary.close()
    window.summary_button.click()
    assert window.summary.isVisible()


def test_selectors_and_controls(window, app):
    labels = {button.text() for button in window.findChildren(QtWidgets.QPushButton)}
    assert {"Previous step", "Next step"} <= labels
    v = window.viewer
    assert window.step.count() == 2
    assert window.step.currentText() == "2"
    assert not window.component.isEnabled()
    assert not window.tensor.isEnabled()
    assert not window.scale.isEnabled()
    window.slider.setValue(0)
    assert v.get_current_step() == 1
    window.checks["show_mesh"].click()
    assert v.show_mesh
    window.checks["show_profile"].click()
    assert v.show_profile and v.ax1 is not None
    assert window.profile_export.isEnabled()
    window.checks["show_profile"].click()
    assert v.ax1 is None and not window.profile_export.isEnabled()
    window.result.setCurrentText("DISPLACEMENT")
    assert window.component.isEnabled()
    assert window.scale.isEnabled()
    window.component.setCurrentText("y")
    window.scale.setValue(2.5)
    window.checks["show_deformation"].click()
    assert v.current_component == "y" and v.deformation_scale == 2.5
    assert v.show_deformation
    window.result.setCurrentText("STRESS")
    assert window.tensor.isEnabled() and not window.component.isEnabled()
    assert not v.show_deformation
    assert window.location.currentText() == "OnGaussPoints"
    window.tensor.setCurrentText("xx")
    assert v.current_tensor_component == "xx"
    window.colormap.setCurrentText("plasma")
    window.levels.setValue(8)
    assert v.current_colormap == "plasma" and v.contour_levels == 8
    assert not window.checks["show_isoline_labels"].isEnabled()
    window.checks["show_isolines"].click()
    assert window.checks["show_isoline_labels"].isEnabled()
    app.processEvents()


def test_show_walls_overlays_geometry_without_results_or_profile(app, options):
    options["all_nodes"].update({101: (0.25, 0, 0), 102: (0.25, 1, 0), 103: (0.45, 0.5, 0)})
    options["line_meshes"] = [("Wall", {101, 102, 103}, [(20, [101, 102, 103], 1)])]
    window = GidMainWindow(**options)
    viewer = window.viewer
    try:
        assert np.isnan(viewer.current_field_source_values[viewer.id_to_pos[101]])
        assert not viewer.show_walls and not viewer.show_mesh and viewer.ax1 is None
        toggle = window.checks["show_walls"]
        toggle.click()
        line, = viewer.ax0.lines
        np.testing.assert_allclose(line.get_xydata(), [
            [0.25, 0], [0.45, 0.5], [0.25, 1], [np.nan, np.nan],
        ])
        assert line.get_color() == "black" and line.get_linewidth() >= 2
        assert line.get_zorder() > max(artist.get_zorder() for artist in viewer.ax0.collections)
        assert not viewer.show_profile and viewer.ax1 is None
        assert len(viewer.fig.axes) == 2  # Field and colorbar only.
        original_geometry = line.get_xydata().copy()
        for field in ("STRESS", "DISPLACEMENT"):
            window.result.setCurrentText(field)
            np.testing.assert_allclose(viewer.ax0.lines[-1].get_xydata(), original_geometry)
            assert viewer.ax1 is None
        window.checks["show_deformation"].click()
        window.scale.setValue(5.0)
        np.testing.assert_allclose(viewer.ax0.lines[-1].get_xydata(), original_geometry)
        window.wall.setCurrentIndex(1)
        assert viewer.show_profile
        np.testing.assert_allclose(viewer.ax0.lines[-1].get_xydata(), original_geometry)
        toggle.click()
        assert not viewer.show_walls and viewer.show_profile
        assert all(line.get_linewidth() < 2 for line in viewer.ax0.lines)
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_show_walls_uses_current_folder_mesh(window, tmp_path):
    viewer = window.viewer
    mesh, result = tmp_path / "other.post.msh", tmp_path / "other.post.res"
    write_second_mesh(mesh)
    write_second_results(result)
    viewer.solution_paths = ((tmp_path / "model.post.msh", viewer.res_path), (mesh, result))
    window.sync_controls()
    window.checks["show_walls"].click()
    assert viewer.ax0.lines
    window.solution.setCurrentIndex(1)
    assert viewer.show_walls and not viewer.ax0.lines
    assert not window.checks["show_walls"].isEnabled()
    window.solution.setCurrentIndex(0)
    assert viewer.ax0.lines and window.checks["show_walls"].isEnabled()


def test_custom_plot_title_replaces_entire_heading_and_can_be_cleared(window):
    viewer = window.viewer
    title = r"Combined indicator $H/\median(H)$"
    assert viewer.ax0.get_title() == "PRESSURE @ step 2"
    window.plot_title.setText(title)
    window.plot_title.returnPressed.emit()
    assert viewer.ax0.get_title() == title
    assert not viewer.ax0.title.get_parse_math()
    window.move_step(-1)
    assert viewer.ax0.get_title() == title
    window.result.setCurrentText("DISPLACEMENT")
    assert viewer.ax0.get_title() == title
    window.checks["show_mesh"].click()
    window.mesh_quality.setCurrentText("Element size")
    assert viewer.ax0.get_title() == title
    window.plot_title.clear()
    buttons = {button.text(): button for button in window.findChildren(QtWidgets.QPushButton)}
    buttons["Apply title"].click()
    assert viewer.ax0.get_title() == "Mesh quality: Element size"
    window.mesh_quality.setCurrentText("Result field")
    assert viewer.ax0.get_title() == "DISPLACEMENT @ step 2"


def test_saved_settings_reuse_zoom_for_another_case(window, app, tmp_path, monkeypatch):
    from kratos_visualization_tools.gid import cli

    window.step.setCurrentText("1")
    window.viewer.ax0.set_xlim(0.1, 0.9)
    window.viewer.ax0.set_ylim(0.2, 0.8)
    settings_path = window.viewer.save_current_settings(tmp_path / "view.json")
    settings = json.loads(settings_path.read_text())
    assert settings["xlim"] == [0.1, 0.9]
    assert settings["ylim"] == [0.2, 0.8]
    mesh, result = tmp_path / "other.post.msh", tmp_path / "other.post.res"
    write_second_mesh(mesh)
    write_second_results(result)
    monkeypatch.setattr(sys, "argv", ["gid", str(mesh), "--gui", "--settings", str(settings_path)])
    cli.main()
    restored = app._gid_windows[-1]
    try:
        assert restored.viewer.res_path == result
        assert restored.viewer.node_ids == [101, 102, 103]
        np.testing.assert_allclose(restored.viewer.ax0.get_xlim(), [0.1, 0.9])
        np.testing.assert_allclose(restored.viewer.ax0.get_ylim(), [0.2, 0.8])
        restored.result.setCurrentText("DISPLACEMENT")
        np.testing.assert_allclose(restored.viewer.ax0.get_xlim(), [0.1, 0.9])
        np.testing.assert_allclose(restored.viewer.ax0.get_ylim(), [0.2, 0.8])
    finally:
        restored.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_mesh_display_selector_switches_quality_and_back(window):
    assert not window.mesh_quality.isEnabled()
    quality_lines = window.checks["show_quality_mesh_lines"]
    assert quality_lines.isChecked() and not quality_lines.isEnabled()
    window.checks["show_mesh"].click()
    assert window.mesh_quality.isEnabled()
    assert not quality_lines.isEnabled()
    window.mesh_quality.setCurrentText("Element size")
    assert quality_lines.isEnabled()
    assert window.viewer.ax0.get_title() == "Mesh quality: Element size"
    assert "median:" in window.viewer.colorbars[0].ax.get_ylabel()
    collection = window.viewer.ax0.collections[0]
    np.testing.assert_allclose(collection.get_edgecolors(), [[0, 0, 0, 1]])
    values = collection.get_array().copy()
    quality_lines.click()
    collection = window.viewer.ax0.collections[0]
    assert len(collection.get_edgecolors()) == 0
    np.testing.assert_allclose(collection.get_array(), values)
    window.mesh_quality.setCurrentText("Skewness")
    assert window.viewer.ax0.get_title() == "Mesh quality: Skewness"
    assert len(window.viewer.ax0.collections[0].get_edgecolors()) == 0
    window.mesh_quality.setCurrentText("Result field")
    assert window.viewer.ax0.get_title() == "PRESSURE @ step 2"
    assert not quality_lines.isEnabled()
    assert window.viewer.show_mesh
    assert window.viewer.ax0.lines
    window.mesh_quality.setCurrentText("Skewness")
    assert not quality_lines.isChecked()
    quality_lines.click()
    np.testing.assert_allclose(window.viewer.ax0.collections[0].get_edgecolors(), [[0, 0, 0, 1]])


def test_tetrahedral_section_control_updates_plot_and_values(app, tmp_path, monkeypatch):
    mesh, result = tmp_path / "cube.post.msh", tmp_path / "cube.post.res"
    write_tetrahedral_case(mesh, result)
    nodes, triangles, elements, lines, _ = parse_post_msh(mesh)
    window = GidMainWindow(
        headers=scan_result_headers(result), res_path=result, all_nodes=nodes,
        triangles=triangles, surface_elements=elements, line_meshes=lines,
        profile_nodes=set(), initial_result="PRESSURE", initial_step="1",
        initial_location=None, profile_x=0.0, x_tol=0.35,
        initial_tensor_component="trace", active_filter=None)
    window.show()
    try:
        assert window.viewer.all_nodes.z == 0
        assert window.section_z.isVisible()
        for z in (0.5, 1.0, 0.3):
            window.section_z.setText(str(z))
            window.section_button.click()
            app.processEvents()
            viewer = window.viewer
            assert viewer.all_nodes.z == z
            assert f"z={z:g}" in viewer.ax0.get_title()
            _, _, values = viewer._load_plot_data()
            assert set(values) == set(viewer.all_nodes)
            for node, (x, y, _) in viewer.all_nodes.items():
                assert values[node][0] == pytest.approx(2 * x + 3 * y + 4 * z)
        window.summary_button.click()
        text = window.summary.toPlainText().splitlines()
        assert "Nodes: 8" in text
        assert "Elements: 6" in text
        assert "Tetrahedra: 6" in text
        assert "Displayed section: z=0.3" in text
        assert f"Section nodes: {len(viewer.all_nodes)}" in text
        assert f"Section elements: {len(viewer.surface_elements)}" in text
        window.select_step("1.5")
        _, values = window.viewer._load_cached_values("PRESSURE", 1.5, "OnNodes")
        assert all(value[0] >= 10 for value in values.values())
        errors = []
        monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                            lambda *args: errors.append(args[2]))
        window.section_z.setText("2")
        window.section_button.click()
        assert window.viewer.all_nodes.z == 0.3
        assert errors and "between" in errors[0]
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_tetrahedral_section_displays_original_element_quality(app, tmp_path):
    mesh, result = tmp_path / "cube.post.msh", tmp_path / "cube.post.res"
    write_tetrahedral_case(mesh, result)
    nodes, triangles, elements, lines, _ = parse_post_msh(mesh)
    window = GidMainWindow(
        headers=scan_result_headers(result), res_path=result, all_nodes=nodes,
        triangles=triangles, surface_elements=elements, line_meshes=lines,
        profile_nodes=set(), initial_result="PRESSURE", initial_step="1",
        initial_location=None, profile_x=0.5, x_tol=0.35,
        initial_tensor_component="trace", active_filter=None)
    try:
        window.checks["show_mesh"].click()
        window.mesh_quality.setCurrentText("Element size")
        window.section_z.setText("0.5")
        window.section_button.click()
        assert "original tetrahedra" in window.viewer.ax0.get_title()
        np.testing.assert_allclose(
            window.viewer.ax0.collections[0].get_array(), (1 / 6) ** (1 / 3))
        window.section_axis.setCurrentText("x")
        window.section_button.click()
        np.testing.assert_allclose(
            window.viewer.ax0.collections[0].get_array(), (1 / 6) ** (1 / 3))
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


@pytest.mark.parametrize("axis,plot_axes,gradient", [
    ("x", ("y", "z"), (3, 4)),
    ("y", ("x", "z"), (2, 4)),
    ("z", ("x", "y"), (2, 3)),
])
def test_section_axis_projects_geometry_vectors_and_gradient(app, tmp_path, axis, plot_axes, gradient):
    mesh, result = tmp_path / "cube.post.msh", tmp_path / "cube.post.res"
    write_tetrahedral_case(mesh, result)
    with result.open("a", encoding="utf-8") as file:
        file.write('Result "DISPLACEMENT" "Kratos" 1 Vector OnNodes\nValues\n')
        for node in range(1, 9):
            file.write(f"{node} 10 20 30\n")
        file.write("End Values\n")
    nodes, triangles, elements, lines, _ = parse_post_msh(mesh)
    window = GidMainWindow(
        headers=scan_result_headers(result), res_path=result, all_nodes=nodes,
        triangles=triangles, surface_elements=elements, line_meshes=lines,
        profile_nodes=set(), initial_result="PRESSURE", initial_step="1",
        initial_location=None, profile_x=0.5, x_tol=0.35,
        initial_tensor_component="trace", active_filter=None)
    window.show()
    try:
        window.section_axis.setCurrentText(axis)
        window.section_z.setText("0.3")
        window.section_button.click()
        v = window.viewer
        assert v.all_nodes.axis == axis
        assert (v.ax0.get_xlabel(), v.ax0.get_ylabel()) == plot_axes
        assert f"{axis}=0.3" in v.ax0.get_title()
        np.testing.assert_allclose(v.xy, v.pts[:, v.all_nodes.plot_axes])
        report = v._build_node_report(0.2, 0.4, v.node_ids[0], 0.0, 0.0, 0.0)
        assert f"Mouse click: {plot_axes[0]}=0.2, {plot_axes[1]}=0.4" in report
        window.checks["show_profile"].click()
        from kratos_visualization_tools.gid.profile_bundle import save_profile_bundle
        config = json.loads(save_profile_bundle(v, tmp_path).read_text())
        assert config["metadata"]["coordinate"] == plot_axes[1]
        assert config["metadata"]["section_axis"] == axis
        assert config["figures"][0]["ylabel"] == plot_axes[1]
        window.checks["show_profile"].click()
        window.checks["show_gradient"].click()
        np.testing.assert_allclose(v.current_field_grad_x, gradient[0], atol=1e-10)
        np.testing.assert_allclose(v.current_field_grad_y, gradient[1], atol=1e-10)
        export = tmp_path / "gradient.csv"
        v.export_current_field_data(export, strict=True)
        import csv
        with export.open(newline="") as file:
            rows = list(csv.DictReader(file))
        assert f"gradient_{plot_axes[0]}" in rows[0]
        assert f"gradient_{plot_axes[1]}" in rows[0]
        assert all(float(row[axis]) == pytest.approx(0.3) for row in rows)
        window.checks["show_gradient"].click()
        window.result.setCurrentText("DISPLACEMENT")
        _, result_type, values = v._load_plot_data()
        _, _, _, u, w, _ = v._compute_plot_arrays(result_type, values)
        expected = [10, 20, 30]
        np.testing.assert_allclose(u, expected[v.all_nodes.plot_axes[0]])
        np.testing.assert_allclose(w, expected[v.all_nodes.plot_axes[1]])
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_section_axis_persists_when_switching_solutions(app, tmp_path):
    first_mesh, first_result = tmp_path / "first.post.msh", tmp_path / "first.post.res"
    second_mesh, second_result = tmp_path / "second.post.msh", tmp_path / "second.post.res"
    write_tetrahedral_case(first_mesh, first_result)
    write_tetrahedral_case(second_mesh, second_result)
    nodes, triangles, elements, lines, _ = parse_post_msh(first_mesh)
    window = GidMainWindow(
        headers=scan_result_headers(first_result), res_path=first_result, all_nodes=nodes,
        triangles=triangles, surface_elements=elements, line_meshes=lines,
        profile_nodes=set(), initial_result="PRESSURE", initial_step="1",
        initial_location=None, profile_x=0.5, x_tol=0.35,
        initial_tensor_component="trace", active_filter=None,
        solution_paths=[(first_mesh, first_result), (second_mesh, second_result)])
    window.show()
    try:
        window.section_axis.setCurrentText("x")
        window.section_z.setText("0.3")
        window.section_button.click()
        window.viewer._switch_solution(1)
        assert window.viewer.all_nodes.axis == "x"
        assert window.viewer.all_nodes.coordinate == 0.3
        assert (window.viewer.ax0.get_xlabel(), window.viewer.ax0.get_ylabel()) == ("y", "z")
        np.testing.assert_allclose(window.viewer.xy, window.viewer.pts[:, (1, 2)])
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_calculated_field_popup_profile_and_settings(window, tmp_path):
    from kratos_visualization_tools.gid.qt_viewer import CalculatedFieldDialog
    from kratos_visualization_tools.gid.profile_bundle import save_profile_bundle

    dialog = CalculatedFieldDialog(window)
    name = "Combined indicator max(H/median H, C/median C)"
    original_results = window.viewer.res_path.read_bytes()
    dialog.name.setCurrentText(name)
    dialog.input.setCurrentText("PRESSURE")
    dialog._insert_input()
    assert dialog.formula.toPlainText() == "PRESSURE"
    dialog.formula.setPlainText("max(abs(pressure * 2), 0)")
    dialog._apply()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    v = window.viewer
    assert v.current_result == name
    assert window.result.currentText() == name
    assert v.ax0.get_title() == f"{name} @ step 2"
    assert window.step.count() == 2
    raw = v._load_cached_values("PRESSURE", v.get_current_step(), "OnNodes")[1]
    computed = v._load_cached_values(name, v.get_current_step(), "OnNodes")[1]
    for node_id in raw:
        assert computed[node_id][0] == abs(raw[node_id][0] * 2)
    window.profile_x.setText("0")
    window.run_action(window.apply_profile)
    assert v.profile_values is not None and window.plotter_button.isEnabled()
    config = save_profile_bundle(v, tmp_path)
    assert json.loads(config.read_text())["metadata"]["formula"] == "max(abs(pressure * 2), 0)"
    settings = v.save_current_settings(tmp_path / "settings.json")
    assert json.loads(settings.read_text())["calculated_fields"] == v.calculated_fields
    assert v.res_path.read_bytes() == original_results


def test_calculated_field_sqrt_button_applies_formula(window):
    from kratos_visualization_tools.gid.qt_viewer import CalculatedFieldDialog

    dialog = CalculatedFieldDialog(window)
    dialog.name.setCurrentText("ROOT")
    buttons = {button.text(): button for button in dialog.findChildren(QtWidgets.QPushButton)}
    buttons["sqrt"].click()
    dialog.formula.insertPlainText("PRESSURE)")
    assert dialog.formula.toPlainText() == "sqrt(PRESSURE)"
    dialog._apply()
    assert window.viewer.calculated_fields["ROOT"] == "sqrt(PRESSURE)"
    values = window.viewer._load_cached_values("ROOT", window.viewer.get_current_step(), "OnNodes")[1]
    original = window.viewer._load_cached_values("PRESSURE", window.viewer.get_current_step(), "OnNodes")[1]
    for node_id in values:
        np.testing.assert_allclose(values[node_id], np.sqrt(original[node_id]))


def test_calculated_field_coordinate_inputs_follow_stage_mesh(window, tmp_path, monkeypatch):
    from kratos_visualization_tools.gid.qt_viewer import CalculatedFieldDialog

    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *args: warnings.append(args[2]))
    dialog = CalculatedFieldDialog(window)
    dialog.name.setCurrentText("COORDINATE_FIELD")
    for token in ("X", "Y"):
        dialog.input.setCurrentText(token)
        assert dialog.component.currentText() == "scalar"
        dialog._insert_input()
        if token == "X":
            dialog.formula.insertPlainText(" + 2 * ")
    assert dialog.formula.toPlainText() == "X + 2 * Y"
    dialog._apply()
    viewer = window.viewer
    assert viewer.current_result == "COORDINATE_FIELD"
    assert window.step.count() == 2
    second_mesh, second_result = tmp_path / "second.post.msh", tmp_path / "second.post.res"
    write_second_mesh(second_mesh)
    write_second_results(second_result)
    viewer.solution_paths = (
        (tmp_path / "model.post.msh", viewer.res_path), (second_mesh, second_result))
    window.sync_controls()
    window.solution.setCurrentIndex(1)
    assert viewer.res_path == second_result
    assert viewer.current_result == "COORDINATE_FIELD"
    values = viewer._load_cached_values("COORDINATE_FIELD", 1, "OnNodes")[1]
    np.testing.assert_allclose(
        [values[node_id][0] for node_id in viewer.node_ids],
        viewer.pts[:, 0] + 2 * viewer.pts[:, 1])
    assert not warnings


def test_calculated_field_popup_restores_applied_and_failed_drafts(window, monkeypatch):
    from kratos_visualization_tools.gid.qt_viewer import CalculatedFieldDialog

    errors = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *args: errors.append(args[2]))
    dialog = CalculatedFieldDialog(window)
    dialog.name.setCurrentText("CUSTOM")
    dialog.formula.setPlainText("abs(PRESSURE)")
    dialog._apply()
    reopened = CalculatedFieldDialog(window)
    assert reopened.name.currentText() == "CUSTOM"
    assert reopened.formula.toPlainText() == "abs(PRESSURE)"
    reopened.formula.setPlainText("PRESSURE / 0")
    reopened._apply()
    assert errors and "Division by zero" in errors[0]
    reopened.reject()
    corrected = CalculatedFieldDialog(window)
    assert corrected.formula.toPlainText() == "PRESSURE / 0"
    assert window.viewer.calculated_fields == {"CUSTOM": "abs(PRESSURE)"}
    corrected.formula.setPlainText("PRESSURE * 3")
    corrected._apply()
    assert window.viewer.calculated_fields == {"CUSTOM": "PRESSURE * 3"}


def test_calculated_field_popup_retains_unapplied_text_and_can_copy_definition(window):
    from kratos_visualization_tools.gid.qt_viewer import CalculatedFieldDialog

    window.define_calculated_field("ORIGINAL", "PRESSURE * 2")
    dialog = CalculatedFieldDialog(window)
    assert dialog.name.currentText() == "ORIGINAL"
    assert dialog.formula.toPlainText() == "PRESSURE * 2"
    dialog.name.setCurrentText("COPY")
    assert dialog.formula.toPlainText() == "PRESSURE * 2"
    dialog.formula.setPlainText("PRESSURE +")
    dialog.close()
    reopened = CalculatedFieldDialog(window)
    assert reopened.name.currentText() == "COPY"
    assert reopened.formula.toPlainText() == "PRESSURE +"
    reopened.name.setCurrentText("ORIGINAL")
    assert reopened.formula.toPlainText() == "PRESSURE * 2"
    reopened.reject()


def test_calculated_field_json_round_trip_and_apply(window, tmp_path, monkeypatch):
    from kratos_visualization_tools.gid.qt_viewer import CalculatedFieldDialog

    name = "Combined indicator max(H/median H, C/median C)"
    window.define_calculated_field(name, "PRESSURE * 2")
    dialog = CalculatedFieldDialog(window)
    formula = ("HESS_S = abs(PRESSURE)\n"
               "WALL_C = 1/(X+Y+0.25)\n"
               "IND = max(HESS_S/median(HESS_S), WALL_C/median(WALL_C))")
    assert isinstance(dialog.formula, QtWidgets.QPlainTextEdit)
    dialog.formula.setPlainText(formula)
    path = tmp_path / "custom.json"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        lambda *args: (str(path), "JSON (*.json)"))
    buttons = {button.text(): button for button in dialog.findChildren(QtWidgets.QPushButton)}
    buttons["Save formula..."].click()
    assert json.loads(path.read_text(encoding="utf-8")) == {
        "name": name, "formula": formula}
    dialog.name.setCurrentText("TEMP")
    dialog.formula.setPlainText("PRESSURE * 4")
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                        lambda *args: (str(path), "JSON (*.json)"))
    buttons["Load formula..."].click()
    assert dialog.name.currentText() == name
    assert dialog.formula.toPlainText() == formula
    assert window.viewer.calculated_fields[name] == "PRESSURE * 2"
    dialog._apply()
    viewer = window.viewer
    assert viewer.calculated_fields[name] == formula
    assert CalculatedFieldDialog(window).formula.toPlainText() == formula
    settings = viewer.save_current_settings(tmp_path / "settings.json")
    assert json.loads(settings.read_text())["calculated_fields"][name] == formula
    window.move_step(-1)
    step = viewer.get_current_step()
    pressure = viewer._load_cached_values("PRESSURE", step, "OnNodes")[1]
    hess = np.array([abs(pressure[node_id][0]) for node_id in viewer.node_ids])
    wall = 1 / (viewer.pts[:, 0] + viewer.pts[:, 1] + 0.25)
    expected = np.maximum(hess / np.median(hess), wall / np.median(wall))
    values = viewer._load_cached_values(name, step, "OnNodes")[1]
    np.testing.assert_allclose([values[node_id][0] for node_id in viewer.node_ids], expected)


@pytest.mark.parametrize("contents", [
    "{", "[]", '{"name": "  ", "formula": "PRESSURE"}',
    '{"name": 42, "formula": "PRESSURE"}',
    '{"name": "BAD\\nNAME", "formula": "PRESSURE"}',
    '{"name": "VALID", "formula": 42}', '{"name": "VALID", "formula": " "}',
])
def test_calculated_field_json_rejects_bad_files_without_losing_draft(
        window, tmp_path, monkeypatch, contents):
    from kratos_visualization_tools.gid.qt_viewer import CalculatedFieldDialog

    dialog = CalculatedFieldDialog(window)
    dialog.name.setCurrentText("DRAFT")
    dialog.formula.setPlainText("PRESSURE * 2")
    path = tmp_path / "bad.json"
    path.write_text(contents, encoding="utf-8")
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *args: warnings.append(args[2]))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                        lambda *args: (str(path), "JSON (*.json)"))
    dialog.load_formula()
    assert warnings
    assert (dialog.name.currentText(), dialog.formula.toPlainText()) == ("DRAFT", "PRESSURE * 2")
    assert not window.viewer.calculated_fields
    assert not dialog.settings.contains("last_formula_directory")


def test_calculated_field_json_cancel_and_file_errors_preserve_draft(window, tmp_path, monkeypatch):
    from kratos_visualization_tools.gid.qt_viewer import CalculatedFieldDialog

    dialog = CalculatedFieldDialog(window)
    dialog.name.setCurrentText("DRAFT")
    dialog.formula.setPlainText("PRESSURE +")
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *args: warnings.append(args[2]))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *args: ("", ""))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *args: ("", ""))
    dialog.save_formula()
    dialog.load_formula()
    assert not warnings
    assert (dialog.name.currentText(), dialog.formula.toPlainText()) == ("DRAFT", "PRESSURE +")
    missing = tmp_path / "missing" / "formula.json"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        lambda *args: (str(missing), ""))
    dialog.save_formula()
    assert "Could not save formula" in warnings[-1]
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                        lambda *args: (str(missing), ""))
    dialog.load_formula()
    assert "Could not load formula" in warnings[-1]
    assert (dialog.name.currentText(), dialog.formula.toPlainText()) == ("DRAFT", "PRESSURE +")
    assert not dialog.settings.contains("last_formula_directory")


@pytest.mark.parametrize("name, filename", [
    ("CUSTOM", "CUSTOM.json"),
    ("Combined indicator max(H/median H, C/median C)",
     "Combined_indicator_max_H_median_H_C_median_C.json"),
    ("../Indicator", "_Indicator.json"),
    ("CON", "_CON.json"),
    ("...", "formula.json"),
])
def test_calculated_field_save_suggests_name_and_json_extension(
        window, tmp_path, monkeypatch, formula_storage, name, filename):
    from kratos_visualization_tools.gid.qt_viewer import CalculatedFieldDialog

    dialog = CalculatedFieldDialog(window)
    dialog.name.setCurrentText(name)
    dialog.formula.setPlainText("PRESSURE * 2")
    suggested = []

    def choose_file(parent, title, filename, file_filter):
        suggested.append(filename)
        return str(tmp_path / "custom"), file_filter

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", choose_file)
    dialog.save_formula()
    assert suggested == [str(formula_storage / filename)]
    assert formula_storage.is_dir()
    assert json.loads((tmp_path / "custom.json").read_text(encoding="utf-8")) == {
        "name": name, "formula": "PRESSURE * 2"}


def test_calculated_field_formula_directory_is_shared_and_remembered(window, tmp_path, monkeypatch):
    from kratos_visualization_tools.gid.qt_viewer import CalculatedFieldDialog

    dialog = CalculatedFieldDialog(window)
    dialog.name.setCurrentText("CUSTOM")
    dialog.formula.setPlainText("PRESSURE * 2")
    saved = tmp_path / "saved"
    loaded = tmp_path / "loaded"
    saved.mkdir()
    loaded.mkdir()
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        lambda *args: (str(saved / "custom.json"), ""))
    dialog.save_formula()
    incoming = loaded / "incoming.json"
    incoming.write_text(json.dumps({"name": "LOADED", "formula": "PRESSURE * 3"}))
    directories = []
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getOpenFileName",
        lambda *args: (directories.append(args[2]) or str(incoming), ""))
    reopened = CalculatedFieldDialog(window)
    reopened.load_formula()
    assert directories == [str(saved)]
    assert reopened.formula.toPlainText() == "PRESSURE * 3"
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName",
        lambda *args: (directories.append(args[2]) or "", ""))
    CalculatedFieldDialog(window).save_formula()
    assert directories[-1] == str(loaded / "LOADED.json")


def test_calculated_field_load_defaults_to_home_when_last_folder_is_missing(
        window, tmp_path, monkeypatch, formula_storage):
    from kratos_visualization_tools.gid.qt_viewer import CalculatedFieldDialog

    dialog = CalculatedFieldDialog(window)
    missing = str(tmp_path / "removed")
    dialog.settings.setValue("last_formula_directory", missing)
    directories = []
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getOpenFileName",
        lambda *args: (directories.append(args[2]) or "", ""))
    dialog.load_formula()
    assert directories == [str(formula_storage)]
    assert formula_storage.is_dir()
    assert dialog.settings.value("last_formula_directory") == missing


@pytest.mark.parametrize("operation", ["save_formula", "load_formula"])
def test_calculated_field_reports_formula_directory_creation_errors(
        window, monkeypatch, formula_storage, operation):
    from kratos_visualization_tools.gid.qt_viewer import CalculatedFieldDialog

    formula_storage.parent.mkdir(parents=True)
    formula_storage.write_text("not a directory")
    dialog = CalculatedFieldDialog(window)
    dialog.name.setCurrentText("DRAFT")
    dialog.formula.setPlainText("PRESSURE")
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *args: warnings.append(args[2]))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        lambda *args: pytest.fail("Cannot browse an unusable formula directory"))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                        lambda *args: pytest.fail("Cannot browse an unusable formula directory"))
    getattr(dialog, operation)()
    assert len(warnings) == 1
    assert "Could not " in warnings[0]
    assert (dialog.name.currentText(), dialog.formula.toPlainText()) == ("DRAFT", "PRESSURE")


def test_calculated_field_reports_directory_settings_write_failure(window, tmp_path, monkeypatch):
    from kratos_visualization_tools.gid.qt_viewer import CalculatedFieldDialog

    dialog = CalculatedFieldDialog(window)
    dialog.name.setCurrentText("CUSTOM")
    dialog.formula.setPlainText("PRESSURE")
    path = tmp_path / "custom.json"
    warnings = []
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        lambda *args: (str(path), ""))
    monkeypatch.setattr(dialog.settings, "status", lambda: QtCore.QSettings.Status.AccessError)
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *args: warnings.append(args[2]))
    dialog.save_formula()
    assert json.loads(path.read_text()) == {"name": "CUSTOM", "formula": "PRESSURE"}
    assert len(warnings) == 1 and "Could not save the last used formula directory" in warnings[0]


@pytest.mark.parametrize("name", ["CUSTOM", "Combined indicator max(H/median H, C/median C)"])
def test_calculated_field_reload_edit_and_rejected_formula(app, options, tmp_path, monkeypatch, name):
    window = GidMainWindow(**options)
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *args: warnings.append(args[2]))
    try:
        assert window.run_action(lambda: window.define_calculated_field(name, "PRESSURE * 2"))
        expected = window.viewer._load_cached_values(name, 2, "OnNodes")[1]
        definitions = dict(window.viewer.calculated_fields)
        assert not window.run_action(lambda: window.define_calculated_field(name, "PRESSURE / 0"))
        assert window.viewer.calculated_fields == definitions
        assert "Division by zero" in warnings[0]
        formula = "A = PRESSURE * 3\nIND = A"
        assert window.run_action(lambda: window.define_calculated_field(name, formula))
        actual = window.viewer._load_cached_values(name, 2, "OnNodes")[1]
        for node_id in expected:
            assert actual[node_id][0] == expected[node_id][0] * 1.5
        settings = window.viewer.save_current_settings(tmp_path / "custom.json")
        from argparse import Namespace
        from kratos_visualization_tools.gid.config import apply_visualization_settings

        args = Namespace()
        apply_visualization_settings(args, json.loads(settings.read_text()))
        restored = GidMainWindow(**{
            **options, "initial_result": args.result,
            "calculated_fields": args.calculated_fields,
        })
        try:
            assert restored.viewer.current_result == name
            assert restored.viewer.ax0.get_title() == f"{name} @ step 2"
            values = restored.viewer._load_cached_values(name, 2, "OnNodes")[1]
            for node_id in actual:
                assert values[node_id][0] == actual[node_id][0]
        finally:
            restored.close()
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_calculated_field_survives_stage_and_step_changes(app, options, tmp_path, monkeypatch):
    second_mesh, second_result = tmp_path / "second.post.msh", tmp_path / "second.post.res"
    write_second_mesh(second_mesh)
    write_second_results(second_result)
    options["solution_paths"] = (
        (tmp_path / "model.post.msh", options["res_path"]), (second_mesh, second_result))
    window = GidMainWindow(**options)
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *args: warnings.append(args[2]))
    try:
        window.run_action(lambda: window.define_calculated_field("DOUBLE", "PRESSURE * 2"))
        window.run_action(lambda: window.move_step(1))
        assert window.viewer.current_result == "DOUBLE"
        assert window.viewer.res_path == second_result
        computed = window.viewer._load_cached_values("DOUBLE", 1, "OnNodes")[1]
        assert {node_id: array[0] for node_id, array in computed.items()} == {
            101: 40, 102: 42, 103: 44}
        window.run_action(lambda: window.move_step(-1))
        assert window.viewer.res_path == options["res_path"]
        assert window.viewer.get_current_step() == 2
        frames = window.viewer._build_animation_frames()
        assert frames == [(0, "DOUBLE", "1"), (0, "DOUBLE", "2"), (1, "DOUBLE", "1")]
        assert not warnings
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_calculated_field_projects_stress_and_computes_gradients(window):
    v = window.viewer
    window.run_action(lambda: window.define_calculated_field("STRESS_COPY", "stress.xx"))
    step = v.get_current_step()
    raw = v._load_cached_values("STRESS", step, "OnGaussPoints")[1]
    computed = v._load_cached_values("STRESS_COPY", step, "OnNodes")[1]
    from kratos_visualization_tools.gid.calculations import tensor_component

    for node_id in computed:
        assert computed[node_id][0] == tensor_component(raw[node_id], "xx")
    window.run_action(lambda: window.define_calculated_field("G", "grad_x(PRESSURE)"))
    assert v.current_result == "G"
    assert all(np.isfinite(array[0]) for array in v._load_cached_values("G", step, "OnNodes")[1].values())


def test_unavailable_calculated_field_stage_switch_rolls_back(app, options, tmp_path, monkeypatch):
    second_mesh, second_result = tmp_path / "second.post.msh", tmp_path / "second.post.res"
    write_second_mesh(second_mesh)
    write_second_results(second_result)
    options["solution_paths"] = (
        (tmp_path / "model.post.msh", options["res_path"]), (second_mesh, second_result))
    window = GidMainWindow(**options)
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *args: warnings.append(args[2]))
    try:
        assert window.run_action(lambda: window.define_calculated_field("COPY", "STRESS.xx"))
        window.solution.setCurrentIndex(1)
        assert window.viewer.res_path == options["res_path"]
        assert window.viewer.current_result == "COPY"
        assert window.solution.currentIndex() == 0
        assert warnings and "unavailable" in warnings[0]
        window.result.setCurrentText("PRESSURE")
        window.solution.setCurrentIndex(1)
        assert window.viewer.res_path == second_result
        assert "COPY" not in window.viewer.result_names
        assert window.viewer.calculated_fields == {"COPY": "STRESS.xx"}
        assert "COPY" in window.statusBar().currentMessage()
        window.solution.setCurrentIndex(0)
        assert "COPY" in window.viewer.result_names
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_control_panel_is_compact_with_long_result_names(window, app):
    window.result.addItem("A_VERY_LONG_RESULT_NAME_" * 8)
    app.processEvents()
    panel = window.findChild(QtWidgets.QScrollArea)
    assert panel.width() == 240
    assert panel.horizontalScrollBar().maximum() == 0
    assert window.viewer.canvas.width() > panel.width()
    quality_lines = window.checks["show_quality_mesh_lines"]
    assert quality_lines.width() >= quality_lines.minimumSizeHint().width()
    assert quality_lines.height() >= quality_lines.minimumSizeHint().height()


def test_apply_profile_shows_hidden_profile_in_folder_mode(app, options, tmp_path):
    options["solution_paths"] = (
        (tmp_path / "model.post.msh", options["res_path"]),)
    window = GidMainWindow(**options)
    try:
        assert not window.viewer.show_profile
        window.profile_x.setText("0.25")
        button = next(button for button in window.findChildren(QtWidgets.QPushButton)
                      if button.text() == "Apply profile")
        button.click()
        assert window.viewer.show_profile
        assert window.checks["show_profile"].isChecked()
        assert window.viewer.ax1 is not None
        assert window.viewer.profile_values is not None
        assert window.plotter_button.isEnabled()
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


@pytest.mark.parametrize("points,elements,coordinates,label", [
    ([(0, 0, 0), (0, 0.5, 0), (0, 1, 0)],
     [(31, [103, 102], 1), (30, [101, 102], 1)], [0, 0.5, 1], "y"),
    ([(0, 0, 0), (1, 1, 0), (0, 2, 0)],
     [(31, [103, 102], 1), (30, [101, 102], 1)],
     [0, np.sqrt(2), 2 * np.sqrt(2)], "distance_along_wall"),
    ([(0, 0, 0), (0, 0.5, 0), (0, 1, 0)],
     [(30, [103, 101, 102], 1)], [0, 0.5, 1], "y"),
])
def test_wall_profile_uses_exact_node_ids_and_exports(
        app, options, tmp_path, points, elements, coordinates, label):
    from kratos_visualization_tools.gid.profile_bundle import save_profile_bundle
    options["all_nodes"].update(dict(zip((101, 102, 103), points)))
    options["line_meshes"].append(("Wall", {101, 102, 103}, elements))
    with options["res_path"].open("a", encoding="utf-8") as file:
        for step, factor in ((1, 1), (2, 2)):
            file.write(f'Result "BENDING_MOMENT" "Load" {step} Vector OnNodes\nValues\n')
            file.write("1 0 0 0\n2 0 0 0\n3 0 0 0\n")
            file.write(f"101 0 0 {-5 * factor}\n102 0 0 0\n103 0 0 {7 * factor}\nEnd Values\n")
    options["headers"] = scan_result_headers(options["res_path"])
    options["initial_result"] = "BENDING_MOMENT"
    options["initial_component"] = "z"
    window = GidMainWindow(**options)
    try:
        window.wall.setCurrentIndex(2)
        v = window.viewer
        assert v.profile_wall == ("Wall", 0)
        assert v.show_profile and not window.profile_x.isEnabled()
        assert not window.checks["show_gradient"].isEnabled()
        np.testing.assert_allclose(v.profile_y_data, coordinates)
        np.testing.assert_allclose(v.profile_values, [-10, 0, 14])
        assert v.ax1.get_title() == "Wall: Wall"
        assert any(line.get_label() == "Wall: Wall" for line in v.ax0.lines)
        window.move_step(-1)
        np.testing.assert_allclose(v.profile_values, [-5, 0, 7])
        csv_path = tmp_path / "wall.csv"
        v.export_profile_data(csv_path, strict=True)
        assert csv_path.read_text().splitlines()[0] == f"{label}_coordinate,value,gradient"
        config = json.loads(save_profile_bundle(v, tmp_path).read_text())
        assert config["metadata"]["coordinate"] == label
        assert config["metadata"]["sampling"] == "selected wall node IDs"
        assert config["metadata"]["profile_wall"]["mesh"] == "Wall"
        assert config["metadata"]["profile_path"] is None
        window.wall.setCurrentIndex(0)
        assert v.profile_wall is None and window.profile_x.isEnabled()
        assert window.checks["show_gradient"].isEnabled()
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


@pytest.mark.parametrize("inclined", [False, True])
def test_two_walls_in_one_mesh_overlay_and_export_all_curves(app, options, tmp_path, inclined):
    import csv
    from kratos_visualization_tools.gid.profile_bundle import save_profile_bundle

    options["all_nodes"].update({
        101: (0, 0, 0), 102: (0, 0.5, 0), 103: (0, 1, 0),
        201: (1, 0, 0), 202: (2 if inclined else 1, 2, 0),
    })
    # Put the right wall first to verify numbering is spatial, not element order.
    options["line_meshes"].append(("Both walls", {101, 102, 103, 201, 202},
                                   [(40, [202, 201], 1), (31, [103, 102], 1),
                                    (30, [101, 102], 1)]))
    with options["res_path"].open("a", encoding="utf-8") as file:
        for step in (1, 2):
            file.write(f'Result "AXIAL_FORCE" "Load" {step} Scalar OnNodes\nValues\n')
            for node, value in ((1, 0), (2, 0), (3, 0), (101, -5),
                                (102, 0), (103, 7), (201, 8), (202, -9)):
                file.write(f"{node} {value * step}\n")
            file.write("End Values\n")
    options["headers"] = scan_result_headers(options["res_path"])
    options["initial_result"] = "AXIAL_FORCE"
    window = GidMainWindow(**options)
    try:
        window.wall.setCurrentIndex(2)
        v = window.viewer
        assert len(v.wall_profiles) == 2
        first, second = v.wall_profiles
        assert first[0] == "Both walls - Wall 1"
        assert second[0] == "Both walls - Wall 2"
        np.testing.assert_allclose(first[1], [0, 0.5, 1])
        np.testing.assert_allclose(second[1], [0, np.sqrt(5) if inclined else 2])
        np.testing.assert_allclose(first[2], [-10, 0, 14])
        np.testing.assert_allclose(second[2], [16, -18])
        curves = [line for line in v.ax1.lines if "Wall" in line.get_label()]
        highlights = [line for line in v.ax0.lines if "Wall" in line.get_label()]
        assert len(curves) == len(highlights) == 2
        assert curves[0].get_color() != curves[1].get_color()
        assert [line.get_color() for line in curves] == [line.get_color() for line in highlights]
        assert [text.get_text() for text in v.ax1.get_legend().get_texts()] == [first[0], second[0]]
        window.move_step(-1)
        np.testing.assert_allclose(v.wall_profiles[0][2], [-5, 0, 7])
        np.testing.assert_allclose(v.wall_profiles[1][2], [8, -9])
        csv_path = tmp_path / "both_walls.csv"
        v.export_profile_data(csv_path, strict=True)
        with csv_path.open(newline="") as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == 5
        assert [row["wall"] for row in rows] == [first[0]] * 3 + [second[0]] * 2
        np.testing.assert_allclose([float(row["value"]) for row in rows], [-5, 0, 7, 8, -9])
        coordinate = "distance_along_wall" if inclined else "y"
        assert f"{coordinate}_coordinate" in rows[0]
        config_path = save_profile_bundle(v, tmp_path)
        config = json.loads(config_path.read_text())
        assert config["metadata"]["coordinate"] == coordinate
        assert [series["label"] for series in config["figures"][0]["series"]] == [first[0], second[0]]
        with (config_path.parent / "profile.csv").open(newline="") as file:
            bundle_rows = list(csv.DictReader(file))
        assert [row["series"] for row in bundle_rows] == ["wall_1"] * 3 + ["wall_2"] * 2
        np.testing.assert_allclose([float(row["value"]) for row in bundle_rows], [-5, 0, 7, 8, -9])
        window.wall.setCurrentIndex(0)
        assert v.wall_profiles == []
        config = json.loads(save_profile_bundle(v, tmp_path).read_text())
        assert len(config["figures"][0]["series"]) == 1
        assert "profile_wall" not in config["metadata"]
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


@pytest.mark.parametrize("gauss", [False, True])
def test_all_line_meshes_option_overlays_separate_walls(app, options, tmp_path, gauss):
    import csv
    from kratos_visualization_tools.gid.profile_bundle import save_profile_bundle

    options["all_nodes"].update({101: (1, 0, 0), 103: (1, 1, 0)})
    options["line_meshes"] = [
        ("Left wall", {1, 3}, [(20, [1, 3], 1)]),
        ("Right wall", {101, 103}, [(30, [101, 103], 1)]),
    ]
    options["profile_path"] = ((0, 0), (0, 1))
    location = 'OnGaussPoints "GP"' if gauss else "OnNodes"
    with options["res_path"].open("a", encoding="utf-8") as file:
        for step in (1, 2):
            file.write(f'Result "SHEAR_FORCE" "Load" {step} Scalar {location}\nValues\n')
            data = ((10, 1000), (20, -5), (30, 7)) if gauss else (
                (1, -5), (2, 0), (3, 0), (101, 7), (103, -9))
            for node, value in data:
                file.write(f"{node} {value * step}\n")
            file.write("End Values\n")
    options["headers"] = scan_result_headers(options["res_path"])
    options["initial_result"] = "SHEAR_FORCE"
    window = GidMainWindow(**options)
    try:
        all_index = window.wall.findText("All line meshes (all walls)")
        assert all_index >= 0
        window.wall.setCurrentIndex(all_index)
        v = window.viewer
        assert v.profile_all_walls and v.profile_wall is None
        assert window.wall.currentText() == "All line meshes (all walls)"
        assert len(v.wall_profiles) == 2
        assert v.ax1.get_title() == "All walls"
        assert not window.profile_x.isEnabled() and not window.profile_path.isEnabled()
        assert not window.checks["show_gradient"].isEnabled()
        np.testing.assert_allclose(v.wall_profiles[0][2], [-10, -10] if gauss else [-10, 0])
        np.testing.assert_allclose(v.wall_profiles[1][2], [14, 14] if gauss else [14, -18])
        labels = [label for label, _, _ in v.wall_profiles]
        assert labels == ["Wall: Left wall [line mesh 1]", "Wall: Right wall [line mesh 2]"]
        window.move_step(-1)
        assert len(v.wall_profiles) == 2 and v.profile_all_walls
        np.testing.assert_allclose(v.wall_profiles[0][2], [-5, -5] if gauss else [-5, 0])
        np.testing.assert_allclose(v.wall_profiles[1][2], [7, 7] if gauss else [7, -9])
        csv_path = tmp_path / "separate_walls.csv"
        v.export_profile_data(csv_path, strict=True)
        with csv_path.open(newline="") as file:
            rows = list(csv.DictReader(file))
        assert [row["wall"] for row in rows] == [labels[0]] * 2 + [labels[1]] * 2
        config_path = save_profile_bundle(v, tmp_path)
        config = json.loads(config_path.read_text())
        assert config["metadata"]["profile_wall"] == {"selection": "all line meshes"}
        assert config["metadata"]["coordinate"] == "y"
        assert config["metadata"]["profile_path"] is None
        assert [series["label"] for series in config["figures"][0]["series"]] == labels
        window.wall.setCurrentIndex(2)
        assert not v.profile_all_walls and v.profile_wall == ("Right wall", 0)
        assert len(v.wall_profiles) == 1
        window.wall.setCurrentIndex(0)
        assert not v.profile_all_walls and v.profile_wall is None
        assert v.wall_profiles == [] and window.profile_path.isEnabled()
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


@pytest.mark.parametrize("point_count", [1, 2, 3])
def test_three_node_gauss_walls_overlay_midside_values_and_export(app, options, tmp_path, point_count):
    import csv
    from kratos_visualization_tools.gid.profile_bundle import save_profile_bundle

    options["all_nodes"].update({
        101: (0, 0, 0), 102: (0, 1, 0), 103: (0, 0.5, 0),
        201: (1, 0, 0), 202: (1, 1, 0), 203: (1, 0.5, 0),
    })
    options["line_meshes"] = [
        ("Left wall", {101, 102, 103}, [(20, [101, 102, 103], 1)]),
        ("Right wall", {201, 202, 203}, [(30, [201, 202, 203], 1)]),
    ]
    xi = np.polynomial.legendre.leggauss(point_count)[0]
    samples = xi ** 2 + 2 * xi - 1 if point_count == 3 else 2 * xi - 1
    expected = [-2, -1, 2] if point_count == 3 else [-3, -1, 1] if point_count == 2 else [-1, -1, -1]
    with options["res_path"].open("a", encoding="utf-8") as file:
        file.write(f'GaussPoints "wall_gp" ElemType Linear\nNumber Of Gauss Points: {point_count}\n'
                   'Natural Coordinates: Internal\nEnd GaussPoints\n')
        for step in (1, 2):
            file.write(f'Result "BENDING_MOMENT" "Load" {step} Vector OnGaussPoints "wall_gp"\nValues\n')
            for element, factor in ((20, 1), (30, -2)):
                for index, sample in enumerate(samples):
                    prefix = f"{element} " if index == 0 else ""
                    file.write(f"{prefix}0 0 {sample * step * factor:.17g}\n")
            file.write("End Values\n")
    options["headers"] = scan_result_headers(options["res_path"])
    options["initial_result"] = "BENDING_MOMENT"
    options["initial_component"] = "z"
    window = GidMainWindow(**options)
    try:
        window.wall.setCurrentIndex(window.wall.findText("All line meshes (all walls)"))
        v = window.viewer
        assert len(v.wall_profiles) == 2
        for index, (_, coordinates, values) in enumerate(v.wall_profiles):
            np.testing.assert_allclose(coordinates, [0, 0.5, 1])
            np.testing.assert_allclose(values, np.array(expected) * (2 if index == 0 else -4), atol=1e-14)
        window.move_step(-1)
        np.testing.assert_allclose(v.wall_profiles[0][2], expected, atol=1e-14)
        np.testing.assert_allclose(v.wall_profiles[1][2], -2 * np.array(expected), atol=1e-14)
        csv_path = tmp_path / "quadratic_walls.csv"
        v.export_profile_data(csv_path, strict=True)
        with csv_path.open(newline="") as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == 6
        np.testing.assert_allclose([float(row["value"]) for row in rows],
                                   list(expected) + list(-2 * np.array(expected)), atol=1e-14)
        bundle = save_profile_bundle(v, tmp_path)
        with (bundle.parent / "profile.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        assert len(rows) == 6
        assert [row["series"] for row in rows] == ["wall_1"] * 3 + ["wall_2"] * 3
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


@pytest.mark.parametrize("wall_values_present", [False, True])
def test_soil_field_along_both_walls_is_explicit_and_excludes_wall_gauss_values(
        app, options, tmp_path, wall_values_present):
    from kratos_visualization_tools.gid.profile_bundle import save_profile_bundle

    options["all_nodes"].update({
        4: (0, 0.5, 0), 101: (0.25, 0, 0), 102: (0.25, 0.5, 0), 103: (0.25, 0.25, 0)})
    options["line_meshes"] = [
        ("Left", {1, 3, 4}, [(20, [1, 3, 4], 1)]),
        ("Right", {101, 102, 103}, [(30, [101, 102, 103], 1)]),
    ]
    with options["res_path"].open("a", encoding="utf-8") as file:
        file.write('GaussPoints "soil_gp" ElemType Triangle\nNumber Of Gauss Points: 3\n'
                   'Natural Coordinates: Internal\nEnd GaussPoints\n'
                   'GaussPoints "wall_gp" ElemType Linear\nNumber Of Gauss Points: 1\n'
                   'Natural Coordinates: Internal\nEnd GaussPoints\n')
        for step in (1, 2):
            file.write(f'Result "ENGINEERING_STRAIN_TENSOR" "Load" {step} Matrix OnGaussPoints "soil_gp"\n'
                       f'Values\n10 {10.5 * step} 0 0 0 0 0\n{11 * step} 0 0 0 0 0\n'
                       f'{11.5 * step} 0 0 0 0 0\nEnd Values\n')
            file.write(f'Result "ENGINEERING_STRAIN_TENSOR" "Load" {step} Matrix OnGaussPoints "wall_gp"\nValues\n')
            if wall_values_present:
                file.write('20 1000 0 0 0 0 0\n30 2000 0 0 0 0 0\n')
            file.write('End Values\n')
    options["headers"] = scan_result_headers(options["res_path"])
    options["initial_result"] = "ENGINEERING_STRAIN_TENSOR"
    options["initial_tensor_component"] = "xx"
    window = GidMainWindow(**options)
    try:
        window.wall.setCurrentIndex(window.wall.findText("All line meshes (all walls)"))
        v = window.viewer
        assert not v.profile_sample_soil
        assert len(v.wall_profiles) == (2 if wall_values_present else 0)
        window.profile_values_source.setCurrentText("Soil field along walls")
        assert v.profile_sample_soil and len(v.wall_profiles) == 2
        np.testing.assert_allclose(v.wall_profiles[0][2], [20, 22, 24])
        np.testing.assert_allclose(v.wall_profiles[1][2], [20.5, 21.5, 22.5])
        assert all(label.startswith("Soil along") for label, _, _ in v.wall_profiles)
        assert window.profile_export.isEnabled() and window.plotter_button.isEnabled()
        window.move_step(-1)
        np.testing.assert_allclose(v.wall_profiles[0][2], [10, 11, 12])
        np.testing.assert_allclose(v.wall_profiles[1][2], [10.25, 10.75, 11.25])
        config = json.loads(save_profile_bundle(v, tmp_path).read_text())
        assert config["metadata"]["sampling"] == "soil field interpolated at wall coordinates"
        assert all(series["label"].startswith("Soil along") for series in config["figures"][0]["series"])
        window.profile_values_source.setCurrentText("Wall element values")
        assert not v.profile_sample_soil
        assert len(v.wall_profiles) == (2 if wall_values_present else 0)
        if wall_values_present:
            np.testing.assert_allclose(v.wall_profiles[0][2], [1000, 1000, 1000])
        else:
            assert "choose Soil field along walls" in v.ax1.texts[0].get_text()
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_wall_profiles_skip_missing_fields_and_restore_available_results(window):
    v = window.viewer
    window.wall.setCurrentIndex(1)
    assert len(v.wall_profiles) == 1
    window.result.setCurrentText("STRESS")
    assert v.current_result == "STRESS"
    assert v.wall_profiles == []
    assert v.profile_values is None
    assert not window.profile_export.isEnabled() and not window.plotter_button.isEnabled()
    assert "Skipped walls without results:" in window.statusBar().currentMessage()
    assert any("No wall results" in text.get_text() for text in v.ax1.texts)
    assert v.ax0.collections
    window.result.setCurrentText("PRESSURE")
    assert len(v.wall_profiles) == 1
    assert window.profile_export.isEnabled() and window.plotter_button.isEnabled()
    assert "Skipped walls" not in window.statusBar().currentMessage()


def test_all_walls_skips_unavailable_wall_but_keeps_valid_zero_values(window):
    v = window.viewer
    v.all_nodes.update({101: (1, 0, 0), 103: (1, 1, 0)})
    v.line_meshes.append(("Missing wall", {101, 103}, [(30, [101, 103], 1)]))
    with v.res_path.open("a", encoding="utf-8") as file:
        file.write('Result "ZERO_FORCE" "Load" 2 Scalar OnGaussPoints "GP"\n'
                   'Values\n20 0\nEnd Values\n')
    v.headers = scan_result_headers(v.res_path)
    v.result_names = sorted({header.name for header in v.headers})
    v.current_result = "ZERO_FORCE"
    v.current_location = "OnGaussPoints"
    window.sync_controls()
    window.wall.setCurrentIndex(window.wall.findText("All line meshes (all walls)"))
    assert len(v.wall_profiles) == 1
    np.testing.assert_allclose(v.wall_profiles[0][2], [0, 0])
    assert v.profile_values is not None
    assert len(v.profile_skipped_walls) == 1
    assert "Missing wall" in window.statusBar().currentMessage()
    assert len(v.ax1.get_legend().get_texts()) == 1


def test_wall_profile_keeps_missing_samples_as_gaps(window):
    v = window.viewer
    v.all_nodes.update({101: (0, 0, 0), 102: (0, 0.5, 0), 103: (0, 1, 0)})
    v.line_meshes.append(("Wall", {101, 102, 103},
                         [(30, [101, 102], 1), (31, [102, 103], 1)]))
    v.profile_wall = ("Wall", 0)
    v.show_profile = True
    v._ensure_plot_figure()
    v._render_profile_panel(None, "Scalar", {101: np.array([-5]), 103: np.array([7])},
                            None, None, False)
    np.testing.assert_allclose(v.profile_values, [-5, np.nan, 7], equal_nan=True)
    assert np.all(np.isnan(v.profile_gradients))


def test_wall_gauss_profile_excludes_soil_projection(window):
    v = window.viewer
    with v.res_path.open("a", encoding="utf-8") as file:
        file.write('Result "SHEAR_FORCE" "Load" 2 Scalar OnGaussPoints "GP"\n'
                   'Values\n10 100\n20 -4\nEnd Values\n')
    v.headers = scan_result_headers(v.res_path)
    v.result_names = sorted({header.name for header in v.headers})
    v.current_result = "SHEAR_FORCE"
    v.current_location = "OnGaussPoints"
    window.sync_controls()
    window.wall.setCurrentIndex(1)
    np.testing.assert_allclose(v.profile_values, [-4, -4])
    np.testing.assert_allclose(v.profile_y_data, [0, 1])


def test_unavailable_wall_reports_error_and_restores_stage(window, tmp_path, monkeypatch):
    errors = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *args: errors.append(args[2]))
    window.wall.setCurrentIndex(1)
    v = window.viewer
    result = tmp_path / "second.post.res"
    mesh = tmp_path / "second.post.msh"
    write_second_mesh(mesh)
    write_second_results(result)
    v.solution_paths = ((tmp_path / "model.post.msh", v.res_path), (mesh, result))
    window.sync_controls()
    window.solution.setCurrentIndex(1)
    assert errors and "wall is unavailable" in errors[-1]
    assert v.solution_index == 0
    assert v.profile_wall == ("Profile", 0)
    assert window.wall.currentIndex() == 1


def test_open_profile_in_plotter_saves_bundle_without_changing_gid(window, tmp_path, monkeypatch):
    window.checks["show_profile"].click()
    assert window.plotter_button.isEnabled()
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory",
                        lambda *args: str(tmp_path))
    launched = []
    monkeypatch.setattr(window, "launch_profile_plotter", lambda config: launched.append(config))
    before = window.viewer.canvas
    window.plotter_button.click()
    assert len(launched) == 1
    assert (launched[0].parent / "profile.csv").is_file()
    assert window.viewer.canvas is before
    assert window.viewer.current_result == "PRESSURE"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory", lambda *args: "")
    window.plotter_button.click()
    assert len(launched) == 1


def test_plotter_process_is_isolated_and_launch_errors_are_visible(window, tmp_path, monkeypatch, app):
    starts = []
    monkeypatch.setattr(QtCore.QProcess, "start", lambda process: starts.append(process))
    config = tmp_path / "plot_config.json"
    window.launch_profile_plotter(config)
    process = starts[0]
    assert process.program() == sys.executable
    assert process.arguments() == [
        "-m", "kratos_visualization_tools.saved_results", str(config), "--show"]
    assert process.processEnvironment().value("PYTHONPATH")
    messages = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *args: messages.append(args[2]))
    process.errorOccurred.emit(QtCore.QProcess.ProcessError.FailedToStart)
    assert "Could not run plotter" in messages[0]
    assert window._plotter_processes == []
    app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_settings_popup_saves_and_loads_current_visualization(window, tmp_path, monkeypatch):
    from kratos_visualization_tools.gid.qt_viewer import SettingsDialog

    labels = {button.text(): button for button in window.findChildren(QtWidgets.QPushButton)}
    assert "Settings…" in labels and "Save settings…" not in labels
    settings_path = tmp_path / "view.json"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        lambda *args: (str(settings_path), ""))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                        lambda *args: (str(settings_path), ""))
    window.define_calculated_field("Derived pressure", "abs(PRESSURE)")
    window.plot_title.setText("My picture")
    window.apply_plot_title()
    window.levels.setValue(7)
    window.checks["show_walls"].click()
    window.viewer.ax0.set_xlim(0.1, 0.9)
    window.viewer.ax0.set_ylim(0.2, 0.8)
    result_path = window.viewer.res_path
    original_results = result_path.read_bytes()

    def use_popup(dialog):
        buttons = {button.text(): button for button in dialog.findChildren(QtWidgets.QPushButton)}
        buttons["Save settings…"].click()
        assert settings_path.is_file()
        window.result.setCurrentText("DISPLACEMENT")
        window.plot_title.setText("Changed picture")
        window.apply_plot_title()
        window.colormap.setCurrentText("plasma")
        window.levels.setValue(20)
        window.checks["show_walls"].click()
        buttons["Load settings…"].click()
        return QtWidgets.QDialog.DialogCode.Accepted

    monkeypatch.setattr(SettingsDialog, "exec", use_popup)
    labels["Settings…"].click()
    assert window.viewer.res_path == result_path
    assert window.viewer.current_result == "Derived pressure"
    assert window.result.currentText() == "Derived pressure"
    assert window.viewer.calculated_fields == {"Derived pressure": "abs(PRESSURE)"}
    assert window.viewer.ax0.get_title() == "My picture"
    assert window.plot_title.text() == "My picture"
    assert window.colormap.currentText() == "viridis"
    assert window.levels.value() == 7
    assert window.viewer.show_walls and window.checks["show_walls"].isChecked()
    assert window.viewer.ax0.lines[-1].get_linewidth() >= 2
    assert not window.viewer.show_profile
    np.testing.assert_allclose(window.viewer.ax0.get_xlim(), [0.1, 0.9])
    np.testing.assert_allclose(window.viewer.ax0.get_ylim(), [0.2, 0.8])
    assert window.viewer.canvas.isVisible()
    assert window.toolbar.canvas is window.viewer.canvas
    assert window.statusBar().currentMessage().startswith("Loaded settings:")
    assert result_path.read_bytes() == original_results


def test_settings_dialogs_default_to_home_library(window, monkeypatch, formula_storage):
    directory = formula_storage.parent / "settings"
    suggestions = []
    viewer, message = window.viewer, window.statusBar().currentMessage()
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getSaveFileName",
        lambda *args: (suggestions.append(args[2]) or "", ""))
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getOpenFileName",
        lambda *args: (suggestions.append(args[2]) or "", ""))
    window.save_file("settings")
    window.load_settings()
    assert directory.is_dir()
    assert suggestions == [str(directory / "PRESSURE_settings.json"), str(directory)]
    assert not window.settings.contains("last_settings_directory")
    assert window.viewer is viewer and window.statusBar().currentMessage() == message


def test_settings_directory_is_shared_and_remembered(
        window, app, options, tmp_path, monkeypatch, formula_storage):
    saved, loaded = tmp_path / "saved", tmp_path / "loaded"
    saved.mkdir()
    loaded.mkdir()
    path = saved / "view.json"
    window.settings.setValue("last_formula_directory", str(formula_storage))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    window.save_file("settings")
    incoming = loaded / "incoming.json"
    incoming.write_text(path.read_text())
    suggestions = []
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getOpenFileName",
        lambda *args: (suggestions.append(args[2]) or str(incoming), ""))
    reopened = GidMainWindow(**options)
    try:
        reopened.load_settings()
        assert suggestions == [str(saved)]
        assert reopened.statusBar().currentMessage().startswith("Loaded settings:")
        monkeypatch.setattr(
            QtWidgets.QFileDialog, "getSaveFileName",
            lambda *args: (suggestions.append(args[2]) or "", ""))
        window.save_file("settings")
        assert suggestions[-1] == str(loaded / "PRESSURE_settings.json")
        assert window.settings.value("last_formula_directory") == str(formula_storage)
    finally:
        reopened.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_settings_directory_falls_back_when_last_folder_is_missing(
        window, tmp_path, monkeypatch, formula_storage):
    missing = str(tmp_path / "removed")
    window.settings.setValue("last_settings_directory", missing)
    suggestions = []
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getOpenFileName",
        lambda *args: (suggestions.append(args[2]) or "", ""))
    window.load_settings()
    directory = formula_storage.parent / "settings"
    assert suggestions == [str(directory)]
    assert directory.is_dir()
    assert window.settings.value("last_settings_directory") == missing


@pytest.mark.parametrize("operation", ["save", "load"])
def test_settings_directory_creation_errors_are_visible(
        window, monkeypatch, formula_storage, operation):
    directory = formula_storage.parent / "settings"
    directory.parent.mkdir(parents=True, exist_ok=True)
    directory.write_text("not a directory")
    warnings = []
    viewer = window.viewer
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        lambda *args: pytest.fail("Cannot browse an unusable settings directory"))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                        lambda *args: pytest.fail("Cannot browse an unusable settings directory"))
    if operation == "save":
        window.run_action(lambda: window.save_file("settings"))
    else:
        window.load_settings()
    assert len(warnings) == 1 and "settings" in warnings[0]
    assert window.viewer is viewer
    assert not window.settings.contains("last_settings_directory")


def test_settings_directory_write_failure_is_reported(window, tmp_path, monkeypatch):
    path = tmp_path / "view.json"
    warnings = []
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    monkeypatch.setattr(window.settings, "status", lambda: QtCore.QSettings.Status.AccessError)
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    window.save_file("settings")
    assert json.loads(path.read_text())["mode"] == "single"
    assert len(warnings) == 1 and "Could not save the last used settings directory" in warnings[0]
    assert window.statusBar().currentMessage().startswith("Saved settings:")


def test_load_settings_reuses_view_without_switching_case(window, app, options, tmp_path, monkeypatch):
    window.step.setCurrentText("1")
    window.viewer.ax0.set_xlim(0.1, 0.9)
    window.viewer.ax0.set_ylim(0.2, 0.8)
    settings_path = window.viewer.save_current_settings(tmp_path / "view.json")
    mesh, result = tmp_path / "other.post.msh", tmp_path / "other.post.res"
    write_second_mesh(mesh)
    write_second_results(result)
    nodes, triangles, elements, lines, _ = parse_post_msh(mesh)
    other = GidMainWindow(**{
        **options, "headers": scan_result_headers(result), "res_path": result,
        "all_nodes": nodes, "triangles": triangles, "surface_elements": elements,
        "line_meshes": lines, "profile_nodes": set(),
    })
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                        lambda *args: (str(settings_path), ""))
    try:
        other.load_settings()
        assert other.viewer.res_path == result
        assert other.viewer.node_ids == [101, 102, 103]
        np.testing.assert_allclose(other.viewer.ax0.get_xlim(), [0.1, 0.9])
        np.testing.assert_allclose(other.viewer.ax0.get_ylim(), [0.2, 0.8])
        assert other.statusBar().currentMessage().startswith("Loaded settings:")
    finally:
        other.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


@pytest.mark.parametrize("contents, error", [
    ("{", "Invalid settings JSON"),
    (json.dumps({"mode": "comparison"}), "single-solution"),
    (json.dumps({"mode": "single", "result": "ABSENT"}), "ABSENT"),
    (json.dumps({"mode": "single", "result": "PRESSURE", "step": "999"}), "999"),
    (json.dumps({"mode": "single", "xlim": [1, 1]}), "xlim"),
    (json.dumps({"mode": "single", "deformation_scale": {}}), "Could not load settings"),
    (json.dumps({"mode": "single", "result": "Broken",
                 "calculated_fields": {"Broken": "PRESSURE/0"}}), "Division by zero"),
])
def test_load_settings_errors_leave_current_view_untouched(window, tmp_path, monkeypatch, contents, error):
    path = tmp_path / "bad.json"
    path.write_text(contents)
    viewer, axes, canvas = window.viewer, window.viewer.ax0, window.viewer.canvas
    axes.set_xlim(0.1, 0.9)
    axes.set_ylim(0.2, 0.8)
    warnings = []
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                        lambda *args: (str(path), ""))
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *args: warnings.append(args[2]))
    window.load_settings()
    assert len(warnings) == 1 and error in warnings[0]
    assert window.viewer is viewer and viewer.ax0 is axes and viewer.canvas is canvas
    assert viewer.current_result == "PRESSURE"
    assert axes.get_title() == "PRESSURE @ step 2"
    np.testing.assert_allclose(axes.get_xlim(), [0.1, 0.9])
    np.testing.assert_allclose(axes.get_ylim(), [0.2, 0.8])
    assert canvas.isVisible()
    assert window.statusBar().currentMessage().startswith("Could not load settings:")
    assert not window.settings.contains("last_settings_directory")


def test_load_settings_render_failure_keeps_original_figure(window, tmp_path, monkeypatch):
    from kratos_visualization_tools.gid.qt_viewer import QtInteractiveViewer

    path = window.viewer.save_current_settings(tmp_path / "settings.json")
    viewer, figure = window.viewer, window.viewer.fig
    original = QtInteractiveViewer.update_plot

    def fail_after_render(candidate):
        original(candidate)
        if candidate is not viewer:
            raise RuntimeError("Cannot render these settings")

    monkeypatch.setattr(QtInteractiveViewer, "update_plot", fail_after_render)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *args: (str(path), ""))
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *args: warnings.append(args[2]))
    window.load_settings()
    assert len(warnings) == 1 and "Cannot render" in warnings[0]
    assert window.viewer is viewer and viewer.fig is figure
    assert viewer.ax0 in figure.axes
    assert viewer.canvas.isVisible()
    assert window.toolbar.canvas is viewer.canvas


def test_load_settings_cancel_keeps_view_and_playback(window, monkeypatch):
    viewer = window.viewer
    message = window.statusBar().currentMessage()
    window.timer.start()
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *args: ("", ""))
    window.load_settings()
    assert window.viewer is viewer
    assert window.timer.isActive()
    assert window.statusBar().currentMessage() == message


def test_profile_gradient_and_files(window, tmp_path, monkeypatch):
    window.checks["show_profile"].click()
    window.profile_x.setText("0.25")
    window.profile_path.setText("0,0;0,1")
    window.apply_profile()
    window.sync_controls()
    assert window.viewer.profile_path == ((0.0, 0.0), (0.0, 1.0))
    for kind, suffix in (("image", ".png"), ("settings", ".json"), ("profile", ".csv")):
        path = tmp_path / (kind + suffix)
        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *args, p=path: (str(p), ""))
        window.save_file(kind)
        assert path.stat().st_size > 0
        assert "Saved" in window.statusBar().currentMessage()
    settings = json.loads((tmp_path / "settings.json").read_text())
    assert settings["show_profile"]
    assert settings["profile_path"] == [[0.0, 0.0], [0.0, 1.0]]
    window.checks["show_gradient"].click()
    assert window.gradient_export.isEnabled()
    path = tmp_path / "gradient.csv"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    window.save_file("gradient")
    assert "gradient_x" in path.read_text()


def test_errors_are_visible_and_no_false_success(window, tmp_path, monkeypatch):
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    window.profile_path.setText("bad")
    window.run_action(window.apply_profile)
    assert "Profile path" in warnings[-1]
    window.coordinate.setText("nan,2")
    window.run_action(window.inspect_typed)
    assert "finite" in warnings[-1]
    path = tmp_path / "missing" / "profile.csv"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *args: (str(path), ""))
    window.run_action(lambda: window.save_file("profile"))
    assert "No profile" in warnings[-1]
    window.checks["show_profile"].click()
    window.run_action(lambda: window.save_file("profile"))
    assert "Saved" not in window.statusBar().currentMessage()
    assert not path.exists()
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", lambda *args: ("", ""))
    old_message = window.statusBar().currentMessage()
    window.save_file("settings")
    assert window.statusBar().currentMessage() == old_message


def test_inspection_and_toolbar(window, monkeypatch):
    event = SimpleNamespace(button=1, inaxes=window.viewer.ax0, xdata=0.0, ydata=0.0)
    window.toolbar.pan()
    window.inspect_click(event)
    assert window.report.toPlainText() == ""
    window.toolbar.pan()
    window.inspect_click(event)
    assert "PRESSURE" in window.report.toPlainText()
    window.profile_path.setFocus()
    old_result = window.viewer.current_result
    QTest.keyClicks(window.profile_path, "npq")
    assert window.viewer.current_result == old_result
    assert window.isVisible()
    assert window.viewer.info_fig is None
    window.coordinate.setText("0,0")
    window.inspect_typed()
    assert "PRESSURE" in window.report.toPlainText()


def test_folder_step_buttons_cross_stage_boundaries(app, options, tmp_path, monkeypatch):
    second_mesh, second_result = tmp_path / "second.post.msh", tmp_path / "second.post.res"
    write_second_mesh(second_mesh)
    write_second_results(second_result)
    options["solution_paths"] = (
        (tmp_path / "model.post.msh", options["res_path"]), (second_mesh, second_result))
    window = GidMainWindow(**options)
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *args: warnings.append(args[2]))
    buttons = {button.text(): button for button in window.findChildren(QtWidgets.QPushButton)}
    try:
        # The first stage starts at its latest step, 2.
        buttons["Next step"].click()
        assert window.viewer.res_path == second_result
        assert window.viewer.get_current_step() == 1
        assert window.solution.currentIndex() == 1
        buttons["Previous step"].click()
        assert window.viewer.res_path == options["res_path"]
        assert window.viewer.get_current_step() == 2
        buttons["Previous step"].click()
        assert window.viewer.get_current_step() == 1
        assert window.solution.currentIndex() == 0
        # Folder ends wrap; a one-step stage can be navigated in either direction.
        buttons["Previous step"].click()
        assert window.solution.currentIndex() == 1
        assert window.viewer.get_current_step() == 1
        buttons["Next step"].click()
        assert window.solution.currentIndex() == 0
        assert window.viewer.get_current_step() == 1
        buttons["Next step"].click()
        assert window.viewer.get_current_step() == 2
        assert not warnings
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_folder_play_and_lifecycle(app, options, tmp_path):
    second_mesh, second_result = tmp_path / "second.post.msh", tmp_path / "second.post.res"
    write_second_mesh(second_mesh)
    write_second_results(second_result)
    options["solution_paths"] = (
        (tmp_path / "model.post.msh", options["res_path"]), (second_mesh, second_result))
    window = GidMainWindow(**options)
    window.solution.setCurrentIndex(1)
    assert window.viewer.res_path == second_result
    assert window.step.count() == 1
    window.solution.setCurrentIndex(0)
    window.toggle_play()
    assert window.timer.isActive()
    QTest.qWait(300)
    window.sync_controls()
    assert window.viewer.res_path == second_result
    window.toggle_play()
    assert not window.timer.isActive()
    window.toggle_play()
    window.close()
    assert not window.timer.isActive()
    assert window.viewer.animation is None
    app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_play_uses_shared_scale_for_calculated_field_and_restores_auto(window):
    window.define_calculated_field("DOUBLE", "PRESSURE * 2")
    assert window.viewer.colorbars[0].mappable.get_clim() == (20.0, 24.0)
    window.toggle_play()
    assert window.timer.isActive()
    assert window.viewer.colorbars[0].mappable.get_clim() == (0.0, 24.0)
    window.advance_frame()
    assert window.viewer.get_current_step() == 1
    assert window.viewer.colorbars[0].mappable.get_clim() == (0.0, 24.0)
    window.toggle_play()
    assert not window.timer.isActive()
    assert window.viewer.colorbars[0].mappable.get_clim() == (0.0, 4.0)


def test_symmetric_log_color_scale_and_playback(window, monkeypatch, tmp_path):
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    window.color_scale.setCurrentText("symlog")
    norm = window.viewer.colorbars[0].mappable.norm
    assert isinstance(norm, SymLogNorm)
    assert norm.linthresh == pytest.approx(0.12)
    window.toggle_play()
    window.advance_frame()
    assert window.viewer.colorbars[0].mappable.norm.linthresh == pytest.approx(0.12)
    window.toggle_play()
    window.color_linthresh.setText("0.5")
    window.run_action(window.apply_color_linthresh)
    assert window.viewer.colorbars[0].mappable.norm.linthresh == 0.5
    settings_path = window.viewer.save_current_settings(tmp_path / "single.json")
    settings = json.loads(settings_path.read_text())
    assert settings["color_scale"] == "symlog"
    assert settings["color_linthresh"] == 0.5
    window.toggle_play()
    assert window.viewer.colorbars[0].mappable.get_clim() == (0.0, 12.0)
    assert window.viewer.colorbars[0].mappable.norm.linthresh == 0.5
    window.advance_frame()
    assert window.viewer.colorbars[0].mappable.norm.linthresh == 0.5
    window.color_linthresh.setText("0")
    assert not window.run_action(window.apply_color_linthresh)
    assert "positive" in warnings[-1]
    assert window.viewer.color_linthresh == 0.5


def test_symmetric_log_applies_to_mesh_quality(window):
    window.checks["show_mesh"].click()
    window.mesh_quality.setCurrentText("Element size")
    window.color_scale.setCurrentText("symlog")
    norm = window.viewer.colorbars[0].mappable.norm
    assert isinstance(norm, SymLogNorm)
    assert norm.linthresh > 0


def test_play_uses_shared_gradient_range(window):
    window.define_calculated_field("SQUARED", "PRESSURE * PRESSURE")
    window.checks["show_gradient"].click()
    window.toggle_play()
    expected = (np.sqrt(17.0), np.sqrt(2377.0))
    assert window.viewer.colorbars[0].mappable.get_clim() == pytest.approx(expected)
    window.advance_frame()
    assert window.viewer.colorbars[0].mappable.get_clim() == pytest.approx(expected)
    window.checks["show_gradient"].click()
    assert not window.timer.isActive()
    assert window.viewer.animation_scale is None


def test_play_shared_scale_across_folder_stages(app, options, tmp_path):
    second_mesh, second_result = tmp_path / "second.post.msh", tmp_path / "second.post.res"
    write_second_mesh(second_mesh)
    write_second_results(second_result)
    options["solution_paths"] = (
        (tmp_path / "model.post.msh", options["res_path"]), (second_mesh, second_result))
    window = GidMainWindow(**options)
    try:
        window.toggle_play()
        assert window.viewer.colorbars[0].mappable.get_clim() == (0.0, 22.0)
        window.advance_frame()
        assert window.viewer.solution_index == 1
        assert window.viewer.colorbars[0].mappable.get_clim() == (0.0, 22.0)
        window.toggle_play()
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_play_shares_mesh_quality_scale_across_folder_stages(app, options, tmp_path):
    second_mesh, second_result = tmp_path / "second.post.msh", tmp_path / "second.post.res"
    write_second_mesh(second_mesh)
    write_second_results(second_result)
    options["solution_paths"] = (
        (tmp_path / "model.post.msh", options["res_path"]), (second_mesh, second_result))
    window = GidMainWindow(**options)
    try:
        window.checks["show_mesh"].click()
        window.mesh_quality.setCurrentText("Element size")
        window.toggle_play()
        initial = window.viewer.colorbars[0].mappable.get_clim()
        assert initial == pytest.approx((np.sqrt(0.5), np.sqrt(2.0)))
        window.advance_frame()
        assert window.viewer.solution_index == 1
        assert window.viewer.colorbars[0].mappable.get_clim() == pytest.approx(initial)
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_play_uses_vector_magnitude_and_stops_when_component_changes(app, options):
    with options["res_path"].open("a", encoding="utf-8") as file:
        file.write('Result "DISPLACEMENT" "Load" 1 Vector OnNodes\nValues\n'
                   '1 0 0\n2 0 1\n3 0 2\nEnd Values\n')
    options["headers"] = scan_result_headers(options["res_path"])
    options["initial_result"] = "DISPLACEMENT"
    window = GidMainWindow(**options)
    try:
        window.toggle_play()
        assert window.timer.isActive()
        assert window.viewer.colorbars[0].mappable.get_clim() == (0.0, 5.0)
        window.advance_frame()
        assert window.viewer.colorbars[0].mappable.get_clim() == (0.0, 5.0)
        window.component.setCurrentText("x")
        assert not window.timer.isActive()
        assert window.viewer.animation_scale is None
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_play_scale_failure_is_visible_and_preserves_state(window, monkeypatch):
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    monkeypatch.setattr(window.viewer, "_build_animation_frames", lambda: [
        (0, "PRESSURE", "1"), (0, "DISPLACEMENT", "2")])
    assert not window.run_action(window.toggle_play)
    assert "unavailable in a stage" in warnings[-1]
    assert not window.timer.isActive()
    assert window.viewer.animation_scale is None
    assert window.viewer.get_current_step() == 2
    assert window.viewer.colorbars[0].mappable.get_clim() == (10.0, 12.0)


def test_playback_scale_scan_preserves_current_result_and_step(window):
    viewer = window.viewer
    before = (viewer.res_path, viewer.current_result, viewer.get_current_step(),
              viewer.colorbars[0].mappable.get_clim())
    viewer.animation_frames = viewer._build_animation_frames()
    assert viewer._calculate_animation_scale() == (0.0, 12.0)
    assert (viewer.res_path, viewer.current_result, viewer.get_current_step(),
            viewer.colorbars[0].mappable.get_clim()) == before


def test_location_switching(app, options, monkeypatch):
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    with options["res_path"].open("a") as stream:
        stream.write(
            'Result "PRESSURE" "Load" 3 Scalar OnGaussPoints "GP"\n'
            "Values\n10 3.0\nEnd Values\n")
    options["headers"] = scan_result_headers(options["res_path"])
    window = GidMainWindow(**options)
    window.location.setCurrentText("OnNodes")
    assert window.step.count() == 2
    assert window.viewer.get_available_steps() == [1, 2]
    window.run_action(lambda: window.move_step(1))
    assert window.viewer.get_current_step() == 1
    window.run_action(lambda: window.move_step(-1))
    assert window.viewer.get_current_step() == 2
    window.run_action(window.toggle_play)
    assert window.timer.isActive()
    QTest.qWait(300)
    assert window.viewer.get_current_step() == 1
    assert window.viewer.current_location == "OnNodes"
    window.location.setCurrentText("OnGaussPoints")
    assert not window.timer.isActive()
    assert window.step.count() == 1
    assert window.step.currentText() == "3"
    assert window.viewer.current_location == "OnGaussPoints"
    assert window.viewer.get_available_steps() == [3]
    window.run_action(lambda: window.move_step(1))
    window.run_action(lambda: window.move_step(-1))
    window.run_action(window.toggle_play)
    QTest.qWait(300)
    assert window.viewer.get_current_step() == 3
    assert not window.timer.isActive()
    assert not warnings
    window.close()
    app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


@pytest.mark.parametrize("attribute, invalid", [
    ("current_result", "UNAVAILABLE"), ("current_step_str", "999"),
])
def test_failed_selection_restores_operable_controls(window, monkeypatch, attribute, invalid):
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    previous = (window.viewer.current_result, window.viewer.get_current_step())
    window.run_action(lambda: window.change(attribute, invalid))
    assert warnings and invalid in warnings[-1]
    assert window.statusBar().currentMessage() == warnings[-1]
    assert (window.viewer.current_result, window.viewer.get_current_step()) == previous
    assert window.result.currentText() == previous[0]
    assert window.step.currentText() == str(previous[1])
    window.run_action(lambda: window.move_step(1))
    assert window.viewer.get_current_step() == 1
    window.checks["show_mesh"].click()
    assert window.viewer.show_mesh


@pytest.mark.parametrize("value", ["-nan(ind)", "nan"])
def test_unavailable_result_preserves_plot_and_zoom(app, options, monkeypatch, value):
    with options["res_path"].open("a", encoding="utf-8") as stream:
        stream.write(
            '\nGaussPoints "head_gp" ElemType Triangle\n'
            'Number Of Gauss Points: 1\nNatural Coordinates: Internal\nEnd GaussPoints\n'
            'Result "HYDRAULIC_HEAD" "Load" 2 Scalar OnGaussPoints "head_gp"\n'
            f'Values\n10 {value}\nEnd Values\n'
        )
    options["headers"] = scan_result_headers(options["res_path"])
    window = GidMainWindow(**options)
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    try:
        viewer = window.viewer
        viewer.ax0.set_xlim(0.2, 0.8)
        viewer.ax0.set_ylim(0.1, 0.7)
        window.result.setCurrentText("HYDRAULIC_HEAD")
        assert warnings and "values" in warnings[-1].lower()
        assert viewer.current_result == window.result.currentText() == "PRESSURE"
        assert viewer.ax0.get_title() == "PRESSURE @ step 2"
        np.testing.assert_allclose(viewer.ax0.get_xlim(), (0.2, 0.8))
        np.testing.assert_allclose(viewer.ax0.get_ylim(), (0.1, 0.7))
        window.result.setCurrentText("DISPLACEMENT")
        assert viewer.current_result == "DISPLACEMENT"
        assert viewer.ax0.get_title() == "DISPLACEMENT @ step 2"
        np.testing.assert_allclose(viewer.ax0.get_xlim(), (0.2, 0.8))
        np.testing.assert_allclose(viewer.ax0.get_ylim(), (0.1, 0.7))
        assert len(warnings) == 1
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_renderer_existing_application(app, options):
    window = render_plot_gui(**options)
    assert window.isVisible()
    assert window in app._gid_windows
    window.close()
    app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    assert window not in app._gid_windows


def test_initial_options(app, options):
    options.update(initial_component="x", initial_show_mesh=True, show_profile=True,
                   initial_colormap="plasma", initial_show_gradient=True,
                   show_isolines=True, contour_levels=6, show_isoline_labels=True)
    window = GidMainWindow(**options)
    assert window.component.currentText() == "x"
    assert window.checks["show_mesh"].isChecked()
    assert window.checks["show_gradient"].isChecked()
    assert window.checks["show_profile"].isChecked()
    assert window.colormap.currentText() == "plasma"
    assert window.levels.value() == 6
    window.close()


def test_real_cli_launch_with_saved_settings(app, options, tmp_path, monkeypatch):
    from kratos_visualization_tools.gid import cli
    settings_path = tmp_path / "initial.json"
    settings_path.write_text(json.dumps({
        "mode": "single", "result": "DISPLACEMENT", "step": "2",
        "component": "y", "show_mesh": True, "show_profile": True,
        "colormap": "plasma", "show_deformation": True, "deformation_scale": 4.0,
        "plot_title": "Combined indicator",
    }))
    monkeypatch.setattr(sys, "argv", [
        "gid", str(tmp_path / "model.post.msh"), "--gui", "--settings", str(settings_path)])
    cli.main()
    window = app._gid_windows[-1]
    assert window.isVisible()
    assert window.component.currentText() == "y"
    assert window.checks["show_mesh"].isChecked()
    assert window.checks["show_profile"].isChecked()
    assert window.checks["show_deformation"].isChecked()
    assert window.scale.value() == 4.0
    assert window.plot_title.text() == "Combined indicator"
    assert window.viewer.ax0.get_title() == "Combined indicator"
    saved = window.viewer.save_current_settings(tmp_path / "saved.json")
    assert json.loads(saved.read_text())["plot_title"] == "Combined indicator"
    window.close()
    app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
