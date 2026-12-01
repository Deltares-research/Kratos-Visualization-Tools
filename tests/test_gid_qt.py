"""Real Qt integration tests; optional dependencies are not needed by other tests."""

import json
import os
import sys
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib.pyplot as plt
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
    dialog.name.setCurrentText("DOUBLED")
    dialog.input.setCurrentText("PRESSURE")
    dialog._insert_input()
    assert dialog.formula.text() == "PRESSURE"
    dialog.formula.setText("max(abs(pressure * 2), 0)")
    dialog._apply()
    assert dialog.result() == QtWidgets.QDialog.DialogCode.Accepted
    v = window.viewer
    assert v.current_result == "DOUBLED"
    assert window.result.currentText() == "DOUBLED"
    assert window.step.count() == 2
    raw = v._load_cached_values("PRESSURE", v.get_current_step(), "OnNodes")[1]
    computed = v._load_cached_values("DOUBLED", v.get_current_step(), "OnNodes")[1]
    for node_id in raw:
        assert computed[node_id][0] == abs(raw[node_id][0] * 2)
    window.profile_x.setText("0")
    window.run_action(window.apply_profile)
    assert v.profile_values is not None and window.plotter_button.isEnabled()
    config = save_profile_bundle(v, tmp_path)
    assert json.loads(config.read_text())["metadata"]["formula"] == "max(abs(pressure * 2), 0)"
    settings = v.save_current_settings(tmp_path / "settings.json")
    assert json.loads(settings.read_text())["calculated_fields"] == v.calculated_fields


def test_calculated_field_popup_restores_applied_and_failed_drafts(window, monkeypatch):
    from kratos_visualization_tools.gid.qt_viewer import CalculatedFieldDialog

    errors = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *args: errors.append(args[2]))
    dialog = CalculatedFieldDialog(window)
    dialog.name.setCurrentText("CUSTOM")
    dialog.formula.setText("abs(PRESSURE)")
    dialog._apply()
    reopened = CalculatedFieldDialog(window)
    assert reopened.name.currentText() == "CUSTOM"
    assert reopened.formula.text() == "abs(PRESSURE)"
    reopened.formula.setText("PRESSURE / 0")
    reopened._apply()
    assert errors and "Division by zero" in errors[0]
    reopened.reject()
    corrected = CalculatedFieldDialog(window)
    assert corrected.formula.text() == "PRESSURE / 0"
    assert window.viewer.calculated_fields == {"CUSTOM": "abs(PRESSURE)"}
    corrected.formula.setText("PRESSURE * 3")
    corrected._apply()
    assert window.viewer.calculated_fields == {"CUSTOM": "PRESSURE * 3"}


def test_calculated_field_popup_retains_unapplied_text_and_can_copy_definition(window):
    from kratos_visualization_tools.gid.qt_viewer import CalculatedFieldDialog

    window.define_calculated_field("ORIGINAL", "PRESSURE * 2")
    dialog = CalculatedFieldDialog(window)
    assert dialog.name.currentText() == "ORIGINAL"
    assert dialog.formula.text() == "PRESSURE * 2"
    dialog.name.setCurrentText("COPY")
    assert dialog.formula.text() == "PRESSURE * 2"
    dialog.formula.setText("PRESSURE +")
    dialog.close()
    reopened = CalculatedFieldDialog(window)
    assert reopened.name.currentText() == "COPY"
    assert reopened.formula.text() == "PRESSURE +"
    reopened.name.setCurrentText("ORIGINAL")
    assert reopened.formula.text() == "PRESSURE * 2"
    reopened.reject()


def test_calculated_field_reload_edit_and_rejected_formula(app, options, tmp_path, monkeypatch):
    window = GidMainWindow(**options)
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *args: warnings.append(args[2]))
    try:
        assert window.run_action(lambda: window.define_calculated_field("CUSTOM", "PRESSURE * 2"))
        expected = window.viewer._load_cached_values("CUSTOM", 2, "OnNodes")[1]
        definitions = dict(window.viewer.calculated_fields)
        assert not window.run_action(lambda: window.define_calculated_field("CUSTOM", "PRESSURE / 0"))
        assert window.viewer.calculated_fields == definitions
        assert "Division by zero" in warnings[0]
        assert window.run_action(lambda: window.define_calculated_field("CUSTOM", "PRESSURE * 3"))
        actual = window.viewer._load_cached_values("CUSTOM", 2, "OnNodes")[1]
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
            assert restored.viewer.current_result == "CUSTOM"
            values = restored.viewer._load_cached_values("CUSTOM", 2, "OnNodes")[1]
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
    window.close()
    app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
