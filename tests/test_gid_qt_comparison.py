"""Offscreen desktop comparison tests using the real shared rendering engine."""

import json
import os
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

from conftest import write_mesh, write_results, write_second_mesh, write_second_results
from kratos_visualization_tools.gid.comparison import ComparisonViewer
from kratos_visualization_tools.gid.qt_comparison import (
    GidComparisonWindow, render_comparison_gui,
)
from kratos_visualization_tools.gid.results import load_solution_data


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    settings_type = QtCore.QSettings
    settings_path = tmp_path / "settings.ini"

    class IsolatedSettings(settings_type):
        def __init__(self, *args):
            super().__init__(str(settings_path), settings_type.Format.IniFormat)

    monkeypatch.setattr(QtCore, "QSettings", IsolatedSettings)
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path / "home"))


@pytest.fixture
def options(tmp_path):
    write_mesh(tmp_path / "first.post.msh")
    write_results(tmp_path / "first.post.res")
    write_second_mesh(tmp_path / "second.post.msh")
    write_second_results(tmp_path / "second.post.res")
    return dict(
        first=load_solution_data("first", "first", base_dir=tmp_path),
        second=load_solution_data("second", "second", base_dir=tmp_path),
        initial_result="PRESSURE", initial_step="latest", initial_location=None,
        component="magnitude", tensor_component_mode="trace", profile_x=0.0,
        style="background+isolines", vmin=None, vmax=None,
    )


@pytest.fixture
def window(app, options):
    before = plt.get_fignums()
    window = GidComparisonWindow(**options)
    window.show()
    app.processEvents()
    assert plt.get_fignums() == before
    yield window
    window.close()
    app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_comparison_model_summary(window):
    window.summary_button.click()
    assert window.summary.isVisible() and window.summary.isReadOnly()
    first, second = window.summary.toPlainText().split("\n\nsecond\n")
    assert first.startswith("first\n")
    for text, solution, count in zip(
            (first, second), window.viewer.solutions, (2, 1)):
        assert f"Mesh file: {solution.msh_path}" in text
        assert f"Results file: {solution.res_path}" in text
        assert "Nodes: 3" in text.splitlines()
        assert f"Elements: {count}" in text.splitlines()
    window.step.setCurrentText("1")
    assert window.summary.isVisible()


def test_comparison_controls_and_layout(window, app):
    v = window.viewer
    assert window.result.count() == 2
    assert [window.step.itemText(i) for i in range(window.step.count())] == ["latest", "1"]
    window.step.setCurrentText("1")
    assert [field["step"] for field in v.fields] == [1, 1]
    window.slider.setValue(0)
    assert [field["step"] for field in v.fields] == [2, 1]
    window.result.setCurrentText("DISPLACEMENT")
    assert window.component.isEnabled()
    window.component.setCurrentText("x")
    assert v.current_component == "x"
    for style in v.styles:
        window.style.setCurrentText(style)
        assert v.current_style == style
    window.colormap.setCurrentText("plasma")
    window.levels.setValue(8)
    assert v.current_colormap == "plasma" and v.contour_levels == 8
    for name in ("show_mesh", "show_domain_edge", "show_isolines"):
        previous = getattr(v, name)
        window.checks[name].click()
        assert getattr(v, name) != previous
    window.checks["show_profile"].click()
    assert v.ax1 is not None and v.ax2 is not None
    window.checks["show_profile"].click()
    assert v.ax1 is None and v.ax2 is None
    window.profile_x.setFocus()
    QTest.keyClicks(window.profile_x, "npq")
    assert v.current_result == "DISPLACEMENT" and window.isVisible()
    app.processEvents()


def test_calculated_field_compares_each_solution_and_restores_settings(window, tmp_path, monkeypatch):
    from kratos_visualization_tools.gid import cli
    from kratos_visualization_tools.gid.profile_bundle import save_profile_bundle
    from kratos_visualization_tools.gid.qt_viewer import CalculatedFieldDialog
    import sys

    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    buttons = {button.text(): button for button in window.findChildren(QtWidgets.QPushButton)}
    assert "New field…" in buttons
    dialog = CalculatedFieldDialog(window)
    assert {dialog.input.itemText(i) for i in range(dialog.input.count())} == {
        "X", "Y", "PRESSURE", "DISPLACEMENT"
    }
    dialog.name.setCurrentText("NORMALIZED")
    dialog.formula.setPlainText("PRESSURE / median(PRESSURE)")
    dialog._apply()
    viewer = window.viewer
    assert not warnings
    assert viewer.current_result == window.result.currentText() == "NORMALIZED"
    assert [field["step"] for field in viewer.fields] == [2, 1]
    np.testing.assert_allclose(viewer.fields[0]["scalar"], np.array([10, 11, 12]) / 11)
    np.testing.assert_allclose(viewer.fields[1]["scalar"], np.array([20, 21, 22]) / 21)
    _, rows = viewer._build_comparison_table(0, 0)
    row = next(row for row in rows if row[0] == "NORMALIZED")
    assert row[1].startswith("0.909091") and row[2].startswith("0.952381")
    window.style.setCurrentText("difference")
    assert viewer.difference_field["scalar"][0] == pytest.approx(20 / 21 - 10 / 11)
    window.step.setCurrentText("1")
    np.testing.assert_allclose(viewer.fields[0]["scalar"], [0, 1, 2])

    dialog = CalculatedFieldDialog(window)
    dialog.name.setCurrentText("NORMALIZED")
    dialog.formula.setPlainText("PRESSURE / 0")
    dialog._apply()
    assert warnings and "Division by zero" in warnings[-1]
    assert viewer.calculated_fields == {"NORMALIZED": "PRESSURE / median(PRESSURE)"}
    assert viewer.current_result == "NORMALIZED"
    dialog.formula.setPlainText("PRESSURE + X")
    dialog._apply()
    assert viewer.calculated_fields == {"NORMALIZED": "PRESSURE + X"}
    np.testing.assert_allclose(viewer.fields[0]["scalar"], [10, 12, 12])
    np.testing.assert_allclose(viewer.fields[1]["scalar"], [20, 23, 22])
    window.profile_path.setText("0,0;0,1")
    window.apply_profile()
    bundle = save_profile_bundle(viewer, tmp_path, include_difference=True)
    assert json.loads(bundle.read_text())["metadata"]["formula"] == "PRESSURE + X"

    path = tmp_path / "comparison.json"
    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                        lambda *args: (str(path), ""))
    window.save_file("settings")
    assert json.loads(path.read_text())["calculated_fields"] == viewer.calculated_fields
    image = tmp_path / "comparison.png"
    monkeypatch.setattr(sys, "argv", ["visualize_gid_results", "--settings", str(path),
                                     "--save", str(image)])
    cli.main()
    assert image.is_file() and image.stat().st_size > 0


def test_calculated_field_rejects_missing_solution_input(window, monkeypatch):
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    assert not window.run_action(lambda: window.define_calculated_field("BAD", "TEMPERATURE + 1"))
    assert warnings and "unavailable" in warnings[-1]
    assert window.viewer.current_result == "PRESSURE"
    assert "BAD" not in window.viewer.calculated_fields


def test_calculated_field_projects_gauss_values_on_each_mesh(app, options, monkeypatch):
    from kratos_visualization_tools.gid.parsing import scan_result_headers

    second = options["second"]
    with second.res_path.open("a", encoding="utf-8") as stream:
        stream.write(
            'Result "STRESS" "Load" 1 Matrix OnGaussPoints "GP"\n'
            'Values\n110 7 2 3 4 5 6\nEnd Values\n'
        )
    second.headers = scan_result_headers(second.res_path)
    window = GidComparisonWindow(**options)
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *args: warnings.append(args[2]))
    try:
        assert window.run_action(lambda: window.define_calculated_field("COMBINED", "STRESS.xx + X"))
        np.testing.assert_allclose(window.viewer.fields[0]["scalar"], [1, 2, 1])
        np.testing.assert_allclose(window.viewer.fields[1]["scalar"], [7, 9, 7])
        assert not window.run_action(
            lambda: window.define_calculated_field("BAD", "1 / (PRESSURE - 20)"))
        assert "second" in warnings[-1] and "Division by zero" in warnings[-1]
        assert window.viewer.current_result == "COMBINED"
        assert window.viewer.calculated_fields == {"COMBINED": "STRESS.xx + X"}
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_comparison_control_panel_is_compact(window, app):
    window.result.addItem("A_VERY_LONG_RESULT_NAME_" * 8)
    app.processEvents()
    panel = window.findChild(QtWidgets.QScrollArea)
    assert panel.width() == 290
    assert panel.horizontalScrollBar().maximum() == 0
    assert window.viewer.canvas.width() > panel.width()
    buttons = {button.text(): button for button in window.findChildren(QtWidgets.QPushButton)}
    for label in ("Inspect nearest", "Inspect interpolated"):
        assert buttons[label].fontMetrics().horizontalAdvance(label) + 10 <= buttons[label].width()


def test_comparison_gui_shows_isoline_legend(window):
    window.style.setCurrentText("both-isolines")
    legend = window.viewer.ax0.get_legend()
    assert [text.get_text() for text in legend.get_texts()] == [
        str(Path(solution.msh_path.parent.name) / solution.msh_path.name)
        for solution in window.viewer.solutions
    ]
    assert [line.get_linestyle() for line in legend.get_lines()] == ["-", "--"]
    window.style.setCurrentText("both-filled")
    assert window.viewer.ax0.get_legend() is None


def test_comparison_symmetric_log_color_scale_and_saved_settings(window, tmp_path):
    window.color_scale.setCurrentText("symlog")
    assert isinstance(window.viewer.colorbar.mappable.norm, SymLogNorm)
    assert window.viewer.colorbar.mappable.norm.linthresh == pytest.approx(0.22)
    window.color_linthresh.setText("0.25")
    window.run_action(window.apply_color_linthresh)
    window.style.setCurrentText("difference")
    norm = window.viewer.colorbar.mappable.norm
    assert isinstance(norm, SymLogNorm)
    assert norm.linthresh == 0.25
    assert np.isfinite(norm([-1.0, 0.0, 1.0])).all()
    settings_path = window.viewer.save_current_settings(tmp_path / "comparison.json")
    settings = json.loads(settings_path.read_text())
    assert settings["color_scale"] == "symlog"
    assert settings["color_linthresh"] == 0.25


def test_apply_profile_shows_hidden_comparison_profiles(window):
    assert not window.viewer.show_profile
    window.profile_path.setText("0,0;0,1")
    button = next(button for button in window.findChildren(QtWidgets.QPushButton)
                  if button.text() == "Apply profile")
    button.click()
    assert window.viewer.show_profile
    assert window.checks["show_profile"].isChecked()
    assert window.viewer.ax1 is not None and window.viewer.ax2 is not None


def test_comparison_plotter_buttons(window, tmp_path, monkeypatch):
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory",
                        lambda *args: str(tmp_path))
    window.profile_path.setText("0,0;0,1")
    window.apply_profile()
    launched = []
    monkeypatch.setattr(window, "launch_profile_plotter", lambda config: launched.append(config))
    window.plotter_button.click()
    window.difference_plotter_button.click()
    assert len(launched) == 2
    assert len(json.loads(launched[0].read_text())["figures"]) == 1
    assert len(json.loads(launched[1].read_text())["figures"]) == 2


def test_comparison_scale_profile_inspection_and_saves(window, tmp_path, monkeypatch):
    v = window.viewer
    window.minimum.setText("-2")
    window.maximum.setText("8")
    window.apply_scale()
    assert (v.vmin, v.vmax) == (-2, 8)
    window.automatic_scale()
    assert v.requested_vmin is None and v.requested_vmax is None
    window.profile_path.setText("0,0;0,1")
    window.apply_profile()
    assert v.profile_path == ((0.0, 0.0), (0.0, 1.0))
    window.checks["show_profile"].click()
    assert v.ax2 is not None
    window.coordinate.setText("0.25,0.25")
    buttons = {button.text(): button for button in window.findChildren(QtWidgets.QPushButton)}
    buttons["Inspect nearest"].click()
    assert "nearest" in window.report.toPlainText()
    assert ": 10\n(step 2, OnNodes)" in window.report.toPlainText()
    assert v.inspection_method == "nearest"
    buttons["Inspect interpolated"].click()
    assert "PRESSURE" in window.report.toPlainText()
    assert "idw" in window.report.toPlainText()
    assert ": 10.4286\n(step 2, OnNodes)" in window.report.toPlainText()
    assert v.inspection_method == "idw"
    assert v.info_fig is None
    window.report.clear()
    event = SimpleNamespace(button=1, inaxes=v.ax0, xdata=0.0, ydata=0.0)
    window.toolbar.pan()
    window.inspect_click(event)
    assert window.report.toPlainText() == ""
    window.toolbar.pan()
    window.inspect_click(event)
    assert "PRESSURE" in window.report.toPlainText()
    for kind, suffix in (("image", ".png"), ("settings", ".json")):
        path = tmp_path / f"comparison{suffix}"
        monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName",
                            lambda *args, p=path: (str(p), ""))
        window.save_file(kind)
        assert path.stat().st_size > 0
    settings = json.loads((tmp_path / "comparison.json").read_text())
    assert settings["mode"] == "comparison"
    assert settings["inspection_method"] == "idw"
    assert settings["profile_path"] == [[0.0, 0.0], [0.0, 1.0]]


def test_comparison_inspection_buttons_report_outside_domain(window):
    window.coordinate.setText("0.75,0.75")
    buttons = {button.text(): button for button in window.findChildren(QtWidgets.QPushButton)}
    for label in ("Inspect nearest", "Inspect interpolated"):
        buttons[label].click()
        report = window.report.toPlainText()
        assert "Outside computational domain" in report
        assert "step 1, OnNodes" in report


def test_comparison_errors_are_visible_and_restore_selection(window, monkeypatch):
    warnings = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *args: warnings.append(args[2]))
    window.minimum.setText("nan")
    window.maximum.setText("2")
    window.run_action(window.apply_scale)
    assert "finite" in warnings[-1]
    assert window.viewer.requested_vmin is None
    window.profile_path.setText("bad")
    window.run_action(window.apply_profile)
    assert "Profile path" in warnings[-1]
    window.coordinate.setText("nan,0")
    window.run_action(window.inspect_typed)
    assert "finite" in warnings[-1]
    window.run_action(lambda: window.select_step("999"))
    assert "Step 999" in warnings[-1]
    assert window.viewer.current_step_str == "latest"
    assert [field["step"] for field in window.viewer.fields] == [2, 1]


def test_comparison_matches_legacy_and_lifecycle(app, options):
    legacy = ComparisonViewer(**options)
    window = render_comparison_gui(**options)
    try:
        np.testing.assert_allclose(
            legacy.difference_field["scalar"], window.viewer.difference_field["scalar"],
            equal_nan=True)
        assert (legacy.vmin, legacy.vmax) == (window.viewer.vmin, window.viewer.vmax)
        assert window in app._gid_windows
    finally:
        plt.close(legacy.fig)
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    assert window not in app._gid_windows


def test_tensor_selection(app, options):
    with options["second"].res_path.open("a") as stream:
        stream.write(
            'Result "STRESS" "Load" 1 Matrix OnGaussPoints "GP"\n'
            "Values\n20 1.0 2.0 3.0 4.0 5.0 6.0\nEnd Values\n")
    options["second"] = load_solution_data(
        str(options["second"].msh_path), "second")
    window = GidComparisonWindow(**options)
    try:
        window.result.setCurrentText("STRESS")
        assert window.tensor.isEnabled() and not window.component.isEnabled()
        window.tensor.setCurrentText("xx")
        assert window.viewer.current_tensor_component == "xx"
        assert window.location.findText("OnGaussPoints") >= 0
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


@pytest.mark.parametrize("minimum,maximum", [(float("nan"), 1), (2, 1)])
def test_invalid_initial_scale_is_reported(app, options, minimum, maximum):
    options.update(vmin=minimum, vmax=maximum)
    with pytest.raises(ValueError, match="Color range"):
        GidComparisonWindow(**options)
