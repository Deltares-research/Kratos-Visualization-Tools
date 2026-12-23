"""Offscreen tests for the GiD workflow chooser."""

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

pytest.importorskip("PySide6")
from PySide6 import QtCore, QtWidgets

from conftest import (
    write_mesh, write_results, write_second_mesh, write_second_results,
    write_tetrahedral_case,
)
from kratos_visualization_tools.gid import cli
from kratos_visualization_tools.gid.qt_start import GidStartWindow


@pytest.fixture(scope="module")
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def picker_settings(tmp_path, monkeypatch):
    settings_type = QtCore.QSettings
    settings_path = tmp_path / "picker.ini"

    class IsolatedSettings(settings_type):
        def __init__(self, *args):
            super().__init__(str(settings_path), settings_type.Format.IniFormat)

    monkeypatch.setattr(QtCore, "QSettings", IsolatedSettings)
    return settings_path


@pytest.fixture
def start_window(app):
    window = GidStartWindow()
    window.show()
    app.processEvents()
    yield window
    window.close()
    app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_chooser_exposes_three_workflows(start_window):
    assert start_window.single_button.text() == "View one solution"
    assert start_window.compare_button.text() == "Compare two solutions"
    assert start_window.folder_button.text() == "Browse a results folder"


def test_picker_remembers_directory_across_windows(
        start_window, app, tmp_path, monkeypatch):
    chosen = tmp_path / "results"
    chosen.mkdir()
    mesh = chosen / "model.post.msh"
    directories = []
    selections = iter((str(mesh), "", ""))

    def pick(*args):
        directories.append(args[2])
        return next(selections), ""

    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", pick)
    assert start_window._choose_solution("First") == mesh
    assert start_window._choose_solution("Canceled") is None
    reopened = GidStartWindow()
    try:
        assert reopened._choose_solution("Reopened") is None
        assert directories == [str(Path.cwd()), str(chosen), str(chosen)]
    finally:
        reopened.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_picker_falls_back_when_saved_directory_is_missing(
        start_window, tmp_path, monkeypatch):
    start_window.settings.setValue("last_directory", str(tmp_path / "removed"))
    directories = []
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getOpenFileName",
        lambda *args: (directories.append(args[2]) or "", ""))
    assert start_window._choose_solution("Missing directory") is None
    assert directories == [str(Path.cwd())]


def test_picker_reports_settings_write_failure(start_window, tmp_path, monkeypatch):
    errors = []
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getOpenFileName",
        lambda *args: (str(tmp_path / "model.post.res"), ""))
    monkeypatch.setattr(
        start_window.settings, "status", lambda: QtCore.QSettings.Status.AccessError)
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *args: errors.append(args[2]))
    assert start_window._choose_solution("Choose") == tmp_path / "model.post.res"
    assert len(errors) == 1 and "Could not save the last used directory" in errors[0]


def test_cli_opens_chooser_without_solution(monkeypatch, app):
    from kratos_visualization_tools.gid import qt_start

    calls = []
    monkeypatch.setattr(qt_start, "render_gid_start_gui",
                        lambda defaults: calls.append(defaults))
    monkeypatch.setattr(sys, "argv", ["gid", "--gui", "--profile"])
    cli.main()
    assert calls == [{
        "result": "WATER_PRESSURE", "step": "latest", "location": None,
        "component": "magnitude", "tensor_component": "trace",
        "profile_x": 18.0, "profile_path": None, "profile": True,
        "isolines": False, "comparison_show_isolines": True,
        "isoline_labels": False, "contour_levels": 12,
        "colormap": None, "color_scale": "linear", "color_linthresh": None,
        "comparison_style": "background+isolines",
        "show_mesh": False, "show_walls": False, "show_gradient": False,
        "show_deformation": False, "deformation_scale": 1.0,
    }]


def test_single_file_picker_launches_viewer(tmp_path, start_window, monkeypatch):
    from kratos_visualization_tools.gid import qt_start

    mesh, result = tmp_path / "model.post.msh", tmp_path / "model.post.res"
    write_mesh(mesh)
    write_results(result)
    start_window.defaults["plot_title"] = "Combined indicator"
    start_window.defaults["show_walls"] = True
    start_window.defaults["xlim"] = (0.1, 0.9)
    start_window.defaults["ylim"] = (0.2, 0.8)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                        lambda *args: (str(mesh), ""))
    calls = []
    monkeypatch.setattr(qt_start, "render_plot_gui", lambda **options: calls.append(options))
    start_window.single_button.click()
    assert calls[0]["res_path"] == result
    assert calls[0]["initial_result"] == "DISPLACEMENT"
    assert calls[0]["plot_title"] == "Combined indicator"
    assert calls[0]["initial_show_walls"]
    assert calls[0]["xlim"] == (0.1, 0.9)
    assert calls[0]["ylim"] == (0.2, 0.8)


def test_comparison_pickers_launch_comparison_window(tmp_path, start_window, monkeypatch):
    from kratos_visualization_tools.gid import qt_start

    first_mesh, first_result = tmp_path / "first.post.msh", tmp_path / "first.post.res"
    second_mesh, second_result = tmp_path / "second.post.msh", tmp_path / "second.post.res"
    write_mesh(first_mesh)
    write_results(first_result)
    write_second_mesh(second_mesh)
    write_second_results(second_result)
    selected = iter((str(first_mesh), str(second_mesh)))
    directories = []

    def pick(*args):
        directories.append(args[2])
        return next(selected), ""

    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                        pick)
    calls = []
    monkeypatch.setattr(qt_start, "render_comparison_gui",
                        lambda **options: calls.append(options))
    start_window.compare_button.click()
    assert len(calls) == 1
    assert calls[0]["first"].msh_path == first_mesh
    assert calls[0]["second"].msh_path == second_mesh
    assert calls[0]["initial_result"] == "DISPLACEMENT"
    assert directories == [str(Path.cwd()), str(tmp_path)]


def test_comparison_picker_accepts_calculated_field_defaults(tmp_path, start_window, monkeypatch):
    from kratos_visualization_tools.gid import qt_start

    first, second = tmp_path / "first.post.msh", tmp_path / "second.post.msh"
    write_mesh(first)
    write_results(tmp_path / "first.post.res")
    write_second_mesh(second)
    write_second_results(tmp_path / "second.post.res")
    selected = iter((str(first), str(second)))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *args: (next(selected), ""))
    calls = []
    monkeypatch.setattr(qt_start, "render_comparison_gui", lambda **options: calls.append(options))
    start_window.defaults["result"] = "DOUBLE"
    start_window.defaults["calculated_fields"] = {"DOUBLE": "PRESSURE * 2"}
    start_window.open_comparison()
    assert calls[0]["initial_result"] == "DOUBLE"
    assert calls[0]["calculated_fields"] == {"DOUBLE": "PRESSURE * 2"}


@pytest.mark.parametrize("single_isolines", [False, True])
def test_cli_chooser_keeps_comparison_isolines_enabled(
        tmp_path, monkeypatch, app, single_isolines):
    from kratos_visualization_tools.gid import qt_start
    from kratos_visualization_tools.gid.qt_comparison import GidComparisonWindow
    from matplotlib.tri import TriContourSet

    mesh = tmp_path / "model.post.msh"
    write_tetrahedral_case(mesh, tmp_path / "model.post.res")
    calls = []
    windows = []

    def open_chooser(defaults):
        windows.append(GidStartWindow(defaults))

    monkeypatch.setattr(qt_start, "render_gid_start_gui", open_chooser)
    monkeypatch.setattr(qt_start, "render_plot_gui", lambda **options: calls.append(options))
    monkeypatch.setattr(qt_start, "render_comparison_gui", lambda **options: calls.append(options))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *args: (str(mesh), ""))
    args = ["gid", "--gui"] + (["--isolines"] if single_isolines else [])
    monkeypatch.setattr(sys, "argv", args)
    cli.main()
    try:
        windows[0].open_single()
        windows[0].open_comparison()
        assert calls[0]["show_isolines"] is single_isolines
        assert calls[1]["initial_show_isolines"] is True
        comparison = GidComparisonWindow(**calls[1])
        try:
            contours = [artist for artist in comparison.viewer.ax0.collections
                        if isinstance(artist, TriContourSet)]
            assert contours
            assert any(path.vertices.size for contour in contours for path in contour.get_paths())
        finally:
            comparison.close()
    finally:
        windows[0].close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


def test_folder_picker_discovers_pairs(tmp_path, start_window, monkeypatch):
    from kratos_visualization_tools.gid import qt_start

    mesh, result = tmp_path / "model.post.msh", tmp_path / "model.post.res"
    write_mesh(mesh)
    write_results(result)
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory",
                        lambda *args: str(tmp_path))
    calls = []
    monkeypatch.setattr(qt_start, "render_plot_gui", lambda **options: calls.append(options))
    start_window.folder_button.click()
    assert calls[0]["solution_paths"] == [(mesh.resolve(), result.resolve())]
    directories = []
    monkeypatch.setattr(
        QtWidgets.QFileDialog, "getOpenFileName",
        lambda *args: (directories.append(args[2]) or "", ""))
    assert start_window._choose_solution("After browsing a folder") is None
    assert directories == [str(tmp_path)]


def test_empty_folder_reports_actionable_error(tmp_path, start_window, monkeypatch):
    errors = []
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory",
                        lambda *args: str(tmp_path))
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *args: errors.append(args[2]))
    start_window.folder_button.click()
    assert "No matching" in errors[0]


def test_folder_selector_keeps_every_solution_after_profile_export(
        tmp_path, start_window, monkeypatch, app):
    from kratos_visualization_tools.gid import qt_start
    from kratos_visualization_tools.gid.qt_viewer import GidMainWindow

    first_mesh, first_result = tmp_path / "1_first.post.msh", tmp_path / "1_first.post.res"
    second_mesh, second_result = tmp_path / "2_second.post.msh", tmp_path / "2_second.post.res"
    write_mesh(first_mesh)
    write_results(first_result)
    write_second_mesh(second_mesh)
    write_second_results(second_result)
    windows = []
    errors = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning",
                        lambda *args: errors.append(args[2]))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory",
                        lambda *args: str(tmp_path))
    monkeypatch.setattr(qt_start, "render_plot_gui",
                        lambda **options: windows.append(GidMainWindow(**options)))
    start_window.folder_button.click()
    window = windows[0]
    try:
        assert window.solution.count() == 2
        assert [window.solution.itemText(i) for i in range(2)] == [
            first_result.name, second_result.name]
        assert window.solution.itemData(1) == str(second_result.resolve())
        assert window.solution.itemData(
            1, QtCore.Qt.ItemDataRole.ToolTipRole) == str(second_result.resolve())
        assert window.form.labelForField(window.solution).text() == "Solution (2)"
        window.result.setCurrentText("PRESSURE")
        window.profile_x.setText("0")
        window.run_action(window.apply_profile)
        launched = []
        monkeypatch.setattr(window, "launch_profile_plotter", launched.append)
        window.run_action(window.open_profile_plotter)
        window.solution.setCurrentIndex(1)
        assert window.viewer.res_path == second_result.resolve()
        window.run_action(window.open_profile_plotter)
        assert not errors
        assert len(launched) == 2
        assert window.solution.count() == 2
        window.solution.setCurrentIndex(0)
        assert window.viewer.res_path == first_result.resolve()
    finally:
        window.close()
        app.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
