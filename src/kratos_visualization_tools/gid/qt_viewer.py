"""Optional Qt single-solution shell around the shared GiD rendering engine.

Import this module only when Qt is explicitly requested. Manual color ranges
remain comparison-only; the single-solution engine retains automatic scaling.
"""

from __future__ import annotations

import json
import math
import sys
from copy import copy
from pathlib import Path
from types import SimpleNamespace
from typing import List, Optional, Tuple

from PySide6 import QtCore, QtWidgets
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from matplotlib.figure import Figure

from .config import apply_visualization_settings, load_visualization_settings, parse_profile_path
from .drawing import color_normalization
from .models import TENSOR_COMPONENTS, VECTOR_COMPONENTS
from .mesh_quality import QUALITY_METRICS
from .parsing import detect_profile_nodes, load_values, scan_result_headers
from .calculations import build_scalar_field_from_values, ordered_line_components, project_element_to_nodes, sample_scalar_at_points
from .viewer import InteractiveViewer
from .profile_bundle import save_profile_bundle
from .expressions import COORDINATES, FieldExpression, FUNCTIONS, TENSOR_ATTRIBUTES, validate_calculated_field_name
from .exports import sanitize_filename_part
from .sections import SectionNodes
from .results import resolve_mesh_result_paths


def _library_directory(settings, folder, key):
    default = Path.home() / "KratosVisualizationTools" / folder
    directory = Path(settings.value(key, str(default), type=str))
    if not directory.is_dir():
        directory = default
        directory.mkdir(parents=True, exist_ok=True)
    return directory


def _remember_library_directory(settings, key, directory):
    settings.setValue(key, str(directory.resolve()))
    settings.sync()
    return settings.status() == QtCore.QSettings.Status.NoError


def _model_summary(mesh_path, result_path, nodes, elements, line_meshes, headers):
    section = nodes if isinstance(nodes, SectionNodes) else None
    source_nodes = section.source_nodes if section is not None else nodes
    element_count = len(section.tetrahedra) if section is not None else len(elements)
    line_count = sum(len(mesh_elements) for _, _, mesh_elements in line_meshes)
    original_headers = [header for header in headers if header.header_line >= 0]
    fields = sorted({header.name for header in original_headers})
    steps = sorted({header.step for header in original_headers})
    lines = [
        f"Mesh file: {mesh_path.resolve()}",
        f"Results file: {result_path.resolve()}",
        "",
        f"Nodes: {len(source_nodes)}",
        f"Elements: {element_count + line_count}",
        f"Line elements: {line_count}",
    ]
    if section is not None:
        lines.extend([
            f"Tetrahedra: {element_count}",
            f"Displayed section: {section.axis}={section.coordinate:g}",
            f"Section nodes: {len(section)}",
            f"Section elements: {len(elements)}",
        ])
    else:
        lines.append(f"Surface elements: {element_count}")
    lines.extend([
        "",
        f"Result fields: {len(fields)}",
        ", ".join(fields),
        f"Locations: {', '.join(sorted({h.location for h in original_headers}))}",
        f"Time steps: {len(steps)}",
    ])
    if steps:
        lines.append(f"Time range: {steps[0]:g} to {steps[-1]:g}")
    return "\n".join(lines)


class QtInteractiveViewer(InteractiveViewer):
    """Use shared calculations and exports with a Qt-owned, non-pyplot figure."""

    def __init__(self, window, **options):
        self.window = window
        self._profile_layout = None
        self.profile_wall: Optional[Tuple[str, int]] = None
        self.profile_all_walls = False
        self.profile_sample_soil = False
        self.profile_coordinate_label = None
        self.wall_profiles: List[Tuple[str, np.ndarray, np.ndarray]] = []
        self.profile_skipped_walls: List[str] = []
        super().__init__(**options)

    def _wall_mesh(self):
        occurrences = {}
        for name, node_ids, elements in self.line_meshes:
            occurrence = occurrences.get(name, 0)
            occurrences[name] = occurrence + 1
            if self.profile_wall == (name, occurrence):
                return name, node_ids, elements
        raise ValueError("The selected wall is unavailable in this solution. Choose another wall or a geometric profile.")

    def _render_profile_panel(self, scalar, result_type, values, plot_xy, active_point_mask, is_vector):
        self.profile_coordinate_label = None
        self.wall_profiles = []
        self.profile_skipped_walls = []
        if self.profile_wall is None and not self.profile_all_walls:
            return super()._render_profile_panel(
                scalar, result_type, values, plot_xy, active_point_mask, is_vector)
        if not self.show_profile or self.ax1 is None:
            return
        if self.show_gradient:
            raise ValueError("Wall profiles show result values, not soil-field gradients.")
        meshes = self.line_meshes if self.profile_all_walls else [self._wall_mesh()]
        if not meshes:
            raise ValueError("No wall line meshes are available in this solution.")
        raw_values = None
        if self.current_location == "OnGaussPoints":
            result_type, raw_values = load_values(
                self.res_path, self.current_result, self.get_current_step(), self.current_location)
        soil_scalar = scalar
        if self.profile_sample_soil:
            if self.tri is None:
                raise ValueError("Soil profiles along walls require a surface mesh.")
            if raw_values is not None:
                soil_values = project_element_to_nodes(raw_values, self.surface_elements, None)
                soil_scalar = build_scalar_field_from_values(
                    soil_values, self.node_ids, self.id_to_pos, result_type,
                    self.current_component, self.current_tensor_component)
                soil_scalar[~active_point_mask] = np.nan
        entries = []
        for mesh_index, (name, _, elements) in enumerate(meshes):
            components = ordered_line_components(elements, self.all_nodes)
            mesh_values = values
            if raw_values is not None and not self.profile_sample_soil:
                mesh_values = project_element_to_nodes(raw_values, [], elements)
            for index, ordered in enumerate(components):
                label = f"Wall: {name}" if len(components) == 1 else f"{name} - Wall {index + 1}"
                if self.profile_all_walls:
                    label += f" [line mesh {mesh_index + 1}]"
                if self.profile_sample_soil:
                    label = "Soil along " + label
                points = np.array([self.all_nodes[node] for node in ordered], dtype=float)
                if self.profile_sample_soil:
                    wall_values = sample_scalar_at_points(self.tri, soil_scalar, points[:, self._plot_axes()])
                else:
                    wall_values = np.array([
                        self._reduce_field_value(result_type, mesh_values[node])
                        if node in mesh_values and (self.active_filter is None or node in self.active_filter.node_ids)
                        else np.nan for node in ordered
                    ])
                if not np.any(np.isfinite(wall_values)):
                    self.profile_skipped_walls.append(label)
                    continue
                entries.append((label, points, wall_values))
        if not entries:
            message = ("No soil results along these walls for this field and step"
                       if self.profile_sample_soil else
                       "No wall results for this field and step\n"
                       "For soil stress/strain, choose Soil field along walls.")
            self.ax1.text(0.5, 0.5, message,
                          ha="center", va="center", transform=self.ax1.transAxes)
            self.ax1.set_axis_off()
            return
        vertical = all(np.all(np.ptp(points[:, [0, 2]], axis=0) <= 1e-10)
                       for _, points, _ in entries)
        self.profile_coordinate_label = "y" if vertical else "distance_along_wall"
        horizontal, vertical_axis = self._plot_axes()
        for index, (label, points, wall_values) in enumerate(entries):
            lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
            if not np.all(np.isfinite(points)) or np.any(lengths <= 0):
                raise ValueError(f"{label} has invalid coordinates or zero-length segments.")
            coordinates = points[:, 1] if vertical else np.r_[0.0, np.cumsum(lengths)]
            self.wall_profiles.append((label, coordinates, wall_values))
            if index == 0:
                self._set_profile_data(
                    coordinates, wall_values, float(points[0, 0]) if vertical and len(entries) == 1 else None)
            color = "red" if len(entries) == 1 else f"C{index % 10}"
            self.ax0.plot(points[:, horizontal], points[:, vertical_axis],
                          "-o", color=color, linewidth=1.5, markersize=3, label=label)
            self.ax1.plot(wall_values, coordinates, "-o", color=color, markersize=3, label=label)
        self.ax0.legend(loc="best")
        self.ax1.legend(loc="best")
        self.ax1.axvline(0, color="black", linewidth=0.7, alpha=0.5)
        self.ax1.set_xlabel(self._current_value_label(result_type))
        self.ax1.set_ylabel("y" if vertical else "Distance along wall")
        title = "All walls" if self.profile_all_walls else f"Wall: {meshes[0][0]}"
        self.ax1.set_title("Soil field along " + title if self.profile_sample_soil else title)
        self.ax1.grid(True, alpha=0.3)

    def _ensure_plot_figure(self):
        if self.fig is None:
            self.fig = Figure(figsize=(12, 8), layout="constrained")
            self.canvas = FigureCanvasQTAgg(self.fig)
            self.canvas.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
            self.canvas.mpl_connect("button_press_event", self.window.inspect_click)
            self.canvas.mpl_connect("button_release_event", lambda event: self._store_current_view())
        else:
            self._clear_click_markers()
            for bar in self.colorbars:
                bar.remove()
            self.colorbars = []
        if self._profile_layout != self.show_profile:
            self.fig.clear()
            if self.show_profile:
                self.ax0, self.ax1 = self.fig.subplots(1, 2)
            else:
                self.ax0 = self.fig.subplots()
                self.ax1 = None
            self._profile_layout = self.show_profile
        else:
            self.ax0.clear()
            if self.ax1 is not None:
                self.ax1.clear()
        self.profile_y_data = self.profile_values = self.profile_gradients = None
        self.wall_profiles = []
        self.current_field_node_ids = self.current_field_xyz = None
        self.current_field_source_values = self.current_field_display_values = None
        self.current_field_grad_x = self.current_field_grad_y = self.current_field_grad_magnitude = None

    def _load_plot_state(self):
        # Unlike the legacy shell, propagate errors to the window's action handler.
        step, result_type, values = self._load_plot_data()
        if not values:
            raise ValueError("No values are available for this result, step and location.")
        if not any(np.any(np.isfinite(value)) for value in values.values()):
            raise ValueError("No finite values are available for this result, step and location.")
        return step, result_type, values, self._compute_plot_arrays(result_type, values)

    def draw_menu(self):
        pass

    def get_available_steps(self):
        return sorted({h.step for h in self.headers
                       if h.name == self.current_result and h.location == self.current_location})

    def get_current_step(self):
        if self.current_result not in self.result_names:
            raise ValueError(f"No result '{self.current_result}' is available.")
        return super().get_current_step()

    def _build_animation_frames(self):
        frames = super()._build_animation_frames()
        headers_by_solution = {self.solution_index: self.headers}
        for index, (_, path) in enumerate(self.solution_paths):
            if index not in headers_by_solution:
                headers_by_solution[index] = self._calculated_headers(scan_result_headers(path))
        return [
            frame for frame in frames
            if any(h.name == frame[1] and str(h.step) == frame[2]
                   and h.location == self.current_location
                   for h in headers_by_solution[frame[0]])
        ]

    def _advance_animation_frame(self, frame_index):
        location = self.current_location
        solution_index, result_name, step = self.animation_frames[frame_index]
        if self.solution_paths and solution_index != self.solution_index:
            self._switch_solution(solution_index - self.solution_index)
        self.current_result = result_name
        self.result_idx = self.result_names.index(result_name)
        self.current_step_str = step
        self.current_location = location
        self.update_plot()

    def _animation_location(self):
        return self.current_location

    def _show_info_popup(self, text):
        self.window.report.setPlainText(text)
        self.window.report.show()


class GidMainWindow(QtWidgets.QMainWindow):
    """Widget-based controls for one solution or a folder of solution pairs."""

    _render_state_names = (
        "fig", "ax0", "ax1", "colorbars", "_profile_layout", "_click_markers",
    )

    def __init__(self, **options):
        super().__init__()
        self.settings = QtCore.QSettings("Kratos-Visualization-Tools", "GiD Results Viewer")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        self.resize(1250, 850)
        self.report = QtWidgets.QPlainTextEdit(self)
        self.report.setReadOnly(True)
        self.report.setWindowFlag(QtCore.Qt.WindowType.Window)
        self.report.setWindowTitle("Coordinate inspection")
        self.report.resize(750, 550)
        self.report.hide()
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(250)
        self.timer.timeout.connect(lambda: self.run_action(self.advance_frame))
        self.frame_index = 0
        self.viewer = QtInteractiveViewer(self, **options)

        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        layout = QtWidgets.QHBoxLayout(central)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(240)
        sidebar = QtWidgets.QWidget()
        self.form = QtWidgets.QFormLayout(sidebar)
        self.form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapAllRows)
        self.form.setContentsMargins(8, 8, 8, 8)
        self.form.setSpacing(4)
        scroll.setWidget(sidebar)
        layout.addWidget(scroll)
        self.plot_layout = plot = QtWidgets.QVBoxLayout()
        self.toolbar = NavigationToolbar2QT(self.viewer.canvas, self)
        plot.addWidget(self.toolbar)
        plot.addWidget(self.viewer.canvas)
        layout.addLayout(plot, 1)

        self.add_model_summary()
        self.solution = self.combo("Solution", [], self.select_solution)
        self.solution.setVisible(bool(self.viewer.solution_paths))
        self.result = self.combo("Result", [], self.select_result)
        self.plot_title = QtWidgets.QLineEdit()
        self.plot_title.setPlaceholderText("Automatic (result @ step)")
        self.plot_title.setClearButtonEnabled(True)
        self.plot_title.setToolTip(
            "Custom text above the picture. Leave empty for the automatic title.")
        self.form.addRow("Plot title", self.plot_title)
        self.button("Apply title", self.apply_plot_title)
        self.plot_title.returnPressed.connect(lambda: self.run_action(self.apply_plot_title))
        self.section_axis = QtWidgets.QComboBox()
        self.section_axis.addItems(["x", "y", "z"])
        self.section_axis.setToolTip("Axis normal to the section plane.")
        self.form.addRow("Section axis", self.section_axis)
        self.section_z = QtWidgets.QLineEdit()
        self.section_z.setToolTip("Coordinate along the selected section axis.")
        self.form.addRow("Section coordinate", self.section_z)
        self.section_button = self.button("Apply section", self.apply_section)
        self.section_z.returnPressed.connect(lambda: self.run_action(self.apply_section))
        self.button("New field…", self.open_calculated_field).setToolTip(
            "Create or edit a calculated field using an arithmetic formula.")
        self.location = self.combo("Location", [], self.select_location)
        self.step = self.combo("Step", [], self.select_step)
        self.component = self.combo("Vector component", VECTOR_COMPONENTS,
                                    lambda value: self.change("current_component", value))
        self.tensor = self.combo("Tensor reduction", TENSOR_COMPONENTS,
                                 lambda value: self.change("current_tensor_component", value))
        self.checks = {}
        for label, attribute in (
            ("Mesh", "show_mesh"), ("Show walls", "show_walls"), ("Gradient", "show_gradient"),
            ("Isolines", "show_isolines"), ("Isoline labels", "show_isoline_labels"),
            ("Profile", "show_profile"), ("Deformation", "show_deformation"),
        ):
            checkbox = QtWidgets.QCheckBox(label)
            self.form.addRow(checkbox)
            checkbox.toggled.connect(
                lambda value, name=attribute: self.run_action(lambda: self.change(name, value)))
            self.checks[attribute] = checkbox
            if attribute == "show_walls":
                checkbox.setToolTip(
                    "Overlay all GiD Linear meshes as bold black lines at their original coordinates, "
                    "without opening a profile.")
            if attribute == "show_mesh":
                self.mesh_quality = self.combo(
                    "Mesh display", ("Result field",) + QUALITY_METRICS,
                    lambda value: self.change("mesh_quality_metric", value))
                self.mesh_quality.setToolTip(
                    "Show the result field with mesh lines, or color surface elements by quality.")
                quality_lines = QtWidgets.QCheckBox("Quality mesh\nlines")
                quality_lines.setToolTip("Show element outlines on mesh quality plots.")
                self.form.addRow(quality_lines)
                quality_lines.toggled.connect(
                    lambda value: self.run_action(
                        lambda: self.change("show_quality_mesh_lines", value)))
                self.checks["show_quality_mesh_lines"] = quality_lines
        self.levels = QtWidgets.QSpinBox()
        self.levels.setRange(2, 1000)
        self.form.addRow("Contour levels", self.levels)
        self.levels.valueChanged.connect(
            lambda value: self.run_action(lambda: self.change("contour_levels", value)))
        self.colormap = self.combo("Colormap", self.viewer.colormaps,
                                   lambda value: self.change("current_colormap", value))
        self.add_color_scale_controls()
        self.wall = self.combo("Profile wall", [], self.select_profile_wall)
        self.wall.setToolTip("Choose wall geometry for exact wall values or soil-field sampling.")
        self.profile_values_source = self.combo(
            "Profile values", ["Wall element values", "Soil field along walls"], self.select_profile_values_source)
        self.profile_values_source.setToolTip(
            "Soil sampling interpolates the surface field at wall coordinates; it is not wall-element stress or strain.")
        self.profile_x = QtWidgets.QLineEdit()
        self.profile_path = QtWidgets.QLineEdit()
        self.profile_path.setPlaceholderText("x,y;x,y;… (blank = vertical)")
        self.form.addRow("Profile x", self.profile_x)
        self.form.addRow("Profile path", self.profile_path)
        self.button("Apply profile", self.apply_profile)
        self.scale = QtWidgets.QDoubleSpinBox()
        self.scale.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
        self.scale.setRange(0.000001, 1e12)
        self.scale.setDecimals(6)
        self.form.addRow("Deformation scale", self.scale)
        self.scale.valueChanged.connect(
            lambda value: self.run_action(lambda: self.change("deformation_scale", value)))
        self.button("Previous step", lambda: self.move_step(-1))
        self.play = self.button("Play / pause", self.toggle_play)
        self.button("Next step", lambda: self.move_step(1))
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.form.addRow(self.slider)
        self.slider.valueChanged.connect(
            lambda index: self.run_action(lambda: self.select_step(self.step.itemText(index))))
        self.button("Save image…", lambda: self.save_file("image"))
        self.button("Settings…", self.open_settings)
        self.profile_export = self.button("Profile CSV…", lambda: self.save_file("profile"))
        self.gradient_export = self.button("Gradient CSV…", lambda: self.save_file("gradient"))
        self.plotter_button = self.button("Open in plotter", self.open_profile_plotter)
        self.coordinate = QtWidgets.QLineEdit()
        self.coordinate.setPlaceholderText("x,y")
        self.form.addRow("Coordinate", self.coordinate)
        self.button("Inspect", self.inspect_typed)
        self.coordinate.returnPressed.connect(lambda: self.run_action(self.inspect_typed))
        self.sync_controls()

    def combo(self, label, values, callback):
        widget = QtWidgets.QComboBox()
        widget.setSizeAdjustPolicy(
            QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        widget.setMinimumContentsLength(12)
        widget.addItems(list(values))
        widget.currentTextChanged.connect(lambda value: self.run_action(lambda: callback(value)))
        self.form.addRow(label, widget)
        return widget

    def add_color_scale_controls(self):
        self.color_scale = self.combo(
            "Color scale", ("linear", "symlog"),
            lambda value: self.change("color_scale", value))
        self.color_linthresh = QtWidgets.QLineEdit()
        self.color_linthresh.setPlaceholderText("auto (1% of range)")
        self.form.addRow("Linear threshold", self.color_linthresh)
        self.button("Apply threshold", self.apply_color_linthresh)

    def apply_color_linthresh(self):
        text = self.color_linthresh.text().strip()
        threshold = float(text) if text else None
        color_normalization(self.viewer.color_scale, threshold, 0.0, 1.0)
        self.change("color_linthresh", threshold)

    def sync_color_scale_controls(self):
        self.set_combo(self.color_scale, ("linear", "symlog"), self.viewer.color_scale)
        self.color_linthresh.setEnabled(self.viewer.color_scale == "symlog")
        if not self.color_linthresh.hasFocus():
            value = self.viewer.color_linthresh
            self.color_linthresh.setText("" if value is None else str(value))

    def button(self, label, callback):
        widget = QtWidgets.QPushButton(label)
        widget.clicked.connect(lambda: self.run_action(callback))
        self.form.addRow(widget)
        return widget

    def add_model_summary(self):
        self.summary = QtWidgets.QPlainTextEdit(self)
        self.summary.setReadOnly(True)
        self.summary.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        self.summary.setWindowFlag(QtCore.Qt.WindowType.Window)
        self.summary.setWindowTitle("Model summary")
        self.summary.resize(800, 550)
        self.summary.hide()
        self.summary_button = self.button("Model summary", self.show_model_summary)

    def model_summary_text(self):
        v = self.viewer
        mesh_path = (v.solution_paths[v.solution_index][0] if v.solution_paths
                     else resolve_mesh_result_paths(str(v.res_path))[0])
        return _model_summary(
            mesh_path, v.res_path, v.all_nodes, v.surface_elements, v.line_meshes, v.headers)

    def show_model_summary(self):
        self.summary.setPlainText(self.model_summary_text())
        self.summary.show()
        self.summary.raise_()
        self.summary.activateWindow()

    def run_action(self, action):
        previous_state = self.viewer.__dict__.copy()
        previous_limits = (self.viewer.ax0.get_xlim(), self.viewer.ax0.get_ylim())
        try:
            action()
            self.sync_controls()
            return True
        except (OSError, ValueError, RuntimeError) as exc:
            self._stop_playback()
            # Axes/colorbars may already have been replaced before rendering failed.
            for name in self._render_state_names:
                previous_state[name] = getattr(self.viewer, name)
            self.viewer.__dict__.update(previous_state)
            self.viewer.animation_scale = None
            message = str(exc)
            try:
                self.viewer.ax0.set_xlim(previous_limits[0])
                self.viewer.ax0.set_ylim(previous_limits[1])
                self.redraw()
            except (OSError, ValueError, RuntimeError) as recovery_error:
                message += f"\nCould not redraw the previous selection: {recovery_error}"
            self.sync_controls()
            self.statusBar().showMessage(message)
            QtWidgets.QMessageBox.warning(self, "GiD viewer", message)
            return False

    def open_calculated_field(self):
        dialog = CalculatedFieldDialog(self)
        dialog.exec()

    def open_settings(self):
        dialog = SettingsDialog(self)
        dialog.exec()

    def _settings_directory(self):
        return _library_directory(self.settings, "settings", "last_settings_directory")

    def _remember_settings_directory(self, directory):
        if not _remember_library_directory(self.settings, "last_settings_directory", directory):
            QtWidgets.QMessageBox.warning(
                self, "Visualization settings",
                "Could not save the last used settings directory. "
                "Check access to the application settings location.")

    def load_settings(self):
        current = self.viewer
        candidate = None
        try:
            filename, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Load visualization settings", str(self._settings_directory()), "Settings (*.json)")
            if not filename:
                return
            candidate = copy(current)
            candidate.fig = candidate.ax0 = candidate.ax1 = None
            candidate.colorbars = []
            candidate._click_markers = []
            candidate._profile_layout = None
            candidate.result_cache = {}
            candidate.animation_scale = None
            candidate.animation_frames = []
            candidate._quality_cache = {}
            candidate._quality_cache_mesh = None
            settings = load_visualization_settings(Path(filename))
            if settings["mode"] != "single":
                raise ValueError("Choose single-solution settings for the current case.")
            args = SimpleNamespace(
                result=current.current_result, step="latest",
                location=None, component=current.current_component,
                tensor_component=current.current_tensor_component, profile_x=current.profile_x,
                profile_path=None, x_tol=current.x_tol, active=None,
                isolines=current.show_isolines, isoline_labels=current.show_isoline_labels,
                profile=current.show_profile, colormap=current.current_colormap,
                color_scale=current.color_scale, color_linthresh=current.color_linthresh,
                contour_levels=current.contour_levels,
            )
            apply_visualization_settings(args, settings)
            candidate.calculated_fields = args.calculated_fields
            candidate.headers = candidate._calculated_headers(
                [header for header in current.headers if header.header_line >= 0])
            candidate.result_names = sorted({header.name for header in candidate.headers})
            if args.result not in candidate.result_names:
                raise ValueError(f"Result '{args.result}' is unavailable in {current.res_path.name}.")
            candidate.current_result = args.result
            candidate.result_idx = candidate.result_names.index(args.result)
            candidate.current_step_str = str(args.step)
            candidate.current_location = args.location
            candidate.get_current_step()
            if args.component not in VECTOR_COMPONENTS or args.tensor_component not in TENSOR_COMPONENTS:
                raise ValueError("The settings contain an unsupported vector or tensor component.")
            candidate.current_component = args.component
            candidate.current_tensor_component = args.tensor_component
            if args.colormap not in candidate.colormaps:
                raise ValueError(f"Unsupported colormap '{args.colormap}'.")
            candidate.current_colormap = args.colormap
            candidate.colormap_idx = candidate.colormaps.index(args.colormap)
            color_normalization(args.color_scale, args.color_linthresh, 0.0, 1.0)
            candidate.color_scale = args.color_scale
            candidate.color_linthresh = args.color_linthresh
            candidate.deformation_scale = args.initial_deformation_scale
            if not math.isfinite(candidate.deformation_scale) or candidate.deformation_scale <= 0:
                raise ValueError("Deformation magnification must be a positive finite number.")
            candidate.show_deformation = (
                args.initial_show_deformation and candidate._is_displacement_result())
            candidate.profile_x, candidate.x_tol = float(args.profile_x), float(args.x_tol)
            path = parse_profile_path(args.profile_path)
            if (not math.isfinite(candidate.profile_x) or not math.isfinite(candidate.x_tol)
                    or candidate.x_tol < 0
                    or (path and any(not math.isfinite(c) for point in path for c in point))):
                raise ValueError("Profile coordinates and tolerance must be finite; tolerance cannot be negative.")
            candidate.profile_path = tuple(path) if path else None
            candidate.profile_nodes = detect_profile_nodes(
                candidate._profile_section_nodes(), candidate.line_meshes,
                candidate.profile_x, candidate.x_tol)
            candidate.profile_wall = None
            candidate.profile_all_walls = candidate.profile_sample_soil = False
            candidate.show_gradient, candidate.show_mesh = args.initial_show_gradient, args.initial_show_mesh
            candidate.show_walls = args.initial_show_walls
            candidate.show_isolines, candidate.show_isoline_labels = bool(args.isolines), bool(args.isoline_labels)
            candidate.show_profile = bool(args.profile)
            candidate.mesh_quality_metric = "Result field"
            if (not isinstance(args.contour_levels, int) or isinstance(args.contour_levels, bool)
                    or not 2 <= args.contour_levels <= 1000):
                raise ValueError("Contour levels must be an integer between 2 and 1000.")
            candidate.contour_levels = args.contour_levels
            candidate.plot_title = args.plot_title.strip()
            if args.active is None:
                candidate.active_filter = None
            elif current.active_filter is None or args.active != current.active_filter.name:
                raise ValueError(
                    f"Settings require active submodelpart '{args.active}'. "
                    "Open the current case with that active filter before loading these settings.")
            candidate._reset_view_bounds()
            if args.xlim is not None:
                candidate.view_xlim = args.xlim
            if args.ylim is not None:
                candidate.view_ylim = args.ylim
            candidate.update_plot()
            toolbar = NavigationToolbar2QT(candidate.canvas, self)
        except (OSError, ValueError, TypeError, OverflowError, RuntimeError) as error:
            if candidate is not None and candidate.fig is not None:
                if candidate.canvas is not current.canvas:
                    candidate.canvas.close()
                    candidate.canvas.deleteLater()
                candidate.fig.clear()
            message = f"Could not load settings: {error}"
            self.statusBar().showMessage(message)
            QtWidgets.QMessageBox.warning(self, "Visualization settings", message)
            return
        self._stop_playback()
        old_toolbar = self.toolbar
        self.plot_layout.replaceWidget(old_toolbar, toolbar)
        self.plot_layout.replaceWidget(current.canvas, candidate.canvas)
        self.viewer, self.toolbar = candidate, toolbar
        self.frame_index = 0
        if hasattr(self, "_calculated_field_draft"):
            del self._calculated_field_draft
        old_toolbar.close()
        old_toolbar.deleteLater()
        current.canvas.close()
        current.canvas.deleteLater()
        current.fig.clear()
        candidate.canvas.show()
        toolbar.show()
        self.sync_controls()
        self._remember_settings_directory(Path(filename).parent)
        message = f"Loaded settings: {filename}"
        unavailable = sorted(set(candidate.calculated_fields) - set(candidate.result_names))
        if unavailable:
            message += "; unavailable calculated fields: " + ", ".join(unavailable)
        self.statusBar().showMessage(message, 10000)

    def define_calculated_field(self, name, formula):
        original = [header for header in self.viewer.headers if header.header_line >= 0]
        validate_calculated_field_name(name)
        if any(header.name.casefold() == name.casefold() for header in original):
            raise ValueError("Choose a display name different from an original result field.")
        if any(key != name and key.casefold() == name.casefold()
               for key in self.viewer.calculated_fields):
            raise ValueError("A calculated field with this name already exists.")
        expression = FieldExpression(formula, original)
        if not expression.steps:
            raise ValueError("The input fields have no common time steps.")
        step = self.viewer.get_current_step()
        if step not in expression.steps:
            step = expression.steps[-1]
        values = expression.evaluate(
            self.viewer.node_ids,
            lambda source, location: self.viewer._load_cached_values(source, step, location),
            self.viewer.tri,
            coordinates=self.viewer.pts,
        )
        self._stop_playback()
        v = self.viewer
        v.calculated_fields = {**v.calculated_fields, name: formula}
        v.headers = v._calculated_headers(original)
        v.result_names = sorted({header.name for header in v.headers})
        v.current_result = name
        v.result_idx = v.result_names.index(name)
        v.current_location = "OnNodes"
        v.current_step_str = str(step)
        v.show_deformation = False
        v.show_gradient = False
        v.result_cache = {key: value for key, value in v.result_cache.items()
                          if key[0] not in v.calculated_fields}
        v.result_cache[(name, step, "OnNodes")] = ("Scalar", values)
        self.redraw()

    @staticmethod
    def set_combo(widget, values, selected):
        widget.blockSignals(True)
        widget.clear()
        widget.addItems([str(value) for value in values])
        widget.setCurrentText(str(selected))
        widget.blockSignals(False)

    def sync_controls(self):
        v = self.viewer
        if not self.plot_title.hasFocus():
            self.plot_title.setText(v.plot_title)
        if v.profile_skipped_walls:
            self.statusBar().showMessage("Skipped walls without results: " + ", ".join(v.profile_skipped_walls))
        elif self.statusBar().currentMessage().startswith("Skipped walls without results:"):
            self.statusBar().clearMessage()
        current_step = v.get_current_step()
        if self.summary.isVisible():
            self.summary.setPlainText(self.model_summary_text())
        self.setWindowTitle(f"GiD Viewer — {v.open_file_name}")
        self.solution.blockSignals(True)
        self.solution.clear()
        for _, result_path in v.solution_paths:
            self.solution.addItem(result_path.name, str(result_path))
            self.solution.setItemData(
                self.solution.count() - 1, str(result_path), QtCore.Qt.ItemDataRole.ToolTipRole)
        self.solution.setCurrentIndex(v.solution_index if v.solution_paths else -1)
        self.solution.setToolTip(str(v.res_path))
        self.form.labelForField(self.solution).setText(
            f"Solution ({len(v.solution_paths)})")
        self.solution.blockSignals(False)
        self.set_combo(self.result, v.result_names, v.current_result)
        unavailable = sorted(set(v.calculated_fields) - set(v.result_names))
        self.result.setToolTip(
            "Unavailable calculated fields in this stage: " + ", ".join(unavailable)
            if unavailable else v.calculated_fields.get(v.current_result, v.current_result))
        if unavailable:
            self.statusBar().showMessage(
                "Unavailable calculated fields in this stage: " + ", ".join(unavailable))
        headers = [h for h in v.headers if h.name == v.current_result]
        self.set_combo(self.location, sorted({h.location for h in headers}), v.current_location)
        steps = sorted({h.step for h in headers if h.location == v.current_location})
        self.set_combo(self.step, steps, current_step)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(0, len(steps) - 1))
        self.slider.setValue(steps.index(current_step) if current_step in steps else 0)
        self.slider.blockSignals(False)
        result_type = next(h.result_type.lower() for h in headers if h.location == v.current_location)
        self.set_combo(self.component, VECTOR_COMPONENTS, v.current_component)
        self.set_combo(self.tensor, TENSOR_COMPONENTS, v.current_tensor_component)
        self.component.setEnabled(result_type == "vector")
        self.tensor.setEnabled(result_type == "matrix")
        deformation = result_type == "vector" and v._is_displacement_result()
        self.checks["show_deformation"].setEnabled(deformation)
        self.scale.setEnabled(deformation)
        geometric_profile = v.profile_wall is None and not v.profile_all_walls
        self.set_combo(self.profile_values_source, ["Wall element values", "Soil field along walls"],
                       "Soil field along walls" if v.profile_sample_soil else "Wall element values")
        self.profile_values_source.setEnabled(not geometric_profile)
        self.checks["show_gradient"].setEnabled(v.tri is not None and geometric_profile)
        self.checks["show_isoline_labels"].setEnabled(v.show_isolines)
        self.checks["show_walls"].setEnabled(any(elements for _, _, elements in v.line_meshes))
        for attribute, widget in self.checks.items():
            widget.blockSignals(True)
            widget.setChecked(getattr(v, attribute))
            widget.blockSignals(False)
        self.set_combo(self.mesh_quality, ("Result field",) + QUALITY_METRICS,
                       v.mesh_quality_metric)
        self.mesh_quality.setEnabled(v.show_mesh)
        self.checks["show_quality_mesh_lines"].setEnabled(
            v.show_mesh and v.mesh_quality_metric != "Result field")
        for widget, value in ((self.scale, v.deformation_scale), (self.levels, v.contour_levels)):
            widget.blockSignals(True)
            widget.setValue(value)
            widget.blockSignals(False)
        self.set_combo(self.colormap, v.colormaps, v.current_colormap)
        self.sync_color_scale_controls()
        self.wall.blockSignals(True)
        self.wall.clear()
        self.wall.addItem("None (geometric profile)", None)
        occurrences = {}
        for index, (name, _, _) in enumerate(v.line_meshes):
            occurrence = occurrences.get(name, 0)
            occurrences[name] = occurrence + 1
            key = (name, occurrence)
            self.wall.addItem(f"{name} [line mesh {index + 1}]", key)
            if key == v.profile_wall:
                self.wall.setCurrentIndex(index + 1)
        if len(v.line_meshes) > 1 or v.profile_all_walls:
            self.wall.addItem("All line meshes (all walls)", "all")
            if v.profile_all_walls:
                self.wall.setCurrentIndex(self.wall.count() - 1)
        self.wall.setEnabled(bool(v.line_meshes))
        self.wall.blockSignals(False)
        self.profile_x.setEnabled(geometric_profile)
        self.profile_path.setEnabled(geometric_profile)
        has_section = isinstance(v.all_nodes, SectionNodes)
        self.section_axis.setVisible(has_section)
        self.form.labelForField(self.section_axis).setVisible(has_section)
        self.section_z.setVisible(has_section)
        self.form.labelForField(self.section_z).setVisible(has_section)
        self.section_button.setVisible(has_section)
        if has_section:
            self.section_axis.setCurrentText(v.all_nodes.axis)
            if not self.section_z.hasFocus():
                self.section_z.setText(str(v.all_nodes.coordinate))
        horizontal, vertical = ("xyz"[i] for i in v._plot_axes())
        self.form.labelForField(self.profile_x).setText(f"Profile {horizontal}")
        self.profile_path.setPlaceholderText(f"{horizontal},{vertical};{horizontal},{vertical};… (blank = vertical)")
        self.coordinate.setPlaceholderText(f"{horizontal},{vertical}")
        if not self.profile_x.hasFocus():
            self.profile_x.setText(str(v.profile_x))
        if not self.profile_path.hasFocus():
            self.profile_path.setText(";".join(f"{x},{y}" for x, y in (v.profile_path or ())))
        self.profile_export.setEnabled(v.show_profile and v.profile_values is not None)
        self.plotter_button.setEnabled(v.show_profile and v.profile_values is not None)
        self.gradient_export.setEnabled(v.show_gradient and v.current_field_grad_x is not None)
        self.play.setText("Pause" if self.timer.isActive() else "Play")

    def redraw(self):
        if self.viewer.ax0 is not None:
            self.viewer._store_current_view()
        self.viewer.update_plot()
        self.toolbar.update()

    def apply_plot_title(self):
        self.change("plot_title", self.plot_title.text().strip())

    def change(self, attribute, value):
        if attribute in ("current_component", "current_tensor_component", "show_gradient",
                         "show_mesh", "mesh_quality_metric"):
            self._stop_playback()
        setattr(self.viewer, attribute, value)
        self.redraw()

    def select_result(self, value):
        v = self.viewer
        self._stop_playback()
        v._jump_to_result(v.result_names.index(value) - v.result_idx)

    def select_solution(self, value):
        self._stop_playback()
        index = self.solution.currentIndex()
        self.viewer._switch_solution(index - self.viewer.solution_index)

    def select_location(self, value):
        self._stop_playback()
        self.viewer.current_location = value
        self.viewer.current_step_str = "latest"
        self.redraw()

    def select_step(self, value):
        self._stop_playback()
        self.viewer.current_step_str = value
        self.redraw()

    def move_step(self, offset):
        self._stop_playback()
        index = self.step.currentIndex() + offset
        if len(self.viewer.solution_paths) > 1 and not 0 <= index < self.step.count():
            self.viewer.current_step_str = "latest"
            self.viewer._switch_solution(1 if offset > 0 else -1)
            steps = self.viewer.get_available_steps()
            if not steps:
                raise ValueError("No time steps are available in the selected stage.")
            self.select_step(str(steps[0] if offset > 0 else steps[-1]))
        else:
            self.select_step(self.step.itemText(index % self.step.count()))

    def _stop_playback(self):
        self.timer.stop()
        self.viewer.animation_scale = None

    def toggle_play(self):
        if self.timer.isActive():
            self._stop_playback()
            self.redraw()
        else:
            self.viewer.animation_frames = self.viewer._build_animation_frames()
            if len(self.viewer.animation_frames) > 1:
                self.viewer.animation_scale = self.viewer._calculate_animation_scale()
                current = (self.viewer.solution_index, self.viewer.current_result,
                           str(self.viewer.get_current_step()))
                self.frame_index = (self.viewer.animation_frames.index(current)
                                    if current in self.viewer.animation_frames else -1)
                self.redraw()
                self.timer.start()

    def advance_frame(self):
        self.frame_index = (self.frame_index + 1) % len(self.viewer.animation_frames)
        self.viewer._advance_animation_frame(self.frame_index)

    def select_profile_wall(self, value):
        if self.viewer.show_gradient:
            self._stop_playback()
        selection = self.wall.currentData()
        self.viewer.profile_all_walls = selection == "all"
        self.viewer.profile_wall = None if self.viewer.profile_all_walls else selection
        if self.viewer.profile_wall is not None or self.viewer.profile_all_walls:
            self.viewer.show_gradient = False
            self.viewer.show_profile = True
        self.redraw()

    def select_profile_values_source(self, value):
        self.viewer.profile_sample_soil = value == "Soil field along walls"
        self.redraw()

    def apply_profile(self):
        if self.viewer.profile_wall is not None or self.viewer.profile_all_walls:
            self.viewer.show_profile = True
            self.redraw()
            return
        x = float(self.profile_x.text())
        path = parse_profile_path(self.profile_path.text())
        if not math.isfinite(x) or (path and any(not math.isfinite(c) for p in path for c in p)):
            raise ValueError("Profile coordinates must be finite.")
        self.viewer.profile_x = x
        self.viewer.profile_path = tuple(path) if path else None
        self.viewer.profile_nodes = detect_profile_nodes(
            self.viewer._profile_section_nodes(), self.viewer.line_meshes, x, self.viewer.x_tol)
        self.viewer.show_profile = True
        self.redraw()

    def apply_section(self):
        self._stop_playback()
        self.viewer.set_section(self.section_axis.currentText(), float(self.section_z.text()))
        self.viewer.update_plot()
        self.toolbar.update()

    def inspect_typed(self):
        coordinates = self.coordinate.text().split(",")
        if len(coordinates) != 2:
            horizontal, vertical = ("xyz"[i] for i in self.viewer._plot_axes())
            raise ValueError(f"Enter a coordinate as {horizontal},{vertical}.")
        x, y = map(float, coordinates)
        if not math.isfinite(x) or not math.isfinite(y):
            raise ValueError("Inspection coordinates must be finite.")
        self.viewer._inspect_coordinate(x, y, source="Qt")

    def inspect_click(self, event):
        if (hasattr(self, "toolbar") and not self.toolbar.mode
                and event.button == 1 and event.inaxes == self.viewer.ax0
                and event.xdata is not None and event.ydata is not None):
            self.run_action(lambda: self.viewer._inspect_coordinate(event.xdata, event.ydata))

    def save_file(self, kind):
        suffix, filters = {
            "image": (".png", "Image (*.png *.pdf *.svg)"),
            "settings": (".json", "Settings (*.json)"),
            "profile": (".csv", "CSV (*.csv)"),
            "gradient": (".csv", "CSV (*.csv)"),
        }[kind]
        suggested = Path(f"{sanitize_filename_part(self.viewer.current_result) or 'result'}_{kind}{suffix}")
        if kind == "settings":
            suggested = self._settings_directory() / suggested
        filename, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, f"Save {kind}", str(suggested), filters)
        if not filename:
            return
        path = Path(filename)
        if kind == "image":
            saved = self.viewer.save_current_plot(path)
        elif kind == "settings":
            saved = self.viewer.save_current_settings(path)
            self._remember_settings_directory(path.parent)
        elif kind == "profile":
            saved = self.viewer.export_profile_data(path, strict=True)
        else:
            saved = self.viewer.export_current_field_data(path, strict=True)
        self.statusBar().showMessage(f"Saved {kind}: {saved}", 10000)

    def open_profile_plotter(self, *, include_difference=False):
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Choose where to save the profile bundle")
        if not folder:
            return
        config = save_profile_bundle(
            self.viewer, folder, include_difference=include_difference)
        self.statusBar().showMessage(f"Saved profile bundle: {config.parent}")
        self.launch_profile_plotter(config)

    def launch_profile_plotter(self, config):
        # Tk/Agg backend changes in the plotter must not affect the Qt GiD viewer.
        process = QtCore.QProcess()
        environment = QtCore.QProcessEnvironment.systemEnvironment()
        package_root = str(Path(__file__).resolve().parents[2])
        existing = environment.value("PYTHONPATH")
        environment.insert("PYTHONPATH", package_root + (";" + existing if existing else ""))
        process.setProcessEnvironment(environment)
        process.setProgram(sys.executable)
        process.setArguments([
            "-m", "kratos_visualization_tools.saved_results", str(config), "--show"])
        processes = getattr(self, "_plotter_processes", None)
        if processes is None:
            processes = self._plotter_processes = []
        processes.append(process)

        def report_failure(message):
            self.statusBar().showMessage(message)
            QtWidgets.QMessageBox.warning(self, "Saved-results plotter", message)

        def finished(code, status):
            if code != 0 or status == QtCore.QProcess.ExitStatus.CrashExit:
                details = bytes(process.readAllStandardError()).decode(errors="replace")
                details += bytes(process.readAllStandardOutput()).decode(errors="replace")
                report_failure(f"Plotter failed (exit {code}).\n{details}")
            processes.remove(process)
            process.deleteLater()

        process.finished.connect(finished)
        def failed(error):
            if error == QtCore.QProcess.ProcessError.FailedToStart:
                report_failure(f"Could not run plotter: {process.errorString()}")
                processes.remove(process)
                process.deleteLater()

        process.errorOccurred.connect(failed)
        process.start()

    def closeEvent(self, event):
        self.timer.stop()
        self.viewer._stop_animation()
        self.report.close()
        self.viewer.canvas.close()
        self.viewer.fig.clear()
        super().closeEvent(event)


class SettingsDialog(QtWidgets.QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.setWindowTitle("Visualization settings")
        layout = QtWidgets.QVBoxLayout(self)
        note = QtWidgets.QLabel("Save this visualization or load settings onto the current case.")
        note.setWordWrap(True)
        layout.addWidget(note)
        save = QtWidgets.QPushButton("Save settings…")
        save.clicked.connect(lambda: window.run_action(lambda: window.save_file("settings")))
        layout.addWidget(save)
        load = QtWidgets.QPushButton("Load settings…")
        load.clicked.connect(window.load_settings)
        layout.addWidget(load)
        close = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Close)
        close.rejected.connect(self.reject)
        layout.addWidget(close)


class CalculatedFieldDialog(QtWidgets.QDialog):
    def __init__(self, window):
        super().__init__(window)
        self.window = window
        self.settings = QtCore.QSettings("Kratos-Visualization-Tools", "GiD Results Viewer")
        self.setWindowTitle("Calculated field")
        self.resize(660, 650)
        layout = QtWidgets.QFormLayout(self)
        self.name = QtWidgets.QComboBox()
        self.name.setEditable(True)
        self.name.addItems(list(window.viewer.calculated_fields))
        current = window.viewer.current_result
        default_name = current if current in window.viewer.calculated_fields else "CALCULATED_FIELD"
        name, formula = getattr(window, "_calculated_field_draft", (
            default_name, window.viewer.calculated_fields.get(default_name, "")))
        self.name.setCurrentText(name)
        self.name.setToolTip("Descriptive display name for the plot; spaces and punctuation are allowed.")
        layout.addRow("Display name", self.name)
        self.formula = QtWidgets.QPlainTextEdit()
        self.formula.setMinimumHeight(120)
        self.formula.setPlainText(formula)
        self.formula.setPlaceholderText(
            "A = abs(WATER_PRESSURE)\nIND = A / median(A)")
        layout.addRow("Formula", self.formula)
        self.input = QtWidgets.QComboBox()
        self.input.addItems(list(COORDINATES) + sorted({
            h.name for h in window.viewer.headers
            if h.header_line >= 0 and h.name.casefold() not in ("x", "y")}))
        self.component = QtWidgets.QComboBox()
        self.input.currentTextChanged.connect(self._components)
        self._components()
        layout.addRow("Input field", self.input)
        layout.addRow("Component", self.component)
        insert = QtWidgets.QPushButton("Insert input")
        insert.clicked.connect(self._insert_input)
        layout.addRow(insert)
        operations = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(operations)
        for index, token in enumerate(("+", "-", "*", "/", "(", ")") + FUNCTIONS):
            button = QtWidgets.QPushButton(token)
            button.clicked.connect(
                lambda checked=False, text=token: self.formula.insertPlainText(
                    text + "(" if text in FUNCTIONS else text))
            grid.addWidget(button, index // 5, index % 5)
        layout.addRow(operations)
        help_text = QtWidgets.QLabel(
            "Result names are case-insensitive. Use STRESS.xx, STRESS.yy or STRESS.trace.\n"
            "X / Y: undeformed mesh coordinates. Assign variables on separate lines;\n"
            "the last line's value is displayed under Display name.\n"
            "abs / mag: scalar absolute value or vector magnitude.\n"
            "sqrt: square root of a non-negative scalar.\n"
            "median(expr): one median over valid nodes, applied to all valid nodes.\n"
            "min(a,b) / max(a,b): pointwise. grad: magnitude; grad_x / grad_y: components.\n"
            "Inputs use the same step; Gauss-point data is projected to nodes.\n"
            "Calculated fields produce scalars. Units are not converted automatically.")
        help_text.setWordWrap(True)
        layout.addRow(help_text)
        file_buttons = QtWidgets.QWidget()
        file_layout = QtWidgets.QHBoxLayout(file_buttons)
        file_layout.setContentsMargins(0, 0, 0, 0)
        save_button = QtWidgets.QPushButton("Save formula...")
        load_button = QtWidgets.QPushButton("Load formula...")
        save_button.clicked.connect(self.save_formula)
        load_button.clicked.connect(self.load_formula)
        file_layout.addWidget(save_button)
        file_layout.addWidget(load_button)
        layout.addRow(file_buttons)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Apply |
            QtWidgets.QDialogButtonBox.StandardButton.Close)
        buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Apply).clicked.connect(self._apply)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)
        self.name.currentTextChanged.connect(self._select_definition)
        self.formula.textChanged.connect(self._remember_draft)

    def _select_definition(self, name):
        if name in self.window.viewer.calculated_fields:
            self.formula.setPlainText(self.window.viewer.calculated_fields[name])
        self._remember_draft()

    def _remember_draft(self):
        self.window._calculated_field_draft = (
            self.name.currentText(), self.formula.toPlainText())

    @staticmethod
    def _validate_formula_file(data):
        if not isinstance(data, dict):
            raise ValueError("Formula JSON must be an object with 'name' and 'formula' strings.")
        name, formula = data.get("name"), data.get("formula")
        validate_calculated_field_name(name)
        if not isinstance(formula, str) or not formula.strip():
            raise ValueError("Formula must be a non-empty string.")
        return name.strip(), formula

    def _formula_directory(self):
        return _library_directory(self.settings, "formulas", "last_formula_directory")

    def _remember_formula_directory(self, directory):
        if not _remember_library_directory(self.settings, "last_formula_directory", directory):
            QtWidgets.QMessageBox.warning(
                self, "Calculated field",
                "Could not save the last used formula directory. "
                "Check access to the application settings location.")

    def save_formula(self):
        try:
            name, formula = self._validate_formula_file({
                "name": self.name.currentText(), "formula": self.formula.toPlainText()})
            filename_stem = sanitize_filename_part(name).strip(".") or "formula"
            reserved = {"CON", "PRN", "AUX", "NUL"} | {
                f"{prefix}{number}" for prefix in ("COM", "LPT") for number in range(1, 10)}
            if filename_stem.split(".", 1)[0].upper() in reserved:
                filename_stem = "_" + filename_stem
            filename, _ = QtWidgets.QFileDialog.getSaveFileName(
                self, "Save calculated field", str(self._formula_directory() / f"{filename_stem}.json"),
                "JSON files (*.json)")
            if not filename:
                return
            path = Path(filename)
            if not path.suffix:
                path = path.with_suffix(".json")
            path.write_text(json.dumps({"name": name, "formula": formula}, indent=2) + "\n",
                            encoding="utf-8")
            self._remember_formula_directory(path.parent)
        except (OSError, ValueError) as error:
            QtWidgets.QMessageBox.warning(self, "Calculated field", f"Could not save formula: {error}")

    def load_formula(self):
        try:
            filename, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Load calculated field", str(self._formula_directory()), "JSON files (*.json)")
            if not filename:
                return
            path = Path(filename)
            data = json.loads(path.read_text(encoding="utf-8"))
            name, formula = self._validate_formula_file(data)
        except (OSError, ValueError) as error:
            QtWidgets.QMessageBox.warning(self, "Calculated field", f"Could not load formula: {error}")
            return
        self.name.setCurrentText(name)
        self.formula.setPlainText(formula)
        self._remember_draft()
        self._remember_formula_directory(path.parent)

    def done(self, result):
        self._remember_draft()
        super().done(result)

    def _components(self):
        name = self.input.currentText()
        result_type = ("scalar" if name in COORDINATES else next(
            h.result_type.lower() for h in self.window.viewer.headers if h.name == name))
        self.component.clear()
        self.component.addItems(
            list(TENSOR_ATTRIBUTES) if result_type == "matrix" else
            ["whole vector"] + list(VECTOR_COMPONENTS) if result_type == "vector" else ["scalar"])

    def _insert_input(self):
        component = self.component.currentText()
        self.formula.insertPlainText(self.input.currentText() +
                                     ("." + component if component not in ("scalar", "whole vector") else ""))
        self.formula.setFocus()

    def _apply(self):
        self._remember_draft()
        if self.window.run_action(lambda: self.window.define_calculated_field(
                self.name.currentText().strip(), self.formula.toPlainText().strip())):
            self.accept()


def render_plot_gui(**options):
    """Launch the optional Qt window; reuse an existing application's event loop."""
    return _render_gui(GidMainWindow, options)


def _render_gui(window_type, options):
    app = QtWidgets.QApplication.instance()
    owns_app = app is None
    if app is None:
        app = QtWidgets.QApplication([])
    window = window_type(**options)
    window.show()
    # Keep the window alive when an embedding caller owns the event loop.
    windows = getattr(app, "_gid_windows", None)
    if windows is None:
        windows = app._gid_windows = []
    windows.append(window)
    window.destroyed.connect(lambda: windows.remove(window))
    if owns_app:
        app.exec()
    return window
