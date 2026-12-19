import json

import pytest

import plot_saved_results as psr


@pytest.mark.parametrize(
    ("points", "expected_marker"),
    [
        ([(1.0, 2.0)], "x"),
        ([(1.0, 2.0), (1.0, 2.0)], "x"),
        ([(1.0, 2.0), (2.0, 2.0)], "None"),
        ([(1.0, 2.0), (1.0, 3.0)], "None"),
        ([(1.0, 2.0), (2.0, 3.0)], "None"),
    ],
)
def test_point_only_marker_depends_on_both_coordinates(points, expected_marker):
    from kratos_visualization_tools.saved_results import building, primitives

    series = building._series_style(
        {"marker": "x", "marker_on_point_only": True}, points
    )
    figure, axes = primitives.plt.subplots()
    try:
        line, = primitives._plot_on_axis(axes, [series])
        assert line.get_marker() == expected_marker
        assert line.get_markevery() == ([0] if expected_marker == "x" else None)
        assert list(zip(line.get_xdata(), line.get_ydata())) == points
    finally:
        primitives.plt.close(figure)


def test_point_only_marker_defaults_to_circle_without_changing_normal_markers():
    from kratos_visualization_tools.saved_results import building, primitives

    point = building._series_style({"marker_on_point_only": True}, [(0.0, 0.0)])
    normal = building._series_style(
        {"marker": "^", "line_style": "None"}, [(0.0, 0.0), (1.0, 1.0)]
    )
    figure, axes = primitives.plt.subplots()
    try:
        lines = primitives._plot_on_axis(axes, [point, normal])
        assert [line.get_marker() for line in lines] == ["o", "^"]
    finally:
        primitives.plt.close(figure)


@pytest.mark.parametrize(
    "spec",
    [
        {"marker_on_point_only": "true"},
        {"marker_on_point_only": True, "line_style": "None"},
        {"marker_on_point_only": True, "line_style": ""},
        {"marker_on_point_only": True, "marker": "None"},
    ],
)
def test_point_only_marker_rejects_invalid_options(spec):
    from kratos_visualization_tools.saved_results import building

    with pytest.raises(ValueError, match="marker_on_point_only"):
        building._series_style(spec, [(0.0, 0.0)])


def test_equal_aspect_keeps_mohr_circle_radii_equal_on_screen():
    from kratos_visualization_tools.saved_results import figures, primitives

    figure, axes = primitives.plt.subplots(layout="constrained")
    try:
        axes.plot([50, 150], [0, 50])
        options = figures._axis_options({"aspect": "equal"}, {})
        primitives._apply_axis_options(axes, options)
        figure.canvas.draw()
        center, right, top = axes.transData.transform([(100, 0), (150, 0), (100, 50)])
        assert right[0] - center[0] == pytest.approx(top[1] - center[1])
    finally:
        primitives.plt.close(figure)


@pytest.mark.parametrize("coordinate", ["x", "y"])
@pytest.mark.parametrize("values", [(-300.020, -299.995), (0.0, 0.0), (1e7, 2e7)])
def test_linear_ticks_show_full_values_without_offset(coordinate, values):
    from kratos_visualization_tools.saved_results import primitives

    figure, axes = primitives.plt.subplots(layout="constrained")
    try:
        axes.plot(values if coordinate == "x" else [0, 10],
                  values if coordinate == "y" else [0, 10])
        primitives._apply_axis_options(axes, primitives.AxisOptions())
        figure.canvas.draw()
        axis = axes.xaxis if coordinate == "x" else axes.yaxis
        assert axis.get_offset_text().get_text() == ""
        for value, label in zip(axis.get_ticklocs(), axis.get_ticklabels()):
            text = label.get_text().replace("\N{MINUS SIGN}", "-")
            assert float(text) == pytest.approx(value, abs=1e-6)
    finally:
        primitives.plt.close(figure)


@pytest.mark.parametrize("values", [(-2e-15, 3e-15), (-3e-7, -1e-7), (0.0, 0.0),
                                     (0.0009, 0.00099)])
def test_near_zero_y_data_use_default_limits_without_multiplier(values):
    from kratos_visualization_tools.saved_results import primitives

    figure, axes = primitives.plt.subplots(layout="constrained")
    try:
        axes.plot([0, 10], values)
        primitives._apply_axis_options(axes, primitives.AxisOptions())
        figure.canvas.draw()
        assert axes.get_ylim() == pytest.approx((-0.001, 0.001))
        assert axes.yaxis.get_offset_text().get_text() == ""
        for value, label in zip(axes.yaxis.get_ticklocs(), axes.yaxis.get_ticklabels()):
            text = label.get_text().replace("\N{MINUS SIGN}", "-")
            assert float(text) == pytest.approx(value, abs=1e-12)
    finally:
        primitives.plt.close(figure)


def test_explicit_y_limits_override_default_and_show_full_values():
    from kratos_visualization_tools.saved_results import figures, primitives

    figure, axes = primitives.plt.subplots(layout="constrained")
    try:
        axes.plot([0, 1], [-2e-8, 3e-8])
        options = figures._axis_options({"ylim": [-5e-8, 5e-8]}, {})
        primitives._apply_axis_options(axes, options)
        figure.canvas.draw()
        assert axes.get_ylim() == pytest.approx((-5e-8, 5e-8))
        assert axes.yaxis.get_offset_text().get_text() == ""
        for value, label in zip(axes.yaxis.get_ticklocs(), axes.yaxis.get_ticklabels()):
            text = label.get_text().replace("\N{MINUS SIGN}", "-")
            assert float(text) == pytest.approx(value, abs=1e-15)
    finally:
        primitives.plt.close(figure)


@pytest.mark.parametrize("values", [(0.0, 0.001), (-0.002, 0.0)])
def test_y_data_at_or_beyond_threshold_keep_autoscaling(values):
    from kratos_visualization_tools.saved_results import primitives

    figure, axes = primitives.plt.subplots()
    try:
        axes.plot([0, 1], values)
        expected = axes.get_ylim()
        primitives._apply_axis_options(axes, primitives.AxisOptions())
        assert axes.get_ylim() == pytest.approx(expected)
    finally:
        primitives.plt.close(figure)


def test_near_zero_y_limits_do_not_apply_to_log_axes():
    from kratos_visualization_tools.saved_results import primitives

    figure, axes = primitives.plt.subplots()
    try:
        axes.plot([0, 1], [1e-8, 1e-7])
        primitives._apply_axis_options(axes, primitives.AxisOptions(yscale="log"))
        assert axes.get_ylim()[0] > 0
        assert axes.get_ylim()[1] < 0.001
    finally:
        primitives.plt.close(figure)


def test_near_zero_default_respects_inverted_y_axis():
    from kratos_visualization_tools.saved_results import primitives

    figure, axes = primitives.plt.subplots()
    try:
        axes.plot([0, 1], [-1e-8, 1e-8])
        primitives._apply_axis_options(axes, primitives.AxisOptions(invert_yaxis=True))
        assert axes.get_ylim() == pytest.approx((0.001, -0.001))
    finally:
        primitives.plt.close(figure)


def test_dense_linear_x_axis_uses_spaced_readable_ticks():
    from kratos_visualization_tools.saved_results import primitives

    figure, axes = primitives.plt.subplots(figsize=(6.4, 4.8), layout="constrained")
    try:
        x_values = [-index / 5000 for index in range(1001)]
        axes.plot(x_values, [index for index in range(len(x_values))])
        primitives._apply_axis_options(axes, primitives.AxisOptions())
        figure.canvas.draw()

        visible_labels = [
            label
            for value, label in zip(axes.get_xticks(), axes.get_xticklabels())
            if axes.get_xlim()[0] <= value <= axes.get_xlim()[1] and label.get_text()
        ]
        assert len(visible_labels) <= 7
        renderer = figure.canvas.get_renderer()
        boxes = [label.get_window_extent(renderer) for label in visible_labels]
        assert all(left.x1 < right.x0 for left, right in zip(boxes, boxes[1:]))
    finally:
        primitives.plt.close(figure)


def test_configured_axis_limits_prevent_close_value_tick_overlap():
    from kratos_visualization_tools.saved_results import figures, primitives

    values = [
        (166.67641666666668, 200.01170000000002),
        (166.6763966666667, 200.01167),
    ]
    figure, axes = primitives.plt.subplots(layout="constrained")
    try:
        for (x_value, y_value), label in zip(
            values, ("SSC UDSM summary", "Native SSC summary")
        ):
            axes.plot([x_value], [y_value], marker="^", linestyle="None", label=label)
        options = figures._axis_options(
            {"xlim": [165.0, 168.0], "ylim": [199.0, 201.0]}, {}
        )
        primitives._apply_axis_options(axes, options)
        figure.legend(loc="outside center right")
        figure.canvas.draw()

        assert axes.get_xlim() == (165.0, 168.0)
        assert axes.get_ylim() == (199.0, 201.0)
        renderer = figure.canvas.get_renderer()
        visible_labels = [
            label
            for value, label in zip(axes.get_xticks(), axes.get_xticklabels())
            if axes.get_xlim()[0] <= value <= axes.get_xlim()[1] and label.get_text()
        ]
        boxes = [label.get_window_extent(renderer) for label in visible_labels]
        assert all(left.x1 < right.x0 for left, right in zip(boxes, boxes[1:]))
    finally:
        primitives.plt.close(figure)


@pytest.mark.parametrize(
    "x_values",
    [
        (166.67641666666668, 166.6763966666667),
        (-166.67641666666668, -166.6763966666667),
    ],
)
def test_close_linear_x_range_reduces_ticks_to_prevent_overlap(x_values):
    from kratos_visualization_tools.saved_results import primitives

    values = [
        (x_values[0], 200.01170000000002),
        (x_values[1], 200.01167),
    ]
    figure, axes = primitives.plt.subplots(layout="constrained")
    try:
        for (x_value, y_value), label in zip(
            values, ("SSC UDSM summary", "Native SSC summary")
        ):
            axes.plot([x_value], [y_value], marker="^", linestyle="None", label=label)
        primitives._apply_axis_options(axes, primitives.AxisOptions())
        figure.legend(loc="outside center right")
        figure.canvas.draw()

        visible_labels = [
            label
            for value, label in zip(axes.get_xticks(), axes.get_xticklabels())
            if axes.get_xlim()[0] <= value <= axes.get_xlim()[1] and label.get_text()
        ]
        assert len(visible_labels) == 2
        renderer = figure.canvas.get_renderer()
        boxes = [label.get_window_extent(renderer) for label in visible_labels]
        assert all(left.x1 < right.x0 for left, right in zip(boxes, boxes[1:]))
    finally:
        primitives.plt.close(figure)


def test_log_x_labels_are_compact_and_do_not_overlap():
    from kratos_visualization_tools.saved_results import primitives

    figure, axes = primitives.plt.subplots(figsize=(6.4, 4.8), layout="constrained")
    try:
        axes.plot([100, 235], [0, 1], label="UDSM Hardening Soil")
        axes.plot([100, 235], [0, 2], label="PLAXIS native Hardening Soil")
        figure.legend(loc="outside center right")
        primitives._apply_axis_options(axes, primitives.AxisOptions(xscale="log"))
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        labels = [
            label for value, label in zip(axes.get_xticks(), axes.get_xticklabels())
            if axes.get_xlim()[0] <= value <= axes.get_xlim()[1] and label.get_text()
        ]
        assert [label.get_text() for label in labels] == ["100", "200"]
        boxes = [label.get_window_extent(renderer) for label in labels]
        assert all(left.x1 < right.x0 for left, right in zip(boxes, boxes[1:]))
        assert all(not label.get_text() for label in axes.get_xticklabels(minor=True))
    finally:
        primitives.plt.close(figure)


def test_log_y_labels_are_compact():
    from kratos_visualization_tools.saved_results import primitives

    figure, axes = primitives.plt.subplots()
    try:
        axes.plot([0, 1], [0.6, 30])
        primitives._apply_axis_options(axes, primitives.AxisOptions(yscale="log"))
        figure.canvas.draw()
        labels = [
            label.get_text() for value, label in zip(axes.get_yticks(), axes.get_yticklabels())
            if axes.get_ylim()[0] <= value <= axes.get_ylim()[1] and label.get_text()
        ]
        assert labels == ["0.5", "1", "2", "5", "10", "20"]
        assert all(not label.get_text() for label in axes.get_yticklabels(minor=True))
    finally:
        primitives.plt.close(figure)


def test_svg_output_keeps_text_and_simplifies_plot_paths(tmp_path):
    from kratos_visualization_tools.saved_results import primitives

    figure, axes = primitives.plt.subplots()
    try:
        points = [(index / 1000, (index / 1000) ** 2) for index in range(10000)]
        axes.plot(*zip(*points))
        axes.set_xlabel("Coordinate")
        axes.set_ylabel("Value")

        reference = tmp_path / "unsimplified.svg"
        with primitives.plt.rc_context(
            {"path.simplify": False, "svg.fonttype": "none"}
        ):
            figure.savefig(reference, bbox_inches="tight")

        optimized = tmp_path / "optimized.svg"
        primitives._write(figure, optimized)

        output = optimized.read_text(encoding="utf-8")
        assert "<text" in output
        assert optimized.stat().st_size < reference.stat().st_size
    finally:
        primitives.plt.close(figure)


def test_legacy_pending_figures_state_is_live(monkeypatch, tmp_path):
    from kratos_visualization_tools import saved_results

    captured = []

    def make_figures(*args):
        assert psr._pending_figures is saved_results._pending_figures
        psr._pending_figures.append("preview")
        captured.append(psr._pending_figures)

    monkeypatch.setattr(psr, "_make_figures", make_figures)
    assert psr.run(tmp_path / "config.json", show=True) == ["preview"]
    assert captured == [["preview"]]
    assert psr._pending_figures is None
    assert saved_results._pending_figures is None


class TestMinMaxAnnotation:
    def test_reports_extremes_per_series(self):
        annotation = psr._min_max_annotation(
            [psr.DataSeries([(0.0, -1.5), (1.0, 2.5)], "Kratos")]
        )

        assert annotation.splitlines() == [
            f"Max. Kratos = {2.5:12.3e}",
            f"Min. Kratos = {-1.5:12.3e}",
        ]


def write_config(directory, figures, **overrides):
    config = {
        "data_dir": ".",
        "output_dir": "plots",
        "mesh": {"mdpa_file": "model.mdpa"},
        "node_sets": {"wall": {"sub_model_part": "wall"}},
        "stages": ["stage_1", "stage_2"],
        "figures": figures,
    }
    config.update(overrides)
    config_path = directory / "config.json"
    config_path.write_text(json.dumps(config))
    return config_path


class TestConfigTemplates:
    def test_expands_defaults_and_series_templates_with_overrides(self):
        config = {
            "figure_defaults": {"type": "profiles_per_stage", "ylabel": "$y$ [m]"},
            "series_templates": {
                "comparison": {"source": "csv", "marker": ".", "color": "blue"}
            },
            "figures": [
                {
                    "name": "plot.svg",
                    "series": [
                        {"template": "comparison", "file": "data.csv", "color": "red"},
                        {"file": "raw.json"},
                    ],
                }
            ],
        }

        assert psr._expand_config(config) == [
            {
                "type": "profiles_per_stage",
                "ylabel": "$y$ [m]",
                "name": "plot.svg",
                "series": [
                    {
                        "source": "csv",
                        "marker": ".",
                        "color": "red",
                        "file": "data.csv",
                    },
                    {"file": "raw.json"},
                ],
            }
        ]

    def test_unknown_series_template_raises_clear_error(self):
        with pytest.raises(KeyError, match="Unknown series template 'missing'"):
            psr._expand_config(
                {
                    "figures": [{"series": [{"template": "missing"}]}],
                }
            )

    def test_expands_figure_template_after_defaults_and_before_overrides(self):
        config = {
            "figure_defaults": {"type": "single", "ylabel": "default"},
            "figure_templates": {
                "history": {
                    "type": "histories_per_node",
                    "node_set": "probes",
                    "ylabel": "template",
                }
            },
            "series_templates": {"kratos": {"label": "Kratos", "marker": "."}},
            "figures": [
                {
                    "template": "history",
                    "name": "history.svg",
                    "ylabel": "figure",
                    "series": [{"template": "kratos", "variable": "PRESSURE"}],
                }
            ],
        }

        assert psr._expand_config(config) == [
            {
                "type": "histories_per_node",
                "ylabel": "figure",
                "node_set": "probes",
                "name": "history.svg",
                "series": [{"label": "Kratos", "marker": ".", "variable": "PRESSURE"}],
            }
        ]

    def test_unknown_figure_template_raises_clear_error(self):
        with pytest.raises(KeyError, match="Unknown figure template 'missing'"):
            psr._expand_config(
                {"figures": [{"template": "missing"}]}
            )


class TestStageDiscovery:
    def test_discovers_unique_stages_and_sorts_them_numerically(self, tmp_path):
        for file_name in (
            "1_Initial_json.json",
            "2_Null_json.json",
            "3_Oude_json.json",
            "3_Zomerkade_json.json",
            "10_End_json.json",
            "1_Initial_nodes.json",
            "3_Oude_nodes.json",
            "10_End_nodes.json",
        ):
            (tmp_path / file_name).write_text("{}")

        figures = psr._expand_config(
            {
                "series_templates": {
                    "json": {"file": "{stage}_json.json"},
                    "nodes": {"file": "{stage}_nodes.json"},
                },
                "figures": [
                    {"series": [{"template": "json"}, {"template": "nodes"}]}
                ],
            }
        )

        assert psr._discover_stages(tmp_path, figures) == [
            "1_Initial",
            "2_Null",
            "3_Oude",
            "3_Zomerkade",
            "10_End",
        ]

    def test_raises_when_no_stage_files_match(self, tmp_path):
        with pytest.raises(ValueError, match="no files matched"):
            psr._discover_stages(
                tmp_path,
                [{"series": [{"file": "{stage}_output.json"}]}],
            )


kratos_profile_series = {
    "file": "{stage}__output.json",
    "node_set": "wall",
    "variable": "BENDING_MOMENT",
    "scale": 0.001,
    "label": "Kratos",
}


class TestRun:
    def test_auto_discovers_stages_from_series_files(self, case_dir):
        config_path = write_config(
            case_dir,
            [
                {
                    "name": "bending_moments.svg",
                    "type": "profiles_per_stage",
                    "series": [kratos_profile_series],
                }
            ],
            stages="auto",
        )

        psr.run(config_path)

        assert (case_dir / "plots" / "bending_moments.svg").is_file()

    def test_creates_one_file_per_figure(self, case_dir):
        config_path = write_config(
            case_dir,
            [
                {
                    "name": "bending_moments.svg",
                    "type": "profiles_per_stage",
                    "series": [kratos_profile_series],
                },
                {
                    "name": "history.svg",
                    "type": "histories_per_node",
                    "node_set": "wall",
                    "series": [
                        {"file": "{stage}__output.json", "variable": "BENDING_MOMENT"}
                    ],
                },
            ],
        )

        psr.run(config_path)

        assert (case_dir / "plots" / "bending_moments.svg").is_file()
        assert (case_dir / "plots" / "history.svg").is_file()

    def test_writes_one_file_per_stage_for_single_figures(self, case_dir):
        config_path = write_config(
            case_dir,
            [
                {
                    "name": "displacement_{stage}.svg",
                    "type": "single",
                    "per_stage_files": True,
                    "title": "{stage}",
                    "annotate_min_max": True,
                    "series": [kratos_profile_series],
                }
            ],
        )

        psr.run(config_path)

        assert (case_dir / "plots" / "displacement_stage_1.svg").is_file()
        assert (case_dir / "plots" / "displacement_stage_2.svg").is_file()

    def test_output_directory_can_be_overridden(self, case_dir, tmp_path):
        config_path = write_config(
            case_dir,
            [
                {
                    "name": "bending_moments.svg",
                    "type": "profiles_per_stage",
                    "series": [kratos_profile_series],
                }
            ],
        )
        elsewhere = tmp_path / "elsewhere"

        psr.run(config_path, elsewhere)

        assert (elsewhere / "bending_moments.svg").is_file()
        assert not (case_dir / "plots").exists()

    def test_node_sets_and_coordinates_may_be_given_explicitly(self, case_dir):
        config_path = write_config(
            case_dir,
            [
                {
                    "name": "bending_moments.svg",
                    "type": "profiles_per_stage",
                    "series": [kratos_profile_series],
                }
            ],
            mesh={"node_coordinates": {"2": [1.0, -5.0], "3": [2.0, -7.0]}},
            node_sets={"wall": {"ids": [2, 3]}},
        )

        pending = psr.run(config_path, show=True)

        first_stage_line = pending[0].figure.axes[0].lines[0]
        assert list(first_stage_line.get_xdata()) == [3.0, 2.0]
        assert list(first_stage_line.get_ydata()) == [-7.0, -5.0]

        psr.run(config_path)

        assert (case_dir / "plots" / "bending_moments.svg").is_file()

    def test_custom_subplots_use_their_own_series_and_axis_options(self, case_dir):
        config_path = write_config(
            case_dir,
            [
                {
                    "name": "custom.svg",
                    "type": "custom_subplots",
                    "subplots": [
                        {
                            "title": "First stage",
                            "xlabel": "Moment [kNm]",
                            "series": [
                                {**kratos_profile_series, "file": "stage_1__output.json"}
                            ],
                        },
                        {
                            "title": "Second stage",
                            "invert_yaxis": True,
                            "series": [
                                {**kratos_profile_series, "file": "stage_2__output.json"}
                            ],
                        },
                    ],
                }
            ],
        )

        pending = psr.run(config_path, show=True)

        assert len(pending) == 1
        first_axes, second_axes = pending[0].figure.axes
        assert first_axes.get_title() == "First stage"
        assert first_axes.get_xlabel() == "Moment [kNm]"
        assert list(first_axes.lines[0].get_xdata()) == [3.0, 2.0, 1.0]
        assert second_axes.get_title() == "Second stage"
        assert second_axes.yaxis_inverted()
        assert list(second_axes.lines[0].get_xdata()) == [6.0, 4.0, 0.0]

        psr.run(config_path)

        assert (case_dir / "plots" / "custom.svg").is_file()

    def test_figure_without_any_data_is_skipped(self, case_dir, capsys):
        config_path = write_config(
            case_dir,
            [
                {
                    "name": "empty.svg",
                    "type": "profiles_per_stage",
                    "stages": ["missing_stage"],
                    "series": [kratos_profile_series],
                }
            ],
        )

        psr.run(config_path)

        assert not (case_dir / "plots" / "empty.svg").exists()
        assert "no data for figure 'empty.svg'" in capsys.readouterr().out

    def test_unknown_figure_type_is_reported(self, case_dir):
        config_path = write_config(
            case_dir, [{"name": "x.svg", "type": "contour", "series": []}]
        )

        with pytest.raises(ValueError, match="contour"):
            psr.run(config_path)


two_stage_single_figures = [
    {
        "name": "displacement_{stage}.svg",
        "type": "single",
        "per_stage_files": True,
        "series": [kratos_profile_series],
    }
]


class TestShow:
    def test_show_collects_figures_without_writing_files(self, case_dir):
        config_path = write_config(case_dir, two_stage_single_figures)

        pending = psr.run(config_path, show=True)

        assert [item.path.name for item in pending] == [
            "displacement_stage_1.svg",
            "displacement_stage_2.svg",
        ]
        assert not (case_dir / "plots").exists()

    def test_viewer_switches_between_all_and_one_by_one(self, case_dir):
        pending = psr.run(write_config(case_dir, two_stage_single_figures), show=True)
        viewer = psr.FigureViewer(pending)

        assert len(viewer._content_axes) == 2

        viewer.show_one_by_one()
        assert len(viewer._content_axes) == 1
        assert viewer._content_axes[0].get_title().startswith("displacement_stage_1.svg")

        viewer.next()
        assert viewer._content_axes[0].get_title().startswith("displacement_stage_2.svg")

        viewer.next()
        assert viewer.index == 0
        viewer.previous()
        assert viewer.index == 1

        viewer.show_all()
        assert len(viewer._content_axes) == 2
        psr.plt.close(viewer.figure)

    def test_viewer_save_button_writes_all_figures(self, case_dir):
        pending = psr.run(write_config(case_dir, two_stage_single_figures), show=True)
        viewer = psr.FigureViewer(pending)

        viewer.save()

        assert (case_dir / "plots" / "displacement_stage_1.svg").is_file()
        assert (case_dir / "plots" / "displacement_stage_2.svg").is_file()
        psr.plt.close(viewer.figure)

    def test_main_with_show_opens_the_viewer(self, case_dir, monkeypatch):
        from kratos_visualization_tools.saved_results import cli
        from unittest.mock import Mock

        session = Mock()
        monkeypatch.setattr(cli, "open_session", lambda *args: session)
        config_path = write_config(case_dir, two_stage_single_figures)
        monkeypatch.setattr(psr.plt, "switch_backend", lambda backend: None)
        shown = []
        monkeypatch.setattr(psr.plt, "show", lambda: shown.append(True))

        assert psr.main([str(config_path), "--show"]) == 0

        assert shown == [True]
        assert not (case_dir / "plots").exists()
        session.attach.assert_called_once()
        session.close.assert_called_once()


class TestMain:
    def test_returns_zero_on_success(self, case_dir):
        config_path = write_config(
            case_dir,
            [
                {
                    "name": "bending_moments.svg",
                    "type": "profiles_per_stage",
                    "series": [kratos_profile_series],
                }
            ],
        )

        assert psr.main([str(config_path)]) == 0

    def test_returns_non_zero_and_a_message_on_a_faulty_config(self, case_dir, capsys):
        config_path = write_config(
            case_dir, [{"name": "x.svg", "type": "contour", "series": []}]
        )

        assert psr.main([str(config_path)]) == 1
        assert "Error:" in capsys.readouterr().err

    def test_prints_the_schema(self, capsys):
        assert psr.main(["--print-schema", "unused.json"]) == 0
        assert "figures" in capsys.readouterr().out
