import numpy as np
import pytest
from matplotlib.tri import Triangulation

from kratos_visualization_tools.gid.expressions import FieldExpression, calculated_headers
from kratos_visualization_tools.gid.models import ResultHeader


@pytest.fixture
def fields():
    headers = [
        ResultHeader("WATER_PRESSURE", step, "Scalar", "OnNodes", None, 1)
        for step in (1, 2)
    ] + [
        ResultHeader("STRESS", 1, "Matrix", "OnGaussPoints", None, 2),
        ResultHeader("DISPLACEMENT", 1, "Vector", "OnNodes", None, 3),
    ]
    values = {
        "WATER_PRESSURE": ("Scalar", {1: np.array([-1.]), 2: np.array([1.]), 3: np.array([2.])}),
        "STRESS": ("Matrix", {i: np.array([4., 1., 1., 6.]) for i in (1, 2, 3)}),
        "DISPLACEMENT": ("Vector", {i: np.array([3., 4.]) for i in (1, 2, 3)}),
    }
    tri = Triangulation([0, 1, 0], [0, 0, 1], [[0, 1, 2]])
    return headers, values, tri


@pytest.mark.parametrize("formula, expected", [
    ("water_pressure", [-1, 1, 2]),
    ("max(abs(WATER_PRESSURE), 1.5)", [1.5, 1.5, 2]),
    ("min(WATER_PRESSURE * 2 + 1, 3)", [-1, 3, 3]),
    ("(stress.xx + stress.yy) / 2", [5, 5, 5]),
    ("stress.trace - WATER_PRESSURE", [11, 9, 8]),
    ("abs(DISPLACEMENT)", [5, 5, 5]),
    ("mag(DISPLACEMENT)", [5, 5, 5]),
    ("sqrt(WATER_PRESSURE + 1)", [0, np.sqrt(2), np.sqrt(3)]),
    ("sqrt(abs(WATER_PRESSURE))", [1, 1, np.sqrt(2)]),
    ("median(WATER_PRESSURE)", [1, 1, 1]),
    ("WATER_PRESSURE / median(abs(WATER_PRESSURE))", [-1, 1, 2]),
    ("DISPLACEMENT.x + DISPLACEMENT.y", [7, 7, 7]),
    ("grad_x(WATER_PRESSURE)", [2, 2, 2]),
    ("grad_y(WATER_PRESSURE)", [3, 3, 3]),
    ("grad(WATER_PRESSURE)", [np.sqrt(13)] * 3),
    ("-WATER_PRESSURE + +1", [2, 0, -1]),
])
def test_formula_numeric_results(fields, formula, expected):
    headers, values, tri = fields
    expression = FieldExpression(formula, headers)
    result = expression.evaluate([1, 2, 3], lambda name, loc: values[name], tri)
    np.testing.assert_allclose([result[i][0] for i in (1, 2, 3)], expected)


@pytest.mark.parametrize("formula", [
    "__import__('os')", "WATER_PRESSURE.__class__", "WATER_PRESSURE[0]",
    "WATER_PRESSURE ** 2", "open('file')", "lambda: WATER_PRESSURE",
    "min(WATER_PRESSURE)", "max(WATER_PRESSURE, x=1)", "True + WATER_PRESSURE",
    "unknown + 1", "WATER_PRESSURE +", "42", "1e400 + WATER_PRESSURE",
    "sqrt(WATER_PRESSURE, 1)", "sqrt()",
    "median()", "median(WATER_PRESSURE, 1)",
    "a = WATER_PRESSURE\nb = a\n a",
    "a = b\nb = WATER_PRESSURE",
    "a = WATER_PRESSURE\nA = 1",
    "X = WATER_PRESSURE", "pressure = WATER_PRESSURE\nWATER_PRESSURE = 1",
    "median = WATER_PRESSURE", "a = b = WATER_PRESSURE",
    "a.xx = WATER_PRESSURE", "a = WATER_PRESSURE\na += 1",
    "WATER_PRESSURE\na = 1", "import os\nWATER_PRESSURE",
    "a = 1",
])
def test_invalid_formula_rejected(fields, formula):
    with pytest.raises(ValueError):
        FieldExpression(formula, fields[0])


@pytest.mark.parametrize("formula, message", [
    ("WATER_PRESSURE / 0", "Division by zero"),
    ("STRESS", "tensor component"),
    ("DISPLACEMENT + 1", "vector component"),
    ("WATER_PRESSURE.xx", "not available"),
    ("STRESS.x", "not available"),
    ("sqrt(WATER_PRESSURE)", "negative"),
    ("sqrt(DISPLACEMENT)", "vector component"),
    ("median(DISPLACEMENT)", "vector component"),
    ("WATER_PRESSURE / median(WATER_PRESSURE - 1)", "Division by zero"),
])
def test_runtime_errors_explicit(fields, formula, message):
    headers, values, tri = fields
    with pytest.raises(ValueError, match=message):
        FieldExpression(formula, headers).evaluate([1, 2, 3], lambda name, loc: values[name], tri)


def test_same_step_selection_and_projected_location(fields):
    expression = FieldExpression("STRESS.xx + WATER_PRESSURE", fields[0])
    assert expression.steps == [1]
    assert expression.locations == {"STRESS": "OnGaussPoints", "WATER_PRESSURE": "OnNodes"}
    headers = calculated_headers(fields[0], {"TOTAL": expression.text})
    assert [(h.name, h.step, h.location) for h in headers if h.header_line < 0] == [
        ("TOTAL", 1, "OnNodes")]
    # Definitions stay stored, but are not selectable when a stage lacks inputs.
    assert calculated_headers(fields[0][:2], {"TOTAL": expression.text}) == fields[0][:2]


def test_sparse_ids_are_aligned_not_zipped(fields):
    headers, values, tri = fields
    del values["STRESS"][1][2]
    result = FieldExpression("STRESS.xx + WATER_PRESSURE", headers).evaluate(
        [1, 2, 3], lambda name, loc: values[name], tri)
    assert set(result) == {1, 3}
    np.testing.assert_allclose([result[1][0], result[3][0]], [3, 6])


def test_sqrt_ignores_nodes_missing_another_input(fields):
    headers, values, tri = fields
    del values["STRESS"][1][1]
    with np.errstate(invalid="raise"):
        result = FieldExpression("sqrt(WATER_PRESSURE) + STRESS.yy", headers).evaluate(
            [1, 2, 3], lambda name, loc: values[name], tri)
    assert set(result) == {2, 3}
    np.testing.assert_allclose([result[2][0], result[3][0]], [7, 6 + np.sqrt(2)])


def test_gradient_requires_triangulation(fields):
    with pytest.raises(ValueError, match="triangulation"):
        FieldExpression("grad(WATER_PRESSURE)", fields[0]).evaluate(
            [1, 2, 3], lambda name, loc: fields[1][name], None)


def test_no_shared_steps_disables_calculated_header(fields):
    fields[0][2].step = 3
    expression = FieldExpression("STRESS.xx + WATER_PRESSURE", fields[0])
    assert expression.steps == []
    assert calculated_headers(fields[0], {"TOTAL": expression.text}) == fields[0]


def test_invalid_settings_formula_is_not_silently_ignored(fields):
    with pytest.raises(ValueError):
        calculated_headers(fields[0], {"BAD": "__import__('os') + unknown"})


def test_coordinate_fields_use_aligned_original_coordinates_without_triangulation(fields):
    expression = FieldExpression("X + 2 * y", fields[0])
    assert expression.steps == [1, 2]
    points = np.array([[8., 3., 9.], [2., 4., 9.], [6., 1., 9.]])
    result = expression.evaluate(
        [30, 10, 20], lambda *args: pytest.fail("Coordinates must not load results"),
        None, coordinates=points)
    assert {node_id: value[0] for node_id, value in result.items()} == {
        30: 14, 10: 10, 20: 8}


def test_coordinates_require_mesh_points(fields):
    with pytest.raises(ValueError, match="coordinates"):
        FieldExpression("X + WATER_PRESSURE", fields[0]).evaluate(
            [1, 2, 3], lambda name, loc: fields[1][name], fields[2])


def test_median_uses_common_finite_nodes(fields):
    headers, values, tri = fields
    del values["STRESS"][1][1]
    result = FieldExpression("median(WATER_PRESSURE) + STRESS.xx", headers).evaluate(
        [1, 2, 3], lambda name, loc: values[name], tri)
    assert set(result) == {2, 3}
    np.testing.assert_allclose([result[2][0], result[3][0]], [5.5, 5.5])


def test_median_ignores_nonfinite_gradient_samples(fields):
    tri = Triangulation([0, 1, 0, 2], [0, 0, 1, 2], [[0, 1, 2]])
    values = {**fields[1]["WATER_PRESSURE"][1], 4: np.array([3.])}
    result = FieldExpression("median(grad(WATER_PRESSURE))", fields[0]).evaluate(
        [1, 2, 3, 4], lambda *args: ("Scalar", values), tri)
    np.testing.assert_allclose([result[i][0] for i in (1, 2, 3, 4)], np.sqrt(13))


def test_median_reports_no_finite_samples(fields):
    tri = Triangulation([0, 1, 2], [0, 0, 0], [[0, 1, 2]])
    with pytest.raises(ValueError, match="median.*finite"):
        FieldExpression("median(grad(WATER_PRESSURE))", fields[0]).evaluate(
            [1, 2, 3], lambda name, loc: fields[1][name], tri)


@pytest.mark.parametrize("final_line", [
    "IND = max(HESS_S/median(HESS_S), WALL_C/median(WALL_C))",
    "max(hess_s/median(hess_s), wall_c/median(wall_c))",
])
def test_multiline_six_term_formula_uses_last_value(final_line):
    headers = [ResultHeader("CAUCHY_STRESS_TENSOR", 1, "Matrix", "OnNodes", None, 1)] + [
        ResultHeader("WALL_DISTANCE", step, "Scalar", "OnNodes", None, 2)
        for step in (1, 2)]
    xy = np.array([[0., 0.], [1., 0.], [0., 1.], [1., 1.]])
    tri = Triangulation(xy[:, 0], xy[:, 1], [[0, 1, 2], [1, 3, 2]])
    values = {
        "CAUCHY_STRESS_TENSOR": ("Matrix", {
            i: x * y * np.array([1., 2., 0., 3., 0., 0.])
            for i, (x, y) in enumerate(xy, 1)}),
        "WALL_DISTANCE": ("Scalar", {
            i: np.array([x + y]) for i, (x, y) in enumerate(xy, 1)}),
    }
    terms = [f"grad(grad_{axis}(CAUCHY_STRESS_TENSOR.{component}))"
             for component in ("xx", "yy", "xy") for axis in ("x", "y")]
    formula = ("HESS_S = (\n" + " +\n".join(terms) +
               ")\nWALL_C = 1/(WALL_DISTANCE+0.25)\n" + final_line)
    expression = FieldExpression(formula, headers)
    assert expression.steps == [1]
    assert expression.dependencies == {"CAUCHY_STRESS_TENSOR", "WALL_DISTANCE"}
    result = expression.evaluate(
        [1, 2, 3, 4], lambda name, loc: values[name], tri)
    np.testing.assert_allclose([result[i][0] for i in (1, 2, 3, 4)], [5, 1, 1, 1])
    combined = calculated_headers(headers, {"INDICATOR": formula})
    assert [(h.name, h.step) for h in combined if h.header_line < 0] == [("INDICATOR", 1)]
    assert calculated_headers(headers[1:], {"INDICATOR": formula}) == headers[1:]


@pytest.mark.parametrize("name", ["X", "y", "median"])
def test_calculated_names_cannot_shadow_coordinates_or_functions(fields, name):
    with pytest.raises(ValueError, match="name"):
        calculated_headers(fields[0], {name: "WATER_PRESSURE"})


def test_calculated_header_preserves_descriptive_display_name(fields):
    name = "Combined indicator max(H/median H, C/median C)"
    headers = calculated_headers(fields[0], {name: "abs(WATER_PRESSURE)"})
    assert [(h.name, h.step) for h in headers if h.header_line < 0] == [(name, 1), (name, 2)]


@pytest.mark.parametrize("name", ["", "  ", "First\nsecond", "Name\tvalue"])
def test_calculated_names_reject_empty_or_control_text(fields, name):
    with pytest.raises(ValueError, match="name"):
        calculated_headers(fields[0], {name: "WATER_PRESSURE"})
