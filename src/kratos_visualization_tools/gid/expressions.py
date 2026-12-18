"""Restricted arithmetic expressions evaluated on aligned nodal fields."""

from __future__ import annotations

import ast
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from .calculations import compute_nodal_gradient, tensor_component, vector_component
from .models import ResultHeader, TENSOR_COMPONENTS, VECTOR_COMPONENTS


FUNCTIONS = ("abs", "mag", "sqrt", "median", "min", "max", "grad", "grad_x", "grad_y")
COORDINATES = ("X", "Y")
RESERVED_NAMES = frozenset(name.casefold() for name in FUNCTIONS + COORDINATES)
TENSOR_ATTRIBUTES = TENSOR_COMPONENTS + ("zz", "yz", "zy", "xz", "zx")
Array = NDArray[np.float64]


def _parse_formula(text: str) -> ast.Module:
    if not isinstance(text, str) or not text.strip() or len(text) > 10000:
        raise ValueError("Enter a formula of at most 10000 characters.")
    try:
        tree = ast.parse(text.strip(), mode="exec")
    except (SyntaxError, RecursionError) as error:
        raise ValueError(f"Invalid formula: {error}") from error
    if not tree.body:
        raise ValueError("Enter an expression or assignments.")
    if len(list(ast.walk(tree))) > 1000:
        raise ValueError("The formula is too complex.")
    return tree


class FieldExpression:
    def __init__(self, text: str, headers: Sequence[ResultHeader]):
        self.tree = _parse_formula(text)
        self.text = text
        self.names = {header.name.casefold(): header.name for header in headers}
        self.dependencies: set[str] = set()
        self.coordinates: set[str] = set()
        self.variables: set[str] = set()
        self.statements: list[tuple[str | None, ast.expr]] = []
        for index, statement in enumerate(self.tree.body):
            if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                    and isinstance(statement.targets[0], ast.Name)):
                name = statement.targets[0].id.casefold()
                if name in RESERVED_NAMES or name in self.names or name in self.variables:
                    raise ValueError(
                        f"Variable name '{statement.targets[0].id}' is reserved or already defined.")
                self._validate(statement.value)
                self.variables.add(name)
                self.statements.append((name, statement.value))
            elif isinstance(statement, ast.Expr) and index == len(self.tree.body) - 1:
                self._validate(statement.value)
                self.statements.append((None, statement.value))
            else:
                raise ValueError("Use simple assignments and a final expression or assignment.")
        if not self.dependencies and not self.coordinates:
            raise ValueError("The formula must reference at least one result field or coordinate.")
        self.locations = {
            name: ("OnNodes" if any(h.name == name and h.location == "OnNodes"
                                  for h in headers) else "OnGaussPoints")
            for name in self.dependencies
        }
        sets = [{h.step for h in headers if h.name == name and
                 h.location == self.locations[name]} for name in self.dependencies]
        self.steps = sorted(set.intersection(*sets) if sets else {h.step for h in headers})

    def _field(self, name: str) -> str:
        if name.casefold() not in self.names:
            raise ValueError(f"Unknown result field '{name}'. Choose a name from the input list.")
        result = self.names[name.casefold()]
        self.dependencies.add(result)
        return result

    def _validate(self, node: ast.AST):
        if isinstance(node, ast.Constant):
            if type(node.value) not in (int, float):
                raise ValueError("Only finite numeric constants are supported.")
            try:
                finite = np.isfinite(float(node.value))
            except OverflowError as error:
                raise ValueError("Numeric constant is too large.") from error
            if not finite:
                raise ValueError("Only finite numeric constants are supported.")
        elif isinstance(node, ast.Name):
            name = node.id.casefold()
            if name in ("x", "y"):
                self.coordinates.add(name)
            elif name not in self.variables:
                self._field(node.id)
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            self._field(node.value.id)
            if node.attr not in TENSOR_ATTRIBUTES + VECTOR_COMPONENTS:
                raise ValueError(f"Unsupported component '{node.attr}'.")
        elif isinstance(node, ast.BinOp) and isinstance(
                node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            self._validate(node.left)
            self._validate(node.right)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            self._validate(node.operand)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            function = node.func.id
            if function not in FUNCTIONS or node.keywords:
                raise ValueError("Supported functions: " + ", ".join(FUNCTIONS))
            count = 2 if function in ("min", "max") else 1
            if len(node.args) != count:
                raise ValueError(f"{function} requires {count} argument(s).")
            for argument in node.args:
                self._validate(argument)
        else:
            raise ValueError("Use fields, components, numbers, + - * /, and supported functions.")

    def evaluate(
        self, node_ids: Sequence[int],
        loader: Callable[[str, str], tuple[str, dict[int, Array]]],
        tri,
        *,
        coordinates: Array | None = None,
    ) -> dict[int, Array]:
        fields = {}
        for name in self.dependencies:
            result_type, values = loader(name, self.locations[name])
            size = next((np.asarray(value).size for value in values.values()), 0)
            if not size:
                raise ValueError(f"No values for input field '{name}'.")
            array = np.full((len(node_ids), size), np.nan)
            for index, node_id in enumerate(node_ids):
                if node_id in values:
                    value = np.asarray(values[node_id], dtype=float).ravel()
                    if value.size != size:
                        raise ValueError(f"Inconsistent component counts in '{name}'.")
                    array[index] = value
            fields[name] = result_type.lower(), array
        valid = np.ones(len(node_ids), dtype=bool)
        for _, array in fields.values():
            valid &= np.isfinite(array).all(axis=1)
        coordinate_values = {}
        if self.coordinates:
            if (coordinates is None or coordinates.ndim != 2 or
                    coordinates.shape[0] != len(node_ids) or coordinates.shape[1] < 2):
                raise ValueError("Nodal coordinates must be aligned with the formula's node IDs.")
            for name in self.coordinates:
                array = coordinates[:, 0 if name == "x" else 1]
                coordinate_values[name] = array
                valid &= np.isfinite(array)
        if not valid.any():
            raise ValueError("The input fields have no common finite nodal values.")

        def field_value(name, component=None):
            result_type, array = fields[self.names[name.casefold()]]
            if component is not None:
                components = (TENSOR_ATTRIBUTES if result_type == "matrix"
                              else VECTOR_COMPONENTS if result_type == "vector" else ())
                if component not in components:
                    raise ValueError(f"Component '{component}' is not available for '{name}'.")
                reducer = tensor_component if result_type == "matrix" else vector_component
                return np.asarray([reducer(row, component) for row in array])
            if result_type == "matrix":
                raise ValueError(f"Select a tensor component, e.g. {name}.xx or {name}.trace.")
            return array[:, 0] if result_type == "scalar" else array

        def scalar(value):
            if np.ndim(value) > 1:
                raise ValueError("Select a vector component or use abs(vector) / mag(vector).")
            return np.broadcast_to(value, (len(node_ids),)).copy()

        variables = {}

        def evaluate(node):
            if isinstance(node, ast.Constant):
                return float(node.value)
            if isinstance(node, ast.Name):
                name = node.id.casefold()
                if name in variables:
                    return variables[name]
                if name in coordinate_values:
                    return coordinate_values[name]
                return field_value(node.id)
            if isinstance(node, ast.Attribute):
                return field_value(node.value.id, node.attr)
            if isinstance(node, ast.UnaryOp):
                value = scalar(evaluate(node.operand))
                return -value if isinstance(node.op, ast.USub) else value
            if isinstance(node, ast.BinOp):
                left, right = scalar(evaluate(node.left)), scalar(evaluate(node.right))
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if np.any(right[valid] == 0):
                    raise ValueError("Division by zero in the formula.")
                return np.divide(left, right, out=np.full_like(left, np.nan),
                                 where=valid)
            function = node.func.id
            value = evaluate(node.args[0])
            if function in ("abs", "mag"):
                return np.linalg.norm(value, axis=1) if np.ndim(value) == 2 else np.abs(value)
            if function == "sqrt":
                value = scalar(value)
                if np.any(value[valid] < 0):
                    raise ValueError("Square root of a negative value in the formula.")
                return np.sqrt(value, out=np.full_like(value, np.nan), where=valid)
            if function == "median":
                value = scalar(value)
                samples = value[valid & np.isfinite(value)]
                if not samples.size:
                    raise ValueError("median has no finite values at valid nodes.")
                return float(np.median(samples))
            if function in ("min", "max"):
                operation = np.minimum if function == "min" else np.maximum
                return operation(scalar(value), scalar(evaluate(node.args[1])))
            if tri is None:
                raise ValueError("Gradient functions require a valid mesh triangulation.")
            value = scalar(value)
            value[~valid] = np.nan
            gx, gy = compute_nodal_gradient(tri, value)
            return gx if function == "grad_x" else gy if function == "grad_y" else np.hypot(gx, gy)

        try:
            with np.errstate(over="raise", invalid="ignore"):
                for name, node in self.statements:
                    value = evaluate(node)
                    if name is not None:
                        variables[name] = value
                result = scalar(value)
        except FloatingPointError as error:
            raise ValueError("Numeric overflow in the formula.") from error
        if np.any(np.isinf(result)) or not np.isfinite(result[valid]).any():
            raise ValueError("The formula produced no finite values or an infinite result.")
        return {node_id: np.array([result[index]])
                for index, node_id in enumerate(node_ids)
                if valid[index] and np.isfinite(result[index])}


def validate_calculated_field_name(name: str):
    if not isinstance(name, str) or not name.strip() or not name.isprintable():
        raise ValueError("Calculated-field name must be non-empty, single-line text.")
    if name.casefold() in RESERVED_NAMES:
        raise ValueError("Calculated-field name must not be X, Y or a function name.")


def calculated_headers(headers: Sequence[ResultHeader], definitions: dict[str, str]):
    original = [header for header in headers if header.header_line >= 0]
    result = list(original)
    for name, formula in definitions.items():
        validate_calculated_field_name(name)
        if name.casefold() in {header.name.casefold() for header in original}:
            raise ValueError(f"Invalid or conflicting calculated-field name '{name}'.")
        tree = _parse_formula(formula)
        functions = {id(node.func) for node in ast.walk(tree) if isinstance(node, ast.Call)}
        variables = {node.id.casefold() for node in ast.walk(tree)
                     if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)}
        inputs = {node.id.casefold() for node in ast.walk(tree)
                  if isinstance(node, ast.Name) and id(node) not in functions
                  and node.id.casefold() not in variables | {"x", "y"}}
        available = {header.name.casefold() for header in original}
        placeholder = [ResultHeader(field, 0, "Scalar", "OnNodes", None, 0)
                       for field in inputs - available]
        expression = FieldExpression(formula, original + placeholder)
        if not inputs <= available:
            continue
        result.extend(ResultHeader(name, step, "Scalar", "OnNodes", None, -1)
                      for step in expression.steps)
    return result
