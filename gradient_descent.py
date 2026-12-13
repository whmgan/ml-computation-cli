"""Symbolic differentiation and iterative gradient descent with history."""

import ast
import operator

import numpy as np
import sympy as sp

from common_utils import format_number, pretty_print_array


# Construct expressions directly from a restricted Python expression tree.
# SymPy's string-based sympify uses eval internally; never pass raw user text to it.
_FUNCTIONS = {
    name: getattr(sp, name)
    for name in (
        "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
        "exp", "log", "sqrt", "Abs", "sign", "erf", "floor", "ceiling",
    )
}
_FUNCTIONS["abs"] = sp.Abs
_FUNCTIONS["ln"] = sp.log
_CONSTANTS = {"pi": sp.pi, "E": sp.E}
_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}


def parse_cost_expression(text):
    """Parse arithmetic, symbols and approved mathematical functions without eval."""
    text = text.strip().replace("^", "**")
    if len(text) > 4096:
        raise ValueError("Cost expression is too long.")
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("Enter a valid mathematical expression.") from exc
    if sum(1 for _ in ast.walk(tree)) > 256:
        raise ValueError("Cost expression is too complex.")

    def convert(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            if isinstance(node.value, float) and not np.isfinite(node.value):
                raise ValueError("Numeric constants must be finite.")
            return sp.Integer(node.value) if isinstance(node.value, int) else sp.Float(node.value)
        if isinstance(node, ast.Name) and not node.id.startswith("_"):
            return _CONSTANTS.get(node.id, sp.Symbol(node.id))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = convert(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            left, right = convert(node.left), convert(node.right)
            return _BINARY_OPERATORS[type(node.op)](left, right)
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _FUNCTIONS and not node.keywords):
            return _FUNCTIONS[node.func.id](*(convert(arg) for arg in node.args))
        raise ValueError("Only arithmetic, variables and supported math functions are allowed.")

    expression = convert(tree.body)
    if not isinstance(expression, sp.Expr):
        raise ValueError("Cost must be a scalar mathematical expression.")
    return expression


def infer_variables(cost_expression):
    """Return the sorted variable names in a mathematical expression."""
    expression = parse_cost_expression(cost_expression)
    return [str(symbol) for symbol in sorted(expression.free_symbols, key=lambda item: item.name)]


def gradient_descent(cost_expression, variables=None, initial_values=None, learning_rate=0.1, iterations=10, tolerance=None):
    """Differentiate a scalar cost and return the expression, derivatives and iteration history."""
    expression = parse_cost_expression(cost_expression)
    if variables is None:
        variables = infer_variables(cost_expression)
    if not variables:
        raise ValueError("At least one variable is required.")

    symbols = [sp.Symbol(name.strip()) for name in variables]
    values = np.asarray(initial_values, dtype=float).reshape(-1)
    if values.size != len(symbols):
        raise ValueError(f"Expected {len(symbols)} initial values, got {values.size}.")

    if not np.all(np.isfinite(values)):
        raise ValueError("Initial values must be finite.")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Learning rate must be positive and finite.")
    if int(iterations) != iterations or iterations < 1:
        raise ValueError("Number of iterations must be a positive integer.")
    if tolerance is not None and (not np.isfinite(tolerance) or tolerance < 0):
        raise ValueError("Tolerance must be finite and non-negative.")

    gradient_expressions = [sp.diff(expression, symbol) for symbol in symbols]
    # Record the starting point as iteration zero, before any update.
    initial_gradient = _evaluate_gradient(gradient_expressions, symbols, values)
    initial_cost = _evaluate_expression(expression, symbols, values)
    if not np.isfinite(initial_cost) or not np.all(np.isfinite(initial_gradient)):
        raise ValueError("Initial cost and gradient must be finite.")
    history = [
        {
            "iteration": 0,
            "values": values.copy(),
            "gradient": initial_gradient.copy(),
            "cost": initial_cost,
        }
    ]

    for iteration in range(1, int(iterations) + 1):
        gradient = history[-1]["gradient"]
        # Standard batch update: parameters move opposite the gradient.
        next_values = values - float(learning_rate) * gradient
        next_cost = _evaluate_expression(expression, symbols, next_values)
        next_gradient = _evaluate_gradient(gradient_expressions, symbols, next_values)
        previous_cost = history[-1]["cost"]
        if not np.all(np.isfinite(next_values)) or not np.isfinite(next_cost) or not np.all(np.isfinite(next_gradient)):
            raise ValueError("Gradient descent produced non-finite values; try a smaller learning rate.")

        history.append(
            {
                "iteration": iteration,
                "values": next_values.copy(),
                "gradient": next_gradient.copy(),
                "cost": next_cost,
            }
        )

        parameter_change = np.max(np.abs(next_values - values))
        cost_change = abs(next_cost - previous_cost)
        values = next_values

        if tolerance is not None and (parameter_change <= tolerance or cost_change <= tolerance):
            break

    return expression, gradient_expressions, history


def print_gradient_descent_result(expression, variables, gradient_expressions, history):
    print(f"cost function: {sp.sstr(expression)}")
    for variable, gradient in zip(variables, gradient_expressions):
        print(f"dC/d{variable} = {sp.sstr(gradient)}")
    print("")

    header = ["iter", *variables, *(f"dC/d{variable}" for variable in variables), "cost"]
    print(" | ".join(header))
    print("-" * (len(" | ".join(header)) + 8))
    for item in history:
        row = [str(item["iteration"])]
        row.extend(format_number(value) for value in item["values"])
        row.extend(format_number(value) for value in item["gradient"])
        row.append(format_number(item["cost"]))
        print(" | ".join(row))

    final_values = history[-1]["values"].reshape(-1, 1)
    pretty_print_array("final_parameters", final_values)


def _evaluate_expression(expression, symbols, values):
    substitutions = {symbol: value for symbol, value in zip(symbols, values)}
    try:
        return float(expression.evalf(subs=substitutions))
    except (TypeError, ValueError, ArithmeticError) as exc:
        raise ValueError("Cost or derivative is not a finite real value at these parameters.") from exc


def _evaluate_gradient(gradient_expressions, symbols, values):
    return np.array(
        [_evaluate_expression(grad_expr, symbols, values) for grad_expr in gradient_expressions],
        dtype=float,
    )
