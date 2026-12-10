"""Safe AST-based mathematical expression evaluator for user-provided formulas."""

from __future__ import annotations

import ast
import math
from typing import Any

import numpy as np

_ALLOWED_FUNCS: dict[str, Any] = {
    "sin": np.sin,
    "cos": np.cos,
    "tan": np.tan,
    "exp": np.exp,
    "log": np.log,
    "sqrt": np.sqrt,
    "abs": np.abs,
    "tanh": np.tanh,
    "sinh": np.sinh,
    "cosh": np.cosh,
}

_ALLOWED_CONSTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}

_ALLOWED_BINOPS = {
    ast.Add: lambda a, b: a + b,
    ast.Sub: lambda a, b: a - b,
    ast.Mult: lambda a, b: a * b,
    ast.Div: lambda a, b: a / b,
    ast.Pow: lambda a, b: a**b,
}

_ALLOWED_UNARYOPS = {
    ast.UAdd: lambda a: +a,
    ast.USub: lambda a: -a,
}


def _eval_node(node: ast.AST, env: dict[str, Any]) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id]
        if node.id in _ALLOWED_CONSTS:
            return _ALLOWED_CONSTS[node.id]
        raise ValueError(f"Unknown identifier: {node.id!r}")
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
        left = _eval_node(node.left, env)
        right = _eval_node(node.right, env)
        return _ALLOWED_BINOPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
        return _ALLOWED_UNARYOPS[type(node.op)](_eval_node(node.operand, env))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        if node.func.id not in _ALLOWED_FUNCS:
            raise ValueError(f"Function {node.func.id!r} is not allowed.")
        if len(node.args) != 1 or node.keywords:
            raise ValueError(f"Function {node.func.id!r} takes exactly 1 positional argument.")
        return _ALLOWED_FUNCS[node.func.id](_eval_node(node.args[0], env))
    raise ValueError(f"Unsupported expression syntax: {ast.dump(node)}")


def compile_math_expr(expr: str, allowed_vars: tuple[str, ...]) -> Any:
    """Parse and validate a math expression, returning a callable ``fn(**vars)``."""
    if not expr or len(expr) > 256:
        raise ValueError("Expression must be between 1 and 256 characters.")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except SyntaxError as exc:
        raise ValueError(f"Invalid syntax in expression: {exc}") from exc

    # Validate names upfront
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            if node.id not in allowed_vars and node.id not in _ALLOWED_CONSTS and node.id not in _ALLOWED_FUNCS:
                raise ValueError(f"Disallowed variable or function: {node.id!r}")

    def evaluator(**kwargs: Any) -> Any:
        return _eval_node(tree, kwargs)

    return evaluator
