"""Lexical helpers for Wyckoff coordinate expressions (not a general CAS).

Only make implicit products explicit. Never simplify/reassociate arithmetic,
split identifiers, rename coordinate parameters, or evaluate the input here.
"""

import re
import tokenize
from functools import lru_cache
from io import StringIO

_COORDINATE_NAME = re.compile(r"[xyz][0-9]*\Z")


@lru_cache(maxsize=16384)
def explicit_multiplication(expression):
    """Insert ``*`` between numeric/parenthesized factors and coordinates.

    Examples: ``-12y`` -> ``-12*y``; ``(1/2)x`` -> ``(1/2)*x``.
    Tokenization keeps scientific notation and indexed names intact. Existing
    whitespace and all other characters are preserved. This normalizes the
    notation; the existing caller remains responsible for expression validity.
    """
    offsets = [0]
    for line in expression.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    insertions = []
    previous = None
    for current in tokenize.generate_tokens(StringIO(expression).readline):
        if current.type in (
            tokenize.ENDMARKER,
            tokenize.NEWLINE,
            tokenize.NL,
            tokenize.INDENT,
            tokenize.DEDENT,
        ):
            previous = None
            continue
        if previous is not None:
            left = (
                previous.type == tokenize.NUMBER
                or previous.string == ")"
                or (previous.type == tokenize.NAME and _COORDINATE_NAME.fullmatch(previous.string))
            )
            right = current.string == "(" or (
                current.type == tokenize.NAME and _COORDINATE_NAME.fullmatch(current.string)
            )
            if left and right:
                insertions.append(offsets[current.start[0] - 1] + current.start[1])
        previous = current
    for position in reversed(insertions):
        expression = expression[:position] + "*" + expression[position:]
    return expression


@lru_cache(maxsize=16384)
def _component_tree(expression):
    """Parse only the arithmetic used by fractional coordinate expressions."""
    import ast
    import operator

    binary = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
    }
    unary = {ast.UAdd: operator.pos, ast.USub: operator.neg}

    def compile_node(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return lambda values: node.value
        if isinstance(node, ast.Name) and _COORDINATE_NAME.fullmatch(node.id):
            return lambda values: float(values[node.id])
        if isinstance(node, ast.UnaryOp) and type(node.op) in unary:
            operand = compile_node(node.operand)
            op = unary[type(node.op)]
            return lambda values: op(operand(values))
        if isinstance(node, ast.BinOp) and type(node.op) in binary:
            lhs, rhs = compile_node(node.left), compile_node(node.right)
            op = binary[type(node.op)]
            return lambda values: op(lhs(values), rhs(values))
        raise ValueError("Unexpected Wyckoff expression")

    return compile_node(ast.parse(expression, mode="eval").body)


def evaluate_component(expression, values):
    return _component_tree(expression.strip())(values)
