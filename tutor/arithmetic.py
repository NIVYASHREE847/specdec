"""Recalculate plain sums in an answer, such as "18 / 3 = 6". Small models make arithmetic slips.

Only complete number-only sums are checked. Everything else (algebra, logic, code) is NOT checked, and the
page says so.
"""
from __future__ import annotations

import ast
import operator
import re

NUM = r"\d+(?:,\d{3})*(?:\.\d+)?"
RESULT = re.compile(rf"=[ \t]*(-?{NUM})(?!\s*[-+*/^(]\s*[\w(]|[\w%]|[.,]\d)")
TOKEN = re.compile(rf"{NUM}|[-+*/()]")
LONGEST = 200  # characters before "=" that are looked at; longer sums are not checked
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def calculate(text: str) -> float:
    def value(node):
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return OPS[type(node.op)](value(node.left), value(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -value(node.operand)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        raise ValueError("not a plain sum")
    return value(ast.parse(text.replace(",", ""), mode="eval").body)


def left_side(text: str, end: int) -> str | None:
    """The number-only sum that ends at text[end] (an "="), or None. Plain scanning, so odd text cannot make it slow."""
    start = end
    while start and text[start - 1] in "0123456789.,+-*/() \t":
        start -= 1
        if end - start > LONGEST:
            return None
    run, tokens, last = text[start:end], [], 0
    for m in TOKEN.finditer(run):
        gap, value = run[last:m.start()].strip(), m[0]
        if gap or (tokens and value[0].isdigit() and (tokens[-1][1][0].isdigit() or tokens[-1][1] == ")")):
            tokens = []  # "1. 20 - 5", "1) 20 - 5" or "15, 3 + 4": the sum starts after the break
        tokens.append((m.start(), value))
        last = m.end()
    if run[last:].strip():
        return None
    while tokens and tokens[0][1] == "(" and sum((v == "(") - (v == ")") for _, v in tokens) > 0:
        tokens.pop(0)  # "(4 + 2 = 6)"
    if sum(v[0].isdigit() for _, v in tokens) < 2 or tokens[0][1] in "+*/)":
        return None
    first = start + tokens[0][0]
    line = text[text.rfind("\n", 0, first) + 1:first]
    before = line.rstrip()
    if before and (before[-1] in "+-*/^=" or (before == line and (before[-1].isalnum() or before[-1] in "_])^"))):
        return None  # the tail of a longer expression, for example "2^3 + 1" or "a2 + 3"
    if tokens[0][1] == "-" and before and before[-1] not in ":,.;(" and text[first + 1] in " \t":
        return None  # "x - 2 * 3"
    return text[first:end]


def check(answer: str) -> dict:
    """{"checked": how many sums, "wrong": [{"sum", "expected"}]}"""
    text = re.sub(r"\\(?:times|cdot)|[×·]", "*", answer)
    text = re.sub(r"\\div|÷", "/", text).replace("−", "-").replace("$", "").replace("₹", "")
    text = re.sub(r"(?<=[\d\s)])x(?=\s*\d)", "*", text)  # "3 x 4"; "3x" stays algebra
    checked, wrong = 0, []
    for m in RESULT.finditer(text):
        left = left_side(text, m.start())
        if left is None:
            continue
        try:
            right = float(calculate(left.strip()))
        except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
            continue
        given = m[1].replace(",", "")
        places = len(given.partition(".")[2])
        checked += 1
        if abs(right - float(given)) > 0.5000001 * 10 ** -places * (1 if places else 2e-6):
            wrong.append({"sum": " ".join(f"{left} {m[0]}".split()), "expected": f"{right:.6g}"})
    return {"checked": checked, "wrong": wrong}
