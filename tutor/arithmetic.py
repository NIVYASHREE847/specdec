"""Recalculate plain sums in an answer, such as "18 / 3 = 6". Small models make arithmetic slips.

Only complete number-only sums are checked. Everything else (algebra, logic, code) is NOT checked, and the
page says so.
"""
from __future__ import annotations

import ast
import operator
import re

NUM = r"\d+(?:,\d{3})*(?:\.\d+)?"
SUM = re.compile(rf"(?<![\w.,)\]^])((?:[(\-]\s*)*{NUM}(?:\s*[)]*\s*[-+*/]\s*[(]*\s*-?{NUM}\s*[)]*)+)\s*=\s*(-?{NUM})(?!\s*[-+*/^(]\s*[\w(]|[\w%]|[.,]\d)")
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


def check(answer: str) -> dict:
    """{"checked": how many sums, "wrong": [{"sum", "expected"}]}"""
    text = re.sub(r"\\(?:times|cdot)|[×·]", "*", answer)
    text = re.sub(r"\\div|÷", "/", text).replace("−", "-").replace("$", "").replace("₹", "")
    text = re.sub(r"(?<=[\d\s)])x(?=\s*\d)", "*", text)  # "3 x 4"; "3x" stays algebra
    checked, wrong = 0, []
    for m in SUM.finditer(text):
        before = text[:m.start()].rstrip(" ")
        if before and before[-1] in "+-*/^=":  # the tail of a longer expression, for example "y + 2 * 3 = 9"
            continue
        try:
            right = calculate(m[1])
        except (ValueError, SyntaxError, ZeroDivisionError):
            continue
        given = m[2].replace(",", "")
        places = len(given.partition(".")[2])
        checked += 1
        if abs(right - float(given)) > 0.5000001 * 10 ** -places * (1 if places else 2e-6):
            wrong.append({"sum": " ".join(m[0].split()), "expected": f"{right:.6g}"})
    return {"checked": checked, "wrong": wrong}
