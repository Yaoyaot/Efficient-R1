"""Offline R0 verification. Only the generated completion belongs in this API."""

import ast
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
import operator
import re
import unicodedata

from ..data.gsm8k import normalize_number


VERSION = "r0-v1"
MAX_COMPLETION = 16_384
MAX_ANSWER = 128
MAX_DEPTH = 8
MAX_MAGNITUDE = 1_000_000_000
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_MARKER = re.compile(r"(?<![a-z0-9_])answer[ \t]*:|####", re.ASCII | re.IGNORECASE)


@dataclass(frozen=True)
class Verification:
    correctness: bool
    reward: float
    validity: bool
    reason: str
    finish_reason: str
    parsed_answer: str | None = None


class _Rejected(ValueError):
    """A completion violated the output contract, not a dataset error."""


def _extract(completion: str) -> str:
    if len(completion) > MAX_COMPLETION:
        raise _Rejected("completion_too_long")
    text = completion.replace("\r\n", "\n").strip(" \t\n")
    if not text:
        raise _Rejected("empty")
    # Detect disguised duplicates without silently rewriting the submitted value.
    if len(_MARKER.findall(unicodedata.normalize("NFKC", text))) > 1:
        raise _Rejected("multiple_answers")
    last = text.rsplit("\n", 1)[-1].strip(" \t")
    if not last.startswith("Answer:"):
        raise _Rejected("missing_final_line")
    answer = last[len("Answer:"):].strip(" \t")
    if not answer:
        raise _Rejected("empty_answer")
    if len(answer) > MAX_ANSWER:
        raise _Rejected("answer_too_long")
    if not re.fullmatch(r"[\t -~]+", answer):
        raise _Rejected("invalid_character")
    return answer


def _countdown(expression: str, numbers: list[int]) -> Fraction:
    if not re.fullmatch(r"[0-9+*/() \t-]+", expression):
        raise _Rejected("invalid_character")
    level = 0
    for char in expression:
        level += (char == "(") - (char == ")")
        if level > MAX_DEPTH:
            raise _Rejected("depth_limit")
        if level < 0:
            raise _Rejected("syntax")
    if level:
        raise _Rejected("syntax")
    try:
        tree = ast.parse(expression)
    except SyntaxError as error:
        raise _Rejected("syntax") from error
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Expr):
        raise _Rejected("syntax")

    leaves = []

    def visit(node: ast.AST, depth: int) -> Fraction:
        if depth > MAX_DEPTH:
            raise _Rejected("depth_limit")
        if isinstance(node, ast.Constant) and type(node.value) is int and node.value > 0:
            leaves.append(node.value)
            value = Fraction(node.value)
        elif isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            left = visit(node.left, depth + 1)
            right = visit(node.right, depth + 1)
            if isinstance(node.op, ast.Div) and not right:
                raise _Rejected("division_by_zero")
            value = _OPS[type(node.op)](left, right)
        else:
            raise _Rejected("unsupported_node")
        if abs(value.numerator) > MAX_MAGNITUDE or value.denominator > MAX_MAGNITUDE:
            raise _Rejected("value_limit")
        return value

    result = visit(tree.body[0].value, 0)
    if Counter(leaves) != Counter(numbers):
        raise _Rejected("number_mismatch")
    return result


def verify(row: dict, completion: str, *, finish_reason: str = "eos") -> Verification:
    """Judge one raw completion against trusted task metadata, independent of the model.

    Length-limited text is retained and follows the same final-line rule as EOS.
    Malformed task metadata raises, so dataset errors cannot become negative examples.
    """
    if finish_reason not in ("eos", "length", "error"):
        raise ValueError("Expected finish_reason eos, length or error")
    if row["task"] == "countdown":
        numbers, target = row["numbers"], row["target"]
        if (not isinstance(numbers, list) or len(numbers) not in (3, 4)
                or any(type(n) is not int or n <= 0 for n in numbers)
                or type(target) is not int or target <= 0):
            raise ValueError("Invalid Countdown task metadata")
        expected = str(target)
    elif row["task"] == "gsm8k":
        expected = normalize_number(row["answer"])
    else:
        raise ValueError(f"Unsupported verification task: {row['task']}")

    if finish_reason == "error":
        return Verification(False, 0.0, False, "generation_error", finish_reason)
    try:
        answer = _extract(completion)
        if row["task"] == "countdown":
            parsed = str(_countdown(answer, numbers))
        else:
            try:
                parsed = normalize_number(answer)
            except ValueError as error:
                raise _Rejected("invalid_number") from error
    except _Rejected as error:
        return Verification(False, 0.0, False, str(error), finish_reason)
    correct = parsed == expected
    return Verification(correct, float(correct), True, "correct" if correct else "wrong_value",
                        finish_reason, parsed)
