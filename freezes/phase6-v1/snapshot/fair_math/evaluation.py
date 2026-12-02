"""Conservative final-answer extraction and exact numerical comparison."""
import re
from fractions import Fraction

from .verification import decimal

NUMBER = r"[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
VALUE = re.compile(r"^(" + NUMBER + r")(?:\s*/\s*(" + NUMBER + r"))?")
# Horizontal whitespace only: an empty heading must not swallow the next
# line's marker (e.g. "Final answer:\n#### 42").
MARKER = re.compile(r"^[ \t]*(?:####|(?:final[ \t]+)?answer[ \t]*:)[ \t]*(.*)$", re.I | re.M)


def parse_value(text):
    text = text.strip().replace("−", "-").replace("**", "").replace("\\,", "")
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"\1/\2", text)
    text = text.strip("$ ")
    match = VALUE.match(text)
    if not match:
        raise ValueError("No numeric final answer")
    for exponent in re.findall(r"[eE]([+-]?\d+)", match[0]):
        if abs(int(exponent)) > 100:
            raise ValueError("Exponent outside supported range")
    tail = text[match.end():].strip().strip("$").strip()
    # Optional ordinary unit text or punctuation only; reject alternatives,
    # malformed grouping, expressions, and additional numeric assertions.
    if tail and not re.fullmatch(r"(?:%|[A-Za-z][A-Za-z -]*)?[.!]?", tail):
        raise ValueError("Ambiguous final answer")
    if re.search(r"\b(?:or|and|to|approximately)\b", tail, re.I):
        raise ValueError("Ambiguous final answer")
    value = Fraction(match[1].replace(",", ""))
    if match[2]:
        value /= Fraction(match[2].replace(",", ""))
    return value


def extract_answer(response):
    markers = list(MARKER.finditer(response))
    if markers:
        candidate = markers[-1][1]
    elif "\\boxed{" in response:
        start = response.rfind("\\boxed{") + len("\\boxed{")
        depth, end = 1, start
        while end < len(response) and depth:
            depth += (response[end] == "{") - (response[end] == "}")
            end += 1
        if depth:
            raise ValueError("Unclosed boxed answer")
        candidate = response[start:end - 1]
    else:
        candidate = response.strip()
        if "\n" in candidate:
            raise ValueError("No explicit final-answer marker")
    if len(candidate) > 1000:
        raise ValueError("Final answer too long")
    try:
        value = parse_value(candidate)
        try:
            return decimal(value)
        except ValueError:
            return f"{value.numerator}/{value.denominator}"
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError("Unparseable final answer") from exc


def evaluate_answer(response, gold):
    try:
        answer = extract_answer(response)
    except ValueError:
        return {"extracted_answer": None, "parse_status": "UNPARSEABLE", "correct": None}
    return {"extracted_answer": answer, "parse_status": "PARSED", "correct": Fraction(answer) == Fraction(gold)}
