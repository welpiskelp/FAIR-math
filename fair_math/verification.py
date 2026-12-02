"""Pure arithmetic and unit primitives; no dataset access or corruption labels."""
import ast
import re
from fractions import Fraction

NUMBER = r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
ANNOTATION = re.compile(r"<<([^<>=]+)=(" + NUMBER + r")>>")
MIRROR = re.compile(r"\s*(" + NUMBER + r")(?!\d|\.\d)")
WORDS = dict(zip("one two three four five six seven eight nine ten eleven twelve".split(), range(1, 13)))
# Larger unit, smaller unit, number of smaller units per larger unit.
UNITS = (
    ("week", "day", 7), ("day", "hour", 24), ("hour", "minute", 60),
    ("minute", "second", 60), ("foot", "inch", 12),
    ("meter", "centimeter", 100), ("kilogram", "gram", 1000),
    ("pound", "ounce", 16), ("dollar", "cent", 100),
)
ALIASES = {
    "foot": r"(?:feet|foot|ft)", "inch": r"(?:inches|inch)",
    "meter": r"(?:meters?|metres?)", "centimeter": r"(?:centimeters?|centimetres?|cm)",
    "kilogram": r"(?:kilograms?|kg)", "gram": r"(?:grams?|g)",
    "pound": r"(?:pounds?|lbs?)", "ounce": r"(?:ounces?|oz)",
}


def unit_pattern(unit):
    return ALIASES.get(unit, unit + "s?")


def unit_label(unit, amount):
    if amount == 1:
        return unit
    return {"foot": "feet", "inch": "inches"}.get(unit, unit + "s")


def numeric(text):
    return Fraction(text.replace(",", ""))


def evaluate(expression):
    """Exact arithmetic with a bounded AST allowlist; never execute dataset text."""
    if len(expression) > 250 or not re.fullmatch(r"[\d\s.+*/()\-]+", expression):
        raise ValueError("Unsupported expression")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        if len(list(ast.walk(tree))) > 100:
            raise ValueError("Expression too complex")

        def visit(node):
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                return Fraction(ast.get_source_segment(expression.strip(), node))
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                return visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
            if isinstance(node, ast.BinOp):
                left, right = visit(node.left), visit(node.right)
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    return left / right
            raise ValueError("Unsupported arithmetic")

        return visit(tree.body)
    except (SyntaxError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError("Invalid arithmetic") from exc


def decimal(value):
    """Serialize terminating fractions exactly; reject repeating decimals."""
    denominator = value.denominator
    for factor in (2, 5):
        while denominator % factor == 0:
            denominator //= factor
    if denominator != 1:
        raise ValueError("Nonterminating result")
    sign = "-" if value < 0 else ""
    whole, remainder = divmod(abs(value.numerator), value.denominator)
    digits = ""
    while remainder:
        digit, remainder = divmod(remainder * 10, value.denominator)
        digits += str(digit)
    return sign + str(whole) + ("." + digits if digits else "")


