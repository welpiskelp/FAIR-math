"""Conservative, deterministic single-step corruption of GSM8K prefixes."""
import ast
import re
from fractions import Fraction

VERSION = "single-step-v1"
TYPES = ("ARITHMETIC", "UNIT_CONVERSION")
from .verification import (
    NUMBER, ANNOTATION, MIRROR, WORDS, UNITS, ALIASES,
    unit_pattern, unit_label, numeric, evaluate, decimal,
)


def checked_step(step):
    matches = list(ANNOTATION.finditer(step))
    if len(matches) != 1 or step.count("<<") != 1 or step.count(">>") != 1:
        raise ValueError("requires_one_annotation_per_step")
    match = matches[0]
    if evaluate(match[1]) != numeric(match[2]):
        raise ValueError("incorrect_or_rounded_source_arithmetic")
    mirror = MIRROR.match(step, match.end())
    if not mirror or numeric(mirror[1]) != numeric(match[2]):
        raise ValueError("missing_or_inconsistent_result_mirror")
    # Reject independent equations outside the annotation. A leading expression
    # followed by '=' is only a restatement and contains no asserted result.
    outside = step[:match.start()] + step[mirror.end():]
    if re.search(r"=\s*\$?\s*" + NUMBER, outside):
        raise ValueError("unverified_unannotated_equation")
    return match, mirror


def conversion(step, match, mirror):
    """Require explicit input quantity/unit, output unit, and a simple factor."""
    if re.search(r"\b(per|square|cubic)\b|/\s*[a-z]", step, re.I):
        return None
    expression = ast.parse(match[1].strip(), mode="eval").body
    if not isinstance(expression, ast.BinOp) or not isinstance(expression.op, (ast.Mult, ast.Div)):
        return None
    if not all(isinstance(node, ast.Constant) for node in (expression.left, expression.right)):
        return None
    left = evaluate(ast.get_source_segment(match[1].strip(), expression.left))
    right = evaluate(ast.get_source_segment(match[1].strip(), expression.right))
    before, after = step[:match.start()], step[mirror.end():]
    quantity_pattern = r"(?<![\w.])(" + NUMBER + "|" + "|".join(WORDS) + r")[\s-]+"
    for large, small, factor in UNITS:
        for source, target, operation in ((large, small, "*"), (small, large, "/")):
            if not re.match(r"\s*" + unit_pattern(target) + r"\b", after, re.I):
                continue
            quantities = re.finditer(quantity_pattern + unit_pattern(source) + r"\b", before, re.I)
            for quantity in quantities:
                token = quantity[1].lower()
                amount = Fraction(WORDS[token]) if token in WORDS else numeric(token)
                correct = ((operation == "*" and isinstance(expression.op, ast.Mult) and
                            ((left == amount and right == factor) or (right == amount and left == factor))) or
                           (operation == "/" and isinstance(expression.op, ast.Div) and left == amount and right == factor))
                if correct and amount > 0:
                    return {"source_unit": source, "target_unit": target, "amount": decimal(amount),
                            "correct_factor": factor, "operation": operation}
    return None


def possible_conversion(case, step):
    """Keep ambiguous conversions out of the arithmetic category as well."""
    context = case["question"] + "\n" + step
    for large, small, factor in UNITS:
        if (re.search(r"\b" + unit_pattern(large) + r"\b", context, re.I) and
                re.search(r"\b" + unit_pattern(small) + r"\b", context, re.I)):
            return True
    return False


def candidate(case, index, error_type):
    steps = case["reference_reasoning"].splitlines()
    if not 0 <= index < len(steps) - 1:
        raise ValueError("not_an_intermediate_step")
    # Earlier steps must also have exactly verified arithmetic. Unsupported prose
    # and unannotated computations are excluded, rather than silently certified.
    for step in steps[:index + 1]:
        checked_step(step)
    original = steps[index]
    match, mirror = checked_step(original)
    if not isinstance(ast.parse(match[1].strip(), mode="eval").body, ast.BinOp):
        raise ValueError("not_an_arithmetic_operation")
    evidence = conversion(original, match, mirror)
    if error_type == "ARITHMETIC":
        if evidence or possible_conversion(case, original):
            raise ValueError("conversion_or_ambiguous_units")
        wrong = decimal(numeric(match[2]) + 1)
        changed = (original[:match.start(2)] + wrong + original[match.end(2):mirror.start(1)] +
                   wrong + original[mirror.end(1):])
        proof = {"expression": match[1], "correct_result": decimal(numeric(match[2])), "wrong_result": wrong}
    elif error_type == "UNIT_CONVERSION":
        if not evidence:
            raise ValueError("no_explicit_supported_conversion")
        # Factor x 10 produces terminating decimals whenever the original did.
        wrong_factor = evidence["correct_factor"] * 10
        expr = f"{evidence['amount']}{evidence['operation']}{wrong_factor}"
        wrong = decimal(evaluate(expr))
        large, small = ((evidence["source_unit"], evidence["target_unit"]) if evidence["operation"] == "*"
                        else (evidence["target_unit"], evidence["source_unit"]))
        source_label = unit_label(evidence["source_unit"], numeric(evidence["amount"]))
        target_label = unit_label(evidence["target_unit"], numeric(wrong))
        changed = (f"Convert {evidence['amount']} {source_label} to {unit_label(evidence['target_unit'], 2)} "
                   f"using {wrong_factor} {unit_label(small, wrong_factor)} per {large}: "
                   f"<<{expr}={wrong}>>{wrong} {target_label}.")
        proof = {**evidence, "wrong_factor": wrong_factor, "wrong_result": wrong}
    else:
        raise ValueError("Unsupported error type")
    return {
        "schema_version": "1.0", "generator_version": VERSION,
        "problem_id": case["problem_id"], "split": case["split"],
        "corruption_id": f"{case['problem_id']}-{error_type.lower()}-v1",
        "error_type": error_type, "step_index": index, "original_step": original,
        "corrupted_step": changed, "original_prefix": "\n".join(steps[:index + 1]),
        "corrupted_prefix": "\n".join(steps[:index] + [changed]),
        "eligible": True, "validated": True, "evidence": proof,
    }


def validate_corruption(record, case):
    """Reconstruct from source and verify the changed claim independently."""
    from .validation import validate_schema
    validate_schema(record, "corruption")
    expected = candidate(case, record["step_index"], record["error_type"])
    if record != expected:
        raise ValueError("Corruption differs from its source-derived construction")
    old, new = record["original_prefix"].splitlines(), record["corrupted_prefix"].splitlines()
    if len(old) != len(new) or sum(a != b for a, b in zip(old, new)) != 1:
        raise ValueError("Must change exactly one step")
    match = ANNOTATION.search(record["corrupted_step"])
    result = numeric(match[2])
    if record["error_type"] == "ARITHMETIC":
        if evaluate(match[1]) == result:
            raise ValueError("Arithmetic corruption is still correct")
    else:
        evidence = record["evidence"]
        correct = evaluate(f"{evidence['amount']}{evidence['operation']}{evidence['correct_factor']}")
        if evaluate(match[1]) != result or result == correct:
            raise ValueError("Unit corruption must use wrong units with consistent arithmetic")


def generate_case(case):
    records, eligibility = [], []
    for error_type in TYPES:
        candidates, rejected = [], {}
        for index in range(max(0, len(case["reference_reasoning"].splitlines()) - 1)):
            try:
                record = candidate(case, index, error_type)
                validate_corruption(record, case)
                candidates.append(record)
            except ValueError as exc:
                reason = str(exc)
                rejected[reason] = rejected.get(reason, 0) + 1
        if candidates:
            records.append(candidates[0])
        eligibility.append({"problem_id": case["problem_id"], "split": case["split"],
                            "error_type": error_type, "eligible": bool(candidates),
                            "eligible_step_count": len(candidates),
                            "selected_step_index": candidates[0]["step_index"] if candidates else None,
                            "exclusion_reason": None if candidates else ("no_intermediate_step" if not rejected else "no_verified_candidate"),
                            "rejected_step_reasons": rejected})
    return records, eligibility
