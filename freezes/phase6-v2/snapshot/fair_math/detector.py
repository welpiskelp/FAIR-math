"""Label-blind verification of explicit arithmetic and unit-conversion claims.

The public input is only question and prefix text. This module cannot load cases,
gold answers, corruption records, or injected-error locations.
"""
import re
from fractions import Fraction
from typing import Protocol

from .verification import ANNOTATION, MIRROR, NUMBER, WORDS, UNITS, evaluate, numeric, unit_pattern

VERSION = "verifier-v1"
UNIT_NAMES = sorted({unit for pair in UNITS for unit in pair[:2]})
UNIT_TOKEN = "(?:" + "|".join(unit_pattern(unit) for unit in UNIT_NAMES) + ")"
QUANTITY = re.compile(r"(?<![\w.])(" + NUMBER + "|" + "|".join(WORDS) + r")[\s-]+(" + UNIT_TOKEN + r")\b", re.I)
FACTOR = re.compile(r"(?<![\w.])(" + NUMBER + r")\s+(" + UNIT_TOKEN + r")\s+per\s+(?:(" + NUMBER + r")\s+)?(" + UNIT_TOKEN + r")\b", re.I)
UNIT_EQUALITY = re.compile(r"(?<![\w.])(" + NUMBER + "|" + "|".join(WORDS) + r")[\s-]+(" + UNIT_TOKEN + r")\s*(?:=|equals?|is|are)\s*(" + NUMBER + r")\s+(" + UNIT_TOKEN + r")\b", re.I)
PLAIN = re.compile(r"(?<![\w.,+*/^%=-])([+-]?(?:\d|\.\d|\()[\d.()\s+*/-]*[+*/-][\d.()\s+*/-]+)\s*=\s*(" + NUMBER + r")(?!\d|\.\d)")


class Detector(Protocol):
    def detect(self, question: str, prefix: str) -> dict:
        """Return category, step_index, confidence, verification_status, version."""


def canonical_unit(text):
    for unit in UNIT_NAMES:
        if re.fullmatch(unit_pattern(unit), text, re.I):
            return unit
    return None


def conversion_ratio(source, target):
    """Only direct, unambiguous supported pairs; no calendar assumptions."""
    for large, small, factor in UNITS:
        if (source, target) == (large, small):
            return Fraction(factor)
        if (source, target) == (small, large):
            return Fraction(1, factor)
    return None


def quantity_value(text):
    return Fraction(WORDS[text.lower()]) if text.lower() in WORDS else numeric(text)


def finding(category, step_index, claim, expected, observed, reason):
    return {"category": category, "step_index": step_index, "claim": claim,
            "expected": str(expected), "observed": str(observed), "reason": reason}


class SymbolicDetector:
    def detect(self, question, prefix):
        return self.inspect(question, prefix)["result"]

    def inspect(self, question, prefix):
        if not isinstance(question, str) or not isinstance(prefix, str):
            raise TypeError("Detector inputs must be question and prefix strings")
        findings, unsupported = [], []
        verified_claims = 0
        for index, step in enumerate(prefix.splitlines()):
            if not step.strip():
                continue
            step_findings, count, reasons = self._inspect_step(index, step)
            findings.extend(step_findings)
            verified_claims += count
            unsupported.extend({"step_index": index, "reason": reason} for reason in sorted(set(reasons)))
        if findings:
            earliest = min(f["step_index"] for f in findings)
            categories = {f["category"] for f in findings if f["step_index"] == earliest}
            if len(categories) == 1:
                category, location, status = categories.pop(), earliest, "VERIFIED"
            else:
                category, location, status = "UNKNOWN", earliest, "UNVERIFIED"
        elif unsupported or not verified_claims:
            category, location, status = "UNKNOWN", None, "UNVERIFIED"
        else:
            category, location, status = "NONE", None, "VERIFIED"
        result = {"category": category, "step_index": location, "confidence": None,
                  "verification_status": status, "version": VERSION}
        return {"result": result, "findings": findings, "verified_claims": verified_claims,
                "unsupported": unsupported,
                "scope": "Explicit numeric claims only; NONE is not a proof of natural-language reasoning"}

    def _inspect_step(self, index, step):
        findings, reasons, count = [], [], 0
        annotations = list(ANNOTATION.finditer(step))
        if step.count("<<") != len(annotations) or step.count(">>") != len(annotations):
            reasons.append("malformed_annotation")
        # Mask calculator annotations, retaining offsets for unit context and
        # avoiding double-counting the displayed copy as another equation.
        masked = list(step)
        for match in annotations:
            for offset in range(match.start(), match.end()):
                masked[offset] = " "
            try:
                expected, observed = evaluate(match[1]), numeric(match[2])
            except ValueError:
                reasons.append("unsupported_arithmetic")
                continue
            count += 1
            if expected != observed:
                findings.append(finding("ARITHMETIC", index, match[0], expected, observed, "equation_mismatch"))
            mirror = MIRROR.match(step, match.end())
            if mirror:
                if numeric(mirror[1]) != observed:
                    findings.append(finding("ARITHMETIC", index, mirror[0], observed, numeric(mirror[1]), "displayed_result_mismatch"))
                unit_findings, unit_count, unit_reasons = self._check_conversion(index, step, match, mirror, expected == observed)
                findings.extend(unit_findings)
                count += unit_count
                reasons.extend(unit_reasons)
        outside = "".join(masked)
        # Normalize whole expressions before matching so '900 x 3/4 = 675'
        # cannot be mistaken for the suffix claim '3/4 = 675'.
        outside = re.sub(r"(?<=[\d)])\s*[x×]\s*(?=[\d.(])", "*", outside)
        outside = re.sub(r"=\s*\$\s*", "=", outside)
        outside = re.sub(r"(?<![\w.,])\d{1,3}(?:,\d{3})+(?![\d,])", lambda m: m[0].replace(",", ""), outside)
        plain = list(PLAIN.finditer(outside))
        for match in plain:
            try:
                expected, observed = evaluate(match[1]), numeric(match[2])
            except ValueError:
                reasons.append("unsupported_plain_equation")
                continue
            count += 1
            if expected != observed:
                findings.append(finding("ARITHMETIC", index, match[0].strip(), expected, observed, "equation_mismatch"))
        # Independent explicit conversion-factor claims, not generator wording.
        for match in FACTOR.finditer(step):
            numerator_unit, denominator_unit = canonical_unit(match[2]), canonical_unit(match[4])
            ratio = conversion_ratio(denominator_unit, numerator_unit)
            if ratio is None:
                continue  # e.g. dollars per hour is a rate, not a unit conversion
            denominator = numeric(match[3]) if match[3] else Fraction(1)
            if denominator == 0:
                reasons.append("zero_conversion_denominator")
                continue
            observed = numeric(match[1]) / denominator
            count += 1
            if observed != ratio:
                findings.append(finding("UNIT_CONVERSION", index, match[0], ratio, observed, "conversion_factor_mismatch"))
        unit_equalities = list(UNIT_EQUALITY.finditer(step))
        for match in unit_equalities:
            ratio = conversion_ratio(canonical_unit(match[2]), canonical_unit(match[4]))
            if ratio is None:
                reasons.append("unsupported_unit_relation")
                continue
            expected, observed = quantity_value(match[1]) * ratio, numeric(match[3])
            count += 1
            if expected != observed:
                findings.append(finding("UNIT_CONVERSION", index, match[0], expected, observed, "explicit_unit_equality_mismatch"))
        if not annotations and not plain and not FACTOR.search(step) and not unit_equalities:
            reasons.append("no_supported_claim_on_line")
        # Unsupported equations outside annotations must not produce a clean bill
        # of health simply because another equation on the line is supported.
        remainder = UNIT_EQUALITY.sub("", PLAIN.sub("", outside))
        # GSM8K often repeats an expression ending '=' immediately before <<...>>.
        remainder = re.sub(r"[\d.()\s+*/x×$-]+=\s*(?=\s|$)", "", remainder)
        if "=" in remainder:
            reasons.append("unverified_equation_text")
        return findings, count, reasons

    def _check_conversion(self, index, step, annotation, mirror, arithmetic_valid):
        # Bind the result's immediate unit to one earlier explicit source quantity.
        # Skip rate/area/volume contexts; they require dimensional parsing.
        if re.search(r"\b(square|cubic)\b|/\s*[a-z]", step, re.I):
            return [], 0, ["unsupported_dimensional_context"]
        output = re.match(r"\s*(" + UNIT_TOKEN + r")\b", step[mirror.end():], re.I)
        if not output:
            return [], 0, []
        target = canonical_unit(output[1])
        before = step[:annotation.start()]
        # Factor declarations are not input quantities.
        before = FACTOR.sub(lambda m: " " * len(m[0]), before)
        quantities = []
        for match in QUANTITY.finditer(before):
            source = canonical_unit(match[2])
            ratio = conversion_ratio(source, target)
            if ratio is not None:
                quantities.append((quantity_value(match[1]), source, ratio))
        quantities = list(dict.fromkeys(quantities))
        if not quantities:
            return [], 0, []
        if len(quantities) != 1 or re.search(r"\bper\b", before, re.I):
            return [], 0, ["ambiguous_conversion_context"]
        amount, source, ratio = quantities[0]
        # Require a simple expression using that quantity, preventing unrelated
        # amounts elsewhere on a line from becoming a conversion claim.
        expression = annotation[1].replace(" ", "")
        parts = re.fullmatch(r"(" + NUMBER + r")([*/])(" + NUMBER + r")", expression)
        if not parts or not (numeric(parts[1]) == amount or (parts[2] == "*" and numeric(parts[3]) == amount)):
            return [], 0, ["unsupported_conversion_expression"]
        expected, observed = amount * ratio, numeric(annotation[2])
        if arithmetic_valid and expected != observed:
            return [finding("UNIT_CONVERSION", index, annotation[0], expected, observed, f"quantity_conversion:{source}_to_{target}")], 1, []
        # When arithmetic is already wrong, the result discrepancy alone does
        # not establish a second unit error. Explicit bad factors remain checked.
        return [], 1 if expected == observed else 0, []
