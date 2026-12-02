import copy
from fractions import Fraction
import json
from pathlib import Path
import tempfile
import unittest

from fair_math.corruption import (
    ANNOTATION, candidate, checked_step, decimal, evaluate, generate_case, validate_corruption,
)
from fair_math.prepare_corruptions import prepare
from fair_math.validation import ROOT


def case(reasoning, question="How many items are left?"):
    return {"problem_id": "synthetic", "split": "development", "question": question,
            "reference_reasoning": reasoning, "gold_answer": "12"}


class CorruptionTests(unittest.TestCase):
    def test_exact_safe_arithmetic(self):
        self.assertEqual(evaluate("0.1+0.2"), Fraction(3, 10))
        self.assertEqual(evaluate("-(2+3)/4"), Fraction(-5, 4))
        self.assertEqual(decimal(Fraction(3, 100)), "0.03")
        for expression in ("__import__('os')", "2**1000000", "1/0", "[1]", "True", "1//2", "1e3"):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                evaluate(expression)
        with self.assertRaises(ValueError):
            decimal(Fraction(1, 3))

    def test_arithmetic_changes_one_claim_and_mirror(self):
        source = case("We have 2+2=<<2+2=4>>4.\nThen 4*3=<<4*3=12>>12 items.")
        record = candidate(source, 0, "ARITHMETIC")
        self.assertEqual(record["corrupted_step"], "We have 2+2=<<2+2=5>>5.")
        self.assertNotIn("Then", record["corrupted_prefix"])
        validate_corruption(record, source)

    def test_prefix_preserved_and_source_not_mutated(self):
        source = case("Start with <<2+2=4>>4 items.\nAdd <<4+3=7>>7 items.\nEnd with <<7+5=12>>12 items.")
        before = copy.deepcopy(source)
        record = candidate(source, 1, "ARITHMETIC")
        self.assertEqual(record["original_prefix"].splitlines()[0], record["corrupted_prefix"].splitlines()[0])
        self.assertEqual(source, before)
        with self.assertRaises(ValueError):
            candidate(source, 2, "ARITHMETIC")

    def test_forward_and_reverse_unit_factors(self):
        for first, factor in (("Two weeks is 7*2=<<7*2=14>>14 days.", 7),
                              ("A six-inch pencil is 6/12=<<6/12=0.5>>0.5 feet long.", 12)):
            source = case(first + "\nThen <<2+2=4>>4 items.")
            record = candidate(source, 0, "UNIT_CONVERSION")
            self.assertEqual(record["evidence"]["wrong_factor"], factor * 10)
            match = ANNOTATION.search(record["corrupted_step"])
            self.assertEqual(evaluate(match[1]), Fraction(match[2]))
            validate_corruption(record, source)
            with self.assertRaises(ValueError):
                candidate(source, 0, "ARITHMETIC")

    def test_rates_and_ambiguous_conversions_excluded(self):
        for first in ("Travel 60 miles per hour for 2 hours: <<60*2=120>>120 miles.",
                      "Snowfall = <<1.5*100=150>>150 cm.",
                      "Two weeks cost <<2*7=14>>14 dollars."):
            source = case(first + "\nThen <<2+2=4>>4 items.")
            with self.assertRaises(ValueError):
                candidate(source, 0, "UNIT_CONVERSION")

    def test_invalid_original_prefixes_rejected(self):
        for first in ("Wrong <<2+2=5>>5 items.", "Rounded <<1/3=0.33>>0.33 items.",
                      "Unannotated 2+2=5 items.", "Mirror <<2+2=4>>5 items.",
                      "Two <<2+2=4>>4 and <<3+3=6>>6.",
                      "Extra 2+2=5 then <<3+3=6>>6 items."):
            source = case(first + "\nThen <<4+3=7>>7 items.\nFinally <<7+5=12>>12 items.")
            for index in (0, 1):
                with self.subTest(first=first, index=index), self.assertRaises(ValueError):
                    candidate(source, index, "ARITHMETIC")

    def test_result_formats_and_punctuation(self):
        for step in ("<<1000+500=1500>>1,500 items.", "<<1+1=2>>2.", "<<0.1+0.2=0.3>>0.30 items."):
            checked_step(step)

    def test_tampering_rejected(self):
        source = case("<<2+2=4>>4 items.\n<<4*3=12>>12 items.")
        record = candidate(source, 0, "ARITHMETIC")
        for field in ("original_step", "corrupted_step", "original_prefix", "corrupted_prefix", "problem_id"):
            changed = copy.deepcopy(record)
            changed[field] += " changed"
            with self.subTest(field=field), self.assertRaises(ValueError):
                validate_corruption(changed, source)

    def test_one_variant_per_type_and_exclusion(self):
        source = case("<<2+2=4>>4 items.\n<<4+3=7>>7 items.\n<<7+5=12>>12 items.")
        records, status = generate_case(source)
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["step_index"], 0)
        self.assertEqual(status[0]["eligible_step_count"], 2)
        self.assertFalse(status[1]["eligible"])
        records, status = generate_case(case("<<2+2=4>>4 items."))
        self.assertFalse(records)
        self.assertTrue(all(e["exclusion_reason"] == "no_intermediate_step" for e in status))

    def test_artifacts_valid_and_reproducible(self):
        cases = {c["problem_id"]: c for c in map(json.loads, (ROOT / "data/processed/cases.jsonl").read_text(encoding="utf-8").splitlines())}
        output = ROOT / "data/corruptions"
        records = [json.loads(line) for line in (output / "corruptions.jsonl").read_text(encoding="utf-8").splitlines()]
        report = json.loads((output / "validation_report.json").read_text())
        self.assertEqual(len(records), report["total_corruptions"])
        self.assertEqual(len(records), len({r["corruption_id"] for r in records}))
        self.assertEqual(len((output / "eligibility.jsonl").read_text().splitlines()), len(cases) * 2)
        for record in records:
            validate_corruption(record, cases[record["problem_id"]])
        for split in ("development", "test"):
            rows = list(map(json.loads, (output / f"{split}.jsonl").read_text(encoding="utf-8").splitlines()))
            self.assertEqual(rows, [r for r in records if r["split"] == split])
        with tempfile.TemporaryDirectory() as directory:
            prepare(ROOT / "data/processed", Path(directory))
            for path in output.iterdir():
                self.assertEqual(path.read_bytes(), (Path(directory) / path.name).read_bytes(), path.name)


if __name__ == "__main__":
    unittest.main()
