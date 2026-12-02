import json
import unittest
from fair_math.validation import ROOT
from fair_math.run_held_out import load_inputs, plan_runs, audit, run_case
from fair_math.inference import MockProvider


class HeldOutTests(unittest.TestCase):
    def test_full_plan_and_missing_coverage(self):
        config = json.loads((ROOT / 'configs/experiment.frozen.json').read_text())
        cases, corruptions = load_inputs(config)
        plan = plan_runs(corruptions)
        self.assertEqual(len(corruptions), 155)
        self.assertEqual(sum(e == 'E1' for e, _, _ in plan), len({c['problem_id'] for c in corruptions}))
        self.assertFalse(audit(plan, [], [])['coverage_complete'])
        records, calls = [], []
        for kind in ('ARITHMETIC', 'UNIT_CONVERSION'):
            c = next(c for c in corruptions if c['error_type'] == kind)
            for e in config['experiments']:
                records.append(run_case(MockProvider(), config, cases[c['problem_id']], e,
                                        None if e == 'E1' else c, calls.append))
        report = audit(plan, records, calls)
        self.assertTrue(report['call_integrity'])
        self.assertEqual(len(records), 12)
        self.assertTrue(all(r['split'] == 'test' for r in records))
        self.assertFalse(audit(plan, records, [])['call_integrity'])
        self.assertEqual(audit(plan, records + records, calls)['duplicate_runs'], 12)

    def test_changed_design_rejected(self):
        config = json.loads((ROOT / 'configs/experiment.frozen.json').read_text())
        config['model']['settings']['temperature'] = 1
        with self.assertRaises(ValueError):
            load_inputs(config)
