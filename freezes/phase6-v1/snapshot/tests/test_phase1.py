import copy
import json
import tempfile
import unittest
from pathlib import Path

from jsonschema import ValidationError

from fair_math.prepare_data import parse_source, prepare, select_cases
from fair_math.validation import ROOT, validate_cases, validate_run, validate_schema


class PhaseOneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = [json.loads(line) for line in (ROOT / 'data/processed/cases.jsonl').read_text(encoding='utf-8').splitlines()]
        cls.config = json.loads((ROOT / 'configs/dataset.json').read_text())

    def test_dataset_integrity(self):
        validate_cases(self.cases)
        self.assertEqual(len(self.cases), 300)
        dev = {c['problem_id'] for c in self.cases if c['split'] == 'development'}
        test = {c['problem_id'] for c in self.cases if c['split'] == 'test'}
        self.assertEqual((len(dev), len(test)), (100, 200))
        self.assertFalse(dev & test)

    def test_rebuild_byte_identical(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            prepare(self.config, ROOT / 'data/raw', output)
            for path in (ROOT / 'data/processed').iterdir():
                self.assertEqual(path.read_bytes(), (output / path.name).read_bytes(), path.name)

    def test_selection_stable_and_seed_sensitive(self):
        self.assertEqual(select_cases(self.cases, 20, 42), select_cases(list(reversed(self.cases)), 20, 42))
        self.assertNotEqual(select_cases(self.cases, 20, 42), select_cases(self.cases, 20, 43))

    def test_reject_invalid_cases(self):
        for field in ('question', 'reference_reasoning', 'gold_answer', 'split'):
            case = copy.deepcopy(self.cases[0])
            case[field] = ''
            with self.assertRaises(ValidationError):
                validate_cases([case])
        with self.assertRaises(ValueError):
            validate_cases([self.cases[0], self.cases[0]])
        duplicate = copy.deepcopy(self.cases[0])
        duplicate['problem_id'] = 'gsm8k-train-99999'
        with self.assertRaises(ValueError):
            validate_cases([self.cases[0], duplicate])

    def test_reject_invalid_source(self):
        for answer in ('missing delimiter', 'reason #### nope', '#### 10'):
            with self.assertRaises(ValueError):
                parse_source(json.dumps({'question': 'Q?', 'answer': answer}).encode(), 'train')

    def test_reject_changed_source(self):
        config = copy.deepcopy(self.config)
        config['source_sha256']['train'] = '0' * 64
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            prepare(config, ROOT / 'data/raw', Path(directory))

    def test_config_and_run_contracts(self):
        config = json.loads((ROOT / 'configs/experiment.json').read_text())
        validate_schema(config, 'experiment_config')
        config['frozen'] = True
        with self.assertRaises(ValidationError):
            validate_schema(config, 'experiment_config')
        record = json.loads((ROOT / 'examples/run_record.json').read_text())
        validate_run(record)
        record['totals']['input_tokens'] += 1
        with self.assertRaises(ValueError):
            validate_run(record)
        record = json.loads((ROOT / 'examples/run_record.json').read_text())
        record['oracle_category'] = 'ARITHMETIC'
        with self.assertRaises(ValidationError):
            validate_run(record)


if __name__ == '__main__':
    unittest.main()
