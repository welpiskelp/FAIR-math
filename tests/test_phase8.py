import unittest
from fair_math.report_held_out import strategy_metrics, paired_comparison


def record(key, correct, experiment='E5', tokens=10):
    return {'experiment': experiment, 'correct': correct, 'status': 'completed',
            'parse_status': 'PARSED' if correct is not None else 'UNPARSEABLE',
            'corruption': {'corruption_id': key}, 'recovery_action': 'SELF_CORRECT',
            'model_calls': [{'input_tokens': tokens, 'output_tokens': tokens,
                             'total_tokens': None if tokens is None else tokens * 2,
                             'usage_status': 'unknown' if tokens is None else 'reported', 'latency_ms': 100}],
            'recovery_metadata': {'detector_latency_ms': 2, 'policy_latency_ms': 1}}


class AnalysisTests(unittest.TestCase):
    def test_recovery_conditions_on_e2_noncorrect_including_null(self):
        baseline = {'a': record('a', True), 'b': record('b', False), 'c': record('c', None)}
        m = strategy_metrics([record('a', False), record('b', True), record('c', False)], baseline)
        self.assertEqual(m['accuracy'], 1 / 3)
        self.assertEqual(m['recovery_denominator'], 2)
        self.assertEqual(m['recovery_rate'], .5)
        self.assertEqual(m['all_attempts_latency_ms'], 309)

    def test_unknown_usage_and_interruption_do_not_become_zero(self):
        m = strategy_metrics([record('a', False, tokens=None), record('b', True)], {}, [{}])
        self.assertIsNone(m['total_tokens'])
        self.assertIsNone(m['all_attempts_latency_ms'])
        self.assertEqual(m['known_total_tokens_subtotal'], 20)
        self.assertEqual(m['identified_attempts'], 3)
        self.assertEqual(m['unknown_usage_calls'], 2)
        self.assertIsNone(m['recovery_rate'])

    def test_pairs_are_matched_by_id_not_position(self):
        a = {'a': record('a', True), 'b': record('b', False)}
        b = {'b': record('b', True), 'a': record('a', False)}
        m = paired_comparison(a, b)
        self.assertEqual(m['adaptive_only_correct'], 1)
        self.assertEqual(m['other_only_correct'], 1)
        self.assertEqual(m['adaptive_minus_other_accuracy'], 0)
        with self.assertRaises(ValueError):
            paired_comparison(a, {'a': b['a']})
