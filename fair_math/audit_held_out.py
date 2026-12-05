"""Reconstruct held-out prompts and scores and audit a requested experiment scope."""
import argparse
import json
from pathlib import Path

from .detector import SymbolicDetector
from .evaluation import evaluate_answer
from .policy import choose_action, policy_input
from .prepare_data import digest, json_bytes
from .prompts import ACTIONS, PURPOSES, build_prompt, build_recovery_prompt
from .resume_held_out import read_source
from .run_held_out import audit, load_inputs, plan_runs
from .validation import ROOT


EXPERIMENTS = ('E1', 'E2', 'E3', 'E4', 'E5', 'E6')


def audit_batch(directory, config, through='E6'):
    if through not in EXPERIMENTS:
        raise ValueError('Unknown experiment scope')
    cases, corruptions = load_inputs(config)
    plan = plan_runs(corruptions)
    records, calls, _, hashes = read_source(directory, config, plan)
    sources = {c['corruption_id']: c for c in corruptions}
    issues = []
    for record in records:
        if record['experiment'] > through:
            continue
        case = cases[record['problem_id']]
        corruption = record['corruption']
        prefix = None
        if corruption:
            source = sources[corruption['corruption_id']]
            if source['problem_id'] != record['problem_id'] or any(source[k] != v for k, v in corruption.items()):
                issues.append([record['run_id'], 'corruption metadata mismatch'])
            prefix = source['corrupted_prefix']
        experiment = record['experiment']
        recovery_checks = {}
        if experiment in ACTIONS:
            expected_prompt = build_prompt(experiment, case['question'], prefix, config['prompt_version'])
            expected_action, expected_purpose = ACTIONS[experiment], PURPOSES[experiment]
            recovery_checks['no oracle metadata'] = record['oracle_category'] is None and record['detector_output'] is None
        else:
            if experiment == 'E5':
                detection = SymbolicDetector().detect(case['question'], prefix)
                evidence = policy_input(detection['category'], detection['verification_status'], detection['confidence'])
                recovery_checks['detector replay'] = record['detector_output'] == detection
                recovery_checks['no oracle category'] = record['oracle_category'] is None
            else:
                evidence = policy_input(source['error_type'], 'VERIFIED', None)
                recovery_checks['oracle category'] = record['oracle_category'] == source['error_type']
                recovery_checks['no oracle detector'] = record['detector_output'] is None
            expected_action, reason = choose_action(evidence)
            expected_purpose = {'CONTINUE': 'continue', 'SELF_CORRECT': 'correct', 'RESTART': 'restart'}[expected_action]
            expected_prompt = build_recovery_prompt(expected_action, case['question'], prefix, config['prompt_version'])
            metadata = record.get('recovery_metadata', {})
            recovery_checks.update({
                'policy version': record['policy_version'] == config['policy_version'],
                'policy evidence': metadata.get('policy_input') == evidence,
                'policy reason': metadata.get('decision_reason') == reason,
            })
        if len(record['model_calls']) != 1:
            issues.append([record['run_id'], 'unexpected call count'])
            continue
        call = record['model_calls'][0]
        checks = {
            'prompt': call['prompt'] == expected_prompt,
            'purpose': call['purpose'] == expected_purpose,
            'action': record['recovery_action'] == expected_action,
            'gold answer': record['gold_answer'] == case['gold_answer'],
            'response': record['generated_response'] == call['response'],
            'status': (record['status'] == 'completed') == (call['status'] == 'success'),
            'error': record['error'] == call['error'],
            'successful completion': (call['status'] != 'success'
                                      or (bool(call['response'].strip()) and call['finish_reason'] == 'stop')),
            **recovery_checks,
        }
        expected_score = (evaluate_answer(call['response'], case['gold_answer']) if call['status'] == 'success'
                          else {'extracted_answer': None, 'parse_status': 'NOT_RUN', 'correct': None})
        checks['evaluation'] = all(record[k] == v for k, v in expected_score.items())
        issues.extend([record['run_id'], name + ' mismatch'] for name, ok in checks.items() if not ok)
    selected = [r for r in records if r['experiment'] <= through]
    scope = audit([p for p in plan if p[0] <= through], selected,
                  [c for r in selected for c in r['model_calls']])
    full = audit(plan, records, calls)
    interruption_path = directory / 'interrupted_requests.json'
    interruptions = (json.loads(interruption_path.read_text(encoding='utf-8'))['attempts']
                     if interruption_path.exists() else [])
    if len({a['attempt_id'] for a in interruptions}) != len(interruptions):
        raise ValueError('Duplicate interrupted attempt IDs')
    for attempt in interruptions:
        evidence = (ROOT / attempt['evidence_file']).resolve()
        if (not evidence.is_relative_to(ROOT.resolve())
                or digest(evidence.read_bytes()) != attempt['evidence_sha256']):
            raise ValueError('Interrupted request evidence mismatch')
        if attempt['usage_status'] != 'unknown' or attempt['total_tokens'] is not None or attempt['latency_ms'] is not None:
            raise ValueError('Interrupted request costs must remain explicitly unknown')
    # The frozen analysis retains token-limit truncations as failed, unscored
    # outcomes. They do not justify retries or a different generation limit.
    truncated = [r['run_id'] for r in selected if r['status'] == 'failed'
                 and len(r['model_calls']) == 1
                 and r['model_calls'][0]['finish_reason'] == 'length'
                 and r['error'] == 'Incomplete response: finish_reason=length'
                 and r['model_calls'][0]['usage_status'] == 'reported']
    review_path = directory / 'failure_reviews.json'
    reviews = json.loads(review_path.read_text(encoding='utf-8'))['reviews'] if review_path.exists() else []
    record_map = {r['run_id']: r for r in records}
    if len({r['run_id'] for r in reviews}) != len(reviews):
        raise ValueError('Duplicate failure reviews')
    for review in reviews:
        record = record_map.get(review['run_id'])
        evidence = (ROOT / review['evidence_file']).resolve()
        if (record is None or record['status'] != 'failed' or record['error'] != review['recorded_error']
                or review['disposition'] != 'retain_failed_without_retry'
                or not evidence.is_relative_to(ROOT.resolve())
                or digest(evidence.read_bytes()) != review['evidence_sha256']):
            raise ValueError('Failure review does not match the failed record and evidence')
    reviewed = {r['run_id'] for r in reviews}
    unresolved = [r['run_id'] for r in selected if r['status'] == 'failed'
                  and r['run_id'] not in truncated and r['run_id'] not in reviewed]
    passed = scope['coverage_complete'] and full['call_integrity'] and not issues
    return {
        'scope': [e for e in EXPERIMENTS if e <= through],
        'scope_complete': scope['coverage_complete'], 'full_coverage_complete': full['coverage_complete'],
        'call_integrity': full['call_integrity'], 'reconstruction_issues': issues,
        'audit_passed': passed,
        'phase7_complete': through == 'E6' and passed and full['coverage_complete'] and not unresolved,
        'scope_coverage': scope, 'full_missing_runs': len(full['missing']),
        'failed_runs': [r['run_id'] for r in selected if r['status'] == 'failed'],
        'truncated_runs': truncated, 'unresolved_execution_failures': unresolved,
        'reviewed_execution_failures': reviews,
        'interrupted_requests': interruptions,
        'identified_model_attempts': len(calls) + len(interruptions),
        'all_attempts_usage_complete': full['usage_complete'] and not interruptions,
        'all_attempts_total_tokens': None if interruptions else full['totals']['total_tokens'],
        'all_attempts_latency_ms': None if interruptions else full['total_latency_with_recovery_ms'],
        'unparseable_runs': [r['run_id'] for r in selected if r['parse_status'] == 'UNPARSEABLE'],
        'source_sha256': hashes, 'audit_source_sha256': digest(Path(__file__).read_bytes()),
    }


def audit_baselines(directory, config, through='E3'):
    """Compatibility entry point for the original first-half audit."""
    if through not in ('E1', 'E2', 'E3', 'E4'):
        raise ValueError('This audit supports baseline strategies E1-E4')
    return audit_batch(directory, config, through)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--through', choices=EXPERIMENTS, default='E6')
    args = parser.parse_args()
    config = json.loads((ROOT / 'configs/experiment.frozen.json').read_text(encoding='utf-8'))
    report = audit_batch(args.run_dir, config, args.through)
    args.output.write_bytes(json_bytes(report))
    print(json.dumps({k: report[k] for k in ('scope_complete', 'audit_passed', 'full_missing_runs')}))
    if not report['audit_passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
