"""Execute the frozen held-out design without changing development runners."""
import argparse
import json
from pathlib import Path
import time

from .corruption import validate_corruption
from .detector import SymbolicDetector
from .freeze import verify_freeze
from .inference import make_provider
from .policy import choose_action, policy_input
from .prepare_data import digest, json_bytes
from .prompts import ACTIONS, PURPOSES, build_prompt, build_recovery_prompt
from .run_baselines import append_jsonl, execute_run, read_verified, summarize
from .validation import ROOT, validate_cases, validate_run


def load_inputs(config):
    verify_freeze(config)
    manifest_path = ROOT / config['dataset_manifest']
    manifest = json.loads(read_verified(manifest_path, config['dataset_manifest_sha256']))
    raw = read_verified(manifest_path.parent / 'test.jsonl', manifest['artifacts']['test.jsonl']['sha256'])
    cases = [json.loads(line) for line in raw.splitlines()]
    validate_cases(cases)
    if any(c['split'] != 'test' for c in cases) or sorted(c['problem_id'] for c in cases) != sorted(manifest['splits']['test']):
        raise ValueError('Held-out split mismatch')
    cases = {c['problem_id']: c for c in cases}
    report_path = ROOT / config['corruption_report']
    report = json.loads(read_verified(report_path, config['corruption_report_sha256']))
    if report['dataset_manifest_sha256'] != config['dataset_manifest_sha256']:
        raise ValueError('Corruption dataset mismatch')
    raw = read_verified(report_path.parent / 'test.jsonl', report['artifact_sha256']['test.jsonl'])
    corruptions = sorted((json.loads(line) for line in raw.splitlines()), key=lambda c: c['corruption_id'])
    if len({c['corruption_id'] for c in corruptions}) != len(corruptions):
        raise ValueError('Duplicate corruption IDs')
    for c in corruptions:
        if c['split'] != 'test' or c['problem_id'] not in cases:
            raise ValueError('Corruption split mismatch')
        validate_corruption(c, cases[c['problem_id']])
    return cases, corruptions


def plan_runs(corruptions):
    return [('E1', p, None) for p in sorted({c['problem_id'] for c in corruptions})] + [
        (e, c['problem_id'], c) for e in ('E2', 'E3', 'E4', 'E5', 'E6') for c in corruptions]


def run_case(provider, config, case, experiment, corruption, sink):
    prefix = corruption['corrupted_prefix'] if corruption else None
    if experiment in ACTIONS:
        return execute_run(provider, config, case, experiment, corruption,
                           build_prompt(experiment, case['question'], prefix, config['prompt_version']),
                           PURPOSES[experiment], ACTIONS[experiment], sink)
    result, category, detector_ms = None, None, 0.0
    if experiment == 'E5':
        start = time.perf_counter()
        result = SymbolicDetector().detect(case['question'], prefix)
        detector_ms = round((time.perf_counter() - start) * 1000, 3)
        evidence = policy_input(result['category'], result['verification_status'], result['confidence'])
    else:
        category = corruption['error_type']
        evidence = policy_input(category, 'VERIFIED', None)
    start = time.perf_counter()
    action, reason = choose_action(evidence)
    metadata = {'policy_input': evidence, 'decision_reason': reason, 'detector_latency_ms': detector_ms,
                'policy_latency_ms': round((time.perf_counter() - start) * 1000, 3)}
    return execute_run(provider, config, case, experiment, corruption,
                       build_recovery_prompt(action, case['question'], prefix, config['prompt_version']),
                       {'CONTINUE': 'continue', 'SELF_CORRECT': 'correct', 'RESTART': 'restart'}[action],
                       action, sink, result, category, metadata)


def key(record):
    return (record['experiment'], record['problem_id'],
            record['corruption']['corruption_id'] if record['corruption'] else None)


def audit(plan, records, calls):
    expected = {(e, p, c['corruption_id'] if c else None) for e, p, c in plan}
    actual = [key(r) for r in records]
    for record in records:
        validate_run(record)
    nested = [c for r in records for c in r['model_calls']]
    integrity = nested == calls and len({c['call_id'] for c in calls}) == len(calls)
    groups = {}
    for kind in ('ARITHMETIC', 'UNIT_CONVERSION'):
        ids = {p for _, p, c in plan if c and c['error_type'] == kind}
        groups[kind] = summarize([r for r in records if
            (r['experiment'] == 'E1' and r['problem_id'] in ids) or
            (r['corruption'] and r['corruption']['error_type'] == kind)])
    missing = sorted(expected - set(actual))
    unexpected = sorted(set(actual) - expected)
    return {'planned_runs': len(plan), 'missing': missing, 'unexpected': unexpected,
            'duplicate_runs': len(actual) - len(set(actual)), 'call_integrity': integrity,
            'coverage_complete': not missing and not unexpected and len(actual) == len(expected),
            'groups': groups, **summarize(records)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/experiment.frozen.json')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'runs/phase7-held-out')
    parser.add_argument('--preflight', action='store_true')
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding='utf-8'))
    cases, corruptions = load_inputs(config)
    plan = plan_runs(corruptions)
    provider = make_provider(config)
    if args.preflight:
        print(json.dumps({'planned_runs': len(plan), 'eligible_corruptions': len(corruptions), 'freeze_verified': True}))
        return
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=False)
    (output / 'config.json').write_bytes(json_bytes(config))
    (output / 'batch_manifest.json').write_bytes(json_bytes({
        'split': 'test', 'freeze_manifest_sha256': config['freeze_manifest_sha256'],
        'runner_sha256': digest(Path(__file__).read_bytes()),
        'plan': [(e, p, c['corruption_id'] if c else None) for e, p, c in plan]}))
    records, calls = [], []
    with (output / 'calls.jsonl').open('x', encoding='utf-8') as call_log, (output / 'runs.jsonl').open('x', encoding='utf-8') as run_log:
        def sink(call):
            append_jsonl(call_log, call)
            calls.append(call)
        try:
            for e, p, c in plan:
                record = run_case(provider, config, cases[p], e, c, sink)
                append_jsonl(run_log, record)
                records.append(record)
                print(f'{len(records)}/{len(plan)} {e} {p}: {record["status"]}', flush=True)
        finally:
            report = audit(plan, records, calls)
            (output / 'coverage.json').write_bytes(json_bytes(report))
    if not (report['coverage_complete'] and report['call_integrity'] and report['all_runs_completed'] and report['usage_complete']):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
