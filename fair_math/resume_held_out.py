"""Continue an interrupted held-out batch in a new directory, preserving its evidence."""
import argparse
import json
from pathlib import Path

from . import run_held_out
from .inference import make_provider
from .prepare_data import digest, json_bytes
from .run_baselines import append_jsonl
from .validation import ROOT


def read_source(source, config, plan):
    names = ('config.json', 'batch_manifest.json', 'runs.jsonl', 'calls.jsonl')
    raw = {name: (source / name).read_bytes() for name in names}
    manifest = json.loads(raw['batch_manifest.json'])
    expected_plan = [[e, p, c['corruption_id'] if c else None] for e, p, c in plan]
    if (json.loads(raw['config.json']) != config
            or manifest['split'] != 'test'
            or manifest['freeze_manifest_sha256'] != config['freeze_manifest_sha256']
            or manifest['runner_sha256'] != digest(Path(run_held_out.__file__).read_bytes())
            or manifest['plan'] != expected_plan):
        raise ValueError('Source batch does not match the frozen held-out plan and runner')
    records = [json.loads(line) for line in raw['runs.jsonl'].splitlines()]
    calls = [json.loads(line) for line in raw['calls.jsonl'].splitlines()]
    report = run_held_out.audit(plan, records, calls)
    if report['unexpected'] or report['duplicate_runs'] or not report['call_integrity']:
        raise ValueError('Source contains unexpected/duplicate runs or unreconciled calls')
    if len({r['run_id'] for r in records}) != len(records):
        raise ValueError('Duplicate run IDs')
    for record in records:
        if (record['split'] != 'test'
                or record['config_sha256'] != digest(json_bytes(config))
                or record['prompt_version'] != config['prompt_version']
                or any(c['model'] != config['model'] or c['usage_status'] == 'synthetic'
                       for c in record['model_calls'])):
            raise ValueError('Source record has inconsistent configuration or synthetic usage')
    return records, calls, manifest, {name: digest(data) for name, data in raw.items()}


def continue_batch(source, output, config, through='E6'):
    if through not in ('E1', 'E2', 'E3', 'E4', 'E5', 'E6'):
        raise ValueError('Unknown stopping experiment')
    cases, corruptions = run_held_out.load_inputs(config)
    plan = run_held_out.plan_runs(corruptions)
    selected_plan = [item for item in plan if item[0] <= through]
    records, calls, manifest, hashes = read_source(source, config, plan)
    # Verify the installed model/server before creating output or making any calls.
    provider = make_provider(config)
    output.mkdir(parents=True, exist_ok=False)
    (output / 'config.json').write_bytes(json_bytes(config))
    (output / 'batch_manifest.json').write_bytes(json_bytes(manifest))
    (output / 'continuation.json').write_bytes(json_bytes({
        'source_directory': str(source.resolve()), 'source_sha256': hashes,
        'inherited_runs': len(records), 'inherited_calls': len(calls),
        'through_experiment': through, 'selected_planned_runs': len(selected_plan),
        'continuation_runner_sha256': digest(Path(__file__).read_bytes()),
        'accounting': 'Cumulative logs; inherited calls are copied, not executed again.'}))
    completed = {run_held_out.key(r) for r in records}
    with (output / 'calls.jsonl').open('x', encoding='utf-8') as call_log, \
            (output / 'runs.jsonl').open('x', encoding='utf-8') as run_log:
        for call in calls:
            append_jsonl(call_log, call)
        for record in records:
            append_jsonl(run_log, record)

        def sink(call):
            append_jsonl(call_log, call)
            calls.append(call)

        try:
            for e, p, c in plan:
                if e > through:
                    continue
                if (e, p, c['corruption_id'] if c else None) in completed:
                    continue
                record = run_held_out.run_case(provider, config, cases[p], e, c, sink)
                append_jsonl(run_log, record)
                records.append(record)
                print(f'{len(records)}/{len(plan)} {e} {p}: {record["status"]}', flush=True)
                (output / 'coverage.json').write_bytes(json_bytes(run_held_out.audit(plan, records, calls)))
        finally:
            report = run_held_out.audit(plan, records, calls)
            (output / 'coverage.json').write_bytes(json_bytes(report))
            selected_records = [r for r in records if r['experiment'] <= through]
            selected_calls = [c for r in selected_records for c in r['model_calls']]
            scope_report = run_held_out.audit(selected_plan, selected_records, selected_calls)
            (output / 'scope_coverage.json').write_bytes(json_bytes(scope_report))
            report['scope_coverage_complete'] = scope_report['coverage_complete']
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-dir', type=Path, default=ROOT / 'runs/phase7-held-out')
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--through', choices=['E1', 'E2', 'E3', 'E4', 'E5', 'E6'], default='E6',
                        help='Stop after this strategy; keep the full frozen plan in coverage.json')
    args = parser.parse_args()
    config = json.loads((ROOT / 'configs/experiment.frozen.json').read_text(encoding='utf-8'))
    report = continue_batch(args.source_dir, args.output_dir, config, through=args.through)
    if not all(report[k] for k in ('scope_coverage_complete', 'call_integrity', 'all_runs_completed', 'usage_complete')):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
