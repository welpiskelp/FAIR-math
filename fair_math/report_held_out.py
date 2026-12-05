"""Reproduce frozen Phase 8 analysis without any model calls."""
import argparse
from collections import Counter
import csv
import html
import json
from pathlib import Path

from .audit_held_out import audit_batch, EXPERIMENTS
from .detector import SymbolicDetector
from .evaluate_detector import metrics as detector_metrics, ratio
from .prepare_data import digest, json_bytes
from .run_held_out import load_inputs
from .validation import ROOT


def strategy_metrics(records, baseline, interruptions=()):
    """Use all planned matched records, including failures and null correctness."""
    calls = [c for r in records for c in r['model_calls']]
    failed_baseline = {k for k, r in baseline.items() if r['correct'] is not True}
    paired = [r for r in records if r['corruption'] and r['corruption']['corruption_id'] in failed_baseline]
    recoverable = bool(records and records[0]['experiment'] in ('E3', 'E4', 'E5', 'E6'))
    result = {'n': len(records), 'correct': sum(r['correct'] is True for r in records),
              'failed': sum(r['status'] == 'failed' for r in records),
              'unparseable': sum(r['parse_status'] == 'UNPARSEABLE' for r in records),
              'recovery_denominator': len(paired) if recoverable else None,
              'recovered': sum(r['correct'] is True for r in paired) if recoverable else None,
              'saved_calls': len(calls), 'interrupted_attempts': len(interruptions),
              'identified_attempts': len(calls) + len(interruptions),
              'unknown_usage_calls': sum(c['usage_status'] != 'reported' for c in calls) + len(interruptions),
              'actions': dict(Counter(r['recovery_action'] for r in records)),
              'symbolic_detector_ms': sum(r.get('recovery_metadata', {}).get('detector_latency_ms', 0) for r in records),
              'policy_ms': sum(r.get('recovery_metadata', {}).get('policy_latency_ms', 0) for r in records),
              'auxiliary_model_calls': 0}
    result['accuracy'] = ratio(result['correct'], result['n'])
    result['recovery_rate'] = ratio(result['recovered'], result['recovery_denominator']) if recoverable else None
    for field in ('input_tokens', 'output_tokens', 'total_tokens'):
        values = [c[field] for c in calls]
        result['known_' + field + '_subtotal'] = sum(v for v in values if v is not None)
        result[field] = None if interruptions or None in values else sum(values)
    result['saved_model_latency_ms'] = sum(c['latency_ms'] for c in calls)
    result['saved_accounted_latency_ms'] = result['saved_model_latency_ms'] + result['symbolic_detector_ms'] + result['policy_ms']
    result['all_attempts_latency_ms'] = None if interruptions else result['saved_accounted_latency_ms']
    return result


def paired_comparison(adaptive, other):
    if adaptive.keys() != other.keys():
        raise ValueError('Paired comparison requires identical corruption IDs')
    wins = sum(adaptive[k]['correct'] is True and other[k]['correct'] is not True for k in adaptive)
    losses = sum(adaptive[k]['correct'] is not True and other[k]['correct'] is True for k in adaptive)
    return {'n': len(adaptive), 'adaptive_only_correct': wins, 'other_only_correct': losses,
            'both_correct': sum(adaptive[k]['correct'] is True and other[k]['correct'] is True for k in adaptive),
            'neither_correct': sum(adaptive[k]['correct'] is not True and other[k]['correct'] is not True for k in adaptive),
            'adaptive_minus_other_accuracy': ratio(wins - losses, len(adaptive))}


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(directory, output):
    config = json.loads((ROOT / 'configs/experiment.frozen.json').read_text())
    audit = audit_batch(directory, config)
    if not audit['phase7_complete']:
        raise ValueError('Complete audited coverage and failure review are required')
    # Require the known interruption ledger: absence must never imply zero cost.
    if not (directory / 'interrupted_requests.json').exists():
        raise ValueError('The Phase 7 interruption ledger is required')
    cases, corruptions = load_inputs(config)
    records = [json.loads(line) for line in (directory / 'runs.jsonl').read_bytes().splitlines()]
    by_id = {c['corruption_id']: c for c in corruptions}
    interrupted = audit['interrupted_requests']
    for a in interrupted:
        if a['inferred_corruption_id'] not in by_id or a['inferred_experiment'] not in EXPERIMENTS:
            raise ValueError('Interrupted request cannot be attributed to the frozen plan')
    groups, flat, comparisons = {}, [], {}
    for group in ('overall', 'ARITHMETIC', 'UNIT_CONVERSION'):
        selected = [c for c in corruptions if group == 'overall' or c['error_type'] == group]
        ids, problems = {c['corruption_id'] for c in selected}, {c['problem_id'] for c in selected}
        subset = [r for r in records if (r['experiment'] == 'E1' and r['problem_id'] in problems)
                  or (r['corruption'] and r['corruption']['corruption_id'] in ids)]
        maps = {e: {r['corruption']['corruption_id']: r for r in subset if r['experiment'] == e and r['corruption']}
                for e in EXPERIMENTS}
        groups[group] = {}
        for e in EXPERIMENTS:
            extras = [a for a in interrupted if a['inferred_experiment'] == e and a['inferred_corruption_id'] in ids]
            m = strategy_metrics([r for r in subset if r['experiment'] == e], maps['E2'], extras)
            groups[group][e] = m
            flat.append({'group': group, 'experiment': e, **{k: v for k, v in m.items() if k != 'actions'}})
        comparisons[group] = {e: paired_comparison(maps['E5'], maps[e]) for e in ('E2', 'E3', 'E4', 'E6')}
        comparisons[group]['oracle_gap'] = groups[group]['E6']['accuracy'] - groups[group]['E5']['accuracy']
        comparisons[group]['policy_action_disagreements'] = sum(maps['E5'][k]['recovery_action'] != maps['E6'][k]['recovery_action'] for k in ids)
        comparisons[group]['prompt_disagreements'] = sum(maps['E5'][k]['model_calls'][0]['prompt'] != maps['E6'][k]['model_calls'][0]['prompt'] for k in ids)
    # Post-freeze, label-blind symbolic diagnostics; no model generations or tuning.
    detector = SymbolicDetector()
    rows, seen = [], set()
    adaptive = {r['corruption']['corruption_id']: r for r in records if r['experiment'] == 'E5'}
    for c in corruptions:
        for kind, prefix, expected, step in [('corrupted', c['corrupted_prefix'], c['error_type'], c['step_index']),
                                              ('clean_control', c['original_prefix'], 'NONE', None)]:
            key = (c['problem_id'], prefix)
            if kind == 'clean_control' and key in seen:
                continue
            if kind == 'clean_control':
                seen.add(key)
            prediction = detector.detect(cases[c['problem_id']]['question'], prefix)
            if kind == 'corrupted' and prediction != adaptive[c['corruption_id']]['detector_output']:
                raise ValueError('Saved detector output does not reproduce')
            rows.append({'problem_id': c['problem_id'], 'corruption_id': c['corruption_id'], 'source_type': c['error_type'],
                         'kind': kind, 'expected_category': expected, 'expected_step_index': step, 'prediction': prediction})
    diagnostics = {'overall': detector_metrics(rows), 'by_source_type': {
        kind: detector_metrics([r for r in rows if r['source_type'] == kind]) for kind in ('ARITHMETIC', 'UNIT_CONVERSION')},
        'counts': dict(Counter(r['kind'] for r in rows)), 'model_calls': 0,
        'clean_prediction_counts': dict(Counter(r['prediction']['category'] for r in rows if r['kind'] == 'clean_control'))}
    failures = []
    for r in records:
        if r['correct'] is True:
            continue
        kind = ('truncated' if r['model_calls'][0]['finish_reason'] == 'length' else
                'transport_failure' if r['status'] == 'failed' else
                'unparseable' if r['parse_status'] == 'UNPARSEABLE' else 'incorrect_numeric_answer')
        failures.append({'run_id': r['run_id'], 'experiment': r['experiment'], 'problem_id': r['problem_id'],
                         'type': r['corruption']['error_type'] if r['corruption'] else 'CLEAN', 'failure_kind': kind,
                         'extracted_answer': r['extracted_answer'], 'gold_answer': r['gold_answer'], 'error': r['error'],
                         'generated_response': r['generated_response']})
    eligibility = json.loads((ROOT / config['corruption_report']).read_text())['counts']['test']
    analysis = json.loads((ROOT / 'configs/analysis.json').read_text())
    result = {'analysis': analysis, 'model': config['model'], 'transport': config['transport'],
              'freeze_manifest_sha256': config['freeze_manifest_sha256'], 'split': 'test', 'planned_results': len(records),
              'identified_attempts': audit['identified_model_attempts'], 'groups': groups, 'comparisons': comparisons,
              'detector': diagnostics, 'eligibility_by_type': eligibility,
              'eligible_unique_problems': len({c['problem_id'] for c in corruptions}),
              'excluded_unique_problems': len(cases) - len({c['problem_id'] for c in corruptions}),
              'failure_counts': dict(Counter(r['failure_kind'] for r in failures)),
              'largest_saved_latency': {k: v for k, v in max(records, key=lambda r: r['totals']['latency_ms']).items()
                                       if k in ('run_id', 'experiment', 'problem_id', 'totals')},
              'all_attempts_total_tokens': audit['all_attempts_total_tokens'],
              'all_attempts_latency_ms': audit['all_attempts_latency_ms'],
              'interruption_attribution': 'E5 arithmetic attribution is inferred from sequential position and matching prompt token counts.',
              'source_sha256': {str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in
                               [directory / name for name in ('runs.jsonl', 'calls.jsonl', 'config.json', 'batch_manifest.json',
                                                              'interrupted_requests.json', 'failure_reviews.json')]
                               + [ROOT / 'configs/analysis.json', Path(__file__)]}}
    output.mkdir(parents=True, exist_ok=False)
    (output / 'audit.json').write_bytes(json_bytes(audit))
    (output / 'results.json').write_bytes(json_bytes(result))
    (output / 'detector_predictions.json').write_bytes(json_bytes(rows))
    (output / 'failures.json').write_bytes(json_bytes(failures))
    write_csv(output / 'strategy_metrics.csv', flat)
    write_csv(output / 'paired_comparisons.csv', [{'group': g, 'comparison': 'E5-' + e, **m}
              for g, values in comparisons.items() for e, m in values.items() if isinstance(m, dict)])
    figures(result, output)
    render_report(result, output)
    (output / 'manifest.json').write_bytes(json_bytes({p.name: digest(p.read_bytes()) for p in output.iterdir() if p.is_file()}))
    return result


def figures(result, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 10, 'svg.hashsalt': 'fair-math-phase8'})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), sharey=True)
    for ax, (group, values) in zip(axes, result['groups'].items()):
        bars = ax.bar(EXPERIMENTS, [100 * values[e]['accuracy'] for e in EXPERIMENTS], color=['#657b91'] * 4 + ['#16847a', '#a35c16'])
        ax.bar_label(bars, labels=[f"{values[e]['correct']}/{values[e]['n']}" for e in EXPERIMENTS], padding=4, fontsize=9)
        ax.set(title=group.replace('_', ' ').title(), ylim=(0, 110), ylabel='Exact-answer accuracy (%)')
    fig.suptitle('Held-out results: failures and unparseable answers remain in denominators')
    fig.tight_layout()
    fig.savefig(output / 'accuracy.png', dpi=180)
    fig.savefig(output / 'accuracy.svg', metadata={'Date': None})
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, field, title in zip(axes, ('total_tokens', 'all_attempts_latency_ms'), ('Total tokens', 'Accounted latency (seconds)')):
        for e, m in result['groups']['overall'].items():
            if m[field] is not None:
                ax.scatter(m[field] / (1000 if 'latency' in field else 1), m['accuracy'] * 100, s=55)
                ax.annotate(e, (m[field] / (1000 if 'latency' in field else 1), m['accuracy'] * 100), xytext=(5, -15) if e == 'E1' else (5, 5), textcoords='offset points')
        missing = [e for e, m in result['groups']['overall'].items() if m[field] is None]
        ax.set(xlabel=title, ylabel='Accuracy (%)', ylim=(0, 100))
        ax.text(.02, .02, 'Unknown totals omitted: ' + ', '.join(missing), transform=ax.transAxes, fontsize=9)
    fig.suptitle('Accuracy-cost comparison: incomplete costs are not plotted as zero')
    fig.tight_layout()
    fig.savefig(output / 'cost.png', dpi=180)
    fig.savefig(output / 'cost.svg', metadata={'Date': None})
    plt.close(fig)


def render_report(r, output):
    def fmt(v, percent=False):
        return 'Unknown / not applicable' if v is None else (f'{100*v:.2f}%' if percent else f'{v:,.2f}' if isinstance(v, float) else str(v))
    parts = ['<!doctype html><html lang="en"><meta charset="utf-8"><title>FAIR-Math: final held-out report</title>',
             '<style>body{font:16px/1.55 system-ui;max-width:1150px;margin:40px auto;padding:0 24px;color:#172a39}table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:9px;border-bottom:1px solid #ccd5dd;text-align:right}th:first-child,td:first-child{text-align:left}img{max-width:100%}.note{background:#fff1d7;padding:18px}h1,h2{line-height:1.2}code{overflow-wrap:anywhere}</style>',
             '<h1>FAIR-Math: held-out results</h1><p>Frozen analysis-v1 · 155 eligible problems · six strategies · 930 saved results</p>',
             '<p class="note">Cost accounting is incomplete: 932 attempts are identified, including two interrupted E5 requests. Two E6 HTTP failures lack token usage. Unknown totals remain null; known subtotals are not complete experimental costs.</p>']
    overall = r['groups']['overall']
    parts.append('<p>Model: qwen3:1.7b on frozen Ollama 0.40.17; temperature 0, top-p 1, 1,024 output-token limit, no fixed seed, thinking disabled. Prompts baselines-v3, detector verifier-v1, policy recovery-v1. Prompts and policy were selected on development data only. The final report performs no new LLM calls.</p>')
    parts.append('<h2>Findings</h2><p>' + ' '.join(f'{e}: {m["correct"]}/{m["n"]} correct ({fmt(m["accuracy"], True)}).' for e, m in overall.items()) + '</p>')
    gap = r['comparisons']['overall']['oracle_gap']
    parts.append(f'<p>The observed E6-minus-E5 gap is {100*gap:.2f} percentage points. E5 and E6 have {r["comparisons"]["overall"]["policy_action_disagreements"]} action disagreements and {r["comparisons"]["overall"]["prompt_disagreements"]} prompt disagreements. Identical actions and prompts mean an answer-score gap cannot be attributed to detector selection alone; generation variation and execution failures also matter. The oracle knows the error category, not the answer, and is not a guaranteed accuracy upper bound.</p>')
    for e in ('E2', 'E3', 'E4'):
        c = r['comparisons']['overall'][e]
        parts.append(f'<p>E5 versus {e}: accuracy difference {100*c["adaptive_minus_other_accuracy"]:+.2f} points; {c["adaptive_only_correct"]} adaptive-only correct pairs and {c["other_only_correct"]} baseline-only correct pairs. E5 total tokens and latency are unknown, so a full accuracy-cost advantage cannot be established.</p>')
    parts.append('<img src="accuracy.png" alt="Accuracy by strategy, overall and by corruption type">')
    for group, values in r['groups'].items():
        parts.append('<h2>' + html.escape(group.replace('_', ' ').title()) + '</h2><table><tr><th>Strategy</th><th>Correct / planned</th><th>Accuracy</th><th>Recovered / E2 errors</th><th>Recovery</th><th>Failed</th><th>Unparseable</th><th>Tokens</th><th>Latency (s)</th></tr>')
        for e, m in values.items():
            rec = 'N/A' if m['recovered'] is None else f'{m["recovered"]}/{m["recovery_denominator"]}'
            parts.append(f'<tr><td>{e}</td><td>{m["correct"]}/{m["n"]}</td><td>{fmt(m["accuracy"], True)}</td><td>{rec}</td><td>{fmt(m["recovery_rate"], True)}</td><td>{m["failed"]}</td><td>{m["unparseable"]}</td><td>{fmt(m["total_tokens"])}</td><td>{fmt(None if m["all_attempts_latency_ms"] is None else m["all_attempts_latency_ms"]/1000)}</td></tr>')
        parts.append('</table><p>Recovery is defined only for E3–E6: correct outcomes among matched E2 non-correct cases. E1 and E2 recovery is not applicable. Failed and unparseable outcomes count as not correct. Oracle gap: ' + f'{100*r["comparisons"][group]["oracle_gap"]:.2f} percentage points.</p>')
    parts.append('<h2>Cost and latency</h2><img src="cost.png" alt="Accuracy against known total tokens and latency"><p>All attempted calls are included where usage exists. CSV and JSON separate input/output tokens, known subtotals, unknown-usage counts, symbolic detector time, policy time, and all-attempt totals. The detector and policy make zero auxiliary LLM calls. Interruption attribution to E5 arithmetic is inferred, not a recovered client record. Two interrupted costs cannot be reconstructed. One inherited E3 call recorded 24,428.213 seconds: it is retained under the frozen wall-time definition. Its cause is not established, and it dominates latency comparisons; no outlier is silently removed.</p>')
    parts.append('<h2>Detector diagnostics</h2><p>Post-freeze symbolic replay on held-out corrupted prefixes and paired clean controls; zero model calls and no retuning. Corrupted predictions reproduce the saved E5 detections. Labels are used only for scoring.</p><table><tr><th>Category</th><th>Support</th><th>TP / FP / FN</th><th>Precision</th><th>Recall</th><th>Joint localization recall</th></tr>')
    for kind, m in r['detector']['overall']['by_type'].items():
        parts.append(f'<tr><td>{kind}</td><td>{m["support"]}</td><td>{m["true_positives"]} / {m["false_positives"]} / {m["false_negatives"]}</td><td>{fmt(m["precision"], True)}</td><td>{fmt(m["recall"], True)}</td><td>{fmt(m["joint_classification_localization_recall"], True)}</td></tr>')
    binary = r['detector']['overall']['binary_detection']
    parts.append(f'</table><p>Overall binary precision {fmt(binary["precision"], True)}, recall {fmt(binary["recall"], True)}, clean false-positive rate {fmt(binary["clean_false_positive_rate"], True)}. Clean-control outputs: {html.escape(str(r["detector"]["clean_prediction_counts"]))}. UNKNOWN is abstention and counts as a miss on injected errors; NONE verifies only supported numeric claims. Full confusion matrices and per-source-type diagnostics are in results.json.</p>')
    parts.append('<h2>Coverage, failures, and limitations</h2><p>Of 200 held-out problems, 155 are eligible and 45 excluded from all six comparisons. Arithmetic eligibility: 152/200 (48 excluded). Unit-conversion eligibility: 3/200 (197 excluded); these per-type exclusions overlap and must not be added. All exclusions are no_verified_candidate. The original dataset has 300 problems: 100 development and 200 held-out.</p>')
    parts.append('<p>Failure classification: ' + html.escape(str(r['failure_counts'])) + '. failures.json contains every non-correct run, original response, extracted and gold answers, and run IDs. Failed calls and unparseable responses are not re-scored or replaced. Numeric mismatches are not automatically evidence of a particular reasoning error.</p>')
    parts.append('<p>Only three unit-conversion cases are available; one case changes accuracy by 33.33 points. Paired controls are correlated with corrupted examples. Generator and detector share symbolic primitives and a unit table, so strong detection scores do not establish broad mathematical reasoning ability. E2 can spontaneously repair supplied errors or reach a correct number through unsound reasoning; exact final-answer scoring does not certify instruction adherence. Temperature zero does not guarantee identical generations. These descriptive comparisons are not causal proof or an independent-sample significance claim. Complete cost superiority cannot be concluded with missing usage and interruption latency.</p>')
    parts.append('<h2>Reproduction and artifacts</h2><p>Run <code>python -m fair_math.report_held_out --run-dir runs/phase7-held-out-final-v2 --output-dir reports/phase8-reproduced</code> from the repository using the project Python and matplotlib. The output directory must be new. No inference service is needed. Frozen source verification, complete coverage, and failure reviews are required. Analyze only the final cumulative batch; summing its ancestors double-counts calls.</p><p><a href="results.json">Results JSON</a> · <a href="strategy_metrics.csv">All strategy metrics CSV</a> · <a href="paired_comparisons.csv">Paired comparisons CSV</a> · <a href="failures.json">Failure records</a> · <a href="detector_predictions.json">Detector predictions</a> · <a href="audit.json">Audit</a> · <a href="manifest.json">Artifact checksums</a></p></html>')
    (output / 'report.html').write_text('\n'.join(parts), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'runs/phase7-held-out-final-v2')
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.run_dir.resolve(), args.output_dir.resolve())
    print(json.dumps({e: m['accuracy'] for e, m in result['groups']['overall'].items()}))


if __name__ == '__main__':
    main()
