"""Verify final acceptance evidence without inference or changing experiment data."""
import json
from pathlib import Path
from fair_math.audit_held_out import audit_batch
from fair_math.freeze import verify_freeze
from fair_math.prepare_data import digest, json_bytes

root = Path.cwd()
config = json.loads(Path('configs/experiment.frozen.json').read_text())
verify_freeze(config)
audit = audit_batch(root / 'runs/phase7-held-out-final-v2', config)
assert audit['audit_passed'] and audit['phase7_complete']
verification = json.loads(Path('reports/phase8-verification.json').read_text())
current = {str(p): digest(p.read_bytes()) for pattern in ('fair_math/*.py', 'tests/*.py') for p in Path('.').glob(pattern)}
assert verification['tests_passed'] and verification['tests_run'] == 79
assert current == verification['code_sha256'], 'Tested sources changed'
output = Path('reports/phase8-final-v2')
for name, checksum in json.loads((output / 'manifest.json').read_text()).items():
    assert digest((output / name).read_bytes()) == checksum, name
    assert (output / name).read_bytes() == (Path('reports/phase8-reproduction-v2') / name).read_bytes(), name
results = json.loads((output / 'results.json').read_text())
for name, checksum in results['source_sha256'].items():
    assert digest(Path(name).read_bytes()) == checksum, name
assert set(results['groups']) == {'overall', 'ARITHMETIC', 'UNIT_CONVERSION'}
assert all(m['n'] == 155 for m in results['groups']['overall'].values())
assert all(m['n'] == 152 for m in results['groups']['ARITHMETIC'].values())
assert all(m['n'] == 3 for m in results['groups']['UNIT_CONVERSION'].values())
checks = [
    ('FR-01 through FR-10 are implemented and verified.', 'QUALIFIED',
     'Implementation and 79 passing tests are verified. Strict per-call recording requirements FR-03/FR-09 cannot be certified for two interrupted requests. FR-10 reports unavailable totals as unknown under analysis-v1.'),
    ('E1 through E6 are completed with consistent settings.', 'PASS',
     '930/930 planned records, 155 per strategy; frozen settings and reconstructed prompts match. Four failed and seven unparseable outcomes remain in denominators.'),
    ('Held-out test cases were not used for prompt or policy selection.', 'PASS',
     'Phase 6 freeze predates held-out execution; frozen prompt, detector, policy, analysis and model configuration checksums still match. This certifies repository provenance, not unobservable activity outside the project.'),
    ('Arithmetic and unit-conversion corruptions are separately analyzed.', 'PASS',
     'Phase 8 reports all six strategies on 152 arithmetic and three unit-conversion cases, with separate detector diagnostics.'),
    ("Detector outputs do not access injected labels except in E6's explicitly oracle-informed policy.", 'PASS',
     'E5 detection is reconstructed from question and visible prefix only. E6 supplies only the known category to the policy; original steps, gold answers and oracle step locations are not passed to recovery prompts.'),
    ('Accuracy, recovery rate, precision/recall, tokens, and latency are reported.', 'PASS',
     'Overall and per-type metrics, paired comparisons, CSV/JSON and figures reproduce byte-for-byte. E1/E2 recovery is not applicable; missing costs remain null, never zero.'),
    ('Full run records support reproducibility and auditing.', 'QUALIFIED',
     'All 930 saved runs and nested/raw calls reconcile and analysis reproduces. Two additional interrupted requests have server evidence but no complete client response/usage/latency record. Two logged HTTP failures also lack token usage. Unconditional full-record coverage is not established.'),
]
report = {'status': 'REVIEW_COMPLETE_WITH_UNRESOLVED_ACCEPTANCE_EXCEPTIONS', 'date': '2026-12-04',
          'unconditional_acceptance': False, 'passed_items': 5, 'qualified_items': 2,
          'tests_run': 79, 'tested_sources_unchanged': True, 'freeze_verified': True,
          'artifact_hashes_verified': True, 'byte_identical_reproduction_verified': True,
          'planned_results': 930, 'identified_attempts': 932,
          'checks': [{'item': item, 'status': status, 'evidence': evidence} for item, status, evidence in checks],
          'remaining_gap': 'Lost client records and missing usage cannot be reconstructed from current evidence. Closing these strict checklist items requires an explicit acceptance exception or a separately planned, fully logged replacement evaluation; do not fabricate data or silently rerun selected outcomes.',
          'evidence': ['reports/phase8-final-v2/report.html', 'reports/phase8-final-v2/audit.json',
                       'reports/phase8-verification.json', 'reports/phase7-interruption-review.json',
                       'reports/phase7-failure-review.json', 'configs/analysis.json']}
Path('reports/final-acceptance.json').write_bytes(json_bytes(report))
p = Path('projectplan.md')
t = p.read_text(encoding='utf-8')
start = t.index('## Final acceptance checklist')
end = t.index('**Ollama verification', start)
section = '## Final acceptance checklist\n\n'
section += '**Reviewed (2026-12-04): five items pass; two remain qualified by documented recording gaps. This is not unconditional acceptance.** See [the acceptance evidence](reports/final-acceptance.json).\n\n'
for item, status, evidence in checks:
    section += f'- [{"x" if status == "PASS" else " "}] {item} **{status}.** {evidence}\n'
section += '\nThe two unchecked items cannot be truthfully closed from the available records. No responses, token counts, or latencies have been invented; no selective reruns were performed. Phase 7 execution and Phase 8 analysis remain complete with their stated limitations.\n\n'
p.write_text(t[:start] + section + t[end:], encoding='utf-8')
p = Path('README.md')
t = p.read_text(encoding='utf-8')
t += '\n\n## Final acceptance review\n\nFive checklist items pass; two remain qualified by the known client-record and usage gaps. All 79 tests match the current sources, the frozen design verifies, and Phase 8 artifacts reproduce byte-for-byte. This review does not certify unconditional FR-03/FR-09 recording compliance. See [the checklist](projectplan.md#final-acceptance-checklist) and [machine-readable evidence](reports/final-acceptance.json).\n'
p.write_text(t, encoding='utf-8')
print(json.dumps({k: report[k] for k in ('status', 'passed_items', 'qualified_items', 'tests_run')}))
