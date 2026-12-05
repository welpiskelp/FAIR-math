"""Record final provenance checks and publish the verified phase status."""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fair_math.prepare_data import digest, json_bytes

directory = ROOT / 'runs/phase7-held-out-final-v2'
audit = json.loads((ROOT / 'reports/phase7-completion-audit.json').read_text())
assert audit['phase7_complete'] and audit['audit_passed']
records = [json.loads(x) for x in (directory / 'runs.jsonl').read_bytes().splitlines()]
calls = [json.loads(x) for x in (directory / 'calls.jsonl').read_bytes().splitlines()]
lineage = []
for name in ('phase7-held-out', 'phase7-first-half', 'phase7-held-out-complete', 'phase7-held-out-final'):
    source = ROOT / 'runs' / name
    old_records = [json.loads(x) for x in (source / 'runs.jsonl').read_bytes().splitlines()]
    old_calls = [json.loads(x) for x in (source / 'calls.jsonl').read_bytes().splitlines()]
    assert records[:len(old_records)] == old_records and calls[:len(old_calls)] == old_calls
    lineage.append({'directory': str(source.relative_to(ROOT)), 'inherited_runs': len(old_records),
                    'records_preserved': True, 'calls_preserved': True})
tests = json.loads((ROOT / 'reports/phase7-completion-tests.json').read_text())
current = {p.relative_to(ROOT).as_posix(): digest(p.read_bytes())
           for pattern in ('fair_math/*.py', 'tests/*.py', 'schemas/*.json') for p in ROOT.glob(pattern)}
assert tests['successful'] and current == tests['code_sha256']
status_path = ROOT / 'reports/phase7-completion-status.json'
status = json.loads(status_path.read_text())
status.update(status='COMPLETE_WITH_ACCOUNTING_LIMITATIONS', phase7_complete=True,
              tests={'successful': True, 'tests_run': tests['tests_run']},
              output_directory='runs/phase7-held-out-final-v2',
              unresolved_execution_failures=[], reviewed_execution_failures=audit['reviewed_execution_failures'],
              interrupted_requests=audit['interrupted_requests'],
              identified_model_attempts=audit['identified_model_attempts'],
              all_attempts_total_tokens=audit['all_attempts_total_tokens'],
              all_attempts_latency_ms=audit['all_attempts_latency_ms'],
              lineage=lineage, audit_passed=True,
              known_usage_calls=sum(c['usage_status'] == 'reported' for c in calls),
              known_reported_token_subtotal=sum(c['total_tokens'] or 0 for c in calls),
              evidence_sha256={p.name: digest(p.read_bytes()) for p in directory.iterdir() if p.is_file()})
status_path.write_bytes(json_bytes(status))
summary = ('**Completed with accounting limitations (2026-12-04):** All 930 planned E1-E6 results '
           '(155 per strategy; 152 arithmetic and three unit-conversion cases per strategy) are saved in '
           '`runs/phase7-held-out-final-v2`. There are no missing, duplicate, or unexpected planned records. '
           'The full prompt, detector, policy, score, raw-call, and provenance audit passes; all 76 tests pass, '
           'and frozen preflight still verifies Ollama 0.40.17 and the Qwen3 digest. All inherited records remain unchanged. '
           'Four failed results (two token-limit truncations and two GPU-memory HTTP failures) and seven unparseable '
           'responses are retained without replacement and count as not correct. Two additional interrupted requests '
           'are documented separately from server evidence, giving 932 identified attempts. Complete token and latency '
           'totals across all attempts are unknown; known usage subtotals must not be presented as full cost. '
           'See `reports/phase7-completion-audit.json`, `reports/phase7-completion-status.json`, '
           '`reports/phase7-failure-review.json`, and `reports/phase7-interruption-review.json`. '
           'No frozen prompts, settings, detector, policy, or scoring definitions were retuned. Phase 8 remains pending.')
for name in ('README.md', 'projectplan.md'):
    path = ROOT / name
    content = path.read_text(encoding='utf-8')
    start = content.index('**Continuation running (2026-12-04):**')
    end = content.index('\n\n', start)
    content = content[:start] + summary + content[end:]
    if name == 'README.md':
        content = content.replace('--run-dir runs/phase7-held-out-final --output', '--run-dir runs/phase7-held-out-final-v2 --output')
        content = content.replace('**Current status (2026-12-01): blocked', '**Historical status (2026-12-01): blocked')
        content = content.replace('from `phase7-held-out-complete`,', 'from `phase7-held-out-final`, `phase7-held-out-complete`,')
    else:
        start = content.index('## Phase 7 ')
        end = content.index('## Phase 8 ', start)
        content = content[:start] + content[start:end].replace('- [ ]', '- [x]') + content[end:]
        content = content.replace('Phase 7 execution is partial; see the Phase 7 progress snapshot below.',
                                  'Phase 7 execution is now complete with documented accounting limitations; see below.')
    path.write_text(content, encoding='utf-8')
print(json.dumps({k: status[k] for k in ('status', 'saved_runs', 'identified_model_attempts', 'known_usage_calls', 'known_reported_token_subtotal', 'tests')}))
