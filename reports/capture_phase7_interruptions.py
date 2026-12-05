"""Preserve server evidence for requests lost during process interruptions."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fair_math.prepare_data import digest, json_bytes

log_root = Path('C:/Users/HP/AppData/Local/Ollama')
first_raw = (log_root / 'server-1.log').read_bytes()
first_lines = first_raw.decode('utf-8', errors='replace').splitlines()
first_start = next(i for i, line in enumerate(first_lines) if '[GIN] 2026/12/04 - 02:50:42' in line)
second_raw = (log_root / 'server.log').read_bytes()
second_lines = second_raw.decode('utf-8', errors='replace').splitlines()
second_start = next(i for i, line in enumerate(second_lines) if '[GIN] 2026/12/04 - 12:24:54' in line)
second_end = next(i for i, line in enumerate(second_lines) if '[GIN] 2026/12/04 - 12:25:12' in line)
specs = [
    (759, 'gsm8k-test-01215', 330, 100, 'INTERRUPTED_NO_COMPLETION_LOGGED',
     'server-1.log', first_raw, first_lines[first_start:]),
    (769, 'gsm8k-test-01290', 248, 185, 'HTTP_500_CLIENT_RECORD_LOST',
     'server.log', second_raw, second_lines[second_start:second_end + 4]),
]
attempts = []
for after, problem, prompt_tokens, generated_min, outcome, source, raw, excerpt in specs:
    evidence = ROOT / f'reports/phase7-interrupted-after-{after}.log'
    evidence.write_text('\n'.join(excerpt) + '\n', encoding='utf-8')
    attempts.append({
        'attempt_id': f'interrupted-after-{after}',
        'inferred_experiment': 'E5', 'inferred_problem_id': problem,
        'inferred_corruption_id': problem + '-arithmetic-v1',
        'attribution': 'Inferred from sequential runner position, adjacent saved runs, and matching server prompt token count.',
        'server_outcome': outcome, 'server_prompt_tokens': prompt_tokens,
        'observed_generated_tokens_lower_bound': generated_min,
        'usage_status': 'unknown', 'input_tokens': None, 'output_tokens': None,
        'total_tokens': None, 'latency_ms': None, 'response': None,
        'evidence_file': evidence.relative_to(ROOT).as_posix(),
        'evidence_sha256': digest(evidence.read_bytes()),
        'original_log': str(log_root / source), 'original_snapshot_sha256': digest(raw),
    })
ledger = {
    'schema_version': '1.0', 'attempts': attempts,
    'interpretation': 'Additional interrupted requests, separate from the 930 planned saved results. Raw responses and complete client usage/latency were not persisted. Do not fabricate them or treat these costs as zero.',
    'aggregation': 'All-attempt token and latency totals are unknown. Saved-run subtotals remain available separately.',
    'resumption': 'These cases were resumed after process interruption, without inspecting or selecting the lost answers. Original saved records remain unchanged.',
}
(ROOT / 'runs/phase7-held-out-final-v2/interrupted_requests.json').write_bytes(json_bytes(ledger))
(ROOT / 'reports/phase7-interruption-review.json').write_bytes(json_bytes(ledger))
print(json.dumps({'interrupted_requests': len(attempts), 'all_attempts_usage_complete': False}))
