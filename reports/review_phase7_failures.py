"""Bind retained HTTP failures to local diagnostic evidence without retrying."""
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fair_math.prepare_data import digest, json_bytes

directory = ROOT / 'runs/phase7-held-out-final-v2'
records = [json.loads(line) for line in (directory / 'runs.jsonl').read_bytes().splitlines()]
raw = Path('C:/Users/HP/AppData/Local/Ollama/server.log').read_bytes()
lines = raw.decode('utf-8', errors='replace').splitlines()
local_zone = timezone(timedelta(hours=5, minutes=30))
events = []
for i, line in enumerate(lines):
    match = re.search(r'\[GIN\] (\d{4}/\d{2}/\d{2} - \d{2}:\d{2}:\d{2}) \| 500 \|.*"/api/chat"', line)
    if match:
        events.append((i, datetime.strptime(match.group(1), '%Y/%m/%d - %H:%M:%S').replace(tzinfo=local_zone)))
reviews = []
for record in records:
    if record['status'] != 'failed' or record['model_calls'][0]['finish_reason'] == 'length':
        continue
    when = datetime.fromisoformat(record['created_at'])
    matching = [(i, date) for i, date in events if abs((when - date).total_seconds()) <= 5]
    if record['error'] != 'Ollama HTTP 500; no automatic retry' or len(matching) != 1:
        raise ValueError('Failure needs separate diagnostic review: ' + record['run_id'])
    index, event_time = matching[0]
    excerpt = '\n'.join(lines[max(0, index - 40):index + 16]) + '\n'
    if 'CUDA error: out of memory' not in excerpt:
        raise ValueError('HTTP failure has no matching GPU-memory evidence')
    evidence = ROOT / ('reports/phase7-failure-' + record['run_id'] + '.log')
    evidence.write_text(excerpt, encoding='utf-8')
    subsequent = [r['run_id'] for r in records if r['created_at'] > record['created_at']
                  and r['status'] == 'completed'][:3]
    reviews.append({
        'run_id': record['run_id'], 'experiment': record['experiment'],
        'problem_id': record['problem_id'], 'recorded_error': record['error'],
        'diagnosis': 'Ollama CUDA out-of-memory failure',
        'disposition': 'retain_failed_without_retry',
        'scoring': 'Keep NOT_RUN and null correctness; include as not correct in the frozen accuracy denominator.',
        'accounting': 'Client latency is retained. Token usage is unknown and must not be treated as zero.',
        'server_event_time': event_time.isoformat(),
        'subsequent_successful_run_ids': subsequent,
        'evidence_file': evidence.relative_to(ROOT).as_posix(),
        'evidence_sha256': digest(evidence.read_bytes()),
    })
report = {'schema_version': '1.0', 'reviews': reviews,
          'interpretation': 'Diagnostic review of retained failures, not replacement responses or model/policy retuning.'}
(directory / 'failure_reviews.json').write_bytes(json_bytes(report))
(ROOT / 'reports/phase7-failure-review.json').write_bytes(json_bytes(report))
print(json.dumps({'reviewed_failures': len(reviews)}))
