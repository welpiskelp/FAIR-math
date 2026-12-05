"""Finish the interrupted batch and audit it independently of the chat session."""
import ctypes
import json
from pathlib import Path
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fair_math.audit_held_out import audit_batch
from fair_math.freeze import verify_freeze
from fair_math.prepare_data import digest, json_bytes
from fair_math.resume_held_out import continue_batch

source = ROOT / 'runs/phase7-held-out-final'
output = ROOT / 'runs/phase7-held-out-final-v2'
status_path = ROOT / 'reports/phase7-completion-status.json'
config = json.loads((ROOT / 'configs/experiment.frozen.json').read_text())
status = json.loads(status_path.read_text())
status.update(status='RUNNING', inherited_runs=769, new_calls_planned=161,
              output_directory=str(output.relative_to(ROOT)),
              source_directory=str(source.relative_to(ROOT)),
              execution_log='reports/phase7-final-v2-execution.log',
              supervisor_sha256=digest(Path(__file__).read_bytes()))
status_path.write_bytes(json_bytes(status))

ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000001))
try:
    coverage = continue_batch(source, output, config)
    audit = audit_batch(output, config)
    (ROOT / 'reports/phase7-completion-audit.json').write_bytes(json_bytes(audit))
    verify_freeze(config, check_model=True)
    continuation = json.loads((output / 'continuation.json').read_text())
    for name, checksum in continuation['source_sha256'].items():
        if digest((source / name).read_bytes()) != checksum:
            raise ValueError('Source evidence changed during continuation: ' + name)
    for name in ('runs.jsonl', 'calls.jsonl'):
        inherited = [json.loads(line) for line in (source / name).read_bytes().splitlines()]
        final = [json.loads(line) for line in (output / name).read_bytes().splitlines()]
        if final[:len(inherited)] != inherited:
            raise ValueError('Inherited records changed: ' + name)
    status.update(status='COMPLETE' if audit['phase7_complete'] else 'REVIEW_REQUIRED',
                  completed_at=datetime.now(timezone.utc).isoformat(),
                  saved_runs=coverage['runs'], missing_runs=len(coverage['missing']),
                  call_integrity=coverage['call_integrity'], usage_complete=coverage['usage_complete'],
                  all_runs_completed=coverage['all_runs_completed'],
                  truncated_runs=len(audit['truncated_runs']),
                  unparseable_runs=len(audit['unparseable_runs']),
                  unresolved_execution_failures=audit['unresolved_execution_failures'],
                  inherited_records_preserved=True,
                  audit='reports/phase7-completion-audit.json')
    print(json.dumps(status), flush=True)
except BaseException as exc:
    status.update(status='INTERRUPTED', error=type(exc).__name__ + ': ' + str(exc))
    raise
finally:
    status_path.write_bytes(json_bytes(status))
    ctypes.windll.kernel32.SetThreadExecutionState(ctypes.c_uint(0x80000000))
