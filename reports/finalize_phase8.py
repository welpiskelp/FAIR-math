from pathlib import Path
from fair_math.prepare_data import digest, json_bytes

a = Path('reports/phase8-final-v2')
b = Path('reports/phase8-reproduction-v2')
assert all(p.read_bytes() == (b / p.name).read_bytes() for p in a.iterdir())
status = {'status': 'COMPLETE_WITH_DOCUMENTED_COST_LIMITATIONS', 'tests_run': 79,
          'tests_passed': True, 'byte_identical_reproduction': True, 'output_directory': str(a),
          'code_sha256': {str(p): digest(p.read_bytes()) for pattern in ('fair_math/*.py', 'tests/*.py')
                         for p in Path('.').glob(pattern)}}
Path('reports/phase8-verification.json').write_bytes(json_bytes(status))
note = ('**Completed (2026-12-04):** Reproducible offline analysis, overall/per-type accuracy and matched recovery rates, '
        'detector precision/recall/localization and clean controls, paired E5 comparisons, cost tables, PNG/SVG figures, '
        'and final HTML report are in `reports/phase8-final-v2/`. All 79 tests pass; generated artifacts reproduce '
        'byte-for-byte. E5 accuracy is 60.65%, versus E2 33.55%, E3 63.23%, E4 75.48%, and E6 61.29%; the oracle gap '
        'is 0.65 percentage points with identical actions/prompts. Detector binary precision is 97.48%, recall 100%; '
        'four clean-control false positives and 23 abstentions remain explicit. Missing total costs are reported as '
        'unknown, with known subtotals separate. No new LLM inference, retuning, exclusion, or repair calls were performed. '
        'See `reports/phase8-verification.json`.')
p = Path('projectplan.md')
t = p.read_text(encoding='utf-8')
start, end = t.index('## Phase 8 '), t.index('## Dependency')
t = t[:start] + t[start:end].replace('- [ ]', '- [x]') + note + '\n\n' + t[end:]
t = t.replace('Phase 8 remains pending.', 'Phase 8 is complete; see its report below.')
p.write_text(t, encoding='utf-8')
p = Path('README.md')
t = p.read_text(encoding='utf-8').replace('Phase 8 remains pending.', 'Phase 8 is complete; see its report below.')
t += '\n\n## Phase 8: final held-out analysis\n\n' + note + '\n\n'
t += ('Open [the final report](reports/phase8-final-v2/report.html). Machine-readable metrics, paired comparisons, '
      'failure records, detector diagnostics, source hashes, and figure exports are beside it. The reported advantage '
      'of E5 over E2 does not extend to E3/E4; complete cost superiority cannot be established.\n\n'
      'Install the additive reporting dependency and reproduce into a new directory:\n\n'
      '```powershell\n.\\.venv\\Scripts\\python -m pip install -r requirements-analysis.txt\n'
      '.\\.venv\\Scripts\\python -m fair_math.report_held_out --output-dir reports/phase8-new-reproduction\n```\n\n'
      'The frozen inference requirements remain unchanged. No Ollama server or model generation is needed for analysis. '
      'Use only the final cumulative Phase 7 batch, including its interruption and failure-review ledgers.\n')
p.write_text(t, encoding='utf-8')
print(status['status'])
