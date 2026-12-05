# FAIR-Math

Phases 1 and 2 prepare a validated, reproducible GSM8K dataset and controlled reasoning corruptions. Phase 3 implements baseline inference, answer evaluation, and run logging. Phase 4 adds symbolic error detection and development diagnostics. Phase 5 adds adaptive and oracle recovery with auditable decisions and measured local-model quality improvements. Synthetic baseline smoke testing has passed; live inference is configured for local Ollama with `qwen3:1.7b`, without API credentials. No held-out model evaluation has been performed.

## Setup and reproduction

Python 3.10+ is required. From the repository root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m fair_math.prepare_data --download
.\.venv\Scripts\python -m unittest discover -s tests -v
```

After the first download, omit `--download` to rebuild offline from `data/raw`. Use `--output-dir` to build into a separate directory. Source checksum mismatches fail before generating the dataset. Generated JSON uses UTF-8 and stable ordering, with no timestamps, so repeated builds are byte-identical.

## Dataset and split protocol

The source is [OpenAI's GSM8K repository](https://github.com/openai/grade-school-math), pinned to commit `3101c7d5072418e28b9008a6636bde82a006892c`. The upstream MIT license is retained at `data/raw/GSM8K-LICENSE`. Full raw files are cached locally and excluded from Git; the selected cases and manifests can be committed.

`configs/dataset.json` selects exactly 300 cases: 100 development cases from the official training split and 200 held-out cases from the official test split. Selection ranks SHA-256 hashes of `seed:problem_id`, with seed 42, separately within each source split. This is independent of Python's random-number implementation and source iteration order. IDs contain the official split and zero-based source row index. This project's split and the original GSM8K split are both retained.

The loader validates all source rows, separates reasoning from the `####` final answer, and stores gold numbers as strings with thousands separators removed. Calculator annotations in reference reasoning are preserved. It rejects missing or malformed fields, duplicate IDs, and normalized duplicate questions. It also checks duplicates across the selected development and test cases. Selection does not depend on corruption eligibility; Phase 2 must report any later exclusions.

- `data/processed/cases.jsonl`: all 300 validated cases.
- `data/processed/development.jsonl`: the 100 cases available for tuning.
- `data/processed/test.jsonl`: the 200 reserved cases.
- `data/processed/split_manifest.json`: exact IDs, source URLs and checksums, selection configuration, artifact checksums, and source counts.
- `data/processed/validation_report.json`: integrity checks and split counts.

Only development data may inform prompts, detectors, and recovery policies. Mechanical validation of test fields is allowed; final test experiments must wait until Phase 6 freezes the design. These public benchmark cases are held out from this project's development, which does not establish that they were absent from a model's training data.

## Schemas and experiment configuration

`schemas/` contains JSON Schema Draft 2020-12 contracts for cases, experiment configuration, and run records. `fair_math.validation.validate_schema` validates these contracts; `validate_cases` additionally checks uniqueness, and `validate_run` checks unique call IDs and arithmetic consistency of token and latency totals.

`configs/experiment.json` is an unfrozen development configuration bound to the manifest checksum. Model, prompt, detector, and policy selections are deliberately null until their implementation phases. A frozen configuration requires an explicit model and prompt version. Do not use this template to run held-out experiments yet.

The run-record schema covers E1–E6, corruption metadata, detector classification and location, recovery action, oracle category, response parsing and correctness, and every model call's prompt, response, identity, settings, usage, and latency. Step indices are zero-based. Null means unavailable or not applicable; it must not be replaced with fabricated measurements. Unparseable answers have null extracted answers and correctness, and must be counted as unsuccessful when computing accuracy later. Failed calls should retain any measured usage. Total latency is the sum of all call latencies, not elapsed parallel wall time. Token totals include all detector, retry, and auxiliary calls; cached input tokens belong in input totals, and any billed reasoning tokens belong in output totals.

`examples/run_record.json` is a synthetic schema example, not an experimental result. The Phase 3 runner now persists baseline records under this contract. Detector and adaptive-policy logging will be connected in their later phases.

## Phase 2: controlled corruption

Build and validate the corruption artifacts offline:

```powershell
.\.venv\Scripts\python -m fair_math.prepare_corruptions
.\.venv\Scripts\python -m unittest discover -s tests -v
```

The builder verifies Phase 1's dataset checksum and split membership before processing. It writes `data/corruptions/corruptions.jsonl`, separate `development.jsonl` and `test.jsonl` files, `eligibility.jsonl` (one entry per source problem and error type), and `validation_report.json`. The report contains source and artifact checksums, counts by split and type, exclusions, and validation limitations. The original dataset and split manifest are unchanged. `schemas/corruption.schema.json` defines the artifact contract.

| Split | Arithmetic variants | Unit-conversion variants |
|---|---:|---:|
| Development | 77 | 2 |
| Held-out test | 152 | 3 |
| Total | 229 | 5 |

Eligibility is deliberately conservative. A step is a newline-delimited reference reasoning line. Every line up to and including the selected step must have exactly one supported calculator annotation, exact arithmetic, and a matching displayed result. Arithmetic is evaluated with rational numbers and an AST allowlist, never `eval`. Unsupported expressions, rounded or incorrect source calculations, unannotated prefix lines, inconsistent displayed results, and independent unverified equations are excluded. The final reasoning line is never eligible: every prefix leaves at least one subsequent source line for continuation. This checks arithmetic consistency, not a formal proof of the reference solution's natural-language semantics.

The first eligible intermediate step is selected deterministically for each error type. Arithmetic corruption changes the result by +1 in both the calculator annotation and its adjacent displayed copy; these are two representations of one incorrect calculation. Operands, operations, other text, and earlier steps are preserved. Ambiguous unit-conversion contexts are excluded from this category.

Unit-conversion corruption requires an explicit input quantity and unit, an explicit output unit, and a simple multiplication or division by a known factor in the same source step. Supported pairs are week/day, day/hour, hour/minute, minute/second, foot/inch, meter/centimeter, kilogram/gram, pound/ounce, and dollar/cent. Rates, area/volume units, and implicit conversions are excluded. The corrupted step states a factor ten times the correct factor and calculates the corresponding result correctly. It therefore introduces one wrong conversion factor without an additional arithmetic mistake. This step uses a canonical sentence rather than the source wording, a formatting difference to account for when interpreting later comparisons.

Each record retains the problem ID, split, zero-based step index, original and corrupted steps and prefixes, error type, eligibility/validation flags, generator version, and verification evidence. Prefixes end at the changed step; later reference reasoning and the gold answer are not appended. A source problem can produce one variant of each type, with distinct corruption IDs. Later runners should join question and gold answer by problem ID and project the existing run schema's corruption fields from these richer preparation records. Detector inputs must receive only the question and corrupted prefix, without eligibility or injected-error metadata.

`validate_corruption` reconstructs each record from the original case, checks that exactly one line changed, and verifies the intended error: arithmetic is false for arithmetic variants; arithmetic is true but the conversion result is false for unit variants. Tests also cover unsafe expressions, invalid earlier steps, tampered records, final-step exclusion, and byte-identical regeneration. Rules were developed using development examples and synthetic fixtures; held-out processing is mechanical preparation, not model evaluation or policy tuning.

Only five source problems support the current explicit conversion rules. The three held-out conversion variants are insufficient for strong conclusions by type. No conversions have been forced into unsuitable problems or additional cases added to the frozen Phase 1 selection. Phase 6 must freeze these rules along with the rest of the experimental design before model evaluation.

## Phase 3: baseline inference and evaluation

Run the offline pipeline smoke test (one development variant per corruption type):

```powershell
.\.venv\Scripts\python -m fair_math.run_baselines --config configs/baselines.mock.json
.\.venv\Scripts\python -m unittest discover -s tests -v
```

The mock provider always returns a synthetic answer of zero. Its token counts are fixture values, and its latency measures local fixture execution. It never sees reference reasoning or gold answers and does not simulate model reasoning. Eight completed smoke runs are saved in `runs/phase3-mock-smoke/`; they verify plumbing only. The automated tests cover parsing, prompt isolation, request construction, usage and failure accounting, data integrity, held-out guards, and persistent logs, as well as Phases 1 and 2. The live provider now uses local Ollama; see the verification update below.

The live configuration (`configs/baselines.live.json`) uses the locally installed Ollama model `qwen3:1.7b` at `http://localhost:11434`. No API key is needed. Keep Ollama running; if it is stopped, start the Ollama app or run `ollama serve`. Run the local smoke test with:

```powershell
.\.venv\Scripts\python -m fair_math.run_baselines --config configs/baselines.live.json
```

The adapter makes one non-streaming request to Ollama's [native chat API](https://docs.ollama.com/api/chat) per run, with no automatic retries. `max_output_tokens` maps to `options.num_predict`; temperature, top-p, and seed are passed as options when non-null. The live configuration uses a 300-second timeout to allow local model loading and generation. `transport.think` is explicitly false so Qwen3 produces the requested solution without spending the response budget on a separate thinking trace. Every baseline uses the same settings. Logs record the returned model identity and Ollama's `prompt_eval_count` and `eval_count` token counts; truncated responses remain failed runs. The older OpenAI-compatible adapter remains available for existing configurations, but this live configuration makes no OpenAI requests.

By default the runner selects the first corruption ID of each error type in the development split. E1 runs once per selected unique problem, while E2–E4 each run once per selected corruption. `--per-type 2` selects two variants of each type; `--all-development` selects all eligible development variants. The runner rejects every held-out request, including configurations marked frozen; Phase 7 will supply the eventual held-out runner. It verifies dataset/corruption hashes and source-derived corruptions before making calls.

E1 solves the original question. E2 retains and continues the supplied corrupted prefix. E3 inspects and repairs the prefix before completing the solution. E4 starts a fresh request using exactly the E1 prompt and the original question; no corrupted prefix or conversation history is supplied. E4 is intentionally a separate call rather than a reused E1 result. Prompts do not include gold answers, clean reference reasoning, injected-error labels, or error locations. The prefix itself remains visible to E2/E3 as required.

Every batch creates a new directory under `runs/`, or the new directory supplied with `--output-dir`. Existing directories are never overwritten. Artifacts include:

- `config.json`: the exact non-secret configuration snapshot.
- `batch_manifest.json`: configuration/code hashes, selected corruption IDs, and planned run count.
- `calls.jsonl`: every attempted call, persisted before its enclosing run record.
- `runs.jsonl`: validated outcomes, corruption metadata, response, correctness, usage, and latency.
- `summary.json`: coverage, failed/unparseable counts, totals, and synthetic/incomplete-usage flags.

Logs are flushed after each call and run. Interrupted batches retain the completed portion; compare the call ledger and planned run count to detect an unfinished batch. There is no resume or automatic retry feature, so retries require a new batch and its usage must be included in eventual analysis.

Run schema version 1.1 extends the earlier contract with provider response identity, finish reason, reported model identity, and `usage_status` (`reported`, `unknown`, or `synthetic`). Token counts are null when unavailable, and any aggregate containing unknown counts is also null. Unknown usage is never presented as zero. Failed, truncated, refused, and empty responses retain measured usage and latency where available. Partial text is retained but is not scored. HTTP failures are logged without raw response bodies or authentication headers. A live CLI run exits nonzero for failed calls or incomplete usage accounting. Synthetic batches always report `usage_complete: false` and must be excluded from model results.

Answer extraction uses the last explicit `####` or `Answer:`/`Final answer:` line, otherwise the last LaTeX boxed answer or an isolated numerical response. It does not guess the answer from the last number in a reasoning paragraph. Normalization supports signed values, thousands separators, currency wrappers, decimal/scientific notation, fractions, and simple trailing units. Percent signs retain the stated number (50% becomes 50, not 0.5). Exact rational comparison avoids floating-point tolerance; repeating fractions remain fraction strings. Malformed, ambiguous, or missing answers are marked `UNPARSEABLE` with null correctness. Later accuracy calculations must count these and failed runs as unsuccessful outcomes, rather than dropping them from the denominator.

## Phase 4: error detection and classification

`SymbolicDetector` in `fair_math/detector.py` accepts only `detect(question, prefix)`. Its inputs contain no case ID, gold answer, injected-error label, original step, or corrupted-step location. Calculator annotations already present in the reasoning are ordinary input text, not oracle metadata. The current verifier examines explicit prefix claims and does not infer facts from the question. The output matches `schemas/detector_output.schema.json` and the existing run-record detector fields:

```python
from fair_math.detector import SymbolicDetector

result = SymbolicDetector().detect(
    "How many items remain?",
    "Start with <<2+2=4>>4 items.\nThen <<4*3=13>>13 items."
)
# category=ARITHMETIC, step_index=1, verification_status=VERIFIED
```

The verifier checks supported calculator annotations, adjacent displayed results, plain arithmetic equalities, explicit unit equalities, conversion-factor statements, and simple quantity conversions. Shared exact arithmetic and unit constants live in `fair_math/verification.py`, which has no dataset access or corruption labels. The detector does not import or call the corruption generator. It can detect wrong factors beyond the generator's particular factor-times-ten pattern.

`ARITHMETIC` and `UNIT_CONVERSION` identify a verified discrepancy at the first affected zero-based line. `NONE` means every nonempty line has supported checks and no explicit discrepancy was found; it does not prove the prose reasoning correct. `UNKNOWN` represents unsupported/malformed claims, empty prefixes, or conflicting verified categories at the earliest affected line. A verifiable error can still be reported when some other claims are unsupported. Confidence is null because no probability calibration has been performed; explicit verification status is supplied instead. `inspect(question, prefix)` additionally returns findings, expected/observed values, supported-check counts, and reasons for incomplete coverage.

Run development diagnostics without credentials or model calls:

```powershell
.\.venv\Scripts\python -m fair_math.evaluate_detector --output-dir reports/phase4-rerun
.\.venv\Scripts\python -m unittest discover -s tests -v
```

Use a new output directory for each evaluation. The evaluator verifies Phase 1/2 artifact checksums, rejects held-out configurations, and passes only the question and prefix to the detector. Labels are joined afterward for scoring. It uses all 79 eligible corrupted development prefixes and 79 distinct paired original prefixes as clean controls. Final artifacts are in `reports/phase4-development-final/`:

- `report.json`: per-type precision/recall, classification confusion matrix, localization, binary detection, abstention counts, input/code hashes, and limitations.
- `predictions.jsonl`: exact detector inputs, predictions, findings, and separate evaluation labels.
- `errors.json`: false positives, missed/misclassified errors, localization errors, and abstentions for inspection.

| Development group | Cases | Precision | Recall | Correctly localized |
|---|---:|---:|---:|---:|
| Arithmetic corruptions | 77 | 1.0 | 1.0 | 77 |
| Unit-conversion corruptions | 2 | 1.0 | 1.0 | 2 |

Among 79 clean controls, 65 return `NONE` and 14 return `UNKNOWN`; none is falsely labeled erroneous. Including these abstentions, four-category classification accuracy is 144/158 (91.14%). Binary detection recall counts every corrupted abstention as a miss. Per-type precision counts wrong-type predictions and false alarms on clean controls as false positives. Localization recall requires both the correct type and location. Undefined metric denominators are null, not a fabricated perfect score.

The initial development review exposed two false positives caused by parsing only the suffix of multiplication written with `x`. Normalizing the complete expression corrected them, with regression fixtures added. Final review found no false positives, false negatives, or localization errors. The 14 abstentions comprise nine unsupported dimensional/rate contexts and five unsupported currency/percentage equation renderings; these remain explicit coverage limitations. Earlier diagnostic iterations are retained in `reports/phase4-development/` and `reports/phase4-development-verified/`; use the `-final` report for current results.

These high detection scores are restricted to simple generated errors with explicit numeric evidence. The generator and detector share an arithmetic evaluator and unit table, paired controls are correlated with corrupted examples, and only two development unit-conversion cases exist. No held-out diagnostics were used for implementation decisions. All 40 tests pass, including label-blind input checks, independent unit examples, abstention semantics, metrics, deterministic reports, and Phases 1–3 regression checks.

The requested baseline smoke test was rerun successfully with eight synthetic calls in `runs/phase4-baseline-smoke/`. The earlier live attempt stopped at configuration preflight before issuing calls. That configuration has since been replaced by local Ollama with `qwen3:1.7b`; no API key is required. See the verification update below.

**Ollama verification (2026-11-21):** Live inference now uses local `qwen3:1.7b` through the native Ollama chat API, with thinking disabled and no API key. All 43 automated tests pass. The eight-call E1-E4 development smoke test completed with reported usage for every call (2,741 total tokens); artifacts are in `runs/ollama-qwen3-smoke/`. Seven answers were unparseable under the existing final-answer contract, and the remaining parsed answer was incorrect. This verifies local inference and logging, but does not establish model accuracy or reliable output formatting. No held-out inference was performed.


## Phase 5: adaptive and oracle recovery

The development runner supports E1-E6 using the same model, decoding settings, cases, and corruption selection. Run locally with Ollama:

```powershell
.\.venv\Scripts\python -m fair_math.run_recovery --config configs/recovery.live.json --per-type 2
```

Use `configs/recovery.mock.json` for an offline pipeline test. The default selection is one corruption per type; `--per-type 2` selects two per type and `--all-development` selects all eligible development corruptions. The runner rejects held-out data, verifies source hashes, and creates a new output directory for each batch.

Policy `recovery-v1` uses the following fixed development rules:

| Evidence | Recovery action |
|---|---|
| Verified arithmetic error | Targeted arithmetic self-correction; recompute equations and dependent results |
| Verified unit-conversion error | Independent restart from the original question |
| Verified `NONE` | Continue the supplied reasoning |
| `UNKNOWN`, unverified evidence, or numeric confidence below 0.8 | Independent restart |

A null confidence is accepted when the symbolic verifier reports `VERIFIED`; it means no probability was estimated. `NONE` covers supported numeric claims and does not certify all natural-language reasoning. These initial policy choices are not claimed to be optimal and remain subject to Phase 6 validation.

E5 passes only the question and visible prefix to the symbolic detector. E6 bypasses detection and supplies only the injected category as verified policy evidence. Both use exactly the same policy and action prompts. The oracle receives no original correct step, gold answer, or true step location. Arithmetic correction targets the error type; the detector's location is logged but is not passed to the action prompt, preserving the category-only oracle comparison. Restart prompts are identical to E1 and never include a corrupted prefix or previous response.

New recovery records use schema version 1.2. They include `recovery_metadata.policy_input`, the decision reason, detector and policy latency, and total accounted latency. Validation replays the policy to reject inconsistent decisions. The detector is symbolic and makes zero LLM calls. Model token totals and `totals.latency_ms` retain their existing meaning; `recovery_metadata.total_latency_ms` adds detector and policy execution time. Batch summaries expose `total_latency_with_recovery_ms`. This measures model, detector, and policy execution, excluding disk logging and other runner overhead. Every attempted generation is persisted, including failures; there are no hidden retries or answer-repair calls.

### Local model output quality

The live configurations use `baselines-v3`: step-by-step calculation, explicit treatment of supplied work as an untrusted draft for correction, and a concrete final-line formatting instruction. Historical `baselines-v1` and `baselines-v2` remain selectable for reproduction. E2 still explicitly retains supplied intermediate results, because error propagation is the intended baseline. All strategies retain the same Ollama model settings and disabled separate thinking output. The numerical evaluator has not been relaxed or changed.

Generate a development comparison from saved runs without making new calls or rescoring responses:

```powershell
.\.venv\Scripts\python -m fair_math.report_development --candidate-dir runs/phase5-ollama-v3-development --baseline-dir runs/ollama-qwen3-smoke --output-dir reports/phase5-quality-comparison
```

The comparison matches experiment, problem, and corruption IDs, requires identical model/transport and dataset settings, and reports accuracy, parse rate, token counts, latency, per-type results, and failures. Failed and unparseable cases count as not correct. The original outputs remain unchanged. Improved scored accuracy can come from better formatting alone; small development results are not a held-out performance estimate.

**Phase 5 quality verification (2026-11-21):** All 53 automated tests pass. The final Ollama development run completed 24/24 calls across four problems (two arithmetic and two unit-conversion corruptions) with complete reported usage: 8,819 tokens and 327.149 seconds of accounted model/detector/policy latency. E1, E4, E5, and E6 each scored 4/4; E2 and E3 each scored 3/4. Overall, 23/24 answers were parseable and 22/24 scored correct. E5 and E6 both selected arithmetic correction twice and independent restart twice, with no accuracy gap on this sample.

On the exact eight baseline experiment/case pairs from the original Ollama smoke test, parseable answers improved from 1/8 to 7/8 and scored-correct answers from 0/8 to 6/8, using identical model and transport settings and an unchanged evaluator. This is a measured improvement in the full output/evaluation pipeline, not proof of an equivalent improvement in mathematical reasoning: several original answers already contained the right number but were unparseable. One self-correction answer still fails the final-answer format. E2 also sometimes repairs errors despite its instruction to retain intermediate results; baseline instruction adherence needs review in Phase 6.

Final raw calls, decisions, configuration, source hashes, and outcomes are in `runs/phase5-ollama-v3-development/`. The matched comparison and per-strategy/per-type metrics are in `reports/phase5-quality-comparison/report.json`; the earlier v2 comparison is retained in `reports/phase5-v2-comparison/report.json`. These are small development samples used for refinement. No held-out data was used for inference, and Phase 6 remains unfrozen.

**Error correction audit (2026-11-21):** The remaining E3 unit-conversion response already ended with `Final answer:` followed by `#### 42`. The evaluator's whitespace regex consumed the second line as part of the empty heading. Restricting marker whitespace to horizontal spaces/tabs fixes extraction without changing model output or accepting ambiguous numbers. All 55 tests pass, including multiline-marker and invalid-final-marker regressions. Re-evaluating all 24 saved responses now gives 24/24 parsed and 23/24 correct; only that E3 evaluation changed. This supersedes the earlier diagnosis that the model failed to supply a readable final answer.

The E2 arithmetic result remains an intentional error-propagation observation: retaining the injected `5+5+5=16` leads to `50-(16+12)=22`. The corrected calculation is `50-(15+12)=23`, already produced by E5 for the same case. Replacing E2 with that correction would change CONTINUE into SELF_CORRECT and invalidate the baseline distinction. The correction audit links the original E2 run to its successful E5 recovery and preserves all historical run files. No new inference calls were required. See `reports/phase5-error-corrections/report.json` for all re-evaluations, source/evaluator hashes, and the linked recovery response. Earlier comparison reports retain the evaluator results recorded at their creation; use this separate audit for the corrected evaluation.


## Phase 6: development validation and frozen design

Phase 6 is complete. The full offline pipeline passed 474 synthetic runs (E1-E6 over all 79 eligible development cases). The detector was rechecked on 79 corrupted and 79 clean prefixes. A fresh local Ollama run completed 24 calls across four development problems: 24 parseable, 23 correct, zero failed calls, and 8,640 reported tokens. E1/E3/E4/E5/E6 each scored 4/4; E2 scored 3/4 because one result retained the injected arithmetic error as instructed. All 64 tests pass after the post-freeze review. Full live evaluation of every development case was not performed.

The canonical frozen design is `configs/experiment.frozen.json`. Its manifest and preserved snapshots are under `freezes/phase6-v2/`. The freeze locks 57 source, schema, test, dataset, corruption, analysis, and validation-evidence files. It pins `qwen3:1.7b` by its full installed digest and records Ollama version 0.40.17. Prompts remain `baselines-v3`, the detector `verifier-v1`, and the policy `recovery-v1` with confidence threshold 0.8. The horizontal-whitespace answer-parser fix is included. Accuracy denominators, recovery rate, oracle gap, type grouping, abstentions, truncation, failure handling, token accounting, latency, and continuation semantics are defined in `configs/analysis.json`.

Verify the frozen design without generating answers:

```powershell
.\.venv\Scripts\python -m fair_math.freeze --config configs/experiment.frozen.json --verify
```

A changed locked file, snapshot, configuration setting, model digest, or Ollama version causes verification to fail. Frozen runs check file/configuration integrity while loading inputs and verify the installed model before creating the provider. Historical development configurations remain available for reproduction; they are not the canonical frozen design. A deliberate design revision requires a new freeze and fresh validation, not editing the existing manifest.

The validation summary is `reports/phase6-validation-v2/report.json`; test evidence is `reports/phase6-review-tests.json`; full offline logs are `runs/phase6-full-offline/`; fresh live logs are `runs/phase6-live-validation/`; detector evidence is `reports/phase6-detector/`. Their hashes and snapshots are included in the freeze. The validation audit reconstructs coverage and prompts, replays detector/policy decisions, reconciles raw and nested call logs, re-evaluates answers, and recomputes summaries.

Phase 6's exit criterion is met: there are no unresolved pipeline failures in the validation evidence and the evaluation decisions are fixed. This does not imply perfect model accuracy or general detector performance. Only two development unit-conversion cases are available. The frozen configuration retains development provenance; existing runners still reject held-out inference. Phase 7 must verify this canonical freeze and use its design unchanged when implementing held-out execution. No held-out model calls have been made.


### Phase 6 review corrections

The active canonical configuration now references revision `phase6-v2`. The original v1 manifest, configuration, snapshots, and all raw runs are preserved. V1 is historical and intentionally no longer matches the revised working code; use the canonical configuration for current verification.

Freeze creation now checks that the exact source/data/analysis inventory still matches the passing validation evidence. New, removed, or modified inputs require revalidation. Test evidence must enumerate the exact current source/test/schema inventory. Detector auditing now regenerates all predictions, expected labels, clean controls, counts, metrics, and error lists from verified development sources and compares all three detector artifacts byte-for-byte. Regression tests cover stale validation inputs and tampered detector metadata.

The review confirms 24/24 parsed and 23/24 correct final answers, with 8,640 reported tokens; no scores or raw responses were changed and no new LLM calls were made. These are four live problems across six strategies, not 24 independent problems. Final-answer accuracy does not certify sound reasoning: E2's dogs problem reaches the correct integer 6 by retaining `15*2=31` and rounding 6.2, while the two unit-conversion E2 answers rebuild correct conversions despite the instruction to retain corrupted results. These observations limit interpretation of the continuation baseline and should accompany Phase 8 reporting; they are not grounds for changing scores or excluding cases.

Full review details and the new manifest reference are in `reports/phase6-review/report.json`. The revised freeze verifies successfully, and all 64 tests pass. No held-out inference was performed.

## Phase 7: held-out execution

**Completed with accounting limitations (2026-12-04):** All 930 planned E1-E6 results (155 per strategy; 152 arithmetic and three unit-conversion cases per strategy) are saved in `runs/phase7-held-out-final-v2`. There are no missing, duplicate, or unexpected planned records. The full prompt, detector, policy, score, raw-call, and provenance audit passes; all 76 tests pass, and frozen preflight still verifies Ollama 0.40.17 and the Qwen3 digest. All inherited records remain unchanged. Four failed results (two token-limit truncations and two GPU-memory HTTP failures) and seven unparseable responses are retained without replacement and count as not correct. Two additional interrupted requests are documented separately from server evidence, giving 932 identified attempts. Complete token and latency totals across all attempts are unknown; known usage subtotals must not be presented as full cost. See `reports/phase7-completion-audit.json`, `reports/phase7-completion-status.json`, `reports/phase7-failure-review.json`, and `reports/phase7-interruption-review.json`. No frozen prompts, settings, detector, policy, or scoring definitions were retuned. Phase 8 is complete; see its report below.

The full audit now reconstructs E5 detector evidence and E6 category-only oracle evidence, replays their policy actions, rebuilds all prompts, and verifies saved scores and accounting:

```powershell
.\.venv\Scripts\python -m fair_math.audit_held_out --run-dir runs/phase7-held-out-final-v2 --output reports/phase7-completion-audit.json
```

Analyze only the final cumulative batch. Its inherited records must not be counted again from `phase7-held-out-final`, `phase7-held-out-complete`, `phase7-first-half`, or `phase7-held-out`. Keep unparseable responses and token-limit truncations as recorded, counting both as not correct without retries. One inherited E3 call has a recorded wall latency of 24,428.213 seconds; its cause is not established by the logs, and it remains included under the frozen latency definition.

**Historical status (2026-12-01): blocked at 18/930 runs.** A fresh audit confirms 912 missing runs, no duplicates or unexpected runs, and matching raw/nested call logs. `runs/phase7-held-out/coverage.json` now records this partial coverage. Frozen files and the Qwen3 digest match, but the running Ollama server is 0.40.19 instead of the frozen 0.40.17. Preflight correctly refuses inference. Restore the frozen server version before continuing; changing the freeze after test execution would change the experimental protocol.

The original `.venv` also references an inaccessible Miniconda Python. Offline auditing and all 70 tests passed using the available Python 3.11.2 with jsonschema 4.23.0; this does not verify the pinned dependency environment (`jsonschema==4.26.0`). A replacement environment could be created, but dependency installation was blocked by network permissions. See `reports/phase7-readiness-2026-12-01.json` for the exact identities and blockers.

After restoring the runtime and pinned dependencies, continue the existing batch into a **new** directory:

```powershell
.\.venv\Scripts\python -m fair_math.run_held_out --preflight
.\.venv\Scripts\python -m fair_math.resume_held_out --output-dir runs/phase7-held-out-complete
```

The continuation validates the source configuration, plan, original runner checksum, run schemas, model settings, and call reconciliation. It preserves the source files, copies the existing evidence into cumulative logs, and executes only missing keys. Failed existing runs are retained without retries. Orphan calls, duplicate runs, inconsistent configuration, and synthetic records are rejected. `continuation.json` records source hashes and the continuation runner checksum; coverage is refreshed after each new run. For another interruption, use `--source-dir` pointing to that partial continuation and a fresh output directory. Analyze only the latest cumulative batch: adding its source batch would double-count inherited calls. No additional model calls were made during this update.

Run the unchanged canonical design on all eligible held-out cases:

```powershell
.\.venv\Scripts\python -m fair_math.run_held_out --preflight
.\.venv\Scripts\python -m fair_math.run_held_out
```

The additive runner verifies the Phase 6 freeze and installed model before creating output. It plans 930 calls: E1 once per 155 unique eligible problems and E2–E6 over all 155 corruptions (152 arithmetic, three unit conversion). The frozen configuration retains its development provenance; actual run records and the batch manifest explicitly identify the test split. No frozen source files or settings are modified.

Outputs go to a new `runs/phase7-held-out` directory: the source configuration, a manifest binding the freeze and runner checksums to the complete plan, durable raw calls and run records, and `coverage.json`. Coverage lists missing and unexpected keys, duplicate runs, call-log reconciliation, failures, unparseable answers, and separate type groups with matching E1 controls. Failures are retained without retries. Existing output directories are rejected. An interrupted batch retains completed logs and writes a partial coverage report on normal Python interruption; abrupt process termination may prevent that final report. Completion requires reviewing coverage and failures; implementation/preflight alone does not establish the Phase 7 experimental exit criterion.


## Phase 8: final held-out analysis

**Completed (2026-12-04):** Reproducible offline analysis, overall/per-type accuracy and matched recovery rates, detector precision/recall/localization and clean controls, paired E5 comparisons, cost tables, PNG/SVG figures, and final HTML report are in `reports/phase8-final-v2/`. All 79 tests pass; generated artifacts reproduce byte-for-byte. E5 accuracy is 60.65%, versus E2 33.55%, E3 63.23%, E4 75.48%, and E6 61.29%; the oracle gap is 0.65 percentage points with identical actions/prompts. Detector binary precision is 97.48%, recall 100%; four clean-control false positives and 23 abstentions remain explicit. Missing total costs are reported as unknown, with known subtotals separate. No new LLM inference, retuning, exclusion, or repair calls were performed. See `reports/phase8-verification.json`.

Open [the final report](reports/phase8-final-v2/report.html). Machine-readable metrics, paired comparisons, failure records, detector diagnostics, source hashes, and figure exports are beside it. The reported advantage of E5 over E2 does not extend to E3/E4; complete cost superiority cannot be established.

Install the additive reporting dependency and reproduce into a new directory:

```powershell
.\.venv\Scripts\python -m pip install -r requirements-analysis.txt
.\.venv\Scripts\python -m fair_math.report_held_out --output-dir reports/phase8-new-reproduction
```

The frozen inference requirements remain unchanged. No Ollama server or model generation is needed for analysis. Use only the final cumulative Phase 7 batch, including its interruption and failure-review ledgers.


## Final acceptance review

Five checklist items pass; two remain qualified by the known client-record and usage gaps. All 79 tests match the current sources, the frozen design verifies, and Phase 8 artifacts reproduce byte-for-byte. This review does not certify unconditional FR-03/FR-09 recording compliance. See [the checklist](projectplan.md#final-acceptance-checklist) and [machine-readable evidence](reports/final-acceptance.json).
