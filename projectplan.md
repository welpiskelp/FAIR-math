# FAIR-Math — Project Plan

## Objective
Build and evaluate a system that detects arithmetic and unit-conversion errors in intermediate GSM8K reasoning and adaptively chooses whether to continue, correct, or restart. Compare adaptive recovery against fixed strategies and an oracle policy on held-out problems.

## Execution principles
- Use approximately 300 GSM8K problems, retaining question, reference reasoning, and gold answer.
- Split into development and held-out test sets before tuning prompts or policies.
- Inject exactly one validated error per eligible corrupted prefix; never force unit conversions into ineligible problems.
- Keep model settings consistent across comparable experiments and account for every model call in tokens and latency.
- Make policy decisions using development data only. Run final held-out evaluation after the design is frozen.

## Phase 1 — Project Setup and Dataset Preparation
**Requirements:** FR-01, FR-09

### Tasks
- [x] Define a consistent case schema: problem ID, question, reference reasoning, gold answer, and split.
- [x] Load approximately 300 GSM8K problems and validate required fields.
- [x] Create reproducible development and held-out test splits.
- [x] Establish experiment configuration and run-record schemas.

**Deliverables:** Validated dataset, split manifest, run-record schema.

**Exit criteria:** Every case has a unique ID and required fields; splits are disjoint and reproducible.

**Completed:** 2026-11-19. Prepared 300 validated cases (100 development / 200 held-out test) from pinned GSM8K sources. Dataset and split manifest are in `data/processed/`; JSON schemas are in `schemas/`. Seven tests pass, including byte-identical offline reproduction, uniqueness, split integrity, invalid-source rejection, and run-accounting validation. See `README.md` for reproduction commands and the held-out protocol. No model experiments were run.

## Phase 2 — Controlled Reasoning Corruption
**Requirements:** FR-02

### Tasks
- [x] Identify reasoning steps eligible for arithmetic corruption.
- [x] Separately identify steps eligible for unit-conversion corruption.
- [x] Generate one controlled error in an otherwise valid intermediate prefix.
- [x] Validate that the original step is correct and the replacement introduces the intended error.
- [x] Record original step, corrupted step, step location, error type, and eligibility.
- [x] Exclude or flag cases that cannot support a valid corruption; preserve counts by type.

**Deliverables:** Validated corruption dataset and eligibility/validation report.

**Exit criteria:** Every included corrupted case has exactly one verified injected error and a traceable original step.

**Completed:** 2026-11-19. Generated 234 validated prefixes: 229 arithmetic variants (77 development / 152 test) and 5 explicit unit-conversion variants (2 development / 3 test). Artifacts, per-case eligibility/exclusions, and the validation report are in `data/corruptions/`; the schema is `schemas/corruption.schema.json`. All 17 tests pass, including exact error checks, unchanged preceding steps, invalid-source rejection, and byte-identical reproduction. Validation covers exact annotated arithmetic and explicit conversion factors, while trusting reference natural-language semantics. Unit-conversion coverage is small and documented in `README.md`; no unsuitable conversions were forced and no model evaluation was run.

## Phase 3 — Inference, Evaluation, Tracking, and Fixed Baselines
**Requirements:** FR-03, FR-04, FR-08, FR-09
**Experiments implemented:** E1, E2, E3, E4

### Tasks
- [x] Build a common model-call interface accepting prompt and model settings.
- [x] Capture model identity, prompt, response, token usage, and latency per call.
- [x] Implement clean solving (E1).
- [x] Implement continuation from a corrupted prefix (E2).
- [x] Implement explicit self-correction of the corrupted prefix (E3).
- [x] Implement independent restart from the original question (E4).
- [x] Extract numerical final answers, normalize numeric formats, and mark unparseable outputs.
- [x] Compare extracted answers to gold answers and persist complete run records.
- [x] Smoke-test all four strategies on development cases.

**Deliverables:** Shared inference runner, four baseline strategies, answer evaluator, experiment logs.

**Exit criteria:** E1–E4 run end-to-end on development cases and produce correctness, token, and latency records.

**Implementation status (2026-11-19):** Shared HTTP inference adapter, baseline prompts, exact numeric evaluation, development-only runner, and durable call/run logs implemented. All 29 tests pass. An eight-run mock smoke test covers E1–E4 on arithmetic and unit-conversion development cases; its usage and responses are explicitly synthetic, not LLM results. At that time, live smoke testing was pending because no model/provider or API credentials were configured. This blocker was resolved by the Ollama configuration and verification update below.

## Phase 4 — Error Detection and Classification
**Requirements:** FR-05, FR-06

### Tasks
- [x] Define detector inputs without the injected-error label or corrupted-step annotation.
- [x] Detect verifiable arithmetic and unit-conversion inconsistencies in supplied prefixes.
- [x] Locate the affected step and return `ARITHMETIC`, `UNIT_CONVERSION`, `NONE`, or `UNKNOWN`.
- [x] Return confidence or explicit verification status with the detection result.
- [x] Evaluate detection and localization against known corruption metadata on development cases only.
- [x] Measure detection precision and recall by error type; inspect false positives and false negatives.

**Deliverables:** Detector interface and implementation, classification outputs, development-set diagnostic report.

**Exit criteria:** Detector can process prefixes without oracle labels and produces measurable detection results.

**Completed (2026-11-19):** Implemented the label-blind symbolic detector and output schema. Evaluated 79 corrupted development prefixes (77 arithmetic / 2 unit conversion) and 79 paired clean controls. Final precision and recall are 1.0 for both error types; all 79 injected errors are correctly localized. Clean controls produce 65 `NONE` and 14 `UNKNOWN`, with no false positives. These are constrained development diagnostics, not evidence of broad detection performance. Report, predictions, and error/abstention records are in `reports/phase4-development-final/`. All 40 tests pass. The requested baseline smoke test also passed eight synthetic runs in `runs/phase4-baseline-smoke/`; the live attempt stopped during preflight because `SET_MODEL_ID` and missing credentials remain unresolved, so Phase 3's live smoke item stayed open at that time. See the subsequent Ollama verification update below.

## Phase 5 — Adaptive and Oracle Recovery
**Requirements:** FR-07, FR-09
**Experiments implemented:** E5, E6

### Tasks
- [x] Specify a policy mapping detector outputs to continuation, targeted correction, or independent restart.
- [x] Define behavior for `NONE`, `UNKNOWN`, and low-confidence or unverified detections.
- [x] Connect detector, policy, and existing baseline strategies into one adaptive runner (E5).
- [x] Implement an oracle-policy runner that receives the known injected error category (E6).
- [x] Ensure the oracle changes only the information supplied to the policy, not the underlying test case or model settings.
- [x] Log detector output, chosen recovery action, all model calls, final answer, and total cost.

**Deliverables:** Adaptive recovery runner, oracle comparison runner, decision logs.

**Exit criteria:** E5 and E6 execute end-to-end on development cases, and all decisions can be audited.

**Completed (2026-11-21):** Implemented the development-only E1-E6 runner, category-only adaptive/oracle policy, shared recovery prompts, and schema 1.2 audit records. Verified arithmetic errors trigger targeted correction, unit-conversion errors trigger restart, verified NONE continues, and UNKNOWN/unverified/low-confidence evidence restarts. E6 changes only policy evidence, without exposing original correct steps, gold answers, or injected locations. All model calls, decisions, detector/policy latency, and aggregate costs are recorded. The 12-run mock smoke and 12-run local Ollama v2 smoke completed; broader v3 development validation is recorded in the quality update below. All 53 tests pass. No held-out inference or Phase 6 freeze has been performed.

## Phase 6 — Development Validation and Freeze
**Requirements:** FR-03 through FR-10

### Tasks
- [x] Validate the full pipeline on development cases for both corruption types.
- [x] Refine prompts, detector thresholds, and recovery policy using development results only.
- [x] Check numeric answer parsing and unparseable-response handling.
- [x] Verify consistent model settings and complete accounting of detector and recovery calls.
- [x] Freeze dataset eligibility rules, prompts, model settings, detector, policy, and analysis definitions.

**Deliverables:** Frozen experiment configuration and development validation summary.

**Exit criteria:** No unresolved pipeline failures; all evaluation decisions are fixed before held-out testing.

**Completed (2026-11-21):** Phase 6 validation passed with 474/474 offline synthetic runs over all 79 eligible development cases, detector checks on 79 corrupted prefixes and 79 clean controls, and a fresh 24/24 live Ollama run across four development problems and all six strategies. Live results: 24/24 parsed, 23/24 correct, no failed calls, complete reported usage (8,640 tokens); the remaining wrong answer is E2 error propagation. All 64 tests pass after review. Dataset/corruption integrity, prompt reconstruction, policy decisions, model settings, raw call logs, evaluations, and costs were audited. Retained baselines-v3, the corrected parser, verifier-v1, and recovery-v1 (threshold 0.8); analysis definitions are fixed in `configs/analysis.json`. The canonical frozen configuration is `configs/experiment.frozen.json`; `freezes/phase6-v2/manifest.json` locks 57 source/data/evidence files with preserved snapshots and pins the full Qwen3 digest plus Ollama 0.40.17. Freeze verification and frozen runner preflight both pass. See `reports/phase6-validation-v2/report.json`. Full development coverage is synthetic, while live coverage is a four-problem sample; this is pipeline validation, not a claim of broad model accuracy. No held-out inference was performed. Phase 7 execution is now complete with documented accounting limitations; see below.

**Post-freeze review (2026-11-21):** Corrected validation-to-freeze source binding, required a complete test-source inventory, and replaced trusted detector metadata checks with byte-identical reconstruction from verified development sources. Created and verified revision v2; the canonical configuration points to v2 and the v1 snapshots and original run records remain intact. Results remain 23/24 correct final answers; E2 includes one correct answer from unsound rounding and two correct answers that depart from strict continuation. These are reasoning/instruction-compliance limitations, not corrected scores. See `reports/phase6-review/report.json`. No new inference or held-out evaluation was performed.

## Phase 7 — Held-Out Experiments
**Requirements:** FR-08, FR-09, FR-10
**Experiments executed:** E1–E6

**Completed with accounting limitations (2026-12-04):** All 930 planned E1-E6 results (155 per strategy; 152 arithmetic and three unit-conversion cases per strategy) are saved in `runs/phase7-held-out-final-v2`. There are no missing, duplicate, or unexpected planned records. The full prompt, detector, policy, score, raw-call, and provenance audit passes; all 76 tests pass, and frozen preflight still verifies Ollama 0.40.17 and the Qwen3 digest. All inherited records remain unchanged. Four failed results (two token-limit truncations and two GPU-memory HTTP failures) and seven unparseable responses are retained without replacement and count as not correct. Two additional interrupted requests are documented separately from server evidence, giving 932 identified attempts. Complete token and latency totals across all attempts are unknown; known usage subtotals must not be presented as full cost. See `reports/phase7-completion-audit.json`, `reports/phase7-completion-status.json`, `reports/phase7-failure-review.json`, and `reports/phase7-interruption-review.json`. No frozen prompts, settings, detector, policy, or scoring definitions were retuned. Phase 8 is complete; see its report below.

### Tasks
- [x] Run E1 clean solving on held-out problems.
- [x] Run E2 corrupted continuation, E3 self-correction, and E4 independent restart on the same eligible held-out corrupted cases.
- [x] Run E5 adaptive recovery using detector outputs and E6 oracle recovery using known error categories.
- [x] Keep settings consistent and log every run and model call.
- [x] Confirm case coverage and identify missing, failed, or unparseable runs.
- [x] Preserve separate arithmetic and unit-conversion result groups.

**Deliverables:** Held-out run records for E1–E6, coverage and integrity checks.

**Exit criteria:** All planned strategies have comparable held-out results on the same eligible cases, with no test-driven retuning.

**Progress snapshot (2026-11-24):** Phase 7 is implemented but experimental execution is incomplete. The frozen design and installed model passed preflight, and all 66 automated tests passed. The full plan contains 930 runs: E1 on 155 unique eligible held-out problems and E2?E6 on all 155 corruptions (152 arithmetic and three unit conversion). Frozen Phase 6 files and settings remain unchanged.

The saved logs currently contain **18/930 runs**, all E1: **16/18 correct (88.9%)**, 18/18 parseable, zero failed calls, and complete reported usage of **6,238 tokens** (2,948 input, 3,290 output). Accounted model latency is **277.391 seconds**. This is a partial E1 snapshot, not final held-out accuracy or a strategy comparison. There are **912 missing planned runs**, no duplicate or unexpected runs, and all 18 raw calls reconcile with the nested run logs. No E2?E6 results are saved yet; recovery rates and oracle comparisons cannot be reported.

Evidence: `runs/phase7-held-out/runs.jsonl`, `calls.jsonl`, and `batch_manifest.json`; progress audit: `reports/phase7-progress.json`; execution log: `reports/phase7-execution.log`. The Phase 7 exit criterion remains unmet; complete execution and final coverage/integrity review are still required. The unchecked tasks above intentionally remain open.

**Continuation preparation (2026-12-01):** Re-audited the 18 saved runs and produced partial `runs/phase7-held-out/coverage.json`; all raw calls reconcile, with 912 missing runs and no duplicate or unexpected keys. Frozen source/data files and model digest still match. Execution is blocked because Ollama changed from frozen 0.40.17 to installed 0.40.19. The original virtual environment's base Python is inaccessible, and installing pinned dependencies in a replacement environment was blocked by network permissions. No new inference was performed and no frozen artifacts were changed. All 70 offline tests pass with available Python 3.11.2/jsonschema 4.23.0 (the required jsonschema version is 4.26.0). Added `fair_math.resume_held_out`, which validates the original evidence and continues only missing runs into a new cumulative batch without overwriting or retrying saved runs. Restore the pinned environment, run preflight, then use `python -m fair_math.resume_held_out --output-dir runs/phase7-held-out-complete`. Evidence: `reports/phase7-readiness-2026-12-01.json` and `reports/phase7-tests-2026-12-01.log`. Phase 7 remains incomplete.

## Phase 8 — Results Analysis and Reporting
**Requirements:** FR-10

### Tasks
- [x] Report answer accuracy and recovery rate for each strategy.
- [x] Report detector precision and recall, including separate arithmetic and unit-conversion results.
- [x] Compare total token usage and latency, including detection and other auxiliary calls.
- [x] Quantify the gap between E5 adaptive recovery and E6 oracle recovery.
- [x] Compare E5 against E2–E4 to assess whether adaptive selection improves the accuracy–cost tradeoff.
- [x] Document eligibility counts, excluded cases, unparseable outputs, limitations, and failure patterns.
- [x] Prepare reproducible result tables, figures, and a concise final report.

**Deliverables:** Comparison tables, figures, failure analysis, final research report.

**Exit criteria:** Every required metric is reported overall and by corruption type, with transparent experimental coverage and cost accounting.

**Completed (2026-12-04):** Reproducible offline analysis, overall/per-type accuracy and matched recovery rates, detector precision/recall/localization and clean controls, paired E5 comparisons, cost tables, PNG/SVG figures, and final HTML report are in `reports/phase8-final-v2/`. All 79 tests pass; generated artifacts reproduce byte-for-byte. E5 accuracy is 60.65%, versus E2 33.55%, E3 63.23%, E4 75.48%, and E6 61.29%; the oracle gap is 0.65 percentage points with identical actions/prompts. Detector binary precision is 97.48%, recall 100%; four clean-control false positives and 23 abstentions remain explicit. Missing total costs are reported as unknown, with known subtotals separate. No new LLM inference, retuning, exclusion, or repair calls were performed. See `reports/phase8-verification.json`.

## Dependency and milestone summary

| Phase | Depends on | Milestone |
|---|---|---|
| 1. Dataset | — | Reproducible dataset and splits |
| 2. Corruption | 1 | Validated corrupted cases |
| 3. Baselines | 1–2 | E1–E4 running |
| 4. Detection | 2 | Detector evaluated on development data |
| 5. Recovery | 3–4 | E5–E6 running |
| 6. Validation | 1–5 | Frozen evaluation setup |
| 7. Experiments | 6 | Complete held-out results |
| 8. Analysis | 7 | Final comparisons and report |

## Final acceptance checklist

**Reviewed (2026-12-04): five items pass; two remain qualified by documented recording gaps. This is not unconditional acceptance.** See [the acceptance evidence](reports/final-acceptance.json).

- [ ] FR-01 through FR-10 are implemented and verified. **QUALIFIED.** Implementation and 79 passing tests are verified. Strict per-call recording requirements FR-03/FR-09 cannot be certified for two interrupted requests. FR-10 reports unavailable totals as unknown under analysis-v1.
- [x] E1 through E6 are completed with consistent settings. **PASS.** 930/930 planned records, 155 per strategy; frozen settings and reconstructed prompts match. Four failed and seven unparseable outcomes remain in denominators.
- [x] Held-out test cases were not used for prompt or policy selection. **PASS.** Phase 6 freeze predates held-out execution; frozen prompt, detector, policy, analysis and model configuration checksums still match. This certifies repository provenance, not unobservable activity outside the project.
- [x] Arithmetic and unit-conversion corruptions are separately analyzed. **PASS.** Phase 8 reports all six strategies on 152 arithmetic and three unit-conversion cases, with separate detector diagnostics.
- [x] Detector outputs do not access injected labels except in E6's explicitly oracle-informed policy. **PASS.** E5 detection is reconstructed from question and visible prefix only. E6 supplies only the known category to the policy; original steps, gold answers and oracle step locations are not passed to recovery prompts.
- [x] Accuracy, recovery rate, precision/recall, tokens, and latency are reported. **PASS.** Overall and per-type metrics, paired comparisons, CSV/JSON and figures reproduce byte-for-byte. E1/E2 recovery is not applicable; missing costs remain null, never zero.
- [ ] Full run records support reproducibility and auditing. **QUALIFIED.** All 930 saved runs and nested/raw calls reconcile and analysis reproduces. Two additional interrupted requests have server evidence but no complete client response/usage/latency record. Two logged HTTP failures also lack token usage. Unconditional full-record coverage is not established.

The two unchecked items cannot be truthfully closed from the available records. No responses, token counts, or latencies have been invented; no selective reruns were performed. Phase 7 execution and Phase 8 analysis remain complete with their stated limitations.

**Ollama verification (2026-11-21):** Live inference now uses local `qwen3:1.7b` through the native Ollama chat API, with thinking disabled and no API key. All 43 automated tests pass. The eight-call E1-E4 development smoke test completed with reported usage for every call (2,741 total tokens); artifacts are in `runs/ollama-qwen3-smoke/`. Seven answers were unparseable under the existing final-answer contract, and the remaining parsed answer was incorrect. This verifies local inference and logging, but does not establish model accuracy or reliable output formatting. No held-out inference was performed.

**Phase 5 quality verification (2026-11-21):** All 53 automated tests pass. The final Ollama development run completed 24/24 calls across four problems (two arithmetic and two unit-conversion corruptions) with complete reported usage: 8,819 tokens and 327.149 seconds of accounted model/detector/policy latency. E1, E4, E5, and E6 each scored 4/4; E2 and E3 each scored 3/4. Overall, 23/24 answers were parseable and 22/24 scored correct. E5 and E6 both selected arithmetic correction twice and independent restart twice, with no accuracy gap on this sample.

On the exact eight baseline experiment/case pairs from the original Ollama smoke test, parseable answers improved from 1/8 to 7/8 and scored-correct answers from 0/8 to 6/8, using identical model and transport settings and an unchanged evaluator. This is a measured improvement in the full output/evaluation pipeline, not proof of an equivalent improvement in mathematical reasoning: several original answers already contained the right number but were unparseable. One self-correction answer still fails the final-answer format. E2 also sometimes repairs errors despite its instruction to retain intermediate results; baseline instruction adherence needs review in Phase 6.

Final raw calls, decisions, configuration, source hashes, and outcomes are in `runs/phase5-ollama-v3-development/`. The matched comparison and per-strategy/per-type metrics are in `reports/phase5-quality-comparison/report.json`; the earlier v2 comparison is retained in `reports/phase5-v2-comparison/report.json`. These are small development samples used for refinement. No held-out data was used for inference, and Phase 6 remains unfrozen.

**Error correction audit (2026-11-21):** The remaining E3 unit-conversion response already ended with `Final answer:` followed by `#### 42`. The evaluator's whitespace regex consumed the second line as part of the empty heading. Restricting marker whitespace to horizontal spaces/tabs fixes extraction without changing model output or accepting ambiguous numbers. All 55 tests pass, including multiline-marker and invalid-final-marker regressions. Re-evaluating all 24 saved responses now gives 24/24 parsed and 23/24 correct; only that E3 evaluation changed. This supersedes the earlier diagnosis that the model failed to supply a readable final answer.

The E2 arithmetic result remains an intentional error-propagation observation: retaining the injected `5+5+5=16` leads to `50-(16+12)=22`. The corrected calculation is `50-(15+12)=23`, already produced by E5 for the same case. Replacing E2 with that correction would change CONTINUE into SELF_CORRECT and invalidate the baseline distinction. The correction audit links the original E2 run to its successful E5 recovery and preserves all historical run files. No new inference calls were required. See `reports/phase5-error-corrections/report.json` for all re-evaluations, source/evaluator hashes, and the linked recovery response. Earlier comparison reports retain the evaluator results recorded at their creation; use this separate audit for the corrected evaluation.
