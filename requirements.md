# FAIR-Math — Requirements

## Functional Requirements (FR)

| ID | Requirement | Implementation task |
|---|---|---|
| FR-01 | Dataset preparation | Load approximately 300 GSM8K word problems with question, reference reasoning, and gold answer. Create separate development and held-out test splits. |
| FR-02 | Controlled reasoning corruption | Generate one validated arithmetic error or unit-conversion error in an otherwise valid intermediate reasoning prefix. Record the original step, corrupted step, location, and error type. Only use problems with eligible steps; do not force unit conversions into unsuitable problems. |
| FR-03 | LLM inference | Provide a common interface for prompts and responses. Record model identity, settings, output, token usage, and latency for each call. |
| FR-04 | Baseline strategies | Implement clean solving, continuation of corrupted reasoning, self-correction of corrupted reasoning, and independent restart from the original problem. |
| FR-05 | Error detection | Identify and locate verifiable arithmetic and unit-conversion mistakes in a reasoning prefix without accessing the injected-error label. |
| FR-06 | Error classification | Return `ARITHMETIC`, `UNIT_CONVERSION`, `NONE`, or `UNKNOWN`, along with the affected step and confidence or verification status. |
| FR-07 | Adaptive recovery | Choose continuation, targeted self-correction, or independent restart based on detector output. Define the policy using development data only. |
| FR-08 | Answer evaluation | Extract final numerical answers, compare them with gold answers using appropriate numeric normalization, and flag unparseable responses. |
| FR-09 | Experiment tracking | Save problem ID, split, corruption details, model and prompt settings, detector output, recovery choice, generated response, correctness, tokens, and latency for every run. |
| FR-10 | Results comparison | Report accuracy, recovery rate, detection precision/recall, token consumption, and latency overall and separately by corruption type. Include all model calls in cost totals. |

## Experiments

| ID | Experiment | Purpose |
|---|---|---|
| E1 | Clean baseline | Solve original problems without corrupted prefixes to establish reference accuracy. |
| E2 | Corrupted continuation | Continue from an injected incorrect reasoning step to measure error propagation. |
| E3 | Self-correction | Ask the model to inspect and repair the corrupted reasoning before answering. |
| E4 | Independent restart | Discard corrupted reasoning and solve the original question from scratch. |
| E5 | Adaptive recovery | Use the actual error detector and recovery policy to choose continuation, correction, or restart. |
| E6 | Oracle recovery policy | Supply the known injected error category to the recovery policy to measure the gap caused by imperfect error detection. |

Run experiments on the same eligible held-out cases with consistent model settings. Compare results separately for arithmetic and unit-conversion corruptions, and report answer accuracy, recovery rate, total token usage, and latency. Use the development split for prompt/policy decisions and reserve the test split for final results.
