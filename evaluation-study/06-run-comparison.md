# Run Comparison — Baseline vs Post-Improvement

## Comparison status

Run 01 is the measured six-item baseline. Run 02 has not yet been executed. This table will be completed only from the saved run records.

## Metric comparison

| Metric | Threshold | Run 01 baseline | Run 02 | Absolute change (Run 02 − Run 01) | Run 01 status | Run 02 status |
|---|---:|---:|---:|---:|---|---|
| Contextual Recall | 0.7000 | 0.8333 | — | — | PASS | Pending |
| Contextual Precision | 0.7000 | 0.8333 | — | — | PASS | Pending |
| Contextual Relevancy | 0.6500 | 0.2861 | — | — | FAIL | Pending |
| Faithfulness | 0.8000 | 1.0000 | — | — | PASS | Pending |
| Answer Relevancy | 0.7500 | 0.9167 | — | — | PASS | Pending |
| Policy Correctness | 0.7500 | 0.9667 | — | — | PASS | Pending |
| Citation Quality | 0.7500 | 1.0000 | — | — | PASS | Pending |
| Safe Refusal | 0.8500 | 0.8000 | — | — | FAIL | Pending |

## Run-level comparison

| Dimension | Run 01 | Run 02 |
|---|---|---|
| Dataset | Golden dataset v1 (41 total) | Pending |
| Evaluated subset | 6 stratified items | Pending |
| Judge model/version | Gemini via `GEMINI_MODEL` CI variable; exact fingerprint to capture | Pending |
| Embedding model | `gemini-embedding-001` | Pending |
| Retrieval namespace | `brightwave-policies` | Pending |
| Improvements applied | Baseline | Pending |
| CI tests | 78 passed | Pending |
| Full evaluation completed | No — subset only | Pending |

## Interpretation rules

- Absolute change = Run 02 score minus Run 01 score. Positive is better for all listed metrics.
- Compare only like-for-like runs. If dataset subset, judge model, prompt, embeddings, index contents, retrieval configuration or evaluation criteria change, state the difference and avoid attributing the score delta solely to code changes.
- Report percentage-point change as `delta × 100` when useful.
- A score improvement does not imply success unless it also meets the configured threshold and does not create unacceptable regressions elsewhere.
- Do not replace the baseline values. Keep each run immutable and append future runs as additional records/files.
