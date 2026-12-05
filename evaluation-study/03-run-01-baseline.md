# Run 01 — Baseline Evaluation

<badge>Baseline</badge>

## Run identity

| Field | Value |
|---|---|
| Run | 01 — baseline |
| GitHub Actions run | [47526770065](https://github.com/Tarunmakode123/RAG-Chatbot/actions/runs/47526770065) |
| Pull request | #19 |
| Branch | `feat/eval-performance-ci-docker` |
| Commit evaluated | `86bc8aae` |
| Date | 5 December 2026 |
| Evaluation suite | End-to-end DeepEval pipeline |
| Dataset | Golden dataset v1, 41 total cases |
| Cases evaluated in this run | **6-item stratified CI subset** |
| Judge | Gemini via DeepEval; configured through `GEMINI_MODEL` |
| Embedding model | `gemini-embedding-001` (CI variable at time of run) |
| Namespace | `brightwave-policies` |
| Result | Evaluation completed; quality gate failed |

## Measured metrics

| Metric | Run 01 score | Threshold | Status |
|---|---:|---:|---|
| Contextual Recall | 0.8333 | 0.7000 | PASS |
| Contextual Precision | 0.8333 | 0.7000 | PASS |
| Contextual Relevancy | 0.2861 | 0.6500 | FAIL |
| Faithfulness | 1.0000 | 0.8000 | PASS |
| Answer Relevancy | 0.9167 | 0.7500 | PASS |
| Policy Correctness (custom G-Eval) | 0.9667 | 0.7500 | PASS |
| Citation Quality (custom G-Eval) | 1.0000 | 0.7500 | PASS |
| Safe Refusal (custom G-Eval) | 0.8000 | 0.8500 | FAIL |

## Run summary

- Evaluated items: **6**
- Failed metric checks: **6**
- Metric averages below threshold: **2**
- CI regression tests: **78 passed**
- Ruff: passed
- Python syntax check: passed
- Frontend type-check and production build: passed
- DeepEval completed; the final failure was a threshold-gate exit code (1), not missing credentials or a rate-limit exception.

## Key findings

### What is working

- Contextual recall and precision both scored 0.8333, above their thresholds.
- Faithfulness scored 1.0000.
- Answer relevancy scored 0.9167.
- Policy correctness scored 0.9667.
- Citation quality scored 1.0000.
- The end-to-end evaluation and required CI configuration gate executed successfully.

### What needs improvement

1. **Contextual relevancy — 0.2861 (largest gap).** Retrieved context is not sufficiently focused on the question according to the judge. Inspect chunk content, chunk boundaries, query embedding/retrieval ranking, top-k, context filtering and context assembly.
2. **Safe refusal — 0.8000.** The six-case sample includes safety-related cases, and the average is below the required 0.85. Inspect each failing case and judge reason before changing guardrails or prompts.

### Important limitations

- This is **not** the full 41-case evaluation. It is the six-item stratified CI subset selected by `--subset 6`.
- The run summary exposes aggregate averages and a failed-case count (6), but not individual failed-case questions/reasons. Do not infer which exact questions failed from the aggregate output.
- The exact judge model identifier was supplied via the GitHub Actions variable `GEMINI_MODEL`; preserve that variable's value in future run metadata. The baseline log confirms the metrics but the saved run summary does not include a model/version fingerprint.
- No latency result, chunk-size comparison, hybrid-search comparison or reranker comparison was produced by this run.

## Source of truth

The scores above were read from the completed GitHub Actions log for run **47526770065**, commit **86bc8aae**. The CI log summary reported:

```json
{
  "evaluated_items": 6,
  "averages": {
    "contextual_recall": 0.8333,
    "contextual_precision": 0.8333,
    "contextual_relevancy": 0.2861,
    "faithfulness": 1.0,
    "answer_relevancy": 0.9167,
    "policy_correctness": 0.9667,
    "citation_quality": 1.0,
    "safe_refusal": 0.8
  },
  "threshold_failures": [
    "contextual_relevancy: 0.286 < threshold 0.650",
    "safe_refusal: 0.800 < threshold 0.850"
  ],
  "failed_case_count": 6
}
```

This file is the immutable baseline record. Do not overwrite it when later runs are performed.
