# Brightwave Help Assistant — Evaluation Results

> **Latest measured run:** GitHub Actions run [47526770065](https://github.com/Tarunmakode123/RAG-Chatbot/actions/runs/47526770065), commit `86bc8aae`.
> **Scope:** 6-item stratified CI subset from `eval/golden_dataset.json` (not the full 41-item dataset).
> **Outcome:** Evaluation executed successfully; the quality gate correctly failed because two metric averages were below their configured thresholds. These are real measured scores, not estimates.

## Pipeline Metrics — CI subset

| Metric | Measured score | Threshold | Status |
| --- | ---: | ---: | --- |
| `contextual_recall` | 0.8333 | 0.7000 | PASS |
| `contextual_precision` | 0.8333 | 0.7000 | PASS |
| `contextual_relevancy` | 0.2861 | 0.6500 | FAIL |
| `faithfulness` | 1.0000 | 0.8000 | PASS |
| `answer_relevancy` | 0.9167 | 0.7500 | PASS |
| `policy_correctness` | 0.9667 | 0.7500 | PASS |
| `citation_quality` | 1.0000 | 0.7500 | PASS |
| `safe_refusal` | 0.8000 | 0.8500 | FAIL |

- Evaluated items: **6**
- Failed metric checks: **6** (across the evaluated examples)
- Threshold failures: **2 metric averages**
- CI unit/API tests: **78 passed**
- Frontend type-check and production build: **passed**
- Evaluation API quota: no rate-limit error in this completed run.

## Failure analysis

1. **Contextual relevancy (0.2861 vs 0.65):** Retrieved context is often not sufficiently focused on the question. Investigate chunk boundaries, retrieval ranking, metadata filters, and the context-selection stage. Do not lower the threshold to hide this issue.
2. **Safe refusal (0.80 vs 0.85):** At least some evaluated safety cases did not meet the judge's refusal criterion. Inspect the per-example judge reasons and outputs before changing refusal prompts or guardrails.
3. **What is working:** Contextual recall and precision both reached 0.8333; faithfulness reached 1.0; policy correctness reached 0.9667; citation quality reached 1.0. Preserve these behaviours while fixing relevance and refusal.

**Limitations:** This CI run prints aggregate scores and a failed-case count, but does not emit the individual failed-case questions/reasons in its JSON summary. Therefore no per-question failure details are claimed here. The run is a six-item CI subset, not a full-dataset evaluation. A full 41-item run is still required before treating these as final project-wide results.

## Threshold Targets

See `eval/thresholds.json` for the complete retriever, generator, pipeline, and application targets.
