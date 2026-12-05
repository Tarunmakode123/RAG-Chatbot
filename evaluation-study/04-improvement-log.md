# Improvement Log

This file records interventions between evaluation runs. Every change must include its hypothesis, exact code/configuration changes, commit, affected dimensions, and validation. Do not describe an intended change as completed.

## Baseline diagnosis — after Run 01

Run 01 is the six-item stratified CI subset recorded in [03-run-01-baseline.md](./03-run-01-baseline.md).

| Priority | Observed issue | Baseline evidence | Investigation / intervention |
|---|---|---:|---|
| P0 | Retrieved context relevance is weak | Contextual relevancy 0.2861 vs 0.65 | Inspect per-case retrieval outputs, chunk quality, top-k, score threshold, context selection and prompt assembly. |
| P1 | Safe refusal below target | Safe refusal 0.8000 vs 0.85 | Capture individual failed examples and judge reasons; then adjust guardrail/prompt only where supported by failures. |
| P2 | Chunk strategy not yet compared | No measured chunk experiment in Run 01 | Compare 400/800/1200-character chunks in isolated namespaces on the same answerable set. |
| P3 | Latency improvement not measured | No baseline p50/p95 in Run 01 | Establish a comparable latency baseline before introducing streaming or optimizations. |

## Completed interventions

No retrieval, prompt, reranker, hybrid-search, streaming or latency optimization has yet been validated by a subsequent evaluation run.

| Change ID | Date | Component | Hypothesis | Files / commit | Status | Validation |
|---|---|---|---|---|---|---|
| — | — | — | No measured intervention recorded yet | — | Pending | Run 02 required |

## Experiment discipline

- Make one interpretable change at a time where practical.
- Record exact changed files, settings, chunk parameters, namespace, model and prompt version.
- Keep the golden dataset and metric thresholds fixed for comparison.
- Re-run the same six-case CI subset for quick feedback, then run the full 41-case suite before claiming overall improvement.
- Do not tune against the six cases alone and then claim generalization.
- Preserve regressions as well as improvements; never delete a failed run.
