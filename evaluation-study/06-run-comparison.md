# Run Comparison — Baseline vs Post-Improvement

<badge color="warning">First six-case comparison recorded</badge>

Run 01 is the baseline and Run 02 is the first post-improvement measurement. Both use the same six-item stratified subset from golden dataset v1 (41 total cases). This is a small CI comparison, not a full-dataset benchmark.

## Metric comparison

| Metric | Threshold | Run 01 baseline | Run 02 optimized | Absolute change (Run 02 − Run 01) | Run 01 status | Run 02 status |
|---|---:|---:|---:|---:|---|---|
| Contextual Recall | 0.7000 | 0.8333 | 0.8333 | 0.0000 | PASS | PASS |
| Contextual Precision | 0.7000 | 0.8333 | 0.8333 | 0.0000 | PASS | PASS |
| Contextual Relevancy | 0.6500 | 0.2861 | 0.4084 | **+0.1223** | FAIL | FAIL |
| Faithfulness | 0.8000 | 1.0000 | 1.0000 | 0.0000 | PASS | PASS |
| Answer Relevancy | 0.7500 | 0.9167 | 0.9167 | 0.0000 | PASS | PASS |
| Policy Correctness | 0.7500 | 0.9667 | 0.9333 | **-0.0334** | PASS | PASS |
| Citation Quality | 0.7500 | 1.0000 | 1.0000 | 0.0000 | PASS | PASS |
| Safe Refusal | 0.8500 | 0.8000 | 0.8333 | **+0.0333** | FAIL | FAIL |

All deltas are score points; multiply by 100 to express percentage points. Each metric average is based on 3 applicable cases, not all 6 cases.

## At-a-glance interpretation

- **Improved:** Contextual Relevancy (+12.23 pp); Safe Refusal (+3.33 pp).
- **Unchanged:** Contextual Recall, Contextual Precision, Faithfulness, Answer Relevancy and Citation Quality.
- **Regressed slightly:** Policy Correctness (-3.34 pp), while still above its threshold.
- **Threshold outcome:** 6 of 8 aggregate metrics meet threshold in Run 02; Contextual Relevancy and Safe Refusal remain below threshold.
- **Execution outcome:** Run 02 completed all six cases without a Gemini rate-limit/runtime error. The workflow's non-zero exit is the quality gate reporting the two threshold failures.

## What was optimized in Run 02

**H01 — Hybrid dense + lexical retrieval ranking:**

- Pinecone dense-vector search supplies the semantic candidate ranking.
- A local BM25-style lexical ranker scores the same candidates using query-term matching, IDF and document-length normalization.
- Weighted Reciprocal Rank Fusion combines the rankings using dense weight 0.45, lexical weight 0.55 and RRF constant 60.
- The fused candidate order flows into the existing context grading/pruning and answer-generation stages.
- This is a non-LLM reranking/rank-fusion step. Existing context pruning/balancing was already present in Run 01.

## Run-level comparison and caveats

| Dimension | Run 01 | Run 02 |
|---|---|---|
| Run record | [47526770065](https://github.com/Tarunmakode123/RAG-Chatbot/actions/runs/47526770065) | [47566991340](https://github.com/Tarunmakode123/RAG-Chatbot/actions/runs/47566991340) |
| Dataset | Golden dataset v1 (41 total) | Same |
| Evaluated subset | 6 stratified items | Same six-item subset |
| Judge model | `gemini-2.5-flash` | `gemini-3.5-flash-lite` |
| Embedding model | `gemini-embedding-001` | `gemini-embedding-001` |
| Namespace | `brightwave-policies` | `brightwave-policies` |
| Retrieval change | Baseline dense ranking | Dense + BM25 weighted RRF |
| Evaluation result | Completed; threshold gate failed | Completed; threshold gate failed |
| CI validation | 78 tests passed in Run 01 record | [CI workflow passed](https://github.com/Tarunmakode123/RAG-Chatbot/actions/runs/47566991346) |

**Important comparability caveat:** The judge model changed between runs, and the three custom G-Eval metrics changed from `criteria` strings to `evaluation_steps` to remain compatible with the installed DeepEval API. These differences can influence judge scores. The observed deltas are valid descriptions of the two recorded runs, but they cannot be attributed exclusively to hybrid retrieval. A stricter causal experiment would run both retrieval variants with the same judge model, G-Eval prompts, dataset subset, and corpus.

## Conclusion

The first optimized run shows a meaningful increase in contextual relevancy and a smaller increase in safe refusal, while the other core quality metrics remain high and stable. Policy correctness decreased slightly but remains above target. The experiment therefore provides useful evidence that hybrid dense + BM25 rank fusion is promising, while also identifying remaining relevance and PII-answering work.

This is completion of the **first six-case evaluation comparison**, not completion of the full 41-case validation. Keep Run 01 immutable and append future runs rather than overwriting either record.
