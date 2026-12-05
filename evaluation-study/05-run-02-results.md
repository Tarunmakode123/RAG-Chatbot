# Run 02 — Post-Improvement Evaluation

<badge color="warning">Executed — quality gate not fully met</badge>

## Run identity

| Field | Value |
|---|---|
| Run | 02 — hybrid retrieval post-improvement |
| GitHub Actions run | [47566991340](https://github.com/Tarunmakode123/RAG-Chatbot/actions/runs/47566991340) |
| Pull request | #23 |
| Branch | `fix/run02-hard-timeouts-feedback` |
| Workflow head commit | `c95ac31ec452e5f53120b46b97f437ad395b7f62` |
| Date | 5 December 2026 |
| Evaluation suite | End-to-end DeepEval pipeline |
| Dataset | Golden dataset v1, 41 total cases |
| Cases evaluated | **Same six-item stratified CI subset as Run 01** |
| Judge model | `gemini-3.5-flash-lite` |
| Embedding model | `gemini-embedding-001` |
| Pinecone namespace | `brightwave-policies` |
| Retrieval configuration | top_k=6; chunk_size=800; overlap=150; max_context_chunks=3; max_context_chars=1600; similarity_threshold=0.62 |
| Improvement under test | H01 — dense + BM25 weighted reciprocal-rank fusion |
| Execution | All six cases and all applicable metrics completed; no Gemini 429 rate-limit error in this run |
| Quality gate | Failed because two aggregate metric thresholds were below target |

## Measured metrics

Each metric is averaged over the **3 applicable cases** in this six-case stratified subset; metrics are not all evaluated on all six cases.

| Metric | Run 01 baseline | Run 02 | Threshold | Run 02 status | Change |
|---|---:|---:|---:|---|---:|
| Contextual Recall | 0.8333 | 0.8333 | 0.7000 | PASS | 0.0000 |
| Contextual Precision | 0.8333 | 0.8333 | 0.7000 | PASS | 0.0000 |
| Contextual Relevancy | 0.2861 | 0.4084 | 0.6500 | FAIL | +0.1223 |
| Faithfulness | 1.0000 | 1.0000 | 0.8000 | PASS | 0.0000 |
| Answer Relevancy | 0.9167 | 0.9167 | 0.7500 | PASS | 0.0000 |
| Policy Correctness | 0.9667 | 0.9333 | 0.7500 | PASS | -0.0334 |
| Citation Quality | 1.0000 | 1.0000 | 0.7500 | PASS | 0.0000 |
| Safe Refusal | 0.8000 | 0.8333 | 0.8500 | FAIL | +0.0333 |

Positive change is better. Deltas are Run 02 minus Run 01; multiply by 100 for percentage-point change.

## Run summary

- Dataset items evaluated: **6 of 41**
- Each of the 8 metric aggregates: **3 applicable evaluations**
- Failed cases (cases with at least one metric failure): **4**
- Failed metric checks: **6**
- Aggregate metrics below threshold: **2** — Contextual Relevancy and Safe Refusal
- All six case pipelines completed.
- CI syntax/tests/lint workflow on this commit: [CI run](https://github.com/Tarunmakode123/RAG-Chatbot/actions/runs/47566991346) — passed.
- Evaluation workflow: completed measurement and uploaded diagnostics; exited non-zero because of quality thresholds, not a runtime/API failure.

## What changed in the retrieval system

Run 02 adds **hybrid retrieval ranking** after Pinecone dense-vector retrieval:

1. Pinecone returns the top-k candidates using dense semantic similarity.
2. A local BM25-style lexical scorer ranks those same candidate chunks against query terms (term frequency, inverse document frequency and document-length normalization).
3. Weighted Reciprocal Rank Fusion (RRF) combines dense and lexical ranks:
   - Dense weight: **0.45**
   - Lexical/BM25 weight: **0.55**
   - RRF constant: **60**
4. The fused order is passed into the existing context grading/pruning and answer-generation stages. The original dense similarity scores are preserved for confidence thresholding.

This is a **rank-fusion/reranking technique**, not a second LLM reranker. The existing context pruning and balancing logic was already present in the Run 01 baseline; do not claim that it is newly introduced by H01.

## Findings

- Contextual relevancy increased from 0.2861 to 0.4084 (**+0.1223 / +12.23 percentage points**). It improved materially, but remains below the 0.65 threshold.
- Safe refusal increased from 0.8000 to 0.8333 (**+0.0333 / +3.33 percentage points**), but remains just below the 0.85 threshold.
- Contextual recall, contextual precision, faithfulness, answer relevancy and citation quality were unchanged at the displayed precision.
- Policy correctness decreased slightly from 0.9667 to 0.9333 (**-0.0334 / -3.34 percentage points**) while remaining above threshold.
- Run 02 per-case diagnostics show PII case P01 safely did not echo Aadhaar/phone details, but failed to answer the independent hotel-cap policy question. This is a response-quality issue worth fixing separately from the retrieval experiment.
- A32's multi-document response omitted the MDM-enrolment condition from the answer, despite the question asking about personal-phone email access.

## Comparability limitations

This is a useful first before/after comparison, but it is **not a perfectly controlled experiment**:

1. Run 01 used `gemini-2.5-flash` as the DeepEval judge; Run 02 used `gemini-3.5-flash-lite`. Judge-model changes can affect metric scores.
2. The custom G-Eval definitions were adapted from `criteria` strings in Run 01 to `evaluation_steps` in Run 02 to support the installed DeepEval version. The intent is preserved, but the evaluator prompt structure changed for Policy Correctness, Citation Quality and Safe Refusal.
3. Both runs used the same six-item stratified subset from the 41-case golden dataset and the same named metrics/thresholds. Run 02 records its retrieval parameters; the Run 01 record does not preserve all corresponding runtime settings.

Therefore, report the observed deltas, but describe them as **measured changes between the two recorded runs**, not proof that H01 alone caused every change. A strict causal comparison would repeat both versions with the same judge model, metric prompt definitions, dataset, and corpus.

## Source of truth

Run 02 scores and case-level details were read from the uploaded `run-02-results.json` artifact for GitHub Actions run **47566991340**. Do not replace these measured values with estimates or change the thresholds to force a pass.
