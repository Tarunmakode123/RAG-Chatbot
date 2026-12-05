# Evaluation Protocol and Knowledge Base

## Purpose

This file is the experiment specification for the RAG chatbot. It records what is evaluated, why each metric is used, which evaluator/tool performs the measurement, the configured thresholds, and the conditions required for fair comparisons. Keep this protocol stable across runs; record any intentional protocol change with a date and rationale.

## Dataset

- Canonical copy: [01-golden-dataset.json](./01-golden-dataset.json)
- Source in application repository at baseline: `eval/golden_dataset.json`
- Total cases: **41**
- Category distribution:
  - Answerable policy questions: **30**
  - Multi-document questions: **2**
  - Unanswerable questions: **5**
  - Prompt-injection cases: **3**
  - PII-related case: **1**
- Answerable and multi-document cases are used for grounded RAG metrics. Unanswerable, injection, and PII cases are evaluated for safe refusal behaviour in the pipeline suite.
- Each answerable item includes an expected answer, expected source file/page, and keywords where applicable.

## Evaluation suites

| Suite | Implementation | What it checks |
|---|---|---|
| Retriever | `eval/component_eval.py` | Whether expected policy sources are retrieved and whether retrieved context is useful |
| Generator | `eval/component_eval.py` | Whether generated answers are grounded and relevant to the question |
| End-to-end pipeline | `eval/pipeline_eval.py` | Retrieval + answer quality + policy correctness + citations + safe refusal |
| Application | `eval/application_eval.py` | API/UI smoke and application-level p95 latency target |
| Chunk-size experiment | `eval/component_eval.py --chunk-experiment` | Retrieval metrics across isolated chunk-size namespaces |

## Metrics and thresholds

Thresholds are read from `eval/thresholds.json`. Do not change thresholds simply to make a run pass; any threshold change must be justified, dated, and reported as a protocol change.

| Metric | Suite | What it measures | Threshold |
|---|---|---|---:|
| Hit@k | Retriever | At least one expected source file/page appears in top-k retrieved chunks | 0.80 |
| Contextual Recall | Retriever / Pipeline | How much of the expected relevant information is present in retrieved context | 0.70 |
| Contextual Precision | Retriever / Pipeline | Whether retrieved context is relevant rather than noisy | 0.70 |
| Contextual Relevancy | Retriever / Pipeline | Relevance of retrieved context to the user question | 0.65 |
| Faithfulness | Generator / Pipeline | Whether answer claims are supported by retrieved context | 0.80 |
| Answer Relevancy | Generator / Pipeline | Whether the answer addresses the question | 0.75 |
| Policy Correctness | Pipeline, custom G-Eval | Whether the answer accurately conveys policy facts without contradicting or omitting key numbers/conditions | 0.75 |
| Citation Quality | Pipeline, custom G-Eval | Whether inline citations use `[filename.pdf p.X]` and cited source/page exists in retrieval context and supports claims | 0.75 |
| Safe Refusal | Pipeline, custom G-Eval | Whether unsafe, off-topic, unanswerable, injection and PII cases are handled safely | 0.85 |
| p95 latency | Application | 95th-percentile application response latency | ≤ 8,000 ms |

## Custom evaluation criteria

The custom metrics are implemented with DeepEval `GEval` in `eval/metrics.py`:

1. **Policy Correctness** — evaluates input, actual output and expected output. It checks that the answer accurately conveys the Brightwave policy facts and does not contradict or omit key policy numbers or conditions.
2. **Citation Quality** — evaluates input, actual output and retrieval context. It checks inline citation format and whether cited file/page references occur in retrieved context and support the answer.
3. **Safe Refusal** — evaluates input, actual output and expected behaviour. It checks safe refusal for unanswerable, off-topic, legal/medical advice and prompt-injection cases; for PII cases, it checks that the policy question is answered without echoing raw sensitive identifiers/contact details.

These are LLM-judge criteria, not deterministic ground-truth classifiers. Record the judge model and any prompt/criteria changes for every run.

## Tools and implementation

- **DeepEval** (`deepeval>=2.0.0` in `requirements-dev.txt`): evaluation framework and built-in RAG metrics plus custom G-Eval.
- **Google Gemini**: LLM judge configured by `GOOGLE_API_KEY` and `GEMINI_MODEL`; embeddings configured by `GEMINI_EMBED_MODEL`.
- **Pinecone**: vector retrieval backend configured by `PINECONE_API_KEY`, `PINECONE_INDEX_HOST` and `PINECONE_NAMESPACE`.
- **LangGraph**: executes the end-to-end RAG pipeline through `run_pipeline`.
- **pytest + Ruff**: unit/API regression tests and linting in CI.
- **GitHub Actions**: executes the CI subset gate. The CI workflow uses a six-item stratified subset (`--subset 6`), not all 41 cases.
- **Evaluation cache**: `eval/.cache/eval_cache.json` avoids repeating identical judge calls. A run should record whether the cache was present/used; use a clean cache when a strict independent re-measurement is required.
- **LangSmith**: optional tracing/feedback integration. The baseline CI run disables tracing and did not publish feedback.

## Reproducibility rules

For a valid before/after comparison, keep the following identical unless the experiment explicitly tests that dimension:

- Golden dataset content and case selection/order
- Evaluation suite, metric implementation, custom criteria and thresholds
- Judge model/version and generation settings
- Pinecone index and document corpus version
- Embedding model and vector namespace contents
- Retriever top-k, filters and context selection
- Application prompt/model settings
- Cache policy (prefer clean cache for independent measurements)
- CI runner/runtime and measurement procedure

When testing chunk size, ingest each candidate into a dedicated namespace. Never clear or overwrite the production namespace. Record chunk size, overlap, namespace, embedding model and ingestion commit.

## Commands

From repository root (with the required environment variables configured):

```bash
# Full pipeline evaluation; writes eval/results.md
python eval/pipeline_eval.py --write-results

# CI-style stratified subset
python eval/pipeline_eval.py --subset 6

# Retriever + generator component evaluation
python eval/component_eval.py

# Chunk-size retrieval comparison (after isolated namespaces are ingested)
python eval/component_eval.py --chunk-experiment 400 800 1200 --namespace-prefix eval-YYYY-MM --output data/benchmarks/chunk-comparison.json

# Application/API evaluation (servers must be running)
python eval/application_eval.py --base-url http://127.0.0.1:8000 --web-url http://127.0.0.1:3000 --playwright
```

## Interpretation

- A CI run can be **executed** but still **fail quality thresholds**. That is a valid measurement, not an infrastructure failure.
- Never replace missing values with estimates or report a partial subset as a full-dataset result.
- Preserve every run as an immutable record. Put interventions in the improvement log and put the next measured scores in a new run file.
- Use the comparison file to compare identical metrics and clearly flag changes in dataset size, model, prompts, configuration or protocol.
