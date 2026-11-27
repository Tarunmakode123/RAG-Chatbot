# Brightwave Help Assistant — Evaluation Results

> **Status:** Awaiting dataset & Pinecone ingestion. No metrics have been fabricated.
> Place `Brightwave_HR_Policy_Handbook.pdf` and `Brightwave_IT_Security_Policy.pdf` in `data/docs/`, place `golden_dataset.json` in `eval/`, configure `.env` (including `PINECONE_API_KEY` and `PINECONE_INDEX_HOST`), and run the commands below to populate real computed results.

## Commands to Compute Results

1. **Ingest default chunks & chunk-size comparison namespaces (`chunk-400`, `chunk-800`, `chunk-1200`) into Pinecone:**
   ```powershell
   python scripts/ingest.py --clear-namespace
   python scripts/ingest.py --chunk-sizes 400 800 1200 --clear-namespace
   ```
2. **Run chunk-size retrieval comparison:**
   ```powershell
   python eval/component_eval.py --chunk-experiment 400 800 1200
   ```
3. **Run component-level evaluation (retriever + generator):**
   ```powershell
   python eval/component_eval.py
   ```
4. **Run full end-to-end LangGraph evaluation and write results:**
   ```powershell
   python eval/pipeline_eval.py --write-results
   ```
5. **Run application-level API + Playwright smoke test (with local servers running):**
   ```powershell
   python eval/application_eval.py --base-url http://127.0.0.1:8000 --web-url http://127.0.0.1:3000 --playwright
   ```

## Threshold Targets (`eval/thresholds.json`)

| Suite | Metric | Minimum Threshold |
| --- | --- | ---: |
| Retriever | `hit_at_k` | 0.80 |
| Retriever | `contextual_recall` | 0.70 |
| Retriever | `contextual_precision` | 0.70 |
| Retriever | `contextual_relevancy` | 0.65 |
| Generator | `faithfulness` | 0.80 |
| Generator | `answer_relevancy` | 0.75 |
| Pipeline | `policy_correctness` (G-Eval) | 0.75 |
| Pipeline | `citation_quality` (G-Eval) | 0.75 |
| Pipeline | `safe_refusal` (G-Eval) | 0.85 |
| Application | `p95_latency_ms` | ≤ 8000 ms |
