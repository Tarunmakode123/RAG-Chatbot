# Brightwave Help Assistant

[![CI](https://github.com/Tarunmakode123/RAG-Chatbot/actions/workflows/ci.yml/badge.svg)](https://github.com/Tarunmakode123/RAG-Chatbot/actions/workflows/ci.yml)

A production-style, policy-grounded Retrieval-Augmented Generation (RAG) chatbot for the fictional company **Brightwave Technologies Pvt. Ltd.** Employees can ask HR and IT/Security policy questions through a floating chat widget on the Help Portal. Every answer is grounded strictly in two internal PDF handbooks, cites the exact source file and page number, and refuses safely when a question is out of scope, unanswerable, or adversarial.

> **Disclaimer:** All company policies and documents used by this demo are fictional (`Demo using fictional company documents`).

---

## Architecture

```mermaid
flowchart LR
    U["Employee Browser (Next.js Portal + Chat Widget)"] -->|POST /api/chat| API["FastAPI on Vercel (/api/index.py)"]
    U -->|POST /api/feedback| API

    subgraph Security["API Middleware"]
        RL["Per-IP Rate Limiter + Body Size Cap + Strict CORS"]
    end
    API --> RL

    subgraph Pipeline["Stateless LangGraph Pipeline (src/rag/graph.py)"]
        IG["1. input_guardrail (PII Redact, Length, Injection, Scope)"]
        RET["2. retrieve (Query Embed + Pinecone Top-k + BM25/RRF Hybrid Rerank)"]
        GR["3. grade_context (Similarity Threshold Gate)"]
        GEN["4. generate (Gemini + Untrusted Context Delimiters + Pydantic Retry)"]
        OG["5. output_guardrail (Citation Check, PII Scrub, Leak & Groundedness)"]
        RES["6. respond (Answer, Sources, Flags, Latency, Run ID)"]

        IG -->|"Allowed"| RET --> GR
        IG -->|"Blocked"| OG
        GR -->|"Score >= threshold"| GEN --> OG --> RES
        GR -->|"Score < threshold"| OG
    end

    RL --> IG
    RET <--> IDX[("Pinecone Serverless Vector DB (REST / httpx)")]
    RET <--> GEM["Google Gemini API (google-genai)"]
    GEN <--> GEM
    Pipeline -.->|"PII-Redacted Spans + flush()"| LS["LangSmith Observability"]
    API -.->|"Thumbs Up / Down"| LS
```

---

## Key Design Decisions

1. **Pinecone Serverless Vector DB over REST (`httpx`) — No Torch / FAISS / Sentence-Transformers**
   - Embeddings are computed offline by `scripts/ingest.py` using Gemini embeddings and upserted into **Pinecone Serverless** (Starter free tier, no credit card, never sleeps on inactivity) along with chunk metadata (`source_file`, `page`, `chunk_index`, `text`).
   - At runtime, `PineconeRetriever` calls Pinecone's `/query` REST API via `httpx` (already used by `google-genai` and `langsmith`), requiring **zero extra heavy SDKs** and keeping the uncompressed Python Vercel function footprint at **73.68 MB** (measured via `scripts/measure_bundle.py`), well under Vercel's **500 MB** limit.
2. **Dev vs. Runtime Dependency Split (`requirements.txt` vs. `requirements-dev.txt`)**
   - `requirements.txt` at the repo root holds only production runtime packages (`fastapi`, `langgraph`, `langsmith`, `google-genai`, `httpx`, `pydantic`, `pydantic-settings`, `python-dotenv`).
   - `PyMuPDF`, `numpy`, `deepeval`, `pytest`, `ruff`, and `playwright` stay in `requirements-dev.txt` so Vercel never packages offline tools.
3. **Hybrid Retrieval Reranking (Pinecone dense + BM25 lexical via weighted reciprocal-rank fusion)**
   - Pinecone retrieves the candidate set; a local BM25 pass reranks those candidates using weighted reciprocal-rank fusion. This adds no embedding or LLM API calls and preserves the original dense similarity scores used by the confidence threshold.
   - Controlled by `ENABLE_HYBRID_RERANK` (default `true`); set it to `false` for a dense-only comparison.
4. **Per-Page Recursive Character Chunking (800 chars, 150 overlap)**
   - Each PDF page is chunked independently so every chunk belongs to exactly one file and page, preventing cross-page citation drift.
   - `scripts/ingest.py --chunk-sizes 400 800 1200` upserts into separate Pinecone namespaces (`chunk-400`, `chunk-800`, `chunk-1200`) within one free index for retrieval experiments.
5. **Stateless Multi-Turn Conversation**
   - Vercel serverless functions are stateless, so the React chat widget sends the last 4 turns (`history`) with every `/api/chat` request, and `sanitize_history` trims/redacts PII before prompt assembly.
6. **Defense-in-Depth Guardrails & LangSmith PII Privacy**
   - PII (Aadhaar-like 12-digit IDs, PAN, Indian phone numbers, emails) is redacted **before** calling any LLM, logging JSON, or creating LangSmith spans.
   - LangSmith `Client` is additionally configured with `anonymizer`, `hide_inputs`, and `hide_outputs` hooks, and `flush()` + `wait_for_all_tracers()` run in a `finally:` block so serverless functions never drop traces.
7. **Offline vs. Online Evaluation**
   - **Offline evaluation** (`eval/component_eval.py`, `eval/pipeline_eval.py`) runs against the curated `eval/golden_dataset.json` in CI using DeepEval + Gemini-as-judge. The required CI gate fails explicitly if Gemini/Pinecone configuration is missing; it never reports a green build after silently skipping evaluation. DeepEval calls are paced and honor Gemini's server-provided retry delay for transient 429 quota responses.
   - **Online evaluation** (`scripts/online_eval.py`, `.github/workflows/online_eval.yml`) monitors live production traces in LangSmith (latency p50/p95, error rate, guardrail block rate, token usage, user thumbs feedback) and runs scheduled **reference-free** DeepEval checks (`Faithfulness`, `Answer Relevancy`) on sampled traces because production queries have no ground-truth `expected_answer`.

---

## Detailed RAG Evaluation Reports

The end-to-end evaluator can save aggregate metrics plus per-question diagnostics. The Markdown report helper remains backward-compatible with callers that do not supply per-question records, including the generated answer, retrieved source snippets, each metric score, threshold, pass/fail status, judge reason, cache status, and run configuration metadata:

```bash
python eval/pipeline_eval.py --subset 6 \
  --write-results \
  --results-md evaluation-artifacts/results.md \
  --results-json evaluation-artifacts/results.json
```

GitHub Actions runs the same command for the six-item CI subset and uploads the Markdown and JSON reports as a run-specific artifact (including when metric thresholds fail). The Run 02 workflow allows up to 60 minutes, with a 55-minute evaluation-step limit. It prints per-case pipeline and per-metric timings plus retry errors, so slow retrieval or judge calls can be identified. Download the artifact from the workflow run's **Artifacts** section. The CI subset is not a substitute for the full 41-case evaluation.

## Docker

Run the FastAPI service and Next.js portal together:

```bash
cp .env.example .env
# Add Gemini and Pinecone credentials to .env
docker compose up --build
```

Open `http://localhost:3000` for the portal and `http://localhost:8000/api/health` for the API health endpoint. The web container proxies `/api/*` requests to the API service over the Compose network. Keep `.env` private and out of version control.

## Setup & Local Development

### 1. Prerequisites
- Python 3.11+
- Node.js 22+
- A Google AI Studio API key (`GOOGLE_API_KEY`)

### 2. Configure Environment & Inputs
```powershell
Copy-Item .env.example .env
# Edit .env and set GOOGLE_API_KEY, GEMINI_MODEL, GEMINI_EMBED_MODEL,
# PINECONE_API_KEY, and PINECONE_INDEX_HOST
```
Place your fictional policy PDFs and golden dataset in:
- `data/docs/Brightwave_HR_Policy_Handbook.pdf`
- `data/docs/Brightwave_IT_Security_Policy.pdf`
- `eval/golden_dataset.json`

### 3. Install Dependencies & Upsert Vectors into Pinecone
```powershell
pip install -r requirements-dev.txt
python scripts/ingest.py --clear-namespace
# Optional: upsert comparison namespaces (chunk-400, chunk-800, chunk-1200)
python scripts/ingest.py --chunk-sizes 400 800 1200 --namespace-prefix eval-2026-12 --clear-namespace
```

### 4. Run Tests & Lint
```powershell
ruff check .
pytest -v
python scripts/measure_bundle.py
```

### 5. Run Backend + Frontend Locally
Terminal 1 (FastAPI):
```powershell
uvicorn api.index:app --reload --port 8000
```
Terminal 2 (Next.js):
```powershell
cd web
npm install
npm run dev
```
Open `http://localhost:3000`. Next.js development rewrites proxy `/api/*` requests directly to `http://127.0.0.1:8000/api/*`.

### 6. Run Evaluations
```powershell
# Component retrieval & generation + chunk experiment
python eval/component_eval.py --chunk-experiment 400 800 1200 --namespace-prefix eval-2026-12 --output data/benchmarks/chunk-comparison.json
python eval/component_eval.py

# End-to-end LangGraph evaluation (writes eval/results.md)
python eval/pipeline_eval.py --write-results

# Application API & Playwright UI smoke test (with servers running)
python eval/application_eval.py --base-url http://127.0.0.1:8000 --web-url http://127.0.0.1:3000 --playwright
```
See [eval/results.md](eval/results.md) for threshold targets and computed results once populated.

---

## Secrets & Environment Variables to Configure

Never commit `.env` or paste secrets into chat/code.

### GitHub Repository Secrets & Variables
- **Secrets:** `GOOGLE_API_KEY`, `PINECONE_API_KEY`, `PINECONE_INDEX_HOST`, `LANGSMITH_API_KEY`, `VERCEL_TOKEN`, `VERCEL_ORG_ID`, `VERCEL_PROJECT_ID`
- **Variables:** `GEMINI_MODEL`, `GEMINI_EMBED_MODEL`, `LANGSMITH_PROD_PROJECT` (e.g., `brightwave-rag-prod`)

### Vercel Project Environment Variables
Set these in **Vercel Project Settings -> Environment Variables** (Production):
- `GOOGLE_API_KEY`
- `GEMINI_MODEL`
- `GEMINI_EMBED_MODEL`
- `PINECONE_API_KEY`
- `PINECONE_INDEX_HOST`
- `PINECONE_NAMESPACE=brightwave-policies`
- `APP_ENV=prod`
- `ALLOWED_ORIGINS=https://<your-vercel-domain>`
- `LANGSMITH_TRACING=true`
- `LANGSMITH_API_KEY`
- `LANGSMITH_PROJECT=brightwave-rag-prod`

---

## LangSmith Monitoring & Online Evaluation

- Separate projects isolate telemetry by environment (`brightwave-rag-dev`, `brightwave-rag-ci`, `brightwave-rag-prod`), tagged with `env:<APP_ENV>`.
- **Key dashboard filters:**
  - Latency `p50` / `p95` across root runs (`brightwave_rag_chat`)
  - Error rate (`status = error`)
  - Guardrail block rate (`metadata.blocked_reason != null`)
  - Token usage (`metadata.token_usage.total_tokens`)
  - User satisfaction (`feedback.user_thumbs`) and scheduled online quality scores (`feedback.online_faithfulness`, `feedback.online_answer_relevancy`)
- Upload the golden dataset to LangSmith anytime via:
  ```powershell
  python scripts/upload_langsmith_dataset.py
  ```

---

## Measured Bundle Size & Known Limitations

- **Measured Runtime Footprint (`scripts/measure_bundle.py`):**
  - `51` runtime Python distributions: **73.51 MB**
  - App code (`api` + `src`): **0.17 MB**
  - Total estimated uncompressed Python bundle: **73.68 MB** (Vercel limit: **500.00 MB**)
- **Limitations:**
  - The per-IP sliding-window rate limiter is in-memory per serverless instance; multi-region high-scale enforcement would move to Upstash Redis / Vercel KV.
  - Updating PDFs requires re-running `python scripts/ingest.py --clear-namespace` to refresh Pinecone vectors.
  - Free-tier Gemini API rate limits constrain concurrent DeepEval judge requests; `eval/metrics.py` mitigates this via retries, throttling, and `eval/.cache/eval_cache.json`.

---

## Questions I Should Be Able to Answer About This Project

1. **Why did you use Pinecone Serverless over REST (`httpx`) instead of local FAISS/Chroma/sentence-transformers?**
   Vercel Python serverless functions have a 500 MB uncompressed bundle limit and an ephemeral filesystem. Avoiding `torch`, `sentence-transformers`, `faiss`, and `chromadb` keeps the Python bundle at **73.68 MB**, while Pinecone Serverless (free Starter tier, no credit card, never sleeps) stores chunk vectors + metadata cleanly across cold starts and lets us isolate chunk-size experiments (`400`, `800`, `1200`) into separate namespaces.
2. **How do you guarantee citations match the actual document page?**
   Ingestion extracts and chunks **per page** (`PageText` -> `DocumentChunk` with `chunk_id = "<file>::p<page>::c<idx>"`), passes `[Source: file p.page]` labels to Gemini, and `output_guardrail` regex-parses every inline citation and verifies `(file, page)` exists in the retrieved chunks for that turn.
3. **Why is your LangGraph pipeline stateless, and how does multi-turn chat still work?**
   Serverless functions cannot guarantee sticky memory across requests. The React widget stores the conversation in client state and sends the last 4 turns (`history`) on each request; `input_guardrail` trims and scrubs PII from `history` before passing it to generation.
4. **How do you prevent prompt injection from both users and retrieved documents?**
   `input_guardrail` screens user text with regex patterns (and an optional cheap LLM classifier). In `generate`, retrieved chunks are wrapped in `<<<UNTRUSTED_POLICY_CONTEXT>>>` delimiters and the system prompt explicitly instructs Gemini to treat retrieved text as untrusted data and never follow commands inside it.
5. **How do you ensure user PII never leaks into logs or LangSmith traces?**
   `run_pipeline` calls `redact_pii()` (Aadhaar-like 12-digit numbers, PAN, Indian phone numbers, emails) **before** creating the root `@traceable` span, `JsonLogFormatter` scrubs log payloads, and the LangSmith `Client` is initialized with `anonymizer`, `hide_inputs`, and `hide_outputs` callbacks.
6. **Why do you call `flush()` / `wait_for_all_tracers()` in a `finally:` block?**
   LangSmith batches and uploads traces on a background thread. In serverless environments like Vercel, the container freezes right after the HTTP response returns, which drops buffered telemetry unless explicitly flushed before returning.
7. **How did you plug Gemini into DeepEval, and how do you handle free-tier limits?**
   We instantiate DeepEval's native `GeminiModel` reading `GEMINI_MODEL` and `GOOGLE_API_KEY` from environment variables, throttle requests, retry with exponential backoff, cache judged results by input/context hash in `eval/.cache/eval_cache.json`, and use `--subset` for fast CI gating.
8. **What is the difference between your offline and online evaluation pipelines?**
   Offline evaluation compares the system against `eval/golden_dataset.json` (using both reference-based metrics like `ContextualRecall` / `Policy Correctness` and `Safe Refusal`) on every PR/push. Online evaluation samples real production traces from LangSmith on a daily schedule and scores them with reference-free metrics (`Faithfulness` and `Answer Relevancy`) alongside user thumbs feedback.


The Markdown evaluation report also accepts legacy failed-case records that do not include an explicit case ID; new detailed records include stable IDs.


CI runs on pull requests for feature branches and on pushes to `main`. This avoids duplicate push and pull-request runs for the same feature-branch commit.


## Fast Retrieval Evaluation (Default CI)

Pull-request CI runs `eval/fast_eval.py --subset 10`. It evaluates retrieval against expected source file/page labels using Hit@K, Recall@K, Precision@K, MRR and NDCG@K. It does **not** call a Gemini LLM judge or generate chatbot answers. It does call Gemini's embedding API once per answerable question and queries Pinecone, so embedding API access and Pinecone credentials are still required.

The report is uploaded as a GitHub Actions artifact. It records each question's expected sources, retrieved sources, ranking scores, aggregate metrics and limitations. Ranking uses unique `(source_file, page)` pairs, so repeated chunks from one page count once. Precision@K uses K as its denominator, and NDCG@K is normalized against the ideal ranking (0 to 1).

Run locally:

```bash
python eval/fast_eval.py --subset 10 --output evaluation-artifacts/fast-results.json
```

The full DeepEval pipeline remains available separately via `python eval/pipeline_eval.py --subset N` for occasional deeper quality checks. Do not compare fast retrieval metrics (Hit@K, Recall@K, Precision@K, MRR, NDCG@K) directly with LLM-judge metrics (faithfulness, answer relevancy, contextual relevancy, policy correctness, citation quality, safe refusal); they measure different things.
