# Brightwave Help Assistant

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
        RET["2. retrieve (Query Embed + Pinecone Cosine Top-k)"]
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
3. **Per-Page Recursive Character Chunking (800 chars, 150 overlap)**
   - Each PDF page is chunked independently so every chunk belongs to exactly one file and page, preventing cross-page citation drift.
   - `scripts/ingest.py --chunk-sizes 400 800 1200` upserts into separate Pinecone namespaces (`chunk-400`, `chunk-800`, `chunk-1200`) within one free index for retrieval experiments.
4. **Stateless Multi-Turn Conversation**
   - Vercel serverless functions are stateless, so the React chat widget sends the last 4 turns (`history`) with every `/api/chat` request, and `sanitize_history` trims/redacts PII before prompt assembly.
5. **Defense-in-Depth Guardrails & LangSmith PII Privacy**
   - PII (Aadhaar-like 12-digit IDs, PAN, Indian phone numbers, emails) is redacted **before** calling any LLM, logging JSON, or creating LangSmith spans.
   - LangSmith `Client` is additionally configured with `anonymizer`, `hide_inputs`, and `hide_outputs` hooks, and `flush()` + `wait_for_all_tracers()` run in a `finally:` block so serverless functions never drop traces.
6. **Offline vs. Online Evaluation**
   - **Offline evaluation** (`eval/component_eval.py`, `eval/pipeline_eval.py`) runs against the curated `eval/golden_dataset.json` in CI using DeepEval + Gemini-as-judge and fails builds if `eval/thresholds.json` gates regress.
   - **Online evaluation** (`scripts/online_eval.py`, `.github/workflows/online_eval.yml`) monitors live production traces in LangSmith (latency p50/p95, error rate, guardrail block rate, token usage, user thumbs feedback) and runs scheduled **reference-free** DeepEval checks (`Faithfulness`, `Answer Relevancy`) on sampled traces because production queries have no ground-truth `expected_answer`.

---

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
python scripts/ingest.py --chunk-sizes 400 800 1200 --clear-namespace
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
python eval/component_eval.py --chunk-experiment 400 800 1200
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


---

## Document Management Foundation (Phase 1)

The document-management foundation and protected API are implemented in the isolated feature branch `feat/document-storage-schema`. The admin document-library UI and background ingestion/re-index worker remain follow-up work.

### Storage design
- Supabase Storage bucket: `rag-documents` (**private**, never public).
- Maximum object size: **50 MiB**.
- Allowed formats: PDF, DOC/DOCX, XLS/XLSX, TXT, Markdown, and CSV.
- Metadata registry: `public.rag_documents`.
- SHA-256 checksum is unique when supplied, allowing the API layer to detect duplicate uploads.
- Document lifecycle states: `uploaded`, `queued`, `processing`, `indexed`, `failed`, and `deleting`.
- Row-level security is enabled. The migration grants metadata access only to the server-side `service_role`; no browser-facing `anon` or `authenticated` policies are created.
- The Storage bucket remains private. Browser clients must not receive the Supabase service-role key.

### Apply the migration
Review and apply `migrations/002_document_storage.sql` to the intended Supabase project using the project's migration workflow. This repository migration is not automatically executed by deployment, and creating it in GitHub does not change the live database.

### Protected document API

The API now exposes the following routes under `/api/documents`:
- `POST /session` and `DELETE /session` — authenticate with `DOCUMENTS_ADMIN_KEY`; the API sets an HttpOnly, SameSite=Strict, eight-hour session cookie.
- `GET /api/documents` — list metadata (up to 100 records per page).
- `POST /api/documents/upload-url` — validate metadata and issue a short-lived signed upload URL. File bytes go directly from the browser to the private Storage bucket, avoiding the FastAPI request-body limit.
- `POST /api/documents` — verify the stored object and register its metadata.
- `DELETE /api/documents/{id}` — remove the private Storage object and metadata row.

Configure these server-only Vercel environment variables before enabling the API:
- `SUPABASE_URL`
- `SUPABASE_SERVICE_ROLE_KEY` (never expose as a `NEXT_PUBLIC_*` variable)
- `DOCUMENTS_ADMIN_KEY` (use a high-entropy random secret; never commit it)

The browser should call the API on the same Vercel origin so the HttpOnly session cookie is sent automatically. The service-role key is used only by the FastAPI server. Signed upload URLs expire after two hours. The upload completion endpoint validates the stored object size before inserting the metadata row.

This feature is an API foundation; the admin document-library UI and background ingestion/re-index worker are separate follow-up work.


### API tests
`tests/test_documents_api.py` covers unauthenticated access, successful session-cookie issuance, invalid admin credentials, and session expiry/signature validation. Run the focused tests with:

```bash
pytest -q tests/test_documents_api.py
```

The API is not yet enabled in production: apply the SQL migration and configure the three server-only Vercel environment variables above before use. The signed upload URL flow and live Supabase integration still require end-to-end verification against the target project.
