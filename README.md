# TicketPilot — Support Ticket Triage Agent (Weeks 1–4 Complete)

**SkillMe AI Engineer Internship — Full 4-Week Milestone Repository**  
**GitHub Repository:** [https://github.com/Venkatas987/ticketpilot-week1-tool-calling-llm](https://github.com/Venkatas987/ticketpilot-week1-tool-calling-llm)

TicketPilot is an end-to-end AI support ticket triage system built with **Python**, **Google Gemini API (`google-genai 3.0.0`)**, **RAG (`gemini-embedding-001` + cosine similarity + SHA-256 JSON cache)**, **FastAPI**, **automated ground-truth evaluation**, and **safety guardrails**.

> **Disclaimer:** All order records, tickets, and policy files are fictional demonstration data. There are no real customer orders, live shipping integrations, or production deployments in this project.

---

## 4-Week Milestone Overview

| Week | Milestone | Key Deliverables | Status |
|---|---|---|---|
| **Week 1** | First Tool-Calling LLM Call | `main.py`, `lookup_order_status()`, `config.py`, `--self-test` (`13/13`) | Complete |
| **Week 2** | Multi-Tool Triage Agent | `tickets.json` (12 tickets), `classify_ticket_category`, `check_refund_eligibility`, `escalate_to_human`, `max_rounds=5` safety cap, tie-break fix | Complete |
| **Week 3** | RAG for Policy-Grounded Replies | 5 policy `.txt` docs, `rag.py` (`chunk_text`, SHA-256 JSON cache, cosine similarity, `search_policy_docs`), `top_k=1` vs `top_k=3` sensitivity | Complete |
| **Week 4** | API, Evals & Guardrails | `api.py` (`GET /health`, `POST /triage`, `POST /triage/batch`), JSONL logging, `eval_tickets.json` (12 tickets), `evaluate.py` (`12/12 = 100.0%`), zero-tool guardrail | Complete |

---

## Architecture

```mermaid
flowchart TD
    A["Ticket (CLI / POST /triage / /triage/batch)"] --> B["Pydantic Validation & Secret-Safe Config"]
    B --> C["triage_ticket() — Multi-Round Gemini Loop (max_rounds=5)"]
    C --> D["classify_ticket_category"]
    C --> E["lookup_order_status"]
    C --> F["check_refund_eligibility"]
    C --> G["search_policy_docs (RAG + SHA-256 Cache)"]
    C --> H["escalate_to_human"]
    D & E & F & G & H --> I["Guardrails: Low Confidence / Policy-Without-RAG"]
    I --> J["JSON Response + [chunk_id] Citations + JSONL Log"]
```

---

## Project Structure

```text
ticketpilot-week1/
├── main.py                      # Week 1 tool-calling demo + --self-test (13/13)
├── tools.py                     # 6 fake orders, classifier, refund check & escalation
├── config.py                    # load_dotenv(override=False), secret-safe validation
├── tickets.json                 # 12 fictional support tickets (Week 2/3 batch)
├── triage_agent.py              # Shared multi-tool + RAG + guardrail agent engine
├── rag.py                       # chunk_text, cached Gemini embeddings & cosine retrieval
├── api.py                       # FastAPI wrapper (/health, /triage, /triage/batch)
├── eval_tickets.json            # 12 ground-truth evaluation tickets (Week 4)
├── evaluate.py                  # Automated eval suite + API & guardrail checks
├── policies/                    # 5 concrete fictional policy .txt documents
│   ├── refund_policy.txt
│   ├── shipping_policy.txt
│   ├── escalation_policy.txt
│   ├── warranty_and_returns.txt
│   └── billing_and_disputes.txt
├── .env.example                 # Safe placeholder template
├── .gitignore                   # Excludes .env, logs/, *.jsonl, cache & __pycache__
├── requirements.txt             # google-genai, dotenv, numpy, fastapi, uvicorn, pydantic, httpx
├── README.md
└── docs/screenshots/            # 11 verbatim evidence PNGs (Weeks 1–4)
```

---

## Setup & Configuration

```bash
git clone https://github.com/Venkatas987/ticketpilot-week1-tool-calling-llm.git
cd ticketpilot-week1-tool-calling-llm
python -m venv .venv
.venv\Scripts\Activate.ps1   # Windows PowerShell
pip install -r requirements.txt
```

Set `GEMINI_API_KEY` in your environment **or** copy `.env.example` to `.env` and replace `paste_your_gemini_api_key_here`. (`config.py` uses `load_dotenv(override=False)`, so existing system env vars are never overwritten.)

---

## How to Run Each Week

### Week 1 — Single-Tool Calling & Self-Tests
```bash
python main.py --self-test                 # 13/13 offline & secret-safe checks
python main.py                             # 4 live Gemini queries
python main.py "Where is my order A123?"
```

### Week 2 — Multi-Tool Triage Agent
```bash
python triage_agent.py --test-cap          # Verifies max_rounds=5 safety cap halts & escalates
python triage_agent.py --test-prompt-fix   # Demonstrates bug > billing tie-break fix
python triage_agent.py --week2             # 12-ticket live batch without RAG
```

### Week 3 — Policy RAG & Sensitivity Check
```bash
python rag.py                              # Builds/reuses SHA-256 embedding cache + top_k=1 vs 3
python triage_agent.py --week3             # 12-ticket live batch with cited policy chunks
```

### Week 4 — FastAPI Server & Evaluation Suite
```bash
uvicorn api:app --reload                   # Serves GET /health, POST /triage, POST /triage/batch
python evaluate.py                         # 12-ticket eval + API 422 + guardrail + live POST /triage
```

---

## Verified Results

### Week 1
- Offline self-tests: **`13 passed, 0 failed`**
- Live Gemini tests: **`4/4 passed`** (`A123`, `B456`, `XYZ999` → honest `"Order not found"`, `"Hello, how are you?"` → no tool call)

### Week 2
- Batch run (`--week2`): **`12 tickets | 12 multi-tool | 0 used RAG | 6 escalated | ESCALATION_LOG=6`**
- Safety cap (`--test-cap`): **`[PASS]`** stopped looping model at round `5` with `[SAFETY CAP WARNING]` and escalated.
- Tie-break fix (`--test-prompt-fix`): `"Checkout crashes with HTTP 500 during payment..."` correctly classified as **`bug`** (`high` confidence) instead of `billing`.

### Week 3
- Embedding cache (`rag.py` with `gemini-embedding-001`, 3072-dim vectors):
  - Cold run: `{'cache_hits': 0, 'api_embeds': 21, 'total_chunks': 21}`
  - Second run: **`{'cache_hits': 21, 'api_embeds': 0, 'total_chunks': 21}`** (zero re-embedding)
  - After refund chunk-split fix: `{'cache_hits': 19, 'api_embeds': 7, 'total_chunks': 26}` → next run **`{'cache_hits': 26, 'api_embeds': 0, 'total_chunks': 26}`**
- Batch run (`--week3`): **`12 tickets | 12 multi-tool | 9 used RAG | 7 escalated`**
- Honest uncertainty verified on `TKT-011` (student discounts / crypto refunds): Round 1 RAG → Round 2 `escalate_to_human`.

### Week 4 — Genuine Before → After Evaluation Improvement
- **Initial `evaluate.py` run (before fixes):**
  - `EVAL-03` & `EVAL-08` mislabeled `shipping` instead of `billing` (refund/cancel on delayed/processing orders).
  - `EVAL-07` missed `refund_policy.txt` (merged 5 sections into one chunk >220 words diluted cosine similarity) and falsely escalated.
  - `EVAL-10..12` hit Gemini free-tier `429 RESOURCE_EXHAUSTED` (15 RPM).
- **Fixes applied:**
  1. Per-section focused chunking in `rag.py`.
  2. Explicit category tie-break rule in `SYSTEM_PROMPT_WEEK3`.
  3. HTTP `429` retry-with-backoff in `triage_agent.py` + 6s pacing in `evaluate.py`.
- **Re-run after fixes (`python evaluate.py`, exit code `0`):**
  - **`EVAL ACCURACY: 12/12 (100.0%) | API=True | GUARDRAIL=True`**
  - `GET /health` → `200`, empty `POST /triage` → `422`
  - Zero-tool policy guardrail → `guardrail=True, escalated=True`
  - Live `POST /triage` → **`HTTP 200`**
  - Live `POST /triage/batch` (stretch goal) → **`HTTP 200 | count=2 | total_ms=24215.3`**

---

## Known Limitations

- Orders, tickets, and policies are synthetic local fixtures (no live SQL/CRM database).
- Gemini free tier caps requests at 15 RPM; production deployments should use paid tier quotas and async task queues.
- Request logging writes locally to `logs/triage_log.jsonl` (excluded by `.gitignore`).

---

## Evidence Screenshots (Weeks 1–4)

### Week 1 — Single-Tool Function Calling
![W1 Project Structure](docs/screenshots/01-project-structure.png)
![W1 Gemini Tool Calling](docs/screenshots/02-gemini-tool-calling.png)
![W1 Python Tool Execution](docs/screenshots/03-python-tool-execution.png)
![W1 Unknown Order Handling](docs/screenshots/04-unknown-order-handling.png)
![W1 No Unnecessary Tool Call](docs/screenshots/05-no-unnecessary-tool-call.png)

### Week 2 — Multi-Tool Triage Agent
![W2 Multi-Tool Triage](docs/screenshots/week2-01-multi-tool-triage.png)
![W2 Safety Cap and Fix](docs/screenshots/week2-02-safety-cap-and-fix.png)

### Week 3 — RAG Policy Grounding
![W3 RAG Cache and Sensitivity](docs/screenshots/week3-01-rag-cache-and-sensitivity.png)
![W3 Policy Grounded Replies](docs/screenshots/week3-02-policy-grounded-replies.png)

### Week 4 — FastAPI, Evals & Guardrails
![W4 Eval Before After](docs/screenshots/week4-01-eval-before-after.png)
![W4 API and Guardrails](docs/screenshots/week4-02-api-and-guardrails.png)

---

## Security Practices

- API keys loaded via `load_dotenv(override=False)`; never printed or hardcoded.
- `.env`, `logs/`, `*.jsonl`, `policy_embeddings_cache.json`, and `__pycache__/` excluded by `.gitignore`.
- `format_safe_error()` strips secrets and raw stack traces from API responses and logs.
