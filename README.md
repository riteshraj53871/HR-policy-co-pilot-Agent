# HR Policy Copilot

An agentic RAG assistant that answers employee HR questions from the company's own policy documents. It checks its evidence before answering, labels where each answer came from, and says so when it cannot find a reliable answer.

## How it works

```
Question
   |
[1] Route ---- greeting / out of scope ----> Direct answer
   |
[2] Retrieve from private KB (Pinecone, employee-visible chunks only)
   |
[3] Grade evidence (score gate, then LLM check)
   |-- GOOD ----------------------------------> Answer from KB   (Company policy)
   |-- WEAK, public-info question --> [4] Web search (Tavily) --> [5] Grade web
   |                                      |-- GOOD ----------------> Answer from web (External, verify with HR)
   |                                      |-- WEAK --+
   |-- WEAK, company-specific question ------------+
                                                    v
                                     [6] Rewrite query, retry (max MAX_RETRIES)
                                                    |
                                     Out of retries --> Insufficient evidence (+ knowledge gap logged)
```

Key rules:

- **Company-specific questions never go to the web.** The router decides once, up front, whether a question needs public information (for example national public holidays) or is about the company's own policy.
- **The answer type is set by the branch taken, never by the LLM.** The UI badge is therefore trustworthy.
- **Only employee-visible documents are retrievable.** Documents tagged `hr_only` (such as the HR operations runbook) are filtered out at query time.
- **Web answers always carry a disclaimer**, added in code, and cite their source URLs.
- **Only a sanitized question is ever sent to Tavily.** Emails and long ID numbers are masked, and no internal document text leaves the system.
- Every request is written to a SQLite audit log, and unanswerable questions are saved as knowledge gaps for HR.

## Tech stack

LangGraph (workflow), Hugging Face `BAAI/bge-small-en-v1.5` (embeddings, 384-d), Groq (LLMs), Pinecone (vector store), Tavily (web search), FastAPI (API), plain HTML/CSS/JS (frontend), SQLite (audit), Docker.

## Quick start (local)

Requires Python 3.12 or newer.

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows PowerShell; on macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                # Windows: copy .env.example .env
```

Edit `.env` and fill in `GROQ_API_KEY`, `PINECONE_API_KEY` and `TAVILY_API_KEY`. Check the Groq model names against your Groq console, because model availability changes. Never commit `.env`.

1. **Create the Pinecone index** (dimension 384, metric cosine). It is created automatically the first time you ingest.
2. **Add your documents** to `data/hr_documents/` (see "Document format").
3. **Ingest them:**
   ```bash
   python -m ingestion.ingest --reset
   ```
4. **Start the app:**
   ```bash
   uvicorn app.main:app --reload
   ```
5. Open http://127.0.0.1:8000

Optional smoke tests against the real services: `python -m tests.smoke_services` and `python -m tests.smoke_retrieval`.

## Run with Docker

```bash
docker compose build
docker compose up -d
docker compose ps                    # wait for "healthy"
```

The app is at http://127.0.0.1:8000. Secrets come from `.env` at runtime and are not baked into the image. The embedding model is baked in, so the container never contacts Hugging Face (rebuild the image if you change `EMBEDDING_MODEL`). The audit database lives in the `audit_data` volume.

Ingest from Docker (only when documents change):

```bash
docker compose run --rm ingest python -m ingestion.ingest --reset
```

Stop: `docker compose down` (keeps audit data) or `docker compose down -v` (also deletes it).

## Document format

Documents are Markdown files placed in `data/hr_documents/`.

- One `#` heading for the document title.
- One `##` heading per policy section. Each section becomes one retrievable chunk, so keep each section about one topic. Sections over about 250 words are split automatically.
- A document whose title contains "runbook" or "operations" is tagged `hr_only` and is never shown to employees. The rule lives in `ingestion/chunker.py` (`HR_ONLY_MARKERS`).
- `.txt`, `.pdf` and `.docx` are read too, but only Markdown headings are split into sections today.

Real HR documents are gitignored. Never commit them.

## Tests

```bash
python -m pytest -v                  # fast, no API calls, services are mocked
python -m tests.run_eval             # real-API evaluation set (about 5-10 minutes)
python -m tests.run_eval --category web --delay 3
```

`tests/eval_questions.json` holds the evaluation questions. The runner checks the path taken, key facts and invariants (web answers carry the disclaimer, no `hr_only` document is ever cited), and writes `data/eval_report.json`. Run it after changing any prompt, threshold or model. If a case fails, work out whether the system or the expectation is wrong before changing anything. Results from LLMs vary slightly between runs, so repeat a failure before trusting it.

## Where do I change X?

| I want to... | Edit |
|---|---|
| Make "good evidence" stricter or looser | `KB_SCORE_THRESHOLD` in `.env`, and the grader prompt in `app/graph/prompts.py` |
| Change how the LLM words answers or grades | `app/graph/prompts.py` |
| Change the flow (add or remove a step) | `app/graph/builder.py` and `app/graph/edges.py` |
| Add logic for a step | `app/graph/nodes.py` |
| Change retry limits or models | `.env` (`MAX_RETRIES`, `ROUTER_MODEL`, `GRADER_MODEL`, `GENERATOR_MODEL`) |
| Swap Pinecone, Groq, Tavily or the embedding model | the matching file in `app/services/` |
| Change which documents are `hr_only` | `ingestion/chunker.py` |
| Add or change an API endpoint | `app/main.py` and `app/schemas.py` |
| Change the audit tables | `app/audit.py` |
| Change the UI | `frontend/` |
| Add a test question | `tests/eval_questions.json` |

If you change `EMBEDDING_MODEL`, create a new Pinecone index with the matching dimension and re-run ingestion. Vectors from different models cannot be mixed.

## Project structure

```
app/
  main.py          FastAPI routes, serves the frontend
  config.py        All settings (env-driven)
  schemas.py       Request and response models
  audit.py         SQLite audit log, knowledge gaps, PII masking
  graph/
    state.py       Shared graph state
    nodes.py       One function per node
    edges.py       All routing decisions (pure functions)
    builder.py     Wires nodes and edges into the LangGraph
    prompts.py     All LLM prompts
  services/        Thin wrappers: embeddings, llm, vector_store, web_search
ingestion/         Offline: chunk, embed and upsert documents
frontend/          index.html, style.css, script.js
tests/             Unit tests, smoke tests, evaluation set
data/              hr_documents/ (gitignored), audit.db (gitignored)
```

Dependencies point one way: `main.py` calls `graph/`, and `graph/` calls `services/`. Services never import from the graph.

## API

| Endpoint | Purpose |
|---|---|
| `POST /api/chat` | `{question, session_id?}` returns the answer, `source_type` (`kb`, `web`, `none`, `direct`), citations and a `request_id` |
| `POST /api/feedback` | `{request_id, rating: up or down, comment?}` |
| `GET /api/health` | Liveness check |
| `GET /api/admin/gaps` | Open knowledge gaps. Needs the `X-Admin-Token` header. Disabled unless `ADMIN_TOKEN` is set. |

Generate an admin token with `python -c "import secrets; print(secrets.token_urlsafe(32))"` and put it in `.env`.

## Known limitations

- **No login.** Anyone who can reach the port can use the chat and spend API credits. The Docker port is bound to localhost on purpose. Before wider use, put it behind your company's SSO or an authenticating proxy. Role-based document visibility should be driven from that login (today the retrieval filter is fixed to `all_employees`).
- **PII masking is limited.** Emails and numbers of 6+ digits are masked in the audit log and in web queries. Names and spaced phone numbers are not. Tell employees not to paste personal details.
- **No automatic data retention.** `audit.purge_older_than(days)` exists, but nothing schedules it. Choose a retention period and run it.
- **Personal data is out of scope.** The assistant explains policy. It cannot look up an individual's leave balance or salary, and it says so.
- **Web answers are the weakest tier.** They are labelled external, cited, and carry a "validate with HR" note. Source quality varies, so review failures in the evaluation set.
- **Model availability changes.** If Groq retires a model, update the model names in `.env`.