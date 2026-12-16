<<<<<<< HEAD
<div align="center">

# 🧠 Agentic RAG Assistant

**Ask questions about your PDFs and get answers that check themselves.**

A LangGraph agent that routes, retrieves, grades, rewrites, falls back to the web, and verifies its own
answers for hallucinations before replying. Served as a streaming FastAPI service and evaluated with RAGAS.

[![CI](https://github.com/Snehyadav007/agentic-rag-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/Snehyadav007/agentic-rag-assistant/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C)
![LangChain](https://img.shields.io/badge/LangChain-LLM%20apps-1C3C3C)
![FastAPI](https://img.shields.io/badge/FastAPI-streaming%20API-009688?logo=fastapi&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-ready-2496ED?logo=docker&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)

[How it works](#-how-it-works) •
[Quickstart](#-quickstart) •
[API](#-api-reference) •
[Evaluation](#-evaluation) •
[Design decisions](#-design-decisions)

</div>

---

## 💡 Why this project

A basic RAG pipeline retrieves the top-k chunks and hopes the LLM answers well. It fails quietly:
it retrieves irrelevant chunks, misses because of wording, or makes up an answer that sounds confident.

This assistant treats answering as a **controlled loop** instead of a single shot. It combines two published
patterns:

- **Adaptive RAG:** route each question to the right source (your documents or the web).
- **Corrective RAG / Self-RAG:** grade what was retrieved and what was generated, and repair the pipeline
  when either check fails.

Every answer comes back with its **sources**, the **path the agent took**, and whether it passed the
**groundedness** and **usefulness** checks.

## ✨ Features

| | |
|---|---|
| 🔀 **Adaptive routing** | An LLM router sends each question to your vector store or to web search. |
| 🧹 **Relevance grading** | Irrelevant chunks are dropped before they can mislead the answer. |
| ✍️ **Query rewriting** | Weak queries are rewritten and retried automatically. |
| 🌐 **Web fallback** | If your documents have nothing relevant, Tavily web search fills the gap. This is optional. |
| 🛡️ **Hallucination check** | An answer that isn't supported by the context is regenerated. |
| 🎯 **Answer check** | A grounded answer that doesn't actually address the question triggers a rewrite. |
| 📄 **PDF ingestion** | Page-aware parsing and chunking, with stable chunk IDs so re-uploads never duplicate data. |
| ⚡ **Streaming API** | Async FastAPI with Server-Sent Events, which streams each agent step as it happens. |
| 🗄️ **Caching** | Redis (or in-memory) cache of verified answers, cleared automatically when documents change. |
| 🔭 **Observability** | One-line LangSmith tracing of every node, prompt and token. |
| 📊 **Evaluation** | RAGAS harness to compare chunking and retrieval settings on faithfulness and precision. |
| ✅ **Tested** | 25 pytest tests with mocked LLMs, run with lint checks in GitHub Actions. No API keys needed. |

## 🔍 How it works

```mermaid
flowchart TD
    Q([Question]) --> R{route_question}
    R -- vectorstore --> RET[retrieve top-k chunks]
    R -- web_search --> WEB[web_search]
    RET --> G{grade_documents}
    G -- relevant chunks found --> GEN[generate answer]
    G -- nothing relevant, rewrites left --> TQ[transform_query]
    G -- nothing relevant, no rewrites left --> WEB
    TQ --> RET
    WEB --> GEN
    GEN --> CHK{grounded? useful?}
    CHK -- both yes --> A([Answer + sources])
    CHK -- not grounded, retries left --> GEN
    CHK -- grounded but not useful --> TQ
    CHK -- limits reached --> A
```

| Step | What happens |
|---|---|
| `route_question` | The LLM returns `{"datasource": "vectorstore" \| "web_search"}`. |
| `retrieve` | Similarity search over the Chroma index of your PDFs. |
| `grade_documents` | An LLM grader keeps only chunks relevant to the question. |
| `transform_query` | Rewrites the question into a better search query, then retrieves again. |
| `web_search` | Tavily search results become extra context. |
| `generate` | Answers only from the kept context, with citations like `[attention.pdf p.5]`. |
| groundedness check | Is every claim supported by the context? If not, regenerate. |
| usefulness check | Does the answer resolve the question? If not, rewrite the query and retry. |

`MAX_REWRITES` and `MAX_GENERATIONS` cap every loop, so the agent **always terminates**.

### Request lifecycle

```mermaid
sequenceDiagram
    participant U as Client
    participant API as FastAPI
    participant C as Cache
    participant G as LangGraph agent
    participant V as Chroma
    participant L as LLM
    U->>API: POST /ask/stream (question)
    API->>C: lookup
    alt answer cached
        C-->>API: verified answer
    else not cached
        API->>G: astream(question)
        G->>L: route question
        G->>V: retrieve top-k chunks
        G->>L: grade chunks, generate, check answer
        G-->>API: one event per step
        API-->>U: SSE: step events
        API->>C: store answer (only if grounded)
    end
    API-->>U: SSE: final answer + sources
```

## 🧰 Tech stack

| Layer | Tools |
|---|---|
| Agent orchestration | LangGraph, LangChain |
| LLM and embeddings | OpenAI (`gpt-4o-mini`, `text-embedding-3-small`), configurable |
| Vector store | Chroma (persistent) |
| Web search | Tavily (optional) |
| API | FastAPI, Uvicorn, Pydantic, Server-Sent Events |
| Caching | Redis, with in-memory fallback |
| Evaluation and tracing | RAGAS, LangSmith |
| Quality | pytest, Ruff, GitHub Actions |
| Deployment | Docker, Docker Compose |

## 🚀 Quickstart

**Prerequisites:** Python 3.11 or 3.12 and an OpenAI API key. Docker is optional.

### 1. Install

```bash
git clone https://github.com/Snehyadav007/agentic-rag-assistant.git
cd agentic-rag-assistant
python -m venv .venv
```

```bash
# Windows (PowerShell)
.venv\Scripts\activate
copy .env.example .env

# macOS / Linux
source .venv/bin/activate
cp .env.example .env
```

```bash
pip install -r requirements.txt -r requirements-dev.txt
```

Open `.env` and set `OPENAI_API_KEY=sk-...`. Run every command from the project folder.

### 2. Check that everything works (free, no API calls)

```bash
pytest -q          # 25 passed
```

### 3. Add a document and ask questions

```bash
curl -L -o data/attention.pdf https://arxiv.org/pdf/1706.03762    # Windows: curl.exe ...
python scripts/ask.py --ingest data/attention.pdf
python scripts/ask.py "How many attention heads does the base model use?"
```

The CLI prints each step the agent takes, then the answer with its sources and checks:

```text
  -> route_question   route:vectorstore
  -> retrieve         retrieve:4
  -> grade_documents  grade:2_relevant
  -> generate         generate:grounded=True,useful=True
```

### 4. Run the API

```bash
uvicorn app.api:app --reload
```

Open **http://localhost:8000/docs** for interactive docs, where you can upload a PDF and ask questions
from the browser.

**Or with Docker** (API + Redis cache):

```bash
docker compose up --build
```

## 📡 API reference

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness check |
| `POST` | `/ingest` | Upload a PDF (multipart `file`) to index it |
| `POST` | `/ask` | Ask a question; returns the answer, sources and agent trace |
| `POST` | `/ask/stream` | The same, streamed as Server-Sent Events: `step` events, then `answer` |

```bash
curl -F "file=@data/attention.pdf" http://localhost:8000/ingest

curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
     -d '{"question": "Which optimizer was used to train the Transformer?"}'

curl -N -X POST http://localhost:8000/ask/stream -H "Content-Type: application/json" \
     -d '{"question": "What dropout rate did the base model use?"}'
```

<details>
<summary>Response shape</summary>

```json
{
  "answer": "The model was trained with the Adam optimizer ... [attention.pdf p.7]",
  "sources": [{ "source": "attention.pdf", "page": 7 }],
  "route": "vectorstore",
  "grounded": true,
  "useful": true,
  "steps": ["route:vectorstore", "retrieve:4", "grade:3_relevant", "generate:grounded=True,useful=True"],
  "cached": false
}
```

</details>

## ⚙️ Configuration

Every setting can be set in `.env` or as an environment variable.

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | — | **Required.** OpenAI key |
| `LLM_MODEL` | `gpt-4o-mini` | Chat model for routing, grading and generation |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `TAVILY_API_KEY` | empty | Enables the web-search fallback |
| `LANGSMITH_TRACING` / `LANGSMITH_API_KEY` | `false` / empty | Trace every run in LangSmith |
| `REDIS_URL` | empty | Redis cache; the in-memory cache is used when empty |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `1000` / `150` | Chunking |
| `TOP_K` | `4` | Chunks retrieved per query |
| `MAX_REWRITES` / `MAX_GENERATIONS` | `2` / `2` | Self-correction limits |
| `CHROMA_DIR` | `.chroma` | Where the index is stored |

## 📊 Evaluation

`eval/run_ragas.py` compares chunking and retrieval settings end to end:

1. It builds a fresh index for each configuration (`chunk_size:overlap:top_k`).
2. It runs every question through the **full agent**, not just the retriever.
3. It scores the results with **RAGAS**:
   - **Faithfulness:** is the answer supported by the retrieved context?
   - **Answer relevancy:** does the answer address the question?
   - **Context precision:** did retrieval surface the right chunks, measured against a reference answer?

```bash
cp eval/questions.example.jsonl eval/questions.jsonl     # Windows: copy ...
python eval/run_ragas.py --configs 500:50:3 1000:150:4 1500:200:6
```

The example questions cover the Transformer paper. Write your own question/reference pairs for your
documents.

### Results

<!-- Run the evaluation, then paste the table from eval/results.md here. -->

## 🧪 Testing

```bash
pytest -q                          # unit and integration tests, LLMs mocked
ruff check . && ruff format --check .
python eval/run_ragas.py --dry-run # checks the evaluation pipeline without API calls
```

The tests cover:
- **Every path through the graph:** routing, rewrite-then-web fallback, regeneration after a failed
  groundedness check, rewrite after an unhelpful answer, and guaranteed termination.
- **LLM output handling:** JSON parsing, including code-fenced JSON, and safe defaults for malformed
  output.
- **A full agent run** with a mocked chat model.
- **Ingestion:** PDF parsing, chunking and de-duplicated upserts.
- **API:** caching, SSE streaming, upload validation, and sync/async parity.

## 🗂️ Project structure

```text
agentic-rag-assistant/
├── app/
│   ├── graph.py        # LangGraph agent: state, nodes, conditional edges, loop limits
│   ├── components.py   # LLM router, graders, rewriter, generator, web search
│   ├── ingest.py       # PDF → pages → chunks → Chroma (stable IDs)
│   ├── service.py      # wiring from settings, caching, sync/async/streaming runs
│   ├── api.py          # FastAPI endpoints
│   ├── cache.py        # Redis or in-memory TTL cache
│   └── config.py       # settings from environment / .env
├── eval/run_ragas.py   # RAGAS comparison of chunking/retrieval configs
├── scripts/ask.py      # command-line demo
├── tests/              # pytest suite (no API keys needed)
├── Dockerfile, docker-compose.yml
└── .github/workflows/ci.yml
```

## 🧭 Design decisions

- **Components are injected into the graph.** `graph.py` holds only decision logic and knows nothing
  about OpenAI. That makes every path testable with plain Python stubs, and models swap in one place.
- **Graders fail safe in different directions.** If a grader returns malformed output, a chunk is
  *kept*, because dropping good context is worse. Groundedness and usefulness *fail*, because the agent
  should never trust an answer it couldn't verify.
- **Hard loop limits.** Self-correction is useful until it becomes an infinite loop. The limits bound
  the cost and latency of every question.
- **Only verified answers are cached**, and the cache is cleared on ingestion, so a cached answer never
  goes stale relative to the index.
- **Stable chunk IDs** (a hash of source, page and text) make ingestion idempotent.

## 🛣️ Roadmap

- [ ] Hybrid search (BM25 + vectors) with reciprocal rank fusion
- [ ] Cross-encoder re-ranking of retrieved chunks
- [ ] Table-aware PDF parsing
- [ ] Per-user collections and authentication
- [ ] Simple chat UI

## 🩺 Troubleshooting

| Problem | Fix |
|---|---|
| `OPENAI_API_KEY` error | Run commands from the project folder, and check that `.env` is saved. |
| `No extractable text found` | The PDF is a scanned image; use a text-based PDF. |
| Install errors on Windows | Use Python 3.11 or 3.12. |
| Start over with a clean index | Delete the `.chroma` folder. |

## 👤 Author

**Sneh Yadav** · [LinkedIn](https://www.linkedin.com/in/snehyadav/) · [GitHub](https://github.com/Snehyadav007)

## 📄 License

[MIT](LICENSE)
=======
# agentic-rag-assistant
>>>>>>> 898e26132d61dc55291c4f46338c572476dee0ba
