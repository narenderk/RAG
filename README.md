# Local Document RAG Pipeline

A production-ready local Retrieval-Augmented Generation (RAG) pipeline built with **LangChain**, **Ollama**, and a persistent **ChromaDB** vector store. Optimized for **16 GB Apple Silicon Macs**, featuring incremental SHA-256 indexing across multiple document formats, a CLI chat tool, a FastAPI REST server, and a Streamlit web UI with live model switching.

## About the Project

### What It Does
1. **Collects / accepts documents** — `.pdf`, `.docx`, `.pptx`, `.txt`, and `.csv` stored in `pdfs/` (plus `crawl_to_pdf.py` to fetch web pages and save them as PDFs).
2. **Incrementally indexes them** into a local ChromaDB database (`chroma_db/`) using SHA-256 content hashes so unchanged files are skipped, modified files are replaced, and deleted files are cleaned up.
3. **Answers questions** from those documents via **3 interfaces** sharing the same core RAG module (`rag_core.py`): a terminal CLI (`ask.py`), a FastAPI REST API (`api.py`), and a Streamlit web UI (`app.py`).

### High-Level Flow

```text
pdfs/ (PDF, DOCX, PPTX, TXT, CSV)
   │
   ▼  ingest.py (SHA-256 dedup + chunking: 1000 chars / 150 overlap)
chroma_db/  (local vector store using qwen3-embedding:0.6b, num_ctx=2048)
   │
   ▼  rag_core.py (top k=4 similarity retrieval + LCEL prompt/chain)
Ollama Chat Model (gemma4:12b [8192 ctx]  or  phi4-mini:latest [16384 ctx])
   │
   ▼
ask.py (CLI)  |  api.py (FastAPI)  |  app.py (Streamlit UI)
```

### Notable Design Features
- **Memory-safe model switching:** Uses `keep_alive="2m"` and explicitly unloads the previous model (`keep_alive=0` via Ollama's `/api/generate`) when toggling between `gemma4:12b` (higher accuracy, `num_ctx=8192`) and `phi4-mini:latest` (faster / lower RAM, `num_ctx=16384`).
- **Two answer modes:**
  - `strict` *(default)*: answers only from retrieved document chunks, responding `"I don't have enough information in the documents."` when missing.
  - `hybrid`: prioritizes retrieved documents first and falls back to general knowledge when missing, clearly noting what goes beyond the uploaded documents.

## Project Structure

```text
.
├── pdfs/               # Org-isolated document folders (pdfs/<org_id>/)
├── chroma_db/          # Local persistent ChromaDB (collection org_<org_id> per org)
├── data/               # SQLite master config DB (master_config.db)
├── tenant_db.py        # SQLite CRUD store for multi-tenant organization configs
├── requirements.txt    # Python dependencies
├── rag_core.py         # Shared config, embeddings, per-org vector store, LCEL chain
├── ingest.py           # Incremental per-org multi-format loader & SHA-256 indexing
├── ask.py              # Interactive streaming CLI chat (--org <org_id>)
├── api.py              # FastAPI server (/orgs CRUD, /health, /ingest, /ask)
├── app.py              # Streamlit UI-first Org Admin Console + Knowledge Base Chat
├── crawl_to_pdf.py     # Optional helper to crawl a web page into pdfs/
└── README.md
```

## Query Flow

Here is what happens step-by-step when you enter a question (for example, at the `You: ` prompt in `ask.py`):

```mermaid
flowchart TD
    A["You: type question & press Enter"] --> B["ask.py reads input()"]
    B --> C["rag_core.py: build_rag_chain()"]

    subgraph Retrieval ["1. Retrieval (local)"]
        C --> D["OllamaEmbeddings (qwen3-embedding:0.6b)<br/>Embeds your question into a vector"]
        D --> E["ChromaDB (./chroma_db)<br/>Finds top k=4 similar PDF chunks"]
        E --> F["Format chunks as context +<br/>extract deduplicated Sources"]
    end

    subgraph Generation ["2. Generation (local Ollama)"]
        F --> G["Build prompt:<br/>system rules + context + question"]
        G --> H["Print label:<br/>Assistant (gemma4:12b): "]
        H --> I["ChatOllama loads model (if cold)<br/>& generates first token (pause here)"]
        I --> J["Stream answer tokens to terminal<br/>as they arrive"]
    end

    J --> K["Print deduplicated Sources<br/>(PDF filename & page number)"]
    K --> A
```

- **Only `You: ` waits for input.** `Assistant (<model>): ` is just the output label printed before `chain.stream({})` starts returning tokens.
- If there is a brief pause right after `Assistant (<model>): `, Ollama is still finishing retrieval, loading the model into memory (on the first query or after switching models), and generating the first token.
- Once streaming finishes, deduplicated **Sources** (filename and 1-indexed page number) are printed and the loop returns to `You: `.

## 1. Pull Ollama Models

Make sure [Ollama](https://ollama.com/) is installed and running locally, then pull the required models:

```bash
ollama pull qwen3-embedding:0.6b
ollama pull gemma4:12b
ollama pull phi4-mini:latest
```

### Memory Optimization (16 GB RAM macOS)

| Model | Role | Context Window (`num_ctx`) | Keep Alive |
| --- | --- | --- | --- |
| `qwen3-embedding:0.6b` | Embeddings | `2048` (avoids 32K KV-cache pre-allocation) | default |
| `gemma4:12b` | Chat (Higher Accuracy) | `8192` | `2m` (unloaded on switch) |
| `phi4-mini:latest` | Chat (Faster / Low RAM) | `16384` | `2m` (unloaded on switch) |

Switching chat models in the API or Streamlit UI explicitly sends `keep_alive=0` to Ollama's `/api/generate` endpoint to unload the previous model immediately.

## 2. Set Up Python Environment

Create and activate a virtual environment, then install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

*(If you use `uv`, activate `.venv` or run with `uv pip install -r requirements.txt`.)*

Optional environment variables:

```bash
export OLLAMA_CHAT_MODEL="gemma4:12b"
export OLLAMA_BASE_URL="http://localhost:11434"
```

## 3. Ingest Documents (Incremental Indexing)

Supported formats: **PDF** (`.pdf`), **Word** (`.docx`), **PowerPoint** (`.pptx`), **Text** (`.txt`), and **CSV** (`.csv`).

Place your files in `./pdfs/` (or upload them via the Streamlit sidebar) and run:

```bash
python ingest.py
```

- Uses SHA-256 content hashes to skip unchanged files.
- Replaces old chunks automatically when a file is modified.
- Removes stale chunks when a file is deleted from `./pdfs/`.
- PowerPoint slides are indexed slide-by-slide (including tables) with 1-indexed slide citations.

To clear ChromaDB and re-index all PDFs from scratch:

```bash
python ingest.py --rebuild
```

## 4. Run the Interfaces

### Interactive CLI

```bash
python ask.py
```

Type your question and press Enter. Answers stream live with cited PDF filenames and page numbers. Type `exit` or `quit` to stop.

### FastAPI REST Server

```bash
uvicorn api:app --reload
```

Interactive OpenAPI docs: http://127.0.0.1:8000/docs

Example requests:

```bash
# Health check & index stats
curl http://127.0.0.1:8000/health

# Incremental ingest (add ?force_rebuild=true for a full rebuild)
curl -X POST http://127.0.0.1:8000/ingest

# Ask a question (non-streaming)
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is this document about?", "model": "gemma4:12b", "stream": false}'

# Ask a question (streaming plain text)
curl -N -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Summarize the setup steps.", "model": "phi4-mini:latest", "stream": true}'
```

### Streamlit Web UI

**Streamlit** is an open-source Python framework for turning Python scripts into interactive web apps without writing HTML, CSS, or JavaScript.

```bash
streamlit run app.py
```

How it works:
- Starts a local web server (by default at `http://localhost:8501`) and opens the app in your browser.
- Every user interaction (dropdown change, file upload, button click, chat message) reruns `app.py` from top to bottom and updates the UI.
- Uses `st.session_state` to remember chat history and the active model, and `@st.cache_resource` to keep the ChromaDB vector store loaded across reruns.

Features in `app.py`:
- Live model switcher in the sidebar (`gemma4:12b` vs `phi4-mini:latest`) with automatic memory unloading.
- Knowledge base metrics (`st.metric`) showing indexed file count and total chunks.
- Multi-file upload directly into `./pdfs/` (`.pdf`, `.docx`, `.pptx`, `.txt`, `.csv`).
- One-click **Index New Files** (incremental) and **Full Rebuild** controls.
- Streaming chat with expandable **Sources** citations showing PDF filenames and page numbers.

### Interface Comparison

| File | Interface | Best For |
| --- | --- | --- |
| `ask.py` | Terminal CLI | Quick local Q&A |
| `api.py` | FastAPI REST API | Integrating RAG into other apps, scripts, or `curl` |
| `app.py` | Streamlit Web UI | Interactive browser experience with uploads and live model switching |

## 5. Running Tests (On Demand)

The unit test suite in `tests/test_security_hardening.py` uses Python's built-in `unittest` (no extra packages or running Ollama required) to verify prompt-injection hardening and multi-tenant org isolation.

```bash
# Run all tests
.venv/bin/python -m unittest discover -s tests -v

# Run only prompt-injection hardening tests
.venv/bin/python -m unittest tests.test_security_hardening.TestPromptInjectionHardening -v

# Run only multi-tenant isolation tests
.venv/bin/python -m unittest tests.test_security_hardening.TestMultiTenantIsolation -v

# Run a single test case
.venv/bin/python -m unittest tests.test_security_hardening.TestPromptInjectionHardening.test_xml_delimiter_escaping_mixed_case -v
```

*(If `.venv` is already activated, you can replace `.venv/bin/python` with `python`.)*
