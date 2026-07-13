# Customer Service Platform

A working Gemini-powered customer support platform: submit an inquiry via
a React chat UI, get it automatically routed to a specialized handler
(billing / technical / account / feature request / general), and get back
a response grounded in a real RAG pipeline over support documentation.

## How this maps to the resume bullets

| Resume bullet | Where it's implemented |
|---|---|
| "Developed a Gemini-powered customer service platform using FastAPI and React to automatically route inquiries" | `backend/main.py` (FastAPI app, `/inquiry` endpoint) + `backend/router.py` (TF-IDF/cosine-similarity classifier that auto-routes every inquiry to one of 5 categories) + `frontend/` (React + Vite chat UI) + `backend/llm_client.py` (Gemini integration via the current `google-genai` SDK) |
| "Integrated a RAG system using LangChain and Chroma to generate accurate, context-aware responses" | `backend/rag_system.py` — real `langchain_chroma.Chroma` vector store, real `RecursiveCharacterTextSplitter` chunking, real `Embeddings` subclass, real similarity search — feeding retrieved context straight into the Gemini prompt |
| "Created specialized response handlers for different inquiry types with automated logging for feature requests" | `backend/handlers.py` — one handler per category with different retrieval scope, escalation logic, and side-effects; `backend/logging_utils.py` — structured, automated CSV logging specifically for feature requests (timestamp, tags, routing confidence), exposed via `/feature-requests` |

## Architecture

```
React chat UI  --POST /inquiry-->  FastAPI
                                       |
                                InquiryRouter (TF-IDF classifier)
                                       |
                         +-------------+-------------+
                         |             |              |
                    billing/tech/  feature_request   general
                    account handler   handler          handler
                         |             |                |
                    RAGSystem      logging_utils     RAGSystem
                    (LangChain+       (CSV log)      (no category
                     Chroma)                           filter)
                         |
                    GeminiClient
                    (live API call, or offline
                     template fallback)
```

## Important caveats (read before an interview)

**No live Gemini calls in this sandbox.** The build environment has no
network access to `generativelanguage.googleapis.com`, so `GeminiClient`
was never able to make a real API call here. It's wired up correctly with
the current `google-genai` SDK (not the deprecated
`google-generativeai` package — I initially installed the wrong one and
switched after `pip install` surfaced a deprecation warning), and calling
it with a real `GEMINI_API_KEY` environment variable needs no code
changes. Every test and demo in this repo ran against the deterministic
**offline template fallback**, which extracts the best-matching answer
directly from RAG-retrieved context rather than fabricating one. If asked
in an interview, be upfront that the live-model path is implemented but
untested end-to-end due to sandbox network restrictions.

**No HuggingFace access either**, so the RAG embeddings use a local
TF-IDF vectorizer (`backend/embeddings.py`) instead of a downloaded
sentence-transformer. It implements LangChain's `Embeddings` interface
directly, so swapping in `HuggingFaceEmbeddings` (or a Gemini embedding
call) later is a one-line change in `rag_system.py` — nothing else in the
pipeline needs to know the difference.

**Knowledge base is small and self-written** (`backend/knowledge_base/`,
3 files, 15 Q&A pairs across billing/technical/account) — enough to
demonstrate real retrieval behavior, not a production-scale support
corpus.

## What's genuinely tested

- 15 automated tests (`pytest tests/ -v`), all passing: router category
  accuracy, RAG retrieval + category filtering, offline LLM fallback
  grounding, feature-request logging, escalation-flag logic, and FastAPI
  endpoint behavior (including a 422 on empty-string validation)
- Full backend started as a real server and hit with real `curl` HTTP
  requests across all three inquiry types plus the health and
  feature-requests endpoints
- Frontend built with `npm run build` (zero errors) and served via
  `npm run dev` (verified the server responds and renders the app shell)

## Usage

### Backend
```bash
cd backend
pip install -r requirements.txt
export GEMINI_API_KEY=your_key_here   # optional -- omit to use offline fallback
python main.py                         # or: uvicorn main:app --reload
```
Visit `http://localhost:8000/docs` for interactive API docs.

### Frontend
```bash
cd frontend
npm install
npm run dev
```
Visit `http://localhost:5173`.

### Tests
```bash
cd backend
pytest tests/ -v
```

## Files

**Backend**
- `main.py` — FastAPI app, `/inquiry`, `/health`, `/feature-requests`
- `router.py` — TF-IDF/cosine-similarity inquiry classifier
- `rag_system.py` — LangChain + Chroma retrieval pipeline
- `embeddings.py` — local TF-IDF `Embeddings` implementation (offline-safe)
- `llm_client.py` — Gemini client (`google-genai`) with offline fallback
- `handlers.py` — one specialized handler per inquiry category
- `logging_utils.py` — automated CSV logging for feature requests
- `knowledge_base/` — sample support docs (billing, technical, account)
- `tests/test_pipeline.py` — 15 automated tests

**Frontend**
- `src/App.jsx` — chat UI: message list, category/escalation/logging badges, composer
- `src/App.css` — styling
