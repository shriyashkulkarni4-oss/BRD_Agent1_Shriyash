# BRD Agent — AI-Powered Business Requirement Document Generator

A production-ready system that generates complete Business Requirement Documents (BRDs) from raw user requirement text using **LangGraph**, **ChromaDB**, **Sentence Transformers**, and **Gemini**.

## 🎯 Key Feature: Maximum 2 Gemini API Calls per BRD

| Agent | Uses Gemini? | What it does |
|-------|-------------|-------------|
| 1. Requirement Analyzer | ✅ Call #1 | Single structured JSON extraction of everything |
| 2. Gap Analysis | ❌ Local Python | Rule-based validation and completeness scoring |
| 3. Knowledge Retrieval | ❌ Local ChromaDB | Semantic search with Sentence Transformers |
| 4. BRD Writer | ✅ Call #2 | Full BRD generation with all context |
| 5. Review | ❌ Local Python | Completeness checking and scoring |

## 🛠️ Tech Stack

- **Backend**: FastAPI + Python
- **Frontend**: Vanilla HTML/CSS/JS + Jinja2 Templates
- **Agent Framework**: LangGraph (StateGraph)
- **Vector DB**: ChromaDB (persistent)
- **Embeddings**: Sentence Transformers (all-MiniLM-L6-v2) — fully local
- **LLM**: Gemini (gemini-2.0-flash)
- **Export**: PDF (fpdf2) + DOCX (python-docx)

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and add your GEMINI_API_KEY
```

### 3. Run the Server

```bash
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Open in Browser

Navigate to `http://localhost:8000`

## 📁 Project Structure

```
app/
├── main.py                 # FastAPI app
├── config.py               # Settings
├── models/schemas.py       # Pydantic models
├── routes/
│   ├── pages.py            # HTML page routes
│   ├── requirements.py     # Requirements API
│   ├── knowledge.py        # Knowledge Base API
│   └── brd.py              # BRD generation API
├── services/
│   ├── chunking_service.py
│   ├── embedding_service.py
│   ├── vector_store_service.py
│   ├── retrieval_service.py
│   ├── brd_service.py
│   └── cache_service.py
├── agents/
│   ├── orchestrator.py     # LangGraph StateGraph pipeline
│   ├── requirement_agent.py
│   ├── gap_agent.py
│   ├── retrieval_agent.py
│   ├── brd_writer_agent.py
│   └── review_agent.py
├── database/
│   └── chroma_client.py
└── templates/              # Jinja2 HTML templates

static/
└── css/style.css           # Premium dark-mode design system
```

## 📄 Pages

1. **Dashboard** — Stats, quick actions, recent BRDs
2. **Requirements** — Input, analyze, and manage requirements
3. **Knowledge Base** — Semantic search, manage stored context
4. **Generate BRD** — Full pipeline with tabbed output + export
5. **Agent Workflow** — Pipeline visualization with real-time progress
