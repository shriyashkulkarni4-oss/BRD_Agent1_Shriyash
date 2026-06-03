"""FastAPI application — BRD Generation System.

Entry point for the application. Configures middleware, routes,
static files, and Jinja2 templates.
"""

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from starlette.templating import Jinja2Templates

from app.config import settings
from app.routes import pages, requirements, knowledge, brd

BASE_DIR = Path(__file__).resolve().parent.parent


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan — startup and shutdown."""
    # Startup: initialize ChromaDB client
    from app.database.chroma_client import get_chroma_client
    get_chroma_client()
    print("OK: ChromaDB client initialized")
    print(f"OK: Data directory: {settings.DATA_DIR}")
    print(f"OK: ChromaDB directory: {settings.CHROMA_PERSIST_DIR}")
    print(f"OK: Gemini model: {settings.GEMINI_MODEL}")
    print(f"OK: Embedding model: {settings.EMBEDDING_MODEL}")

    yield

    # Shutdown: cleanup
    print("Shutting down BRD Agent...")


# ── Create the FastAPI app ──────────────────────────────────────────────

app = FastAPI(
    title="BRD Generation System",
    description="AI-powered Business Requirement Document generator using LangGraph, ChromaDB, and Gemini",
    version="1.0.0",
    lifespan=lifespan,
)

# ── Middleware ──────────────────────────────────────────────────────────

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Static files & Templates ───────────────────────────────────────────

app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")

templates = Jinja2Templates(directory=str(Path(__file__).parent / "templates"))
app.state.templates = templates

# ── Register routes ─────────────────────────────────────────────────────

app.include_router(pages.router)
app.include_router(requirements.router)
app.include_router(knowledge.router)
app.include_router(brd.router)
