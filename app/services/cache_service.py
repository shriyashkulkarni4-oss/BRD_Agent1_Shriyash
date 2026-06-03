"""Cache service — hash-based caching to prevent duplicate Gemini API calls."""

import hashlib
from functools import lru_cache
from typing import Any

# In-memory caches
_analysis_cache: dict[str, dict] = {}
_brd_cache: dict[str, dict] = {}


def text_hash(text: str) -> str:
    """Generate a stable hash for a text string."""
    normalized = text.strip().lower()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def cache_analysis(raw_text: str, result: dict) -> None:
    """Cache a requirement analysis result keyed by text hash."""
    key = text_hash(raw_text)
    _analysis_cache[key] = result


def get_cached_analysis(raw_text: str) -> dict | None:
    """Retrieve a cached analysis result. Returns None on miss."""
    key = text_hash(raw_text)
    return _analysis_cache.get(key)


def cache_brd(raw_text: str, context_hash: str, result: dict) -> None:
    """Cache a BRD generation result keyed by text + context hash."""
    key = f"{text_hash(raw_text)}_{context_hash}"
    _brd_cache[key] = result


def get_cached_brd(raw_text: str, context_hash: str) -> dict | None:
    """Retrieve a cached BRD result. Returns None on miss."""
    key = f"{text_hash(raw_text)}_{context_hash}"
    return _brd_cache.get(key)


def clear_all_caches() -> None:
    """Clear all in-memory caches."""
    _analysis_cache.clear()
    _brd_cache.clear()


def get_cache_stats() -> dict:
    """Return cache statistics."""
    return {
        "analysis_cache_size": len(_analysis_cache),
        "brd_cache_size": len(_brd_cache),
    }
