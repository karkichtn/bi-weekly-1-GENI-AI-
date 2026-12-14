"""Central configuration loaded from environment variables and .env."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

NOT_FOUND_TEXT = "[not found]"


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else (PROJECT_ROOT / path)


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}") from exc


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a float, got {raw!r}") from exc


@dataclass(frozen=True)
class AppSettings:
    project_root: Path
    pdf_path: Path
    chroma_db_dir: Path
    collection_name: str
    embedding_model_name: str
    gemini_api_key: str
    gemini_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    max_cosine_distance: float


def get_settings() -> AppSettings:
    """Build current settings from environment variables (reloadable for tests)."""
    load_dotenv(PROJECT_ROOT / ".env", override=False)

    chunk_size = _get_int("CHUNK_SIZE", 900)
    chunk_overlap = _get_int("CHUNK_OVERLAP", 180)
    top_k = _get_int("TOP_K", 5)
    max_cosine_distance = _get_float("MAX_COSINE_DISTANCE", 0.78)

    if chunk_size <= 0:
        raise ValueError("CHUNK_SIZE must be greater than 0.")
    if not (0 <= chunk_overlap < chunk_size):
        raise ValueError("CHUNK_OVERLAP must be >= 0 and strictly less than CHUNK_SIZE.")
    if top_k <= 0:
        raise ValueError("TOP_K must be greater than 0.")
    if not (0.0 <= max_cosine_distance <= 2.0):
        raise ValueError("MAX_COSINE_DISTANCE must be between 0.0 and 2.0.")

    return AppSettings(
        project_root=PROJECT_ROOT,
        pdf_path=_resolve_path(
            os.getenv("PDF_PATH", "data/mirai_academic_and_hostel_handbook_50p.pdf").strip()
            or "data/mirai_academic_and_hostel_handbook_50p.pdf"
        ),
        chroma_db_dir=_resolve_path(os.getenv("CHROMA_DB_DIR", "chroma_db").strip() or "chroma_db"),
        collection_name=os.getenv("CHROMA_COLLECTION_NAME", "university_handbook").strip()
        or "university_handbook",
        embedding_model_name=os.getenv(
            "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
        ).strip()
        or "sentence-transformers/all-MiniLM-L6-v2",
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash").strip() or "gemini-3.8-flash",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        top_k=top_k,
        max_cosine_distance=max_cosine_distance,
    )
