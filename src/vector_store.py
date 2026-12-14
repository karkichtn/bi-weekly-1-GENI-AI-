"""Persistent ChromaDB vector store with hash-based change detection."""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import chromadb
from chromadb.config import Settings as ChromaSettings

from src.chunking import TextChunk, chunk_pages
from src.config import AppSettings, get_settings
from src.embeddings import embed_texts
from src.pdf_loader import PDFDocument, compute_file_sha256, load_pdf

logger = logging.getLogger(__name__)

STATE_FILENAME = "index_state.json"
BATCH_SIZE = 128

EmbedBatchFn = Callable[[list[str], str], list[list[float]]]


class PersistentVectorStore:
    """Manages a persistent ChromaDB collection backed by a single handbook PDF."""

    def __init__(self, persist_dir: Path | str, collection_name: str) -> None:
        self.persist_dir = Path(persist_dir)
        self.collection_name = collection_name
        self.state_path = self.persist_dir / STATE_FILENAME
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(
            path=str(self.persist_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )

    def _get_existing_collection(self):
        try:
            return self._client.get_collection(name=self.collection_name)
        except Exception:
            return None

    def _create_collection(self):
        return self._client.create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def _read_state(self) -> dict | None:
        if not self.state_path.is_file():
            return None
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Could not read index state file '%s': %s", self.state_path, exc)
            return None

    def _write_state(self, state: dict) -> None:
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        temp_path = self.state_path.with_suffix(".tmp")
        temp_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        temp_path.replace(self.state_path)

    def is_up_to_date(
        self,
        pdf_hash: str,
        embedding_model: str,
        chunk_size: int,
        chunk_overlap: int,
    ) -> bool:
        """Return True when persistent storage already matches PDF hash and config."""
        state = self._read_state()
        if not state:
            return False

        collection = self._get_existing_collection()
        if collection is None:
            return False

        expected_count = state.get("chunk_count", 0)
        try:
            actual_count = collection.count()
        except Exception:
            return False

        if expected_count <= 0 or actual_count != expected_count:
            return False

        return (
            state.get("pdf_hash") == pdf_hash
            and state.get("embedding_model") == embedding_model
            and state.get("chunk_size") == chunk_size
            and state.get("chunk_overlap") == chunk_overlap
            and state.get("collection_name") == self.collection_name
        )

    def index_document(
        self,
        document: PDFDocument,
        chunks: list[TextChunk],
        embedding_model: str,
        chunk_size: int,
        chunk_overlap: int,
        embed_fn: EmbedBatchFn = embed_texts,
    ) -> dict:
        """Compute embeddings and replace the persistent collection atomically."""
        if not chunks:
            raise ValueError(
                f"No text chunks were extracted from '{document.source}'. Cannot build index."
            )

        texts = [chunk.text for chunk in chunks]
        embeddings = embed_fn(texts, embedding_model)
        if len(embeddings) != len(chunks):
            raise RuntimeError(
                f"Embedding count ({len(embeddings)}) does not match chunk count ({len(chunks)})."
            )

        existing = self._get_existing_collection()
        if existing is not None:
            self._client.delete_collection(name=self.collection_name)

        collection = self._create_collection()

        for start in range(0, len(chunks), BATCH_SIZE):
            batch_chunks = chunks[start : start + BATCH_SIZE]
            batch_embeddings = embeddings[start : start + BATCH_SIZE]
            collection.add(
                ids=[c.chunk_id for c in batch_chunks],
                documents=[c.text for c in batch_chunks],
                metadatas=[c.to_metadata() for c in batch_chunks],
                embeddings=batch_embeddings,
            )

        state = {
            "source_file": document.source,
            "pdf_hash": document.file_hash,
            "collection_name": self.collection_name,
            "embedding_model": embedding_model,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "total_pages": document.total_pages,
            "non_empty_pages": document.non_empty_pages,
            "empty_pages": document.empty_pages,
            "error_pages": {str(k): v for k, v in document.error_pages.items()},
            "total_chars": document.total_chars,
            "total_words": document.total_words,
            "chunk_count": len(chunks),
            "indexed_at": datetime.now(timezone.utc).isoformat(),
        }
        self._write_state(state)
        logger.info(
            "Indexed %d chunks from '%s' (%d pages) into ChromaDB at '%s'.",
            len(chunks),
            document.source,
            document.total_pages,
            self.persist_dir,
        )
        return state

    def similarity_search(
        self,
        query_embedding: list[float],
        top_k: int = 5,
    ) -> list[dict]:
        """Search persistent ChromaDB for the top_k closest document chunks."""
        collection = self._get_existing_collection()
        if collection is None:
            raise RuntimeError(
                f"ChromaDB collection '{self.collection_name}' is not initialized. "
                "Run PDF ingestion first."
            )

        count = collection.count()
        if count == 0:
            return []

        n_results = min(top_k, count)
        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            include=["documents", "metadatas", "distances"],
        )

        ids = (results.get("ids") or [[]])[0]
        documents = (results.get("documents") or [[]])[0]
        metadatas = (results.get("metadatas") or [[]])[0]
        distances = (results.get("distances") or [[]])[0]

        hits: list[dict] = []
        for idx, doc_id in enumerate(ids):
            meta = metadatas[idx] if idx < len(metadatas) and metadatas[idx] else {}
            distance = float(distances[idx]) if idx < len(distances) else 2.0
            hits.append(
                {
                    "chunk_id": str(meta.get("chunk_id", doc_id)),
                    "page_number": int(meta.get("page_number", 0)),
                    "source": str(meta.get("source", "")),
                    "text": str(documents[idx]) if idx < len(documents) else "",
                    "distance": round(distance, 4),
                    "similarity": round(1.0 - distance, 4),
                }
            )
        return hits

    def get_status(self) -> dict:
        """Return persistent vector database and PDF indexing status."""
        state = self._read_state() or {}
        collection = self._get_existing_collection()
        chunk_count = 0
        db_loaded = False
        if collection is not None:
            try:
                chunk_count = collection.count()
                db_loaded = chunk_count > 0
            except Exception as exc:
                logger.warning("Failed checking ChromaDB collection count: %s", exc)

        return {
            "db_dir": str(self.persist_dir),
            "db_exists": (self.persist_dir / "chroma.sqlite3").is_file(),
            "db_loaded": db_loaded,
            "collection_name": self.collection_name,
            "chunk_count": chunk_count,
            "source_file": state.get("source_file"),
            "pdf_hash": state.get("pdf_hash"),
            "embedding_model": state.get("embedding_model"),
            "chunk_size": state.get("chunk_size"),
            "chunk_overlap": state.get("chunk_overlap"),
            "total_pages": state.get("total_pages"),
            "non_empty_pages": state.get("non_empty_pages"),
            "empty_pages": state.get("empty_pages", []),
            "error_pages": state.get("error_pages", {}),
            "total_chars": state.get("total_chars"),
            "total_words": state.get("total_words"),
            "indexed_at": state.get("indexed_at"),
        }


def ensure_indexed(
    settings: AppSettings | None = None,
    force: bool = False,
    embed_fn: EmbedBatchFn = embed_texts,
) -> dict:
    """Index the configured PDF only if missing, changed, config-modified, or forced."""
    cfg = settings or get_settings()
    store = PersistentVectorStore(cfg.chroma_db_dir, cfg.collection_name)

    if not cfg.pdf_path.is_file():
        raise FileNotFoundError(
            f"Assigned handbook PDF not found at '{cfg.pdf_path}'. "
            "Place 'mirai_academic_and_hostel_handbook_50p.pdf' inside the data/ directory."
        )

    pdf_hash = compute_file_sha256(cfg.pdf_path)

    if not force and store.is_up_to_date(
        pdf_hash=pdf_hash,
        embedding_model=cfg.embedding_model_name,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    ):
        status = store.get_status()
        status["reindexed"] = False
        logger.info("Index is already up to date for '%s'; skipping re-indexing.", cfg.pdf_path.name)
        return status

    document = load_pdf(cfg.pdf_path)
    chunks = chunk_pages(
        pages=document.pages,
        source=document.source,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
    store.index_document(
        document=document,
        chunks=chunks,
        embedding_model=cfg.embedding_model_name,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
        embed_fn=embed_fn,
    )
    status = store.get_status()
    status["reindexed"] = True
    return status
