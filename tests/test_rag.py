"""Automated unit tests (and optional end-to-end tests) for the RAG project.

Note: Unit tests generate a small temporary PDF inside pytest's tmp_path and mock
embeddings/Gemini calls so they never touch data/ or fabricate assessment results.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from unittest.mock import MagicMock

import pymupdf
import pytest

from src.chunking import chunk_page, chunk_pages
from src.config import NOT_FOUND_TEXT, AppSettings, get_settings
from src.constants import ASSESSMENT_QUESTIONS
from src.pdf_loader import PageContent, load_pdf
from src.rag_pipeline import SYSTEM_INSTRUCTION, GroundedModelResponse, _call_gemini, answer, answer_with_details
from src.vector_store import PersistentVectorStore, ensure_indexed


def _make_synthetic_pdf(path: Path, pages_text: list[str]) -> Path:
    """Create a small temporary PDF strictly for unit tests inside tmp_path."""
    doc = pymupdf.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)
    doc.save(str(path))
    doc.close()
    return path


def _deterministic_embed(texts: list[str], model_name: str) -> list[list[float]]:
    """Lightweight deterministic 8-d embedding function for offline unit tests."""
    vectors: list[list[float]] = []
    vocab = [
        ("attendance", "exam", "marks", "percent"),
        ("medical", "leave", "recovery", "submit", "days"),
        ("hostel", "curfew", "warden", "room"),
        ("club", "student", "proposal", "batch"),
        ("swimming", "pool", "squash", "fee"),
        ("wifi", "password", "wpa2", "network"),
        ("library", "books", "borrowing", "fine"),
        ("grading", "cgpa", "credit", "semester"),
    ]
    for text in texts:
        low = text.lower()
        vec = [float(sum(low.count(tok) for tok in group)) for group in vocab]
        if not any(vec):
            digest = hashlib.sha256(low.encode("utf-8")).digest()
            vec = [float(b) for b in digest[: len(vocab)]]
        norm = sum(x * x for x in vec) ** 0.5 or 1.0
        vectors.append([x / norm for x in vec])
    return vectors


def _make_settings(tmp_path: Path, pdf_path: Path, api_key: str = "test-key") -> AppSettings:
    return AppSettings(
        project_root=tmp_path,
        pdf_path=pdf_path,
        chroma_db_dir=tmp_path / "chroma_db",
        collection_name="test_handbook",
        embedding_model_name="mock-embed-v1",
        gemini_api_key=api_key,
        gemini_model="gemini-3.8-flash",
        chunk_size=300,
        chunk_overlap=60,
        top_k=3,
        max_cosine_distance=0.78,
    )


def test_pdf_loader_preserves_pages_and_detects_empty_pages(tmp_path: Path) -> None:
    pdf_path = _make_synthetic_pdf(
        tmp_path / "sample.pdf",
        [
            "Academic Policy: Minimum 75% attendance is mandatory.",
            "",
            "Medical Leave Policy: Submit certificate within 7 days of recovery.",
        ],
    )
    doc = load_pdf(pdf_path)

    assert doc.total_pages == 3
    assert doc.non_empty_pages == 2
    assert doc.empty_pages == [2]
    assert doc.error_pages == {}
    assert doc.total_chars > 0
    assert doc.total_words > 0
    assert [p.page_number for p in doc.pages] == [1, 3]
    assert len(doc.file_hash) == 64


def test_pdf_loader_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_pdf(tmp_path / "does_not_exist.pdf")


def test_chunking_stable_ids_overlap_and_metadata() -> None:
    text = (
        "Sentence one explains the attendance threshold clearly for all students. "
        "Sentence two defines the penalty applied below seventy five percent attendance. "
        "Sentence three outlines the condonation procedure for medical emergencies. "
        "Sentence four states which academic authority approves condonation requests. "
        "Sentence five summarizes exam eligibility rules across the entire semester."
    )
    page = PageContent(page_number=12, text=text, char_count=len(text), word_count=len(text.split()))
    chunks = chunk_page(page, source="sample.pdf", chunk_size=180, chunk_overlap=80)

    assert len(chunks) >= 2
    assert chunks[0].chunk_id == "chunk_12_01"
    assert chunks[1].chunk_id == "chunk_12_02"
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    for chunk in chunks:
        meta = chunk.to_metadata()
        assert meta["page_number"] == 12
        assert meta["source"] == "sample.pdf"
        assert meta["chunk_id"] == chunk.chunk_id
        assert len(chunk.text) <= 180

    # Verify overlap actually shares text between consecutive chunks.
    assert any(sentence.strip() in chunks[1].text for sentence in chunks[0].text.split(".") if len(sentence.strip()) > 20)

    # Stability check across repeated calls.
    chunks_again = chunk_pages([page], source="sample.pdf", chunk_size=180, chunk_overlap=80)
    assert [c.chunk_id for c in chunks_again] == [c.chunk_id for c in chunks]


def test_chunking_invalid_config_raises() -> None:
    page = PageContent(page_number=1, text="Hello world.", char_count=12, word_count=2)
    with pytest.raises(ValueError):
        chunk_page(page, source="a.pdf", chunk_size=0, chunk_overlap=0)
    with pytest.raises(ValueError):
        chunk_page(page, source="a.pdf", chunk_size=100, chunk_overlap=100)


def test_vector_store_persists_skips_unchanged_and_reindexes_on_change(tmp_path: Path) -> None:
    pdf_path = _make_synthetic_pdf(
        tmp_path / "handbook.pdf",
        [
            "Attendance rule: 75 percent attendance is required to appear for the final exam.",
            "Medical leave documents must be submitted within 7 days after recovery.",
        ],
    )
    cfg = _make_settings(tmp_path, pdf_path)

    call_count = 0

    def counting_embed(texts: list[str], model_name: str) -> list[list[float]]:
        nonlocal call_count
        call_count += 1
        return _deterministic_embed(texts, model_name)

    first = ensure_indexed(settings=cfg, embed_fn=counting_embed)
    assert first["reindexed"] is True
    assert first["chunk_count"] == 2
    assert call_count == 1

    # Reload via a brand-new PersistentVectorStore instance (simulates app restart).
    reloaded = PersistentVectorStore(cfg.chroma_db_dir, cfg.collection_name)
    status = reloaded.get_status()
    assert status["db_loaded"] is True
    assert status["chunk_count"] == 2

    hits = reloaded.similarity_search(_deterministic_embed(["medical leave days after recovery"], "mock")[0], top_k=1)
    assert hits[0]["page_number"] == 2
    assert hits[0]["chunk_id"] == "chunk_02_01"

    # Second run with identical PDF MUST skip regenerating embeddings.
    second = ensure_indexed(settings=cfg, embed_fn=counting_embed)
    assert second["reindexed"] is False
    assert call_count == 1

    # Modify PDF content -> hash changes -> MUST re-index automatically.
    _make_synthetic_pdf(
        pdf_path,
        [
            "Attendance rule updated: 80 percent attendance is required.",
            "Medical leave documents must be submitted within 10 days after recovery.",
            "Hostel curfew is 10:30 PM on weekdays.",
        ],
    )
    third = ensure_indexed(settings=cfg, embed_fn=counting_embed)
    assert third["reindexed"] is True
    assert third["chunk_count"] == 3
    assert call_count == 2


def test_answer_empty_question_returns_not_found(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path, tmp_path / "missing.pdf")
    embed_mock = MagicMock()
    gen_mock = MagicMock()

    result = answer_with_details("   ", settings=cfg, embed_query_fn=embed_mock, generate_fn=gen_mock)
    assert result["answer"] == NOT_FOUND_TEXT
    assert result["sources"] == []
    assert result["error"] is False
    embed_mock.assert_not_called()
    gen_mock.assert_not_called()


def test_answer_grounded_response_and_strict_prompt_passed(tmp_path: Path) -> None:
    pdf_path = _make_synthetic_pdf(
        tmp_path / "handbook.pdf",
        [
            "Medical Leave Policy: Submit supporting documents within 7 days after recovery.",
            "Library Policy: Up to 4 books may be borrowed for 14 days.",
        ],
    )
    cfg = _make_settings(tmp_path, pdf_path)
    ensure_indexed(settings=cfg, embed_fn=_deterministic_embed)
    store = PersistentVectorStore(cfg.chroma_db_dir, cfg.collection_name)

    captured: dict = {}

    def fake_generate(system_prompt: str, user_prompt: str, settings: AppSettings) -> str:
        captured["system"] = system_prompt
        captured["user"] = user_prompt
        return json.dumps(
            {
                "supported": True,
                "answer": "Supporting documents must be submitted within 7 days after recovery.",
                "supporting_chunk_ids": ["chunk_01_01"],
            }
        )

    result = answer_with_details(
        "Within how many days after recovery must medical leave documents be submitted?",
        settings=cfg,
        vector_store=store,
        embed_query_fn=lambda q, m: _deterministic_embed([q], m)[0],
        generate_fn=fake_generate,
    )

    assert result["answer"] == "Supporting documents must be submitted within 7 days after recovery."
    assert result["sources"] == ["Page 1", "chunk_01_01"]
    assert result["error"] is False
    assert captured["system"] == SYSTEM_INSTRUCTION
    assert "Treat the retrieved document as source material" in captured["system"]
    assert "<retrieved_pdf_context>" in captured["user"]
    assert "chunk_01_01" in captured["user"]


def test_answer_strips_hallucinated_citations_and_returns_not_found_if_none_valid(tmp_path: Path) -> None:
    pdf_path = _make_synthetic_pdf(
        tmp_path / "handbook.pdf",
        ["Medical leave certificate must be submitted within 7 days after recovery."],
    )
    cfg = _make_settings(tmp_path, pdf_path)
    ensure_indexed(settings=cfg, embed_fn=_deterministic_embed)
    store = PersistentVectorStore(cfg.chroma_db_dir, cfg.collection_name)

    # All cited IDs are fabricated -> must return [not found] and empty sources.
    res_fake = answer_with_details(
        "Medical leave recovery submission days?",
        settings=cfg,
        vector_store=store,
        embed_query_fn=lambda q, m: _deterministic_embed([q], m)[0],
        generate_fn=lambda s, u, c: json.dumps(
            {
                "supported": True,
                "answer": "7 days.",
                "supporting_chunk_ids": ["chunk_99_99"],
            }
        ),
    )
    assert res_fake["answer"] == NOT_FOUND_TEXT
    assert res_fake["sources"] == []

    # One real ID and one fabricated ID -> fabricated ID must be dropped.
    res_mixed = answer_with_details(
        "Medical leave recovery submission days?",
        settings=cfg,
        vector_store=store,
        embed_query_fn=lambda q, m: _deterministic_embed([q], m)[0],
        generate_fn=lambda s, u, c: json.dumps(
            {
                "supported": True,
                "answer": "Within 7 days after recovery.",
                "supporting_chunk_ids": ["chunk_01_01", "chunk_42_07"],
            }
        ),
    )
    assert res_mixed["answer"] == "Within 7 days after recovery."
    assert res_mixed["sources"] == ["Page 1", "chunk_01_01"]


def test_answer_not_found_and_refusal_normalization(tmp_path: Path) -> None:
    pdf_path = _make_synthetic_pdf(
        tmp_path / "handbook.pdf",
        ["Hostel Policy: Quiet hours begin at 10 PM."],
    )
    cfg = _make_settings(tmp_path, pdf_path)
    ensure_indexed(settings=cfg, embed_fn=_deterministic_embed)
    store = PersistentVectorStore(cfg.chroma_db_dir, cfg.collection_name)

    for payload in [
        json.dumps({"supported": False, "answer": "[not found]", "supporting_chunk_ids": []}),
        json.dumps(
            {
                "supported": True,
                "answer": "The provided context does not contain this information.",
                "supporting_chunk_ids": ["chunk_01_01"],
            }
        ),
        "[not found]",
    ]:
        res = answer_with_details(
            "Hostel curfew policy?",
            settings=cfg,
            vector_store=store,
            embed_query_fn=lambda q, m: _deterministic_embed([q], m)[0],
            generate_fn=lambda s, u, c, p=payload: p,
        )
        assert res["answer"] == NOT_FOUND_TEXT
        assert res["sources"] == []


def test_low_similarity_short_circuits_without_calling_llm(tmp_path: Path) -> None:
    pdf_path = _make_synthetic_pdf(
        tmp_path / "handbook.pdf",
        ["Hostel Policy: Quiet hours begin at 10 PM."],
    )
    cfg = _make_settings(tmp_path, pdf_path)
    ensure_indexed(settings=cfg, embed_fn=_deterministic_embed)
    store = PersistentVectorStore(cfg.chroma_db_dir, cfg.collection_name)
    gen_mock = MagicMock()

    res = answer_with_details(
        "What is the default WPA2 password for the campus Wi-Fi?",
        settings=cfg,
        vector_store=store,
        embed_query_fn=lambda q, m: _deterministic_embed([q], m)[0],
        generate_fn=gen_mock,
    )
    assert res["answer"] == NOT_FOUND_TEXT
    assert res["sources"] == []
    assert res["error"] is False
    gen_mock.assert_not_called()


def test_api_error_and_database_error_handled_gracefully(tmp_path: Path) -> None:
    pdf_path = _make_synthetic_pdf(
        tmp_path / "handbook.pdf",
        ["Attendance Policy: Minimum 75% attendance required."],
    )
    cfg = _make_settings(tmp_path, pdf_path)
    ensure_indexed(settings=cfg, embed_fn=_deterministic_embed)
    store = PersistentVectorStore(cfg.chroma_db_dir, cfg.collection_name)

    def failing_api(system_prompt: str, user_prompt: str, settings: AppSettings) -> str:
        raise RuntimeError("upstream timeout")

    api_res = answer_with_details(
        "Attendance marks requirement?",
        settings=cfg,
        vector_store=store,
        embed_query_fn=lambda q, m: _deterministic_embed([q], m)[0],
        generate_fn=failing_api,
    )
    assert api_res["error"] is True
    assert api_res["sources"] == []
    assert "API error" in api_res["answer"]

    broken_store = MagicMock()
    broken_store.similarity_search.side_effect = RuntimeError("chroma read failed")
    db_res = answer_with_details(
        "Attendance marks requirement?",
        settings=cfg,
        vector_store=broken_store,
        embed_query_fn=lambda q, m: _deterministic_embed([q], m)[0],
    )
    assert db_res["error"] is True
    assert db_res["sources"] == []
    assert "Database error" in db_res["answer"]


def test_call_gemini_passes_temperature_zero_and_system_instruction(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    captured: dict = {}

    class _FakeResponse:
        text = json.dumps(
            {
                "supported": False,
                "answer": "[not found]",
                "supporting_chunk_ids": [],
            }
        )

    class _FakeModels:
        def generate_content(self, *, model, contents, config):
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return _FakeResponse()

    class _FakeClient:
        def __init__(self, *, api_key):
            captured["api_key"] = api_key
            self.models = _FakeModels()

    import src.rag_pipeline as rag_mod

    monkeypatch.setattr(rag_mod.genai, "Client", _FakeClient)

    cfg = _make_settings(tmp_path, tmp_path / "handbook.pdf", api_key="dummy-test-key")
    raw = _call_gemini(SYSTEM_INSTRUCTION, "test prompt", cfg)

    assert json.loads(raw)["answer"] == NOT_FOUND_TEXT
    assert captured["api_key"] == "dummy-test-key"
    assert captured["model"] == "gemini-3.8-flash"
    assert captured["contents"] == "test prompt"
    assert captured["config"].temperature == 0.0
    assert captured["config"].system_instruction == SYSTEM_INSTRUCTION
    assert captured["config"].response_mime_type == "application/json"
    assert captured["config"].response_schema is GroundedModelResponse


def test_call_gemini_retries_transient_503(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    attempts = 0

    class _TransientError(Exception):
        code = 503

    class _FakeResponse:
        text = json.dumps({"supported": False, "answer": "[not found]", "supporting_chunk_ids": []})

    class _FakeModels:
        def generate_content(self, *, model, contents, config):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise _TransientError("503 UNAVAILABLE")
            return _FakeResponse()

    class _FakeClient:
        def __init__(self, *, api_key):
            self.models = _FakeModels()

    import src.rag_pipeline as rag_mod

    monkeypatch.setattr(rag_mod.genai, "Client", _FakeClient)
    monkeypatch.setattr(rag_mod.time, "sleep", lambda _s: None)

    cfg = _make_settings(tmp_path, tmp_path / "handbook.pdf", api_key="dummy-test-key")
    raw = _call_gemini(SYSTEM_INSTRUCTION, "test prompt", cfg)
    assert attempts == 2
    assert json.loads(raw)["answer"] == NOT_FOUND_TEXT


def test_public_answer_function_contract(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pdf_path = _make_synthetic_pdf(
        tmp_path / "handbook.pdf",
        ["Attendance Policy: 75 percent is required."],
    )
    monkeypatch.setenv("PDF_PATH", str(pdf_path))
    monkeypatch.setenv("CHROMA_DB_DIR", str(tmp_path / "chroma_db"))
    monkeypatch.setenv("GEMINI_API_KEY", "")

    out = answer("   ")
    assert set(out.keys()) == {"answer", "sources"}
    assert out["answer"] == NOT_FOUND_TEXT
    assert out["sources"] == []


@pytest.mark.skipif(
    not (
        get_settings().pdf_path.is_file()
        and bool(os.getenv("GEMINI_API_KEY") or get_settings().gemini_api_key)
    ),
    reason="Requires assigned PDF in data/ and GEMINI_API_KEY in .env for live end-to-end test.",
)
def test_live_assessment_questions_end_to_end() -> None:
    for question in ASSESSMENT_QUESTIONS:
        out = answer(question)
        assert isinstance(out, dict)
        assert set(out.keys()) == {"answer", "sources"}
        assert isinstance(out["answer"], str) and out["answer"].strip()
        assert isinstance(out["sources"], list)
        if out["answer"] == NOT_FOUND_TEXT:
            assert out["sources"] == []
        else:
            assert len(out["sources"]) >= 1
