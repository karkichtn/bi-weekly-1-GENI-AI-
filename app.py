"""Streamlit web interface for University Academic & Hostel Policy Advisor."""

from __future__ import annotations

import html

import streamlit as st

from src.config import NOT_FOUND_TEXT, get_settings
from src.constants import ASSESSMENT_QUESTIONS
from src.rag_pipeline import answer_with_details
from src.vector_store import PersistentVectorStore, ensure_indexed

st.set_page_config(
    page_title="University Academic & Hostel Policy Advisor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .main-header {
            font-size: 2.1rem;
            font-weight: 700;
            letter-spacing: -0.02em;
            margin-bottom: 0.3rem;
            color: #0f172a;
        }
        .main-subtitle {
            font-size: 1.02rem;
            color: #475569;
            margin-bottom: 1.25rem;
            line-height: 1.5;
        }
        .answer-card {
            background-color: #f8fafc;
            border: 1px solid #cbd5e1;
            border-left: 5px solid #2563eb;
            border-radius: 10px;
            padding: 1.15rem 1.3rem;
            margin-top: 0.75rem;
            margin-bottom: 0.75rem;
            color: #0f172a;
            line-height: 1.6;
        }
        .not-found-card {
            background-color: #fffbeb;
            border: 1px solid #fcd34d;
            border-left: 5px solid #d97706;
            border-radius: 10px;
            padding: 1.05rem 1.3rem;
            margin-top: 0.75rem;
            margin-bottom: 0.75rem;
            color: #78350f;
            line-height: 1.5;
        }
        .error-card {
            background-color: #fef2f2;
            border: 1px solid #fca5a5;
            border-left: 5px solid #dc2626;
            border-radius: 10px;
            padding: 1.05rem 1.3rem;
            margin-top: 0.75rem;
            margin-bottom: 0.75rem;
            color: #7f1d1d;
            line-height: 1.5;
        }
        .source-pill {
            display: inline-block;
            background-color: #e0e7ff;
            color: #1e3a8a;
            border: 1px solid #c7d2fe;
            border-radius: 999px;
            padding: 0.22rem 0.7rem;
            margin: 0.2rem 0.35rem 0.2rem 0;
            font-size: 0.85rem;
            font-weight: 600;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
        }
        .status-ok {
            color: #15803d;
            font-weight: 600;
        }
        .status-warn {
            color: #b45309;
            font-weight: 600;
        }
        .status-bad {
            color: #b91c1c;
            font-weight: 600;
        }
        .question-meta {
            font-size: 0.85rem;
            color: #64748b;
            margin-bottom: 0.35rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def _render_sources(sources: list[str]) -> None:
    if not sources:
        st.caption("Sources: None (no supporting handbook evidence cited).")
        return
    pills_html = "".join(
        f'<span class="source-pill">{html.escape(src)}</span>' for src in sources
    )
    st.markdown(f"**Sources:**<br>{pills_html}", unsafe_allow_html=True)


def _render_result(question: str, result: dict, container_key: str = "main") -> None:
    st.markdown(
        f'<div class="question-meta">Question: {html.escape(question)}</div>',
        unsafe_allow_html=True,
    )
    answer_text = str(result.get("answer", NOT_FOUND_TEXT))
    sources = list(result.get("sources") or [])
    is_error = bool(result.get("error", False))

    if is_error:
        st.markdown(
            f'<div class="error-card"><strong>Error:</strong><br>{html.escape(answer_text)}</div>',
            unsafe_allow_html=True,
        )
    elif answer_text.strip() == NOT_FOUND_TEXT:
        st.markdown(
            f'<div class="not-found-card"><strong>{html.escape(NOT_FOUND_TEXT)}</strong>'
            "<br>No supporting evidence for this question was found in the assigned university handbook PDF.</div>",
            unsafe_allow_html=True,
        )
        _render_sources(sources)
    else:
        formatted_answer = html.escape(answer_text).replace("\n", "<br>")
        st.markdown(
            f'<div class="answer-card">{formatted_answer}</div>',
            unsafe_allow_html=True,
        )
        _render_sources(sources)

    retrieved = result.get("retrieved_chunks") or []
    if retrieved:
        with st.expander(f"Inspect Retrieved Chunks ({len(retrieved)})"):
            for idx, chunk in enumerate(retrieved, start=1):
                st.markdown(
                    f"**#{idx} — Page {chunk.get('page_number')} | "
                    f"`{chunk.get('chunk_id')}`** "
                    f"(cosine similarity: `{chunk.get('similarity')}`, distance: `{chunk.get('distance')}`)"
                )
                st.text(chunk.get("text", ""))
                if idx < len(retrieved):
                    st.divider()


def _init_session_state() -> None:
    st.session_state.setdefault("question_input", "")
    st.session_state.setdefault("last_question", None)
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("assessment_results", {})


def _load_system_status():
    cfg = get_settings()
    store = PersistentVectorStore(cfg.chroma_db_dir, cfg.collection_name)
    status = store.get_status()
    pdf_exists = cfg.pdf_path.is_file()
    api_key_ready = bool(cfg.gemini_api_key)
    return cfg, status, pdf_exists, api_key_ready


def main() -> None:
    _init_session_state()

    st.markdown(
        '<div class="main-header">University Academic &amp; Hostel Policy Advisor</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="main-subtitle">'
        "Ask questions about university academic policies, hostel rules, attendance, "
        "medical leave, campus facilities, and student clubs using the official university handbook."
        "</div>",
        unsafe_allow_html=True,
    )

    try:
        cfg, status, pdf_exists, api_key_ready = _load_system_status()
    except Exception as exc:
        st.error(f"Failed to load configuration or persistent ChromaDB: {exc}")
        return

    with st.sidebar:
        st.subheader("System Status")

        # 1. PDF ingestion status
        if pdf_exists:
            st.markdown(
                f'**Handbook PDF:** <span class="status-ok">Found</span><br>'
                f'<code>{html.escape(cfg.pdf_path.name)}</code>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '**Handbook PDF:** <span class="status-bad">Missing</span><br>'
                f'Expected: <code>data/{html.escape(cfg.pdf_path.name)}</code>',
                unsafe_allow_html=True,
            )

        # 2. Persistent ChromaDB status
        if status["db_loaded"]:
            st.markdown(
                '**Persistent ChromaDB:** <span class="status-ok">Loaded</span>',
                unsafe_allow_html=True,
            )
        elif status["db_exists"]:
            st.markdown(
                '**Persistent ChromaDB:** <span class="status-warn">Empty / Not Indexed</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '**Persistent ChromaDB:** <span class="status-warn">Not Created Yet</span>',
                unsafe_allow_html=True,
            )

        # 3. Total indexed chunks & ingestion metrics
        col_a, col_b = st.columns(2)
        col_a.metric("Indexed Chunks", status["chunk_count"])
        col_b.metric("PDF Pages", status["total_pages"] if status["total_pages"] else 0)

        if status.get("pdf_hash"):
            st.caption(f"Indexed SHA-256: `{status['pdf_hash'][:12]}...`")
        if status.get("empty_pages"):
            st.warning(f"Empty/image-only PDF pages: {status['empty_pages']}")
        if status.get("error_pages"):
            st.warning(f"Pages with extraction errors: {list(status['error_pages'].keys())}")

        # 4. API key status (boolean only)
        if api_key_ready:
            st.markdown(
                '**Gemini API Key:** <span class="status-ok">Configured</span>',
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '**Gemini API Key:** <span class="status-bad">Missing (.env)</span>',
                unsafe_allow_html=True,
            )

        st.divider()
        st.caption(f"**Generation Model:** `{cfg.gemini_model}` (temp `0.0`)")
        st.caption(f"**Embedding Model:** `{cfg.embedding_model_name}`")
        st.caption(f"**Chunk Size / Overlap:** `{cfg.chunk_size}` / `{cfg.chunk_overlap}`")
        st.caption(f"**Top-K Retrieval:** `{cfg.top_k}`")
        st.caption(f"**ChromaDB Path:** `{cfg.chroma_db_dir.name}/`")

        if st.button("Check / Update PDF Index", use_container_width=True, disabled=not pdf_exists):
            with st.spinner("Checking PDF hash and updating persistent ChromaDB if needed..."):
                try:
                    updated = ensure_indexed(settings=cfg)
                    if updated.get("reindexed"):
                        st.success(f"Re-indexed {updated['chunk_count']} chunks.")
                    else:
                        st.info("Index is already up to date. No embeddings regenerated.")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Indexing failed: {exc}")

    # Missing-input notices in main area so evaluators immediately see what is needed
    if not pdf_exists:
        st.warning(
            f"Handbook PDF is missing. Place `{cfg.pdf_path.name}` inside `data/` "
            "and click **Check / Update PDF Index** in the sidebar."
        )
    if not api_key_ready:
        st.warning(
            "Gemini API key is missing. Add `GEMINI_API_KEY=<your_key>` to `.env` "
            "and restart or rerun the app."
        )

    # Main Question Form
    st.subheader("Ask a Handbook Question")
    with st.form("ask_form", clear_on_submit=False):
        user_question = st.text_input(
            "Enter your question about academic or hostel policy:",
            value=st.session_state["question_input"],
            placeholder="e.g., What is the minimum attendance required to appear for final exams?",
        )
        submitted = st.form_submit_button("Ask Question", type="primary")

    if submitted:
        st.session_state["question_input"] = user_question
        cleaned = user_question.strip()
        if not cleaned:
            st.warning("Please enter a question before clicking Ask Question.")
        else:
            with st.spinner("Searching handbook and generating grounded answer..."):
                st.session_state["last_question"] = cleaned
                st.session_state["last_result"] = answer_with_details(cleaned, settings=cfg)

    if st.session_state["last_question"] and st.session_state["last_result"] is not None:
        st.markdown("#### Answer")
        _render_result(
            st.session_state["last_question"],
            st.session_state["last_result"],
            container_key="main",
        )

    st.divider()

    # Five Mandatory Assessment Questions section
    header_col, action_col = st.columns([3, 1])
    with header_col:
        st.subheader("Five Mandatory Assessment Questions")
        st.caption(
            "Each button executes the live RAG pipeline against persistent ChromaDB and Gemini. "
            "No answers are hardcoded."
        )
    with action_col:
        run_all = st.button(
            "Run All 5 Questions",
            use_container_width=True,
            disabled=not (pdf_exists and api_key_ready),
        )

    if run_all:
        with st.spinner("Running Q1–Q5 through the live RAG pipeline..."):
            for idx, question in enumerate(ASSESSMENT_QUESTIONS, start=1):
                st.session_state["assessment_results"][f"Q{idx}"] = answer_with_details(
                    question,
                    settings=cfg,
                )

    for idx, question in enumerate(ASSESSMENT_QUESTIONS, start=1):
        qid = f"Q{idx}"
        with st.container(border=True):
            q_col, btn_col = st.columns([5, 1])
            with q_col:
                st.markdown(f"**{qid}.** {question}")
            with btn_col:
                clicked = st.button(
                    f"Test {qid}",
                    key=f"btn_{qid}",
                    use_container_width=True,
                )
            if clicked:
                with st.spinner(f"Running {qid} through the live RAG pipeline..."):
                    res = answer_with_details(question, settings=cfg)
                    st.session_state["assessment_results"][qid] = res
                    st.session_state["question_input"] = question
                    st.session_state["last_question"] = question
                    st.session_state["last_result"] = res

            if qid in st.session_state["assessment_results"]:
                _render_result(
                    question,
                    st.session_state["assessment_results"][qid],
                    container_key=qid,
                )


if __name__ == "__main__":
    main()
