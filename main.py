"""CLI entry point for ingestion, status checks, single queries, and Q1-Q5 assessment."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from src.config import get_settings
from src.constants import ASSESSMENT_QUESTIONS
from src.rag_pipeline import answer, answer_with_details
from src.vector_store import PersistentVectorStore, ensure_indexed

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(name)s | %(message)s")


def _print_ingestion_summary(status: dict) -> None:
    action = "Re-indexed PDF" if status.get("reindexed") else "Loaded existing persistent index (no re-indexing needed)"
    print(f"\nStatus: {action}")
    print(f"Source PDF: {status.get('source_file')}")
    print(f"PDF SHA-256: {status.get('pdf_hash')}")
    print(f"Total Pages: {status.get('total_pages')}")
    print(f"Non-Empty Pages: {status.get('non_empty_pages')}")
    print(f"Empty Pages: {status.get('empty_pages') or 'None'}")
    print(f"Error Pages: {status.get('error_pages') or 'None'}")
    print(f"Total Characters: {status.get('total_chars')}")
    print(f"Total Words: {status.get('total_words')}")
    print(f"Indexed Chunks: {status.get('chunk_count')}")
    print(f"Embedding Model: {status.get('embedding_model')}")
    print(f"Chunk Size / Overlap: {status.get('chunk_size')} / {status.get('chunk_overlap')}")
    print(f"ChromaDB Directory: {status.get('db_dir')}")
    print(f"Indexed At (UTC): {status.get('indexed_at')}")


def cmd_ingest(force: bool) -> int:
    try:
        cfg = get_settings()
        status = ensure_indexed(settings=cfg, force=force)
    except Exception as exc:
        print(f"Ingestion failed: {exc}", file=sys.stderr)
        return 1
    _print_ingestion_summary(status)
    return 0


def cmd_status() -> int:
    cfg = get_settings()
    store = PersistentVectorStore(cfg.chroma_db_dir, cfg.collection_name)
    status = store.get_status()
    status["pdf_exists"] = cfg.pdf_path.is_file()
    status["pdf_path"] = str(cfg.pdf_path)
    status["gemini_api_key_configured"] = bool(cfg.gemini_api_key)
    status["gemini_model"] = cfg.gemini_model
    print(json.dumps(status, indent=2))
    return 0


def cmd_ask(question: str, details: bool) -> int:
    if details:
        result = answer_with_details(question)
    else:
        result = answer(question)
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


def cmd_assess(output_path: str | None) -> int:
    cfg = get_settings()
    if not cfg.pdf_path.is_file():
        print(
            f"Missing handbook PDF at '{cfg.pdf_path}'. "
            "Place 'mirai_academic_and_hostel_handbook_50p.pdf' in data/ first.",
            file=sys.stderr,
        )
        return 1
    if not cfg.gemini_api_key:
        print(
            "GEMINI_API_KEY is missing. Add your API key to .env before running assessment.",
            file=sys.stderr,
        )
        return 1

    try:
        index_status = ensure_indexed(settings=cfg)
        _print_ingestion_summary(index_status)
    except Exception as exc:
        print(f"Ingestion failed before assessment: {exc}", file=sys.stderr)
        return 1

    records: list[dict] = []
    print("\n=== Running Five Mandatory Assessment Questions ===")
    for idx, question in enumerate(ASSESSMENT_QUESTIONS, start=1):
        print(f"\n--- Q{idx} ---")
        print(f"Question: {question}")
        detailed = answer_with_details(question, settings=cfg)
        public_output = {
            "answer": detailed["answer"],
            "sources": detailed["sources"],
        }
        print(f"Answer: {public_output['answer']}")
        print(f"Sources: {public_output['sources']}")
        records.append(
            {
                "id": f"Q{idx}",
                "question": question,
                "answer": public_output["answer"],
                "sources": public_output["sources"],
                "grounded": detailed["grounded"],
                "error": detailed["error"],
                "retrieved_chunks": [
                    {
                        "chunk_id": c["chunk_id"],
                        "page_number": c["page_number"],
                        "distance": c["distance"],
                        "similarity": c["similarity"],
                    }
                    for c in detailed["retrieved_chunks"]
                ],
            }
        )

    if output_path:
        target = Path(output_path)
        target.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved assessment output to: {target}")

    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="University Academic & Hostel Policy Advisor CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest_parser = subparsers.add_parser("ingest", help="Ingest the handbook PDF into ChromaDB")
    ingest_parser.add_argument("--force", action="store_true", help="Force re-indexing even if unchanged")

    subparsers.add_parser("status", help="Show PDF, ChromaDB, and configuration status")

    ask_parser = subparsers.add_parser("ask", help="Ask a single question via the RAG pipeline")
    ask_parser.add_argument("question", type=str, help="Question to answer from the handbook")
    ask_parser.add_argument("--details", action="store_true", help="Include retrieval metadata and scores")

    assess_parser = subparsers.add_parser("assess", help="Run all 5 mandatory assessment questions")
    assess_parser.add_argument(
        "--output",
        type=str,
        default="assessment_results.json",
        help="Optional JSON file path to store actual Q1-Q5 results",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.command == "ingest":
        return cmd_ingest(force=args.force)
    if args.command == "status":
        return cmd_status()
    if args.command == "ask":
        return cmd_ask(question=args.question, details=args.details)
    if args.command == "assess":
        return cmd_assess(output_path=args.output)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
