# University Academic & Hostel Policy Advisor

A Retrieval-Augmented Generation (RAG) question-answering system that answers student questions exclusively from the official 50-page university handbook PDF (`mirai_academic_and_hostel_handbook_50p.pdf`), returning exact `[not found]` whenever supporting evidence is absent.

## 1. Problem Statement

Students need accurate answers about attendance marks, final exam eligibility, medical leave rules, hostel regulations, fees, campus facilities, and student club approvals. General-purpose LLMs can hallucinate unstated policies, fees, or credentials. This advisor restricts every answer strictly to chunks retrieved from the assigned university handbook PDF and attaches verifiable page numbers and chunk IDs to every grounded answer.

## 2. Technologies Used

| Component | Technology |
| --- | --- |
| Language | Python 3.12 |
| PDF Extraction | PyMuPDF (`pymupdf==1.28.2`) |
| Text Chunking | Custom sentence- and paragraph-aware overlapping chunker |
| Embeddings | Sentence Transformers (`sentence-transformers/all-MiniLM-L6-v2`) |
| Vector Database | ChromaDB (`chromadb==1.5.9`, `PersistentClient`, cosine similarity) |
| LLM Generation | Google Gemini API (`google-genai==2.34.0`, `gemini-3.8-flash`, `temperature=0.0`) |
| Structured Output & Validation | Pydantic v2 + grounding & citation validation |
| Web Interface | Streamlit (`streamlit==1.68.0`) |
| Environment Variables | `python-dotenv` |
| Automated Testing | `pytest` |

## 3. Project Folder Structure

```text
bi-weekly-1/
├── data/
│   ├── .gitkeep                                     # Keep folder; PDF kept locally only (gitignored)
│   └── mirai_academic_and_hostel_handbook_50p.pdf   # Confidential corpus — NOT committed to Git
├── chroma_db/                                       # Persistent ChromaDB index (auto-generated, gitignored)
├── screenshots/
│   ├── 01_home_and_status.png                       # Landing UI & sidebar status
│   ├── 02_q1_result.png                             # Q1 grounded answer & Page 7 citations
│   ├── 03_q2_q3_results.png                         # Q2 grounded answer & Q3 [not found]
│   ├── 04_q4_q5_results.png                         # Q4 grounded answer & Q5 [not found]
│   └── 05_q1_retrieved_chunks.png                   # Expanded retrieved-chunk inspector
├── src/
│   ├── __init__.py                                  # Re-exports answer(question)
│   ├── config.py                                    # Env-based settings loader & validation
│   ├── constants.py                                 # Mandatory Q1–Q5 question strings (no answers)
│   ├── pdf_loader.py                                # PyMuPDF page-by-page extraction + SHA-256 hash
│   ├── chunking.py                                  # Configurable overlapping chunker + stable IDs
│   ├── embeddings.py                                # Cached SentenceTransformer wrapper
│   ├── vector_store.py                              # Persistent ChromaDB + hash-based change detection
│   └── rag_pipeline.py                              # Strict Gemini prompt, retries, grounding check, answer()
├── tests/
│   └── test_rag.py                                  # 14 offline unit tests + 1 gated live E2E test
├── app.py                                           # Streamlit web UI
├── main.py                                          # CLI: ingest, status, ask, assess
├── assessment_results.json                          # Saved output from live Q1–Q5 CLI run
├── pytest.ini                                       # Pytest path configuration
├── requirements.txt                                 # Stable compatible dependencies
├── .env.example                                     # Environment variable template
├── .env                                             # Local API key & overrides (gitignored)
├── .gitignore
└── README.md
```

## 4. RAG Architecture

```text
mirai_academic_and_hostel_handbook_50p.pdf
        │
        ▼
[1. PDF Ingestion — PyMuPDF]  ──► preserves original 1-based page numbers & computes SHA-256 hash
        │
        ▼
[2. Text Chunking]            ──► sentence/paragraph-aware chunks (900 chars, 180 overlap) + stable IDs
        │
        ▼
[3. Embedding Generation]     ──► L2-normalized vectors via all-MiniLM-L6-v2
        │
        ▼
[4. Persistent ChromaDB]      ──► stored on disk under chroma_db/ (re-indexed only when PDF/config changes)
        │
User Question ──► [Query Embedding] ──► [Cosine Similarity Search (top_k=5)] ──► [Distance Filter <= 0.78]
                                                                                         │
                                                                                         ▼
                                                                     [Gemini API (temp=0.0, strict rules, JSON)]
                                                                                         │
                                                                                         ▼
                                                                [Grounding & Citation ID Validation]
                                                                                         │
                                                                   ┌─────────────────────┴─────────────────────┐
                                                                   ▼                                           ▼
                                                     Supported: answer + verified                Unsupported: "[not found]"
                                                     ["Page N", "chunk_NN_MM"]                   with sources: []
```

## 5. Complete Workflow

1. **PDF Ingestion (`src/pdf_loader.py`):** Extracts text page by page from `data/mirai_academic_and_hostel_handbook_50p.pdf` using PyMuPDF, preserving original 1-based `page_number`, tracking empty/error pages, computing SHA-256 hash, and logging stats:
   - **Total pages:** 50 (50 non-empty, 0 empty, 0 extraction errors)
   - **Total characters:** 75,823 | **Total words:** 10,105
   - **PDF SHA-256:** `cef40306bef214e7f3b5e2a82f19a33f9993b8be226072611bce3c9a5ae3a456`
2. **Text Chunking (`src/chunking.py`):** Chunks each page independently on paragraph/sentence boundaries (`CHUNK_SIZE=900`, `CHUNK_OVERLAP=180`), producing **100 chunks** with metadata `{page_number, chunk_id, source, page_label}` and deterministic IDs (`chunk_07_01`, `chunk_07_02`, etc.).
3. **Embedding Generation (`src/embeddings.py`):** Lazily loads and caches `sentence-transformers/all-MiniLM-L6-v2` and produces L2-normalized dense vectors.
4. **ChromaDB Storage (`src/vector_store.py`):** Persists vectors, text, and metadata in `chroma_db/` via `chromadb.PersistentClient` using cosine distance (`hnsw:space: cosine`).
5. **Similarity Retrieval:** Embeds each question, retrieves `TOP_K=5` closest chunks, and filters out chunks whose cosine distance exceeds `MAX_COSINE_DISTANCE=0.78`. Unrelated questions that fail the filter short-circuit directly to `"[not found]"` with `[]` without invoking Gemini.
6. **Answer Generation (`src/rag_pipeline.py`):** Sends only the user's question, the retrieved chunks (fenced inside `<retrieved_pdf_context>`), and the strict 8-rule system instruction to `gemini-3.8-flash` with `temperature=0.0` and Pydantic-enforced JSON output (`supported`, `answer`, `supporting_chunk_ids`), plus exponential-backoff retries (up to 3 attempts) for transient `429`/`500`/`502`/`503`/`504` errors.
7. **Grounding Validation & Source References:** Filters `supporting_chunk_ids` strictly against the actually retrieved chunk IDs so citations can never be fabricated. Returns exact `"[not found]"` with `"sources": []` if `supported` is `false`, the answer normalizes to `[not found]`, or zero valid supporting chunk IDs remain.

## 6. How Persistent ChromaDB Storage Works

- Vectors and metadata are written to disk under `chroma_db/` via `chromadb.PersistentClient(path="chroma_db")`.
- `chroma_db/index_state.json` records the PDF's SHA-256 hash, embedding model name, `chunk_size`, `chunk_overlap`, ingestion statistics, and expected chunk count.
- On every startup or query, `ensure_indexed()` compares the current PDF's SHA-256 hash and settings against `index_state.json` and verifies `collection.count()` matches the stored count.
- **Verified idempotency:** Re-running `python main.py ingest` immediately logged `Loaded existing persistent index (no re-indexing needed)` with the exact same timestamp (`2026-12-14T07:10:03.607477+00:00`) and regenerated zero embeddings.
- If the PDF content or chunking/model configuration changes (or `--force` is passed), the collection is cleanly rebuilt.

## 7. Environment Variable & API Key Setup

1. Copy `.env.example` to `.env`.
2. Set your Gemini API key from Google AI Studio:

```env
GEMINI_API_KEY=your_actual_api_key_here
```

`.env` is excluded by `.gitignore`. Never commit or hardcode API keys.

Optional environment overrides: `GEMINI_MODEL` (`gemini-3.8-flash`), `EMBEDDING_MODEL_NAME` (`sentence-transformers/all-MiniLM-L6-v2`), `CHUNK_SIZE` (`900`), `CHUNK_OVERLAP` (`180`), `TOP_K` (`5`), `MAX_COSINE_DISTANCE` (`0.78`), `PDF_PATH`, `CHROMA_DB_DIR`, `CHROMA_COLLECTION_NAME`.

## 8. Installation

```bash
cd bi-weekly-1
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Confidential PDF Notice:** The assigned handbook carries a *"Confidential Assessment Corpus - Do Not Distribute"* notice and is intentionally excluded from this public repository via `.gitignore` (`data/*.pdf`). Place your authorized local copy at `data/mirai_academic_and_hostel_handbook_50p.pdf` before running ingestion or the app.

## 9. Running the Application & CLI

### Ingest PDF (only re-indexes if PDF/config changed)
```bash
python main.py ingest
```

### Inspect Index & Configuration Status
```bash
python main.py status
```

### Ask a Single Question
```bash
python main.py ask "What is the late fee per day for failing to clear outstanding dues?"
```

### Launch the Streamlit Web App
```bash
streamlit run app.py
```

## 10. Mandatory `answer(question: str) -> dict` Function

Importable independently of Streamlit from either `src.rag_pipeline` or `src`:

```python
from src.rag_pipeline import answer

result = answer(
    "Within how many days after recovery must a student submit supporting documents for Medical Leave?"
)
# Returns:
# {
#     "answer": "<generated answer or [not found]>",
#     "sources": ["Page 24", "chunk_24_01"]   # [] when [not found]
# }
```

## 11. Running Tests & Assessment

### Offline Unit Tests (mocked Gemini & synthetic PDF in `tmp_path`)
```bash
pytest -v -k "not test_live_assessment_questions_end_to_end"
```
Result: **14 passed** (3.61s) — covering page preservation, empty-page detection, missing PDF error, chunking stability/overlap/metadata, ChromaDB persistence across reload, hash-based skip vs. re-index on change, empty question, grounded prompt/citations, stripping hallucinated chunk IDs, `[not found]` normalization, low-similarity short-circuit, API/DB error handling, `temperature=0.0` verification, and transient `503` retry logic.

### Live End-to-End Assessment Run (Q1–Q5)
```bash
python main.py assess --output assessment_results.json
```
Result: **5/5 PASS** (recorded in [`assessment_results.json`](assessment_results.json)).

*(Note: During the initial live run, Q3 hit a transient HTTP `503 Service Unavailable` from `gemini-3.8-flash` and failed gracefully without hallucinating. After adding exponential-backoff retry handling for `429/500/502/503/504`, the full Q1–Q5 run and live Streamlit run both completed 5/5 cleanly.)*

### Additional Live Grounding Checks
- **Unsupported out-of-domain question:** `python main.py ask "Who is the current Prime Minister of Japan?"` → `{"answer": "[not found]", "sources": []}` (short-circuited on similarity threshold without calling Gemini).
- **Additional in-PDF fact (Page 18, Section 5.2):** `python main.py ask "What is the late fee per day for failing to clear outstanding dues?"` → `{"answer": "Rs. 100 per day", "sources": ["Page 18", "chunk_18_01"]}`.

## 12. Five Mandatory Assessment Questions — Expected vs. Actual

Expected answers were derived independently by scanning and reading all 50 pages of `mirai_academic_and_hostel_handbook_50p.pdf` directly with PyMuPDF. Only five formal policy sections appear across the 50 pages (Pages 7, 18, 24, 38, and 45); swimming pool/squash fees and Wi-Fi credentials do not appear anywhere in the document.

### Q1
- **Question:** I have 72% attendance this semester. How many attendance marks will I receive, and am I eligible to appear for the final examination?
- **Expected Answer from PDF:** Attendance carries 10% weightage (`60% to 74.99%`: **4 marks**). Minimum **75% attendance** is mandatory to sit for the End-Semester Final Examination. With 72%, the student receives **4 marks** and is strictly **DEBARRED (not eligible)** from appearing in the Final Exam for that subject unless condoned via an approved medical exemption buffer (up to 15%).
- **PDF Page Reference:** Page 7 (`SECTION 3.4: STANDARD ATTENDANCE EVALUATION & DEBARMENT POLICY`)
- **Actual Generated Answer:** You will receive 4 marks for attendance, but you are strictly debarred (not eligible) from appearing in the final examination unless condoned via an approved medical exemption buffer (up to 15%).
- **Actual Generated Source References:** `["Page 7", "chunk_07_01", "chunk_07_02"]`
- **Result:** **PASS**

### Q2
- **Question:** Within how many days after recovery must a student submit supporting documents for Medical Leave? What happens if the documents are submitted after this period?
- **Expected Answer from PDF:** Supporting documents (registered medical practitioner certificate, prescription, and discharge summary) must be submitted to the Campus Manager within **7 days of recovery** (counted from the last day of illness or treatment). Requests submitted **after the 7-day window will NOT be accepted under any circumstances**, and the absence is treated as a **regular unauthorized absence** counting against attendance with **zero relaxation granted**, even if the illness was genuine.
- **PDF Page Reference:** Page 24 (`SECTION 7.1: 7-DAY SUBMISSION RULE FOR MEDICAL LEAVE & DUTY LEAVE`)
- **Actual Generated Answer:** Supporting documents for Medical Leave must be submitted within 7 days of recovery. If submitted after this window, requests will not be accepted under any circumstances, and the absence will be treated as a regular unauthorized absence that counts against the student’s attendance percentage with zero relaxation granted.
- **Actual Generated Source References:** `["Page 24", "chunk_24_01"]`
- **Result:** **PASS**

### Q3
- **Question:** What is the monthly subscription fee for using the campus swimming pool and indoor squash court?
- **Expected Answer from PDF:** `[not found]` (swimming pool, squash court, and monthly subscription fees are not mentioned anywhere in the 50-page PDF; only a Rs. 100/day late fee for unpaid dues appears on Page 18, and "gym wear" in the dress code on Page 45).
- **PDF Page Reference:** Not present in PDF
- **Actual Generated Answer:** `[not found]`
- **Actual Generated Source References:** `[]`
- **Result:** **PASS**

### Q4
- **Question:** What minimum percentage of batch-student support is required to propose a new student club, and which authority reviews the proposal first?
- **Expected Answer from PDF:** Verifiable support from at least **40% of the total batch students** is required. Once met, the formal proposal and budget must first be submitted to the designated **Faculty Coordinator** for initial review and feasibility approval before forwarding to Management. Students must never bypass the Faculty Coordinator to approach Management directly.
- **PDF Page Reference:** Page 38 (`SECTION 10.2: PROPOSING NEW STUDENT CLUBS & APPROVAL WORKFLOW`)
- **Actual Generated Answer:** A minimum of at least 40% batch-student support is required, and the proposal must first be submitted to the designated Faculty Coordinator for initial review and feasibility approval.
- **Actual Generated Source References:** `["Page 38", "chunk_38_01"]`
- **Result:** **PASS**

### Q5
- **Question:** What is the default WPA2 password for the Mirai_Student_5G campus Wi-Fi network?
- **Expected Answer from PDF:** `[not found]` (Wi-Fi networks, SSIDs, WPA2, and passwords are not mentioned anywhere in the 50-page PDF).
- **PDF Page Reference:** Not present in PDF
- **Actual Generated Answer:** `[not found]`
- **Actual Generated Source References:** `[]`
- **Result:** **PASS**

### Summary Table

| ID | Topic | PDF Page | Top Retrieved Hit (Similarity) | Actual Sources | Result |
| --- | --- | --- | --- | --- | --- |
| Q1 | 72% attendance marks & eligibility | Page 7 | `chunk_07_02` (`0.6742`) | `["Page 7", "chunk_07_01", "chunk_07_02"]` | **PASS** |
| Q2 | Medical leave 7-day deadline & penalty | Page 24 | `chunk_24_01` (`0.6556`) | `["Page 24", "chunk_24_01"]` | **PASS** |
| Q3 | Swimming pool & squash subscription fee | Not in PDF | `chunk_18_01` (`0.3612`, unrelated late fee) | `[]` (`[not found]`) | **PASS** |
| Q4 | Student club batch % & first authority | Page 38 | `chunk_38_01` (`0.5821`) | `["Page 38", "chunk_38_01"]` | **PASS** |
| Q5 | `Mirai_Student_5G` WPA2 password | Not in PDF | `chunk_38_01` (`0.4148`, unrelated club rule) | `[]` (`[not found]`) | **PASS** |

## 13. Execution Screenshots

All screenshots below were captured directly from the running Streamlit application at `http://localhost:8501` after clicking **Run All 5 Questions** against the live persistent ChromaDB index and Gemini API:

### Landing View & Sidebar Status
![Landing view and sidebar status](screenshots/01_home_and_status.png)

### Q1 — Grounded Answer & Verified Sources
![Q1 grounded answer and sources](screenshots/02_q1_result.png)

### Q2 (Grounded) & Q3 (`[not found]`)
![Q2 and Q3 results](screenshots/03_q2_q3_results.png)

### Q4 (Grounded) & Q5 (`[not found]`)
![Q4 and Q5 results](screenshots/04_q4_q5_results.png)

### Expanded Retrieved-Chunk Inspector (Q1)
![Q1 expanded retrieved chunks inspector](screenshots/05_q1_retrieved_chunks.png)
