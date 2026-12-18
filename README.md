# Hybrid Research Paper & Citation Finder (Endee Vector DB)

A semantic search and citation retrieval API built with **Endee Cloud**, **FastAPI**, and **Sentence-Transformers**. Users can query AI, ML, and Cybersecurity research papers in plain English, apply metadata filters (`topic`, `min_year`), and receive ranked matches along with instant **APA** and **BibTeX** citations.

---

## 1. Overview & Problem Statement

Traditional keyword search fails when researchers don't remember the exact terminology or title of a paper (e.g., searching *"how to explain black-box ML predictions"* won't match *"SHAP"* via exact string matching).

This project solves that by combining:
- **Semantic vector search** to match queries by meaning rather than exact words.
- **Metadata filtering** to narrow results by research `topic` and publication `year`.
- **Automated citation formatting** to return ready-to-use APA and BibTeX entries alongside similarity scores and query latency.

---

## 2. System Architecture

```text
User Query (plain English + optional filters)
        │
        ▼
Sentence-Transformers (all-MiniLM-L6-v2, 384-dim, normalized)
        │
        ▼
Endee Cloud Vector DB (cosine similarity, int8 quantization)
  ├── Metadata filtering: topic ($eq), year ($gte)
  └── Top-K vector retrieval
        │
        ▼
FastAPI Backend (/search)
  └── Returns ranked papers, similarity scores, APA/BibTeX citations & latency_ms
```

### Project Structure

```text
├── data/
│   └── papers.json          # Research paper corpus with abstracts & metadata
├── src/
│   ├── __init__.py
│   ├── schemas.py           # Pydantic request/response models
│   ├── embedder.py          # Sentence-Transformers embedding pipeline
│   ├── endee_store.py       # Endee Cloud SDK wrapper
│   └── app.py               # FastAPI server & citation formatter
├── scripts/
│   ├── ingest.py            # Embeds corpus & upserts into Endee
│   └── benchmark.py         # Evaluates Top-1 accuracy, Top-3 recall & latency
├── .env                     # Local Endee auth token (gitignored)
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 3. How Endee Is Used

All vector storage, indexing, filtering, and retrieval are powered by the official **Endee Python SDK** (`endee`) connected to **Endee Cloud**:

1. **Collection Creation (`create_collection`):** Creates a `research_papers` collection with a 384-dimensional vector field configured for `cosine` similarity and `int8` precision.
2. **Ingestion (`upsert`):** Stores each paper's embedding inside `fields.embedding`, full paper JSON inside `meta`, and searchable attributes (`topic`, `year`, `venue`) inside `filter`.
3. **Hybrid Search (`search`):** Executes Top-K nearest-neighbor vector search with optional metadata filter clauses (`{"topic": {"$eq": ...}}` and `{"year": {"$gte": ...}}`).

---

## 4. Benchmark Results

Evaluated across the 5 built-in semantic test queries in `scripts/benchmark.py` (measuring end-to-end local `all-MiniLM-L6-v2` embedding + Endee Cloud vector search):

| Metric | Value |
| :--- | :--- |
| **Top-1 Accuracy** | `4/5 (80.0%)` |
| **Top-3 Recall** | `5/5 (100.0%)` |
| **Average Latency** | `325.12 ms` |

### Per-Query Breakdown

| Query | Expected ID | Top-3 Returned IDs | Result |
| :--- | :--- | :--- | :--- |
| `how to explain black-box ML predictions` | `paper_002` | `['paper_002', 'paper_004', 'paper_006']` | Top-1 |
| `combining LLMs with vector database retrieval` | `paper_003` | `['paper_004', 'paper_003', 'paper_005']` | Top-3 |
| `fast nearest neighbor graph search` | `paper_005` | `['paper_005', 'paper_004', 'paper_008']` | Top-1 |
| `siamese network sentence embeddings` | `paper_008` | `['paper_008', 'paper_006', 'paper_003']` | Top-1 |
| `self-attention transformer without recurrence` | `paper_001` | `['paper_001', 'paper_006', 'paper_003']` | Top-1 |

Run `python -m scripts.benchmark` to reproduce these numbers on your machine.

---

## 5. Setup & Execution

### Prerequisites
- Python 3.10+
- An [Endee Cloud](https://app.endee.io/) account and Auth Token

### Installation

```bash
# 1. Create and activate virtual environment
python -m venv .venv

# Windows (PowerShell)
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt
```

### Configure Environment

Create a `.env` file in the project root:

```env
ENDEE_AUTH_TOKEN=your-endee-auth-token
```

### Run Ingestion, Benchmark & API

```bash
# 1. Embed and upsert papers into Endee Cloud
python -m scripts.ingest

# 2. Run retrieval accuracy & latency benchmark
python -m scripts.benchmark

# 3. Start the FastAPI server
uvicorn src.app:app --reload
```

### Example API Request

Open `http://127.0.0.1:8000/docs` or send a `POST` request to `/search`:

```bash
curl -X POST "[http://127.0.0.1:8000/search](http://127.0.0.1:8000/search)" \
  -H "Content-Type: application/json" \
  -d '{
    "query": "how to explain black-box ML models",
    "top_k": 3,
    "min_year": 2017
  }'
```

---

## 6. Future Improvements
- Expand `data/papers.json` using live ingestion from the public arXiv API.
- Add hybrid keyword (BM25) + vector re-ranking for acronym-heavy queries.
- Build a lightweight frontend UI for interactive filtering and one-click BibTeX copying.