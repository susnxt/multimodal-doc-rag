# Distributed Multimodal Document Intelligence & RAG

An end-to-end document intelligence system that extracts text and structured entities from scanned enterprise forms, invoices, and memos, indexes dense vector embeddings in cloud PostgreSQL (`pgvector`), and answers user questions with grounded citations via hybrid retrieval and PyTorch cross-encoder re-ranking.

**[Live Demo App](https://doklens-rag.streamlit.app/)**

![Multimodal Document RAG Demo](assets/demo.png)

## Engineering Decisions & Trade-Offs

* **Decoupled Batch Ingestion vs. Online Serving:** Heavy PaddleOCR inference and PySpark DataFrame schema validation run offline in `ingestion/spark_ingest.py`, keeping the deployed Streamlit web container lightweight and responsive for low-latency query serving.
* **Two-Stage Hybrid Retrieval + Cross-Encoder Re-Ranking:** Combines `pgvector` cosine similarity search with PostgreSQL `ILIKE` keyword matching to capture both semantic meaning and exact invoice numbers/dates, then re-scores top candidates jointly using a PyTorch Cross-Encoder (`ms-marco-MiniLM-L-6-v2`).
* **Strict Grounding:** Enforces filename citations (`[filename.png]`) via system instructions and surfaces raw OCR evidence chunks so users can verify every claim.

## Evaluation & Latency Benchmarks

Measured across **12 domain-specific queries** over the indexed corpus (`25` scanned documents / `87` chunks, `Top-K = 4`):

| Metric | Measured Result | Notes |
| :--- | :--- | :--- |
| **Retrieval Hit Rate@4** | **100.0% (12/12)** | Hybrid `pgvector` cosine + SQL keyword search + Cross-Encoder |
| **Mean Reciprocal Rank (MRR@4)** | **1.000** | Target source ranked `#1` across all 12 test queries |
| **Retrieval + Re-Rank Latency** | **853 ms** (p50) / **1,000 ms** (p95) | BGE-small query embedding + Neon `pgvector` + `ms-marco-MiniLM-L-6-v2` |
| **End-to-End Cited RAG Latency** | **2.06 s** (p50) / **7.13 s** (p95) | Includes retrieval, re-ranking, and grounded Groq LLM synthesis |

## Architecture

1. **Batch OCR & Structured ETL (`ingestion/spark_ingest.py`)**
   - Extracts text from scanned document images using lightweight mobile OCR models (`PP-OCRv5_mobile_det` + `en_PP-OCRv5_mobile_rec`).
   - Validates and transforms the extracted corpus using **PySpark DataFrames** (`StructType` schema enforcement) and regex entity extraction (dates, monetary amounts, emails) stored as SQL `JSONB`.
   - Splits documents into overlapping word chunks (`120` words, `25`-word overlap) and encodes `384`-dimensional normalized embeddings with `BAAI/bge-small-en-v1.5`.
2. **Cloud Vector & Relational Storage (Neon PostgreSQL + `pgvector`)**
   - Stores document metadata (`documents`) and chunk embeddings (`document_chunks`) in serverless PostgreSQL with cosine distance (`<=>`) vector indexing.
3. **Two-Stage Hybrid Retrieval & Re-Ranking (`app/retrieval.py`)**
   - Combines `pgvector` semantic similarity search with PostgreSQL `ILIKE` keyword matching to capture both conceptual meaning and exact identifiers/numbers.
   - Re-ranks candidate chunks using a PyTorch Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) to score `(query, chunk)` pairs jointly before context assembly.
4. **Grounded Generation & Interactive UI (`app/rag_engine.py`, `app/streamlit_app.py`)**
   - Synthesizes answers via Groq API using strict system instructions that require filename citations (`[filename.png]`) and refuse unsupported claims.

## Local Setup

```bash
# 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate

# 2. Install web app dependencies
pip install -r requirements.txt

# 3. Configure environment variables in .env
# NEON_DATABASE_URL="postgresql://..."
# GROQ_API_KEY="gsk_..."

# 4. Launch the Streamlit application
streamlit run app/streamlit_app.py
