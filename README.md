# Distributed Multimodal Document Intelligence & RAG

An end-to-end document intelligence system that extracts text and structured entities from scanned enterprise forms, invoices, and memos, indexes dense vector embeddings in cloud PostgreSQL (`pgvector`), and answers user questions with grounded citations via hybrid retrieval and PyTorch cross-encoder re-ranking.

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