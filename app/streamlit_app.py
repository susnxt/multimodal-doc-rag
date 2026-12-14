import os
import sys
import psycopg2
import streamlit as st
from dotenv import load_dotenv

# Ensure the project root is on sys.path when launched via `streamlit run`
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.rag_engine import MultimodalRAGEngine

load_dotenv()

st.set_page_config(
    page_title="Distributed Multimodal Document RAG",
    page_icon="📄",
    layout="wide",
)


@st.cache_resource(show_spinner="Loading BGE-small embeddings & PyTorch Cross-Encoder...")
def load_rag_engine() -> MultimodalRAGEngine:
    return MultimodalRAGEngine()


@st.cache_data(ttl=300)
def get_corpus_stats() -> tuple[int, int]:
    conn = psycopg2.connect(os.getenv("NEON_DATABASE_URL"))
    cur = conn.cursor()
    cur.execute(
        """
        SELECT
            (SELECT COUNT(*) FROM documents),
            (SELECT COUNT(*) FROM document_chunks);
        """
    )
    doc_count, chunk_count = cur.fetchone()
    cur.close()
    conn.close()
    return doc_count, chunk_count


# Sidebar: Architecture & Database Status
with st.sidebar:
    st.header("Pipeline Architecture")
    st.markdown(
        """
        - **Batch OCR & ETL:** PaddleOCR + PySpark
        - **Vector Store:** Neon PostgreSQL (`pgvector`)
        - **Dense Embeddings:** `BAAI/bge-small-en-v1.5` (384-d)
        - **Re-Ranker:** PyTorch `ms-marco-MiniLM-L-6-v2`
        - **Grounded LLM:** Groq API
        """
    )
    st.divider()
    try:
        total_docs, total_chunks = get_corpus_stats()
        col1, col2 = st.columns(2)
        col1.metric("Indexed Docs", total_docs)
        col2.metric("Vector Chunks", total_chunks)
    except Exception as e:
        st.error(f"Database status unavailable: {e}")

    st.divider()
    top_k = st.slider("Top-K Evidence Chunks", min_value=2, max_value=8, value=4)


# Main Workspace
st.title("📄 Multimodal Document Intelligence & RAG")
st.caption(
    "Query scanned enterprise forms, invoices, and memos indexed via OCR, pgvector, and PyTorch re-ranking."
)

engine = load_rag_engine()

# Quick sample prompts for effortless testing
sample_questions = [
    "Summarize the key dates, organizations, or monetary amounts in these documents.",
    "Which documents mention invoices, payments, or dollar totals?",
    "List any people, titles, or contact details found across the scanned records.",
]

st.markdown("**Try a sample query:**")
preset_cols = st.columns(len(sample_questions))
selected_preset = ""
for idx, (col, q_text) in enumerate(zip(preset_cols, sample_questions)):
    if col.button(f"Sample {idx + 1}", help=q_text, use_container_width=True):
        selected_preset = q_text

query = st.text_input(
    "Ask a question across your scanned documents:",
    value=selected_preset,
    placeholder="e.g., What total amount or date is listed on the invoice?",
)

if st.button("Search & Generate Answer", type="primary") and query.strip():
    with st.spinner("Running hybrid SQL + pgvector search, PyTorch re-ranking, and Groq synthesis..."):
        result = engine.answer_question(query.strip(), top_k=top_k)

    st.subheader("Grounded Answer")
    st.markdown(result["answer"])

    st.subheader("Retrieved & Re-Ranked Evidence")
    if not result["sources"]:
        st.info("No matching document chunks were retrieved.")
    else:
        for rank, src in enumerate(result["sources"], start=1):
            label = (
                f"#{rank} • {src['filename']} (Page {src['page_num']}) "
                f"— Cross-Encoder Score: {src['rerank_score']:.3f} | "
                f"Vector Sim: {src['vector_score']:.3f}"
            )
            with st.expander(label, expanded=(rank == 1)):
                st.write(src["chunk_text"])
                if src.get("entities"):
                    st.caption(f"Extracted SQL JSONB Entities: `{src['entities']}`")