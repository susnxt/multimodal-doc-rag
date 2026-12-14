import os
import psycopg2
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, CrossEncoder

load_dotenv()
NEON_URL = os.getenv("NEON_DATABASE_URL")


class HybridRetriever:
    """
    Two-stage retrieval engine:
    1. Hybrid SQL + pgvector candidate retrieval from Neon PostgreSQL.
    2. PyTorch Cross-Encoder re-ranking on CPU for high precision.
    """

    def __init__(self):
        self.embed_model = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
        self.reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")

    def search(self, query: str, top_k: int = 4, candidate_limit: int = 12) -> list[dict]:
        # 1. Convert the user's question into a 384-number query vector
        query_vec = self.embed_model.encode([query], normalize_embeddings=True)[0].tolist()
        vec_str = str(query_vec)

        conn = psycopg2.connect(NEON_URL)
        cur = conn.cursor()

        # 2A. Vector similarity search via pgvector cosine distance (<=>)
        cur.execute(
            """
            SELECT c.chunk_id, d.filename, c.page_num, c.chunk_text,
                   d.extracted_entities, 1 - (c.embedding <=> %s::vector) AS vec_score
            FROM document_chunks c
            JOIN documents d ON c.doc_id = d.doc_id
            ORDER BY c.embedding <=> %s::vector
            LIMIT %s;
            """,
            (vec_str, vec_str, candidate_limit),
        )
        vector_hits = cur.fetchall()

        # 2B. Keyword search for exact dates, IDs, or names
        keywords = [w.strip(".,?!\"'") for w in query.split() if len(w.strip(".,?!\"'")) > 3]
        keyword_hits = []
        if keywords:
            like_patterns = [f"%{kw}%" for kw in keywords[:4]]
            cur.execute(
                """
                SELECT c.chunk_id, d.filename, c.page_num, c.chunk_text,
                       d.extracted_entities, 0.5 AS vec_score
                FROM document_chunks c
                JOIN documents d ON c.doc_id = d.doc_id
                WHERE c.chunk_text ILIKE ANY(%s)
                LIMIT %s;
                """,
                (like_patterns, candidate_limit),
            )
            keyword_hits = cur.fetchall()

        cur.close()
        conn.close()

        # 3. Merge and deduplicate candidates by chunk_id
        candidates_map = {}
        for row in vector_hits + keyword_hits:
            chunk_id, filename, page_num, chunk_text, entities, vec_score = row
            if chunk_id not in candidates_map:
                candidates_map[chunk_id] = {
                    "chunk_id": chunk_id,
                    "filename": filename,
                    "page_num": page_num,
                    "chunk_text": chunk_text,
                    "entities": entities,
                    "vector_score": float(vec_score),
                }

        candidates = list(candidates_map.values())
        if not candidates:
            return []

        # 4. PyTorch Cross-Encoder re-ranking: score every (query, chunk_text) pair
        pairs = [(query, item["chunk_text"]) for item in candidates]
        rerank_scores = self.reranker.predict(pairs)

        for item, score in zip(candidates, rerank_scores):
            item["rerank_score"] = float(score)

        # Sort highest re-ranker score first and return the top_k chunks
        candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
        return candidates[:top_k]


if __name__ == "__main__":
    retriever = HybridRetriever()
    sample_query = "What dates, amounts, or names are mentioned in the documents?"
    print(f"\nTesting Hybrid Search for: '{sample_query}'\n")
    results = retriever.search(sample_query, top_k=3)
    for rank, hit in enumerate(results, start=1):
        print(f"#{rank} | File: {hit['filename']} | Re-rank Score: {hit['rerank_score']:.3f}")
        print(f"   Preview: {hit['chunk_text'][:140]}...\n")