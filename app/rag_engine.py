import os
from dotenv import load_dotenv
from groq import Groq
from app.retrieval import HybridRetriever

load_dotenv()


class MultimodalRAGEngine:
    """
    Connects HybridRetriever (Neon pgvector + PyTorch Cross-Encoder)
    to Groq for strictly grounded question-answering with citations.
    """

    def __init__(self, model_id: str = "openai/gpt-oss-120b"):
        self.retriever = HybridRetriever()
        self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        self.model_id = model_id

    def answer_question(self, query: str, top_k: int = 4) -> dict:
        # 1. Retrieve and re-rank top matching document chunks from Neon
        sources = self.retriever.search(query, top_k=top_k)

        if not sources:
            return {
                "answer": "I could not find any matching documents in the database.",
                "sources": [],
            }

        # 2. Format retrieved chunks into numbered evidence blocks
        context_blocks = []
        for idx, hit in enumerate(sources, start=1):
            block = (
                f"[Document {idx} | File: {hit['filename']} | "
                f"Page: {hit['page_num']} | Relevance Score: {hit['rerank_score']:.2f}]\n"
                f"{hit['chunk_text']}"
            )
            context_blocks.append(block)

        context_str = "\n\n---\n\n".join(context_blocks)

        system_instruction = (
            "You are a precise enterprise document analyst. Answer the user's question "
            "using ONLY the provided scanned document excerpts below. "
            "Every factual claim must cite its source filename in brackets like [sample_00_train_0.png]. "
            "If the excerpts do not contain enough information to answer, state that clearly "
            "and do not invent details."
        )

        user_prompt = f"RETRIEVED DOCUMENT EXCERPTS:\n{context_str}\n\nUSER QUESTION:\n{query}"

        # 3. Generate grounded answer using Groq Chat Completions API
        completion = self.client.chat.completions.create(
            model=self.model_id,
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
            max_completion_tokens=1024,
        )

        return {
            "answer": completion.choices[0].message.content,
            "sources": sources,
        }


if __name__ == "__main__":
    engine = MultimodalRAGEngine()
    test_q = "Summarize the key dates, organizations, or amounts found in these documents."
    print(f"\nAsking: {test_q}\n")
    result = engine.answer_question(test_q, top_k=4)
    print("--- Groq Grounded Answer ---")
    print(result["answer"])
    print("\n--- Sources Used ---")
    for s in result["sources"]:
        print(f"  - {s['filename']} (re-rank score: {s['rerank_score']:.3f})")