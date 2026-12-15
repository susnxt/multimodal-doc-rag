import inspect
import os
import sys
import time
import statistics
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
load_dotenv()

from app.retrieval import HybridRetriever
import app.rag_engine as rag_mod

# 12 natural, human-style queries grounded in your actual Neon documents
EVAL_SET = [
    {
        "query": "Who was listed on the routing list for the RJRT PR approval form from January 1993?",
        "expected_files": ["sample_00_train_0.png"],
    },
    {
        "query": "What was the subject of C. J. Cook's May 8, 1995 R&D memo to R. H. Honeycutt at Brown & Williamson?",
        "expected_files": ["sample_01_train_3.png", "sample_02_train_4.png", "sample_03_train_5.png"],
    },
    {
        "query": "Which brainstorming ideas were reviewed in the May 1995 Brown & Williamson memo?",
        "expected_files": ["sample_02_train_4.png", "sample_03_train_5.png", "sample_01_train_3.png"],
    },
    {
        "query": "What replaced the rotometer in the smoke run apparatus to give more precise flow settings?",
        "expected_files": ["sample_04_train_6.png"],
    },
    {
        "query": "What is the model number of the Hastings mass flow meter used before each smoke run?",
        "expected_files": ["sample_04_train_6.png"],
    },
    {
        "query": "What did Ted Sanders write to Dr. K. S. Houghton on June 11, 1990 regarding paper technology?",
        "expected_files": ["sample_05_train_7.png", "sample_06_train_9.png", "sample_07_train_10.png"],
    },
    {
        "query": "What updates were reported on Reduced Sidestream technology in the June 1990 Philip Morris memo?",
        "expected_files": ["sample_06_train_9.png", "sample_07_train_10.png", "sample_05_train_7.png"],
    },
    {
        "query": "Who sent the Flavor Development Monthly Summary for April 1990 to James L. Myracle?",
        "expected_files": ["sample_08_train_11.png", "sample_09_train_12.png", "sample_10_train_13.png", "sample_11_train_14.png"],
    },
    {
        "query": "What project updates were covered in the April 27, 1990 Flavor Development summary?",
        "expected_files": ["sample_09_train_12.png", "sample_10_train_13.png", "sample_11_train_14.png", "sample_08_train_11.png"],
    },
    {
        "query": "What is the franchise retention rate for B&W Carlton in the Consumer Dynamics report?",
        "expected_files": ["sample_12_train_15.png", "sample_13_train_16.png", "sample_14_train_17.png"],
    },
    {
        "query": "What percentage of B&W Carlton consumers are single brand users in the franchise?",
        "expected_files": ["sample_12_train_15.png", "sample_13_train_16.png", "sample_14_train_17.png"],
    },
    {
        "query": "Compare the rate of switching losses versus quitting losses for B&W Carlton.",
        "expected_files": ["sample_12_train_15.png", "sample_13_train_16.png", "sample_14_train_17.png"],
    },
]


def resolve_rag_callable():
    """Finds the generator class or function inside app.rag_engine automatically."""
    classes = [
        obj for _, obj in inspect.getmembers(rag_mod, inspect.isclass)
        if obj.__module__ == rag_mod.__name__
    ]
    if classes:
        instance = classes[0]()
        for method_name in ("answer_question", "generate_answer", "query", "run", "answer", "generate"):
            if hasattr(instance, method_name):
                return getattr(instance, method_name)

    funcs = [
        obj for _, obj in inspect.getmembers(rag_mod, inspect.isfunction)
        if obj.__module__ == rag_mod.__name__
    ]
    if funcs:
        return funcs[0]

    raise RuntimeError(f"Could not find a callable in app.rag_engine: {dir(rag_mod)}")


def invoke_rag(rag_fn, query: str, results: list, top_k: int):
    """Calls rag_fn regardless of whether it takes (query, top_k) or (query, chunks)."""
    params = list(inspect.signature(rag_fn).parameters.keys())
    if len(params) == 1:
        return rag_fn(query)
    second = params[1].lower()
    if "k" in second:
        return rag_fn(query, top_k)
    return rag_fn(query, results)


def run_benchmark(top_k: int = 4):
    retriever = HybridRetriever()
    rag_fn = resolve_rag_callable()

    search_fn = getattr(retriever, "search", None) or getattr(retriever, "retrieve")

    # Warm-up query so initial model loading and Neon connection don't skew latency
    _ = search_fn(EVAL_SET[0]["query"], top_k=top_k)

    hits = 0
    mrr_scores = []
    retrieval_ms = []
    e2e_ms = []

    for i, item in enumerate(EVAL_SET, 1):
        q = item["query"]
        targets = set(item["expected_files"])

        t0 = time.perf_counter()
        results = search_fn(q, top_k=top_k)
        t1 = time.perf_counter()
        ret_time = (t1 - t0) * 1000
        retrieval_ms.append(ret_time)

        returned_files = [
            r.get("filename") or r.get("source") or r.get("doc_name")
            for r in results
        ]

        matched_ranks = [
            idx + 1 for idx, fname in enumerate(returned_files) if fname in targets
        ]
        if matched_ranks:
            hits += 1
            mrr_scores.append(1.0 / matched_ranks[0])
            matched = True
        else:
            mrr_scores.append(0.0)
            matched = False

        t2 = time.perf_counter()
        _ = invoke_rag(rag_fn, q, results, top_k)
        t3 = time.perf_counter()
        gen_time = (t3 - t2) * 1000

        # If rag_fn internally runs retrieval itself, use its total time; otherwise add ret_time + gen_time
        second_param = list(inspect.signature(rag_fn).parameters.keys())[1:2]
        takes_chunks = bool(second_param and "k" not in second_param[0].lower())
        total_e2e = (ret_time + gen_time) if takes_chunks else gen_time
        e2e_ms.append(total_e2e)

        print(f"[{i}/{len(EVAL_SET)}] Hit={matched} | Ret={ret_time:.0f}ms | E2E={total_e2e:.0f}ms")
        time.sleep(2.1)

    n = len(EVAL_SET)
    hit_rate = (hits / n) * 100
    mrr = sum(mrr_scores) / n
    ret_p50 = statistics.median(retrieval_ms)
    ret_p95 = sorted(retrieval_ms)[max(0, int(0.95 * n) - 1)]
    e2e_p50 = statistics.median(e2e_ms)
    e2e_p95 = sorted(e2e_ms)[max(0, int(0.95 * n) - 1)]

    print("\n================ FINAL BENCHMARK SUMMARY ================")
    print(f"Queries Evaluated:              {n} (Top-K = {top_k})")
    print(f"Retrieval Hit Rate@{top_k}:           {hit_rate:.1f}% ({hits}/{n})")
    print(f"Mean Reciprocal Rank (MRR@{top_k}):   {mrr:.3f}")
    print(f"Retrieval + Rerank Latency:     p50 = {ret_p50:.0f} ms | p95 = {ret_p95:.0f} ms")
    print(f"End-to-End RAG Latency (Groq):  p50 = {e2e_p50:.0f} ms | p95 = {e2e_p95:.0f} ms")
    print("=========================================================")


if __name__ == "__main__":
    run_benchmark(top_k=4)