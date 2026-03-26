"""
A/B comparison: bi-encoder only vs bi-encoder + cross-encoder reranking.
Also tests the References section filter.

Run: python -m tests.test_retriever
"""
import time
from dotenv import load_dotenv
from src.retrieval.retriever import Retriever

load_dotenv()

QUERIES = [
    "How does RLHF reduce toxicity in language models?",
    "What are the compute tradeoffs of mixture of experts models?",
    "How do diffusion models compare to GANs for image synthesis?",
    "What is the role of layer normalization in transformer stability?",
]

EXCLUDE = ["References", "REFERENCES", "Bibliography"]


def print_result(i, chunk, show_ce=True):
    ce = f" | ce={chunk.cross_encoder_score:.3f}" if show_ce else ""
    print(f"  [{i}] bi={chunk.bi_encoder_score:.3f}{ce}")
    print(f"       {chunk.title[:65]}...")
    print(f"       section={chunk.section} | {chunk.published[:10]}")
    print(f"       \"{chunk.text[:120]}...\"")


def run():
    r = Retriever()

    for query in QUERIES:
        print(f"\n{'='*65}")
        print(f"Query: {query}")
        print(f"{'='*65}")

        # --- A: bi-encoder only ---
        print("\n  [A] Bi-encoder only (no reranking):")
        t0 = time.time()
        results_a = r.retrieve_no_rerank(query, top_k=3, exclude_sections=EXCLUDE)
        t_a = time.time() - t0
        for i, chunk in enumerate(results_a, 1):
            print_result(i, chunk, show_ce=False)
        print(f"  ⏱  {t_a:.2f}s")

        # --- B: with cross-encoder reranking ---
        print("\n  [B] Bi-encoder + cross-encoder reranking:")
        t0 = time.time()
        results_b = r.retrieve(query, top_k=3, candidate_pool=20, exclude_sections=EXCLUDE)
        t_b = time.time() - t0
        for i, chunk in enumerate(results_b, 1):
            print_result(i, chunk, show_ce=True)
        print(f"  ⏱  {t_b:.2f}s")

        # --- Delta ---
        if results_a and results_b:
            same = results_a[0].arxiv_id == results_b[0].arxiv_id
            print(f"\n  Top result {'unchanged' if same else 'CHANGED by reranking'}")

    print(f"\n{'='*65}")
    print("Week 2 retriever test complete.")


if __name__ == "__main__":
    run()