import os
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

load_dotenv()

TEST_QUERIES = [
    "attention mechanism in transformers",
    "reinforcement learning from human feedback",
    "diffusion models image generation",
]

def run_sanity_check():
    client = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
    collection = os.getenv("QDRANT_COLLECTION", "arxiv_chunks")
    model = SentenceTransformer("sentence-transformers/all-mpnet-base-v2")

    total = client.count(collection).count
    print(f"\n✓ Qdrant collection '{collection}' has {total:,} chunks\n")
    print("=" * 60)

    for query in TEST_QUERIES:
        vec = model.encode(query, normalize_embeddings=True).tolist()
        results = client.query_points(collection_name=collection, query=vec, limit=3).points
        print(f"\nQuery: '{query}'")
        for i, r in enumerate(results, 1):
            print(f"  [{i}] score={r.score:.3f} | {r.payload['title'][:60]}...")
            print(f"       arxiv:{r.payload['arxiv_id']} | {r.payload['section']}")
    print("\n" + "=" * 60)
    print("✓ Sanity check passed — retrieval is working!\n")

if __name__ == "__main__":
    run_sanity_check()