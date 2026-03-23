import os
from tqdm import tqdm
from loguru import logger
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct


EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
VECTOR_DIM = 768
BATCH_SIZE = 64


def get_qdrant_client() -> QdrantClient:
    url = os.getenv("QDRANT_URL", "http://localhost:6333")
    return QdrantClient(url=url)


def setup_collection(client: QdrantClient, collection_name: str) -> None:
    existing = [c.name for c in client.get_collections().collections]
    if collection_name in existing:
        logger.info(f"Collection '{collection_name}' already exists — skipping creation")
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
    )
    logger.success(f"Created Qdrant collection '{collection_name}'")


def embed_and_upload(
    records: list[dict],
    collection_name: str = "arxiv_chunks",
) -> None:
    client = get_qdrant_client()
    setup_collection(client, collection_name)

    existing_count = client.count(collection_name).count
    if existing_count >= len(records):
        logger.info(f"All {len(records)} chunks already in Qdrant — nothing to do")
        return
    records = records[existing_count:]
    logger.info(f"Embedding {len(records)} chunks (resuming from {existing_count})...")

    model = SentenceTransformer(EMBEDDING_MODEL)

    for i in tqdm(range(0, len(records), BATCH_SIZE), desc="Embedding & uploading"):
        batch = records[i : i + BATCH_SIZE]
        texts = [r["text"] for r in batch]
        vectors = model.encode(texts, show_progress_bar=False, normalize_embeddings=True)

        points = [
            PointStruct(
                id=r["chunk_id"],
                vector=v.tolist(),
                payload={k: r[k] for k in r if k != "chunk_id"},
            )
            for r, v in zip(batch, vectors)
        ]
        client.upsert(collection_name=collection_name, points=points)

    logger.success(f"Uploaded all chunks to Qdrant collection '{collection_name}'")