import os
from dataclasses import dataclass
from dotenv import load_dotenv
from loguru import logger
from sentence_transformers import SentenceTransformer, CrossEncoder
from qdrant_client import QdrantClient
from qdrant_client.models import Filter, FieldCondition, MatchText

load_dotenv()

BI_ENCODER_MODEL    = "sentence-transformers/all-mpnet-base-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@dataclass
class RetrievedChunk:
    text: str
    arxiv_id: str
    title: str
    authors: list[str]
    published: str
    section: str
    bi_encoder_score: float
    cross_encoder_score: float


class Retriever:
    """
    Two-stage retriever:
      Stage 1 — bi-encoder (fast, high recall): fetch top-20 candidates
      Stage 2 — cross-encoder (slow, high precision): rerank to top-k
    """

    def __init__(self, collection: str | None = None):
        self.collection = collection or os.getenv("QDRANT_COLLECTION", "arxiv_chunks")
        logger.info("Loading bi-encoder...")
        self.bi_encoder = SentenceTransformer(BI_ENCODER_MODEL)
        logger.info("Loading cross-encoder...")
        self.cross_encoder = CrossEncoder(CROSS_ENCODER_MODEL)
        self.qdrant = QdrantClient(url=os.getenv("QDRANT_URL", "http://localhost:6333"))
        logger.success("Retriever ready")

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_pool: int = 20,
        year_min: int | None = None,
        year_max: int | None = None,
        exclude_sections: list[str] | None = None,
    ) -> list[RetrievedChunk]:

        # --- Stage 1: bi-encoder vector search ---
        query_vec = self.bi_encoder.encode(
            query, normalize_embeddings=True
        ).tolist()

        # Build optional metadata filters
        must_not = []
        if exclude_sections:
            for sec in exclude_sections:
                must_not.append(
                    FieldCondition(key="section", match=MatchText(text=sec))
                )

        qdrant_filter = Filter(must_not=must_not) if must_not else None

        candidates = self.qdrant.query_points(
            collection_name=self.collection,
            query=query_vec,
            limit=candidate_pool,
            query_filter=qdrant_filter,
        ).points

        if not candidates:
            return []

        # --- Stage 2: cross-encoder reranking ---
        pairs = [(query, c.payload["text"]) for c in candidates]
        ce_scores = self.cross_encoder.predict(pairs)

        ranked = sorted(
            zip(candidates, ce_scores),
            key=lambda x: x[1],
            reverse=True,
        )

        return [
            RetrievedChunk(
                text=c.payload["text"],
                arxiv_id=c.payload["arxiv_id"],
                title=c.payload["title"],
                authors=c.payload.get("authors", []),
                published=c.payload.get("published", ""),
                section=c.payload.get("section", ""),
                bi_encoder_score=float(c.score),
                cross_encoder_score=float(score),
            )
            for c, score in ranked[:top_k]
        ]

    def retrieve_no_rerank(
        self,
        query: str,
        top_k: int = 5,
        exclude_sections: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Bi-encoder only — used for A/B comparison."""
        query_vec = self.bi_encoder.encode(
            query, normalize_embeddings=True
        ).tolist()

        must_not = []
        if exclude_sections:
            for sec in exclude_sections:
                must_not.append(
                    FieldCondition(key="section", match=MatchText(text=sec))
                )
        qdrant_filter = Filter(must_not=must_not) if must_not else None

        candidates = self.qdrant.query_points(
            collection_name=self.collection,
            query=query_vec,
            limit=top_k,
            query_filter=qdrant_filter,
        ).points

        return [
            RetrievedChunk(
                text=c.payload["text"],
                arxiv_id=c.payload["arxiv_id"],
                title=c.payload["title"],
                authors=c.payload.get("authors", []),
                published=c.payload.get("published", ""),
                section=c.payload.get("section", ""),
                bi_encoder_score=float(c.score),
                cross_encoder_score=0.0,
            )
            for c in candidates
        ]