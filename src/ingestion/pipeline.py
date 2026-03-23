import os
from dotenv import load_dotenv
from loguru import logger
from src.ingestion.fetcher import fetch_papers
from src.ingestion.pdf_extractor import download_and_extract
from src.ingestion.chunker import build_chunk_records
from src.ingestion.embedder import embed_and_upload

load_dotenv()


def run_pipeline():
    category   = os.getenv("ARXIV_CATEGORY", "cs.AI")
    max_papers = int(os.getenv("ARXIV_MAX_PAPERS", 5000))
    max_pdfs   = int(os.getenv("PDF_MAX_PAPERS", 1000))
    chunk_size = int(os.getenv("CHUNK_SIZE", 400))
    chunk_overlap = int(os.getenv("CHUNK_OVERLAP", 50))
    collection = os.getenv("QDRANT_COLLECTION", "arxiv_chunks")

    logger.info("=== WEEK 1: Data Pipeline ===")

    # 1. Fetch metadata
    papers = fetch_papers(category=category, max_papers=max_papers)
    logger.info(f"Papers loaded: {len(papers)}")

    # 2. Download + extract PDFs
    pdf_sections = download_and_extract(papers, max_pdfs=max_pdfs)

    # 3. Chunk
    records = build_chunk_records(papers, pdf_sections, chunk_size, chunk_overlap)

    # 4. Embed + upload to Qdrant
    embed_and_upload(records, collection_name=collection)

    logger.success("Pipeline complete. Run the sanity check next.")


if __name__ == "__main__":
    run_pipeline()