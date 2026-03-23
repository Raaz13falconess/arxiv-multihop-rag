from loguru import logger

def chunk_text(text: str, chunk_size: int = 400, overlap: int = 50) -> list[str]:
    words = text.split()
    if len(words) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
    
    return chunks

def build_chunk_records(papers: list[dict], pdf_sections: dict[str, list[dict]], chunk_size: int = 400, overlap: int = 50) -> list[dict]:

    records = []
    chunk_id = []

    for paper in papers:
        aid = paper["arxiv_id"]

        if aid in pdf_sections:
            
            for section in pdf_sections[aid]:
                for chunk in chunk_text(section["text"], chunk_size, overlap):
                    if len(chunk.split()) < 30:
                        continue
                    records.append({
                        "chunk_id": chunk_id, 
                        "arxiv_id": aid,
                        "title": paper["title"],
                        "authors": paper["authors"],
                        "published": paper["published"],
                        "section": section["section"],
                        "text": chunk,
                        "source": "pdf",
                    })
                    chunk_id += 1
        else:
            records.append({
                "chunk_id": chunk_id,
                "arxiv_id": aid,
                "title": paper["title"],
                "authors": paper["authors"],
                "published": paper["published"],
                "section": "Abstract",
                "text": paper["abstract"],
                "source": "abstract",
            })
            chunk_id += 1
    
    logger.success(f"Built {len(records)} chunk records from {len(papers)} papers")
    return records