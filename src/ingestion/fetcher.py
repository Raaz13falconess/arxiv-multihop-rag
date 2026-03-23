import arxiv
import json
import time
from pathlib import Path
from loguru import logger
from tqdm import tqdm

def fetch_papers(
        category: str = "cs.AI",
        max_papers: int = 5000,
        output_path: str = "data/raw/papers.json") -> list[dict]:
    
    output = Path(output_path)
    if output.exists():
        logger.info(f"Loading cached papers from {output}")
        return json.loads(output.read_text())
    
    logger.info(f"Fetching up to {max_papers} papers from arxiv [{category}]...")

    search = arxiv.Search(
        query= f"cat:{category}",
        max_results=max_papers,
        sort_by= arxiv.SortCriterion.SubmittedDate,
        sort_order= arxiv.SortOrder.Descending,
    )

    papers = []
    client = arxiv.Client(page_size=100, delay_seconds=3, num_retries=3)

    for result in tqdm(client.results(search), total=max_papers, desc="Fetching"):
        papers.append({
            "arxiv_id": result.entry_id.split("/")[-1],
            "title": result.title,
            "abstract": result.summary,
            "authors": [a.name for a in result.authors],
            "published": result.published.isoformat(),
            "categories": result.categories,
            "pdf_url": result.pdf_url,
        })
        time.sleep(0.1)
    
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(papers, indent=2))
    logger.success(f"Saved {len(papers)} papers to {output}")

    return papers

