import fitz
import requests
import time
from pathlib import Path
from loguru import logger
from tqdm import tqdm

def download_pdf(arxiv_id: str, pdf_url: str, pdf_dir: str = "data/pdfs") -> Path | None:
    pdf_path = Path(pdf_dir) / f"{arxiv_id}.pdf"
    if pdf_path.exists():
        return pdf_path
    
    try:
        r = requests.get(pdf_url, timeout=30, headers={"User-Agent": "ResearchBot/1.0"})
        r.raise_for_status()
        pdf_path.write_bytes(r.content)
        return pdf_path
    except Exception as e:
        logger.warning(f"Failed to download {arxiv_id}: {e}")
        return None
    
def extract_text_from_pdf(pdf_path: Path) -> list[dict]:

    doc = fitz.open(pdf_path)
    sections = []
    current_section = "Abstract"
    current_text = []

    SECTION_KEYWORDS = {
        "abstract", "introduction", "related work", "background",
        "method", "methodology", "approach", "experiment", "evaluation", 
        "results", "discussion", "conclusion", "references"
    }

    for page_num, page in enumerate(doc):
        blocks = page.get_text("blocks")
        for block in blocks:
            text = block[4].strip()
            if not text or len(text) < 10:
                continue

            first_line = text.split("\n")[0].lower().strip(" 0123456789.")
            if len(first_line) < 50 and any(kw in first_line for kw in SECTION_KEYWORDS):
                if current_text:
                    sections.append({
                        "section": current_section,
                        "text": " ".join(current_text),
                        "page": page_num + 1,
                    })
                current_section = text.split("\n")[0].strip()
                current_text = []
            else:
                current_text.append(text)
    
    if current_text:
        sections.append({"section": current_section, "text": " ".join(current_text), "page": -1})
    
    doc.close()
    return sections

def download_and_extract(papers: list[dict], max_pdfs: int = 1000) -> dict[str, list[dict]]:
    Path("data/pdfs").mkdir(parents=True, exist_ok=True)
    results = {}

    for paper in tqdm(papers[:max_pdfs], desc="Downloading & extracting PDFs"):
        aid = paper["arxiv_id"]
        pdf_path = download_pdf(aid, paper["pdf_url"])
        if pdf_path:
            sections = extract_text_from_pdf(pdf_path)
            if sections:
                results[aid] = sections
        time.sleep(0.5)

    logger.success(f"Extracted text from {len(results)} PDFs")
    return results