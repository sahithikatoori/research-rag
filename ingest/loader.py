import arxiv
import fitz
import os
import time


def fetch_arxiv_papers(query: str, max_results: int = 5) -> list[dict]:
    client = arxiv.Client(
        page_size=5,
        delay_seconds=3,  # wait 3 seconds between requests
        num_retries=3
    )
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance
    )
    papers = []
    os.makedirs("papers", exist_ok=True)

    for result in client.results(search):
        filename = f"papers/{result.get_short_id()}.pdf"
        result.download_pdf(filename=filename)
        papers.append({
            "title": result.title,
            "path": filename,
            "abstract": result.summary,
            "arxiv_id": result.get_short_id(),
        })
        print(f"Downloaded: {result.title}")
        time.sleep(2)  # polite delay between downloads
    return papers


def load_pdf_text(path: str) -> str:
    doc = fitz.open(path)
    return "\n".join(page.get_text() for page in doc)
