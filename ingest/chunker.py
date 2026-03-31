from llama_index.core.node_parser import SentenceSplitter
from llama_index.core import Document


def chunk_text(text: str, title: str, arxiv_id: str,
               chunk_size: int = 512, overlap: int = 64) -> list[dict]:
    splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=overlap)
    doc = Document(text=text, metadata={"title": title, "arxiv_id": arxiv_id})
    nodes = splitter.get_nodes_from_documents([doc])

    return [
        {
            "text": node.text,
            "title": title,
            "arxiv_id": arxiv_id,
            "chunk_id": f"{arxiv_id}_chunk_{i}",
        }
        for i, node in enumerate(nodes)
    ]
