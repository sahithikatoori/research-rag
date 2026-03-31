from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank(query: str, chunks: list[dict]) -> list[dict]:
    pairs = [(query, c["text"]) for c in chunks]
    scores = reranker.predict(pairs)
    for i, c in enumerate(chunks):
        c["rerank_score"] = float(scores[i])
    return sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)
