import chromadb
from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi
from config import CHROMA_DB_PATH, COLLECTION_NAME, EMBED_MODEL, TOP_K

embed_model = SentenceTransformer(EMBED_MODEL)
chroma_client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
collection = chroma_client.get_or_create_collection(COLLECTION_NAME)


def dense_retrieve(query: str, top_k: int = TOP_K) -> list[dict]:
    query_emb = embed_model.encode([query]).tolist()
    results = collection.query(query_embeddings=query_emb, n_results=top_k)
    chunks = []
    for i, doc in enumerate(results["documents"][0]):
        chunks.append({
            "text": doc,
            "metadata": results["metadatas"][0][i],
            "score": 1 - results["distances"][0][i],
        })
    return chunks


def hybrid_retrieve(query: str, top_k: int = TOP_K) -> list[dict]:
    dense_results = dense_retrieve(query, top_k * 2)
    corpus = [r["text"] for r in dense_results]
    tokenized = [t.lower().split() for t in corpus]
    bm25 = BM25Okapi(tokenized)
    bm25_scores = bm25.get_scores(query.lower().split())

    dense_scores = [r["score"] for r in dense_results]
    max_d = max(dense_scores) or 1
    max_b = max(bm25_scores) or 1

    for i, r in enumerate(dense_results):
        r["hybrid_score"] = (r["score"] / max_d) + (bm25_scores[i] / max_b)

    return sorted(dense_results, key=lambda x: x["hybrid_score"], reverse=True)[:top_k]
