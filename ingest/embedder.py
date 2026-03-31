import chromadb
from sentence_transformers import SentenceTransformer
from config import CHROMA_DB_PATH, COLLECTION_NAME, EMBED_MODEL

model = SentenceTransformer(EMBED_MODEL)
client = chromadb.PersistentClient(path=CHROMA_DB_PATH)
collection = client.get_or_create_collection(COLLECTION_NAME)


def embed_and_store(chunks: list[dict]):
    texts = [c["text"] for c in chunks]
    ids = [c["chunk_id"] for c in chunks]
    metadatas = [{"title": c["title"], "arxiv_id": c["arxiv_id"]}
                 for c in chunks]

    embeddings = model.encode(texts, show_progress_bar=True).tolist()
    collection.add(documents=texts, embeddings=embeddings,
                   ids=ids, metadatas=metadatas)
    print(f"Stored {len(chunks)} chunks in ChromaDB.")
