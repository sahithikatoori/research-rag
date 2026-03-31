# 🔬 ArXiv Research Assistant (RAG)

An AI-powered research assistant that lets you ask questions across multiple research papers and get **cited answers** — running 100% locally on your machine.

Built with **Retrieval-Augmented Generation (RAG)** — the same architecture powering enterprise AI search tools at Google, Microsoft, and Perplexity.

---

## 🎯 What It Does

- 📄 Fetches research papers directly from **ArXiv**
- ✂️ Splits papers into smart chunks and converts them into vectors
- 🔍 Uses **hybrid search** (dense vectors + BM25) to find relevant chunks
- 🎯 **Re-ranks** results using a cross-encoder for higher precision
- 🤖 Feeds context to **Mistral 7B** running locally via Ollama
- 📎 Returns answers that **cite the exact source paper**

---

## 🏗️ Architecture
```
User Query
    ↓
Hybrid Retriever (Dense + BM25)
    ↓
Cross-Encoder Reranker
    ↓
Prompt Builder (with citations)
    ↓
Mistral 7B (local via Ollama)
    ↓
Cited Answer
```

---

## 🛠️ Tech Stack

| Layer | Tool |
|---|---|
| PDF Parsing | PyMuPDF |
| Chunking | LlamaIndex SentenceSplitter |
| Embeddings | BAAI/bge-large-en-v1.5 |
| Vector Store | ChromaDB (local) |
| Keyword Search | BM25 (rank-bm25) |
| Reranking | cross-encoder/ms-marco-MiniLM-L-6-v2 |
| LLM | Mistral 7B via Ollama |
| UI | Streamlit |

---

## 📁 Project Structure
```
research-rag/
├── ingest/
│   ├── loader.py       # ArXiv fetcher + PDF parser
│   ├── chunker.py      # Semantic chunking
│   └── embedder.py     # Embed + store in ChromaDB
├── retrieval/
│   ├── retriever.py    # Hybrid dense + BM25 search
│   └── reranker.py     # Cross-encoder reranking
├── generation/
│   ├── prompt.py       # Citation-grounded prompt builder
│   └── generator.py    # Ollama LLM call
├── app.py              # Streamlit UI
└── config.py           # Central configuration
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- [Ollama](https://ollama.com) installed

### 1. Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/research-rag.git
cd research-rag
```

### 2. Create virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install arxiv pymupdf llama-index llama-index-vector-stores-chroma \
  llama-index-embeddings-huggingface sentence-transformers chromadb \
  rank-bm25 streamlit requests
```

### 4. Pull Mistral model
```bash
ollama pull mistral
```

### 5. Run the app
```bash
streamlit run app.py
```

Open your browser at `http://localhost:8501`

---

## 💡 How to Use

1. Enter an ArXiv search query in the sidebar (e.g. `attention mechanism transformer`)
2. Set number of papers (start with 2)
3. Click **Fetch & Index** — papers are downloaded and indexed
4. Type your question in the main area
5. Click **Ask** — get a cited answer with source chunks

---

## 🧠 How RAG Works

Traditional LLMs answer from training data — which can be outdated or hallucinated.

RAG fixes this by:
1. **Storing** your documents as vectors in a database
2. **Retrieving** only the most relevant chunks for each question
3. **Grounding** the LLM's answer strictly in those chunks

The result: accurate, cited, up-to-date answers from your own documents.

---

## 📊 Key Features That Stand Out

- **Hybrid Search** — combines semantic similarity + keyword matching for better recall
- **Cross-encoder Reranking** — second-pass scoring dramatically improves precision
- **100% Local** — no OpenAI API, no data leaves your machine
- **Citation Grounding** — every answer references its source paper

---

## 🔮 Future Improvements

- [ ] Add query expansion with HyDE
- [ ] Multi-document summarization
- [ ] Export answers as PDF report
- [ ] Add evaluation with RAGAS metrics
- [ ] Deploy to cloud (Streamlit Cloud / HuggingFace Spaces)

---

## 👩‍💻 Author

**Sahithi Katoori**  
[LinkedIn](https://www.linkedin.com/in/sahithikatoori24) • [GitHub](https://github.com/sahithikatoori)

---

## 📄 License

MIT License — feel free to use and modify!