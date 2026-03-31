import streamlit as st
from ingest.loader import fetch_arxiv_papers, load_pdf_text
from ingest.chunker import chunk_text
from ingest.embedder import embed_and_store
from retrieval.retriever import hybrid_retrieve
from retrieval.reranker import rerank
from generation.prompt import build_prompt
from generation.generator import generate_answer
from config import CHUNK_SIZE, CHUNK_OVERLAP

st.set_page_config(page_title="Research RAG", page_icon="🔬", layout="wide")
st.title("🔬 ArXiv Research Assistant")

with st.sidebar:
    st.header("📥 Load Papers")
    query = st.text_input("ArXiv search query",
                          "attention mechanism transformer")
    num_papers = st.slider("Number of papers", 1, 10, 3)
    if st.button("Fetch & Index"):
        with st.spinner("Downloading and indexing papers..."):
            papers = fetch_arxiv_papers(query, num_papers)
            for p in papers:
                text = load_pdf_text(p["path"])
                chunks = chunk_text(text, p["title"], p["arxiv_id"],
                                    CHUNK_SIZE, CHUNK_OVERLAP)
                embed_and_store(chunks)
        st.success(f"✅ Indexed {len(papers)} papers!")

st.header("💬 Ask a Question")
user_query = st.text_input("Ask anything about the indexed papers...")

if st.button("Ask") and user_query:
    with st.spinner("Thinking..."):
        chunks = hybrid_retrieve(user_query)
        chunks = rerank(user_query, chunks)
        prompt = build_prompt(user_query, chunks)
        answer = generate_answer(prompt)

    st.markdown("### Answer")
    st.write(answer)

    with st.expander("📄 Source Chunks Used"):
        for i, chunk in enumerate(chunks):
            st.markdown(
                f"**[{i+1}] {chunk['metadata'].get('title', 'Unknown')}**")
            st.caption(chunk["text"][:400] + "...")
