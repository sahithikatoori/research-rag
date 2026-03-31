def build_prompt(query: str, chunks: list[dict]) -> str:
    context = ""
    for i, chunk in enumerate(chunks):
        title = chunk["metadata"].get("title", "Unknown")
        context += f"[{i+1}] From '{title}':\n{chunk['text']}\n\n"

    return f"""You are a research assistant. Answer the question using ONLY the provided context.
After each claim, cite the source number in brackets like [1] or [2].
If the context doesn't contain the answer, say "I don't have enough context."

Context:
{context}

Question: {query}

Answer:"""
