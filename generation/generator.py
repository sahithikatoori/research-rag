import requests
from config import OLLAMA_URL, LLM_MODEL


def generate_answer(prompt: str) -> str:
    response = requests.post(
        f"{OLLAMA_URL}/api/generate",
        json={"model": LLM_MODEL, "prompt": prompt, "stream": False}
    )
    return response.json()["response"]
