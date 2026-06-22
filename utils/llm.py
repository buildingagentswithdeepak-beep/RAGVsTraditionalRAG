# utils/llm.py
"""GitHub Copilot Models API wrapper for chat and embeddings"""
import openai
from config import GITHUB_TOKEN, MODEL_ENDPOINT, CHAT_MODEL, EMBEDDING_MODEL


def _get_client():
    """Create OpenAI client configured for GitHub Models API"""
    if not GITHUB_TOKEN:
        raise RuntimeError(
            "GITHUB_TOKEN not found. Set it via environment variable or ensure 'gh auth token' works."
        )
    return openai.OpenAI(
        base_url=MODEL_ENDPOINT,
        api_key=GITHUB_TOKEN,
    )


client = _get_client()


def chat(messages: list[dict], temperature: float = 0.3) -> str:
    """Send chat completion request to GitHub Models API"""
    response = client.chat.completions.create(
        model=CHAT_MODEL,
        messages=messages,
        temperature=temperature,
    )
    return response.choices[0].message.content


def embed(texts: list[str]) -> list[list[float]]:
    """Generate embeddings via GitHub Models API"""
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=texts,
    )
    return [e.embedding for e in response.data]
