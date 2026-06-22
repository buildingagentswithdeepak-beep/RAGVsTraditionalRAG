# config.py
"""Configuration for RAG Demo — GitHub Copilot Models API"""
import os
import subprocess


def get_github_token():
    """Get GitHub token from environment or gh CLI"""
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        return token
    # Try gh auth token
    try:
        result = subprocess.run(
            ["gh", "auth", "token"], capture_output=True, text=True, timeout=5
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        pass
    return None


GITHUB_TOKEN = get_github_token()
MODEL_ENDPOINT = "https://models.inference.ai.azure.com"
CHAT_MODEL = "gpt-4o"
EMBEDDING_MODEL = "text-embedding-3-small"

# ChromaDB
CHROMA_PATH = "./chroma_db"
COLLECTION_NAME = "ai_ml_docs"

# RAG Settings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
TOP_K = 5
