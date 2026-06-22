#!/usr/bin/env python
"""
traditional_rag.py — Traditional RAG Pipeline (Single-Pass)

Usage: python traditional_rag.py "Your question here"
Steps: RETRIEVE → AUGMENT → GENERATE
"""
import os
import sys
import time

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.llm import chat
from utils.vector_store import search
from utils.display import (
    header, step, info, chunk_display, metrics, answer_display, thinking, console
)
from config import TOP_K


def traditional_rag(query: str) -> str:
    """Execute the traditional RAG pipeline: Retrieve → Augment → Generate"""
    start_time = time.time()
    total_chunks_retrieved = 0

    header("🔗 TRADITIONAL RAG", style="bold blue")
    info(f'Query: [bold]"{query}"[/bold]', indent=3)

    # ─── Step 1: RETRIEVE ───────────────────────────────────────────
    step(1, "📥", "RETRIEVE", style="bold yellow")
    thinking("Embedding query and searching vector store", 0.3)

    chunks = search(query, top_k=TOP_K)
    total_chunks_retrieved = len(chunks)

    info(f"Found [bold]{len(chunks)}[/bold] chunks", indent=5)
    if chunks:
        scores = [c["score"] for c in chunks]
        scores_str = ", ".join(f"{s:.2f}" for s in scores)
        info(f"Scores: [{scores_str}]", indent=5)
    chunk_display(chunks)

    # ─── Step 2: AUGMENT ────────────────────────────────────────────
    step(2, "📝", "AUGMENT", style="bold yellow")

    # Build context from all retrieved chunks
    context = "\n\n---\n\n".join(
        f"[Source: {c['metadata']['source']}]\n{c['content']}" for c in chunks
    )

    system_prompt = (
        "You are a helpful AI assistant specializing in machine learning and AI. "
        "Answer the user's question based ONLY on the provided context. "
        "If the context doesn't contain enough information, say so."
    )

    user_prompt = f"""Context:
{context}

Question: {query}

Provide a clear, comprehensive answer based on the context above."""

    token_estimate = len(system_prompt.split()) + len(user_prompt.split())
    info(f"Prompt: [system + {len(chunks)} chunks + query]", indent=5)
    info(f"Estimated tokens: ~{token_estimate}", indent=5)

    # ─── Step 3: GENERATE ───────────────────────────────────────────
    step(3, "🤖", "GENERATE", style="bold yellow")
    thinking("Generating answer with LLM", 0.3)

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    answer = chat(messages, temperature=0.3)

    elapsed = time.time() - start_time

    # Display results
    answer_display(answer)
    metrics(elapsed, total_chunks_retrieved, total_chunks_retrieved, iterations=1)
    console.print()

    return answer


def main():
    if len(sys.argv) < 2:
        console.print(
            "\n[bold red]Usage:[/bold red] python traditional_rag.py "
            '"Your question here"\n'
        )
        console.print("  Example:")
        console.print(
            '    python traditional_rag.py "What is self-attention in transformers?"'
        )
        console.print(
            '    python traditional_rag.py "Compare LoRA vs full fine-tuning"\n'
        )
        sys.exit(1)

    query = sys.argv[1]
    traditional_rag(query)


if __name__ == "__main__":
    main()
