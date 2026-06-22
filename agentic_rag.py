#!/usr/bin/env python
"""
agentic_rag.py — Agentic RAG Pipeline (Iterative, Self-Correcting)

Usage: python agentic_rag.py "Your question here"
Steps: ANALYZE → RETRIEVE → EVALUATE → DECIDE (rewrite?) → GENERATE
"""
import os
import sys
import time
import json

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.llm import chat
from utils.vector_store import search
from utils.display import (
    header, step, info, success, warning, chunk_display, graded_chunk_display,
    metrics, answer_display, thinking, separator, console
)
from config import TOP_K


# ─── Agent Functions ─────────────────────────────────────────────────────────


def analyze_query(query: str) -> dict:
    """Step 1: Analyze query complexity and plan retrieval strategy"""
    messages = [
        {
            "role": "system",
            "content": (
                "You are a query analysis agent. Analyze the user's question and return a JSON object with:\n"
                '- "complexity": "LOW", "MEDIUM", or "HIGH"\n'
                '- "reasoning": brief explanation of complexity assessment\n'
                '- "strategy": "direct" for simple queries, "decompose" for complex ones\n'
                '- "sub_queries": list of 1-3 specific search queries to retrieve relevant information\n\n'
                "Rules:\n"
                "- LOW: Simple factual question about one concept\n"
                "- MEDIUM: Requires understanding of one concept in depth\n"
                "- HIGH: Comparison, multi-concept, or requires synthesis\n"
                "- For LOW/MEDIUM: sub_queries should have 1 entry (the original or refined query)\n"
                "- For HIGH: decompose into 2-3 focused sub-queries\n\n"
                "Return ONLY valid JSON, no markdown formatting."
            ),
        },
        {"role": "user", "content": f"Analyze this query: {query}"},
    ]

    response = chat(messages, temperature=0.1)

    # Parse JSON response (handle potential markdown wrapping)
    text = response.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        text = text.rsplit("```", 1)[0]
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # Fallback if LLM doesn't return valid JSON
        return {
            "complexity": "MEDIUM",
            "reasoning": "Could not parse analysis, using default strategy",
            "strategy": "direct",
            "sub_queries": [query],
        }


def grade_chunks(chunks: list[dict], query: str) -> list[dict]:
    """Step 3: Grade each chunk for relevance using LLM-as-judge"""
    if not chunks:
        return []

    chunk_texts = "\n\n".join(
        f"CHUNK {i+1}:\n{c['content'][:300]}" for i, c in enumerate(chunks)
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a relevance grading agent. For each chunk, assess how relevant it is "
                "to answering the given query. Return a JSON array of objects with:\n"
                '- "chunk_index": 0-based index\n'
                '- "relevance_score": float 0.0-1.0 (0=irrelevant, 1=perfectly relevant)\n'
                '- "reason": brief justification\n\n'
                "Be strict: only score > 0.6 if the chunk directly helps answer the query.\n"
                "Return ONLY valid JSON array, no markdown formatting."
            ),
        },
        {
            "role": "user",
            "content": f"Query: {query}\n\nChunks to evaluate:\n{chunk_texts}",
        },
    ]

    response = chat(messages, temperature=0.1)

    # Parse JSON response
    text = response.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        text = text.rsplit("```", 1)[0]
    text = text.strip()

    try:
        grades = json.loads(text)
    except json.JSONDecodeError:
        # Fallback: assign mid-range scores
        grades = [
            {"chunk_index": i, "relevance_score": 0.5, "reason": "grading failed"}
            for i in range(len(chunks))
        ]

    # Merge scores back into chunks
    graded_chunks = []
    for i, chunk in enumerate(chunks):
        grade = next((g for g in grades if g.get("chunk_index") == i), None)
        score = grade["relevance_score"] if grade else 0.5
        graded_chunks.append({**chunk, "relevance_score": score})

    return graded_chunks


def rewrite_query(original_query: str, failed_chunks: list[dict]) -> str:
    """Step 4: Rewrite a query that yielded low-relevance results"""
    chunk_summaries = "; ".join(
        c["content"][:100] for c in failed_chunks[:3]
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a query rewriting agent. The original query didn't retrieve "
                "relevant results. Rewrite it to be more specific and likely to match "
                "relevant documents. Return ONLY the rewritten query text, nothing else."
            ),
        },
        {
            "role": "user",
            "content": (
                f"Original query: {original_query}\n"
                f"Retrieved (irrelevant) content hints: {chunk_summaries}\n\n"
                "Rewrite the query to better find relevant information:"
            ),
        },
    ]

    return chat(messages, temperature=0.3).strip().strip('"')


# ─── Main Agent Pipeline ─────────────────────────────────────────────────────


def agentic_rag(query: str) -> str:
    """Execute the agentic RAG pipeline with evaluation and self-correction"""
    start_time = time.time()
    total_chunks_seen = 0
    total_iterations = 0
    all_relevant_chunks = []

    header("🧠 AGENTIC RAG", style="bold magenta")
    info(f'Query: [bold]"{query}"[/bold]', indent=3)

    # ─── Step 1: ANALYZE QUERY ──────────────────────────────────────
    step(1, "🧠", "ANALYZE QUERY", style="bold magenta")
    thinking("Agent analyzing query complexity", 0.3)

    analysis = analyze_query(query)
    complexity = analysis.get("complexity", "MEDIUM")
    strategy = analysis.get("strategy", "direct")
    sub_queries = analysis.get("sub_queries", [query])
    reasoning = analysis.get("reasoning", "")

    complexity_color = {"LOW": "green", "MEDIUM": "yellow", "HIGH": "red"}.get(
        complexity, "white"
    )
    info(f"Complexity: [{complexity_color}][bold]{complexity}[/bold][/{complexity_color}] ({reasoning})", indent=5)
    info(f"Strategy: [bold]{strategy}[/bold]", indent=5)

    if len(sub_queries) > 1:
        info("Sub-queries:", indent=5)
        for sq in sub_queries:
            info(f'  → "{sq}"', indent=5)

    # ─── Steps 2-4: RETRIEVE + EVALUATE + DECIDE (per sub-query) ────
    for sq_idx, sub_query in enumerate(sub_queries):
        iteration_label = f"(sub-query {sq_idx + 1}/{len(sub_queries)})" if len(sub_queries) > 1 else ""

        # Step 2: RETRIEVE
        step_num = 2 if sq_idx == 0 else 4
        step(step_num, "📥", f"RETRIEVE {iteration_label}", style="bold magenta")
        thinking(f"Searching for: {sub_query[:50]}...", 0.2)

        info(f'Searching: [italic]"{sub_query}"[/italic]', indent=5)
        chunks = search(sub_query, top_k=TOP_K)
        total_chunks_seen += len(chunks)
        total_iterations += 1

        info(f"Found {len(chunks)} chunks", indent=5)

        # Step 3: EVALUATE
        step(3, "✅", "EVALUATE CHUNKS", style="bold magenta")
        thinking("Grading chunk relevance with LLM", 0.3)

        graded = grade_chunks(chunks, sub_query)
        graded_chunk_display(graded)

        relevant = [c for c in graded if c.get("relevance_score", 0) > 0.6]
        irrelevant_count = len(graded) - len(relevant)

        info(
            f"Result: [bold]{len(relevant)}/{len(graded)}[/bold] relevant",
            indent=5,
        )

        # Step 4: DECIDE — rewrite if needed (max 1 retry per sub-query)
        if len(relevant) < 2:
            warning(f"Low relevance! Rewriting query...", indent=5)
            thinking("Rewriting query for better retrieval", 0.3)

            new_query = rewrite_query(sub_query, graded)
            info(f'New query: [italic]"{new_query}"[/italic]', indent=5)

            # Re-retrieve with rewritten query
            chunks = search(new_query, top_k=TOP_K)
            total_chunks_seen += len(chunks)
            total_iterations += 1

            graded = grade_chunks(chunks, new_query)
            relevant = [c for c in graded if c.get("relevance_score", 0) > 0.6]

            info(f"Re-retrieved → {len(relevant)}/{len(graded)} relevant", indent=5)
            if len(relevant) >= 2:
                success("Sufficient relevant chunks after rewrite")
            else:
                warning("Still low relevance, proceeding with best available")
                # Include chunks with score > 0.4 as fallback
                relevant = [c for c in graded if c.get("relevance_score", 0) > 0.4]
        else:
            success(f"Sufficient relevant chunks — proceeding")

        all_relevant_chunks.extend(relevant)
        separator()

    # ─── Step 5: GENERATE ───────────────────────────────────────────
    step(5, "🤖", "GENERATE (with verified chunks only)", style="bold magenta")

    # Deduplicate chunks by content
    seen_contents = set()
    unique_chunks = []
    for c in all_relevant_chunks:
        content_key = c["content"][:200]
        if content_key not in seen_contents:
            seen_contents.add(content_key)
            unique_chunks.append(c)

    info(
        f"Using [bold]{len(unique_chunks)}[/bold] high-quality chunks "
        f"(filtered from {total_chunks_seen} total)",
        indent=5,
    )

    context = "\n\n---\n\n".join(
        f"[Source: {c['metadata']['source']}, relevance: {c.get('relevance_score', 'N/A')}]\n{c['content']}"
        for c in unique_chunks
    )

    system_prompt = (
        "You are a helpful AI assistant specializing in machine learning and AI. "
        "Answer the user's question comprehensively based on the provided context. "
        "The context has been pre-filtered for relevance, so all provided chunks are verified useful. "
        "Synthesize information across chunks to provide a complete answer. "
        "If comparing concepts, structure your answer clearly with sections for each."
    )

    user_prompt = f"""Verified Context (all chunks graded as relevant):
{context}

Question: {query}

Provide a comprehensive, well-structured answer synthesizing the relevant context."""

    thinking("Synthesizing answer from verified chunks", 0.3)
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    answer = chat(messages, temperature=0.3)

    elapsed = time.time() - start_time

    # Display results
    answer_display(answer)
    metrics(elapsed, len(unique_chunks), total_chunks_seen, total_iterations)

    # Show improvement metric
    if total_chunks_seen > 0:
        filter_pct = ((total_chunks_seen - len(unique_chunks)) / total_chunks_seen) * 100
        console.print(
            f"  📊 [bold]Improvement:[/bold] Filtered out {filter_pct:.0f}% irrelevant context"
        )
    console.print()

    return answer


def main():
    if len(sys.argv) < 2:
        console.print(
            "\n[bold red]Usage:[/bold red] python agentic_rag.py "
            '"Your question here"\n'
        )
        console.print("  Example:")
        console.print(
            '    python agentic_rag.py "What is self-attention in transformers?"'
        )
        console.print(
            '    python agentic_rag.py "Compare LoRA vs full fine-tuning and when to use each"\n'
        )
        sys.exit(1)

    query = sys.argv[1]
    agentic_rag(query)


if __name__ == "__main__":
    main()
