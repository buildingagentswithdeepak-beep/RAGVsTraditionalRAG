#!/usr/bin/env python
"""
ingest.py — One-time document ingestion into ChromaDB

Usage: python ingest.py
Output: Chunks documents/* → embeds → stores in ChromaDB
"""
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from pathlib import Path
from rich.console import Console
from config import CHUNK_SIZE, CHUNK_OVERLAP
from utils.vector_store import add_documents, clear_collection, get_chunk_count

console = Console()


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into overlapping chunks by character count"""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        # Try to break at a sentence boundary or newline
        if end < len(text):
            # Look for a good break point in the last 50 chars
            for sep in ["\n\n", "\n", ". ", "! ", "? "]:
                last_sep = chunk.rfind(sep, max(0, len(chunk) - 80))
                if last_sep > len(chunk) // 2:
                    chunk = chunk[: last_sep + len(sep)]
                    break
        chunk = chunk.strip()
        if chunk:
            chunks.append(chunk)
        start += len(chunk) if chunk else chunk_size
        start = max(start - overlap, start - overlap)  # Apply overlap
        if start <= (end - chunk_size):
            start = end - overlap  # Prevent infinite loop
    return chunks


def load_documents(docs_path: str = "./documents") -> list[dict]:
    """Load all markdown files from the documents directory"""
    documents = []
    docs_dir = Path(docs_path)
    if not docs_dir.exists():
        console.print(f"[red]❌ Documents directory not found: {docs_path}[/red]")
        sys.exit(1)

    for md_file in sorted(docs_dir.glob("*.md")):
        content = md_file.read_text(encoding="utf-8")
        documents.append({"source": md_file.name, "content": content})
        console.print(f"  📄 Loaded: [cyan]{md_file.name}[/cyan] ({len(content)} chars)")

    return documents


def main():
    console.print("\n[bold cyan]📚 Document Ingestion Pipeline[/bold cyan]\n")
    console.print("  Clearing existing collection...")
    clear_collection()

    # Load documents
    console.print("\n  [bold]Loading documents:[/bold]")
    documents = load_documents()

    if not documents:
        console.print("[red]❌ No .md files found in documents/[/red]")
        sys.exit(1)

    # Chunk all documents
    console.print(f"\n  [bold]Chunking documents[/bold] (size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP}):")
    all_chunks = []
    all_metadatas = []
    all_ids = []

    for doc in documents:
        chunks = chunk_text(doc["content"])
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_metadatas.append({"source": doc["source"], "chunk_index": i})
            all_ids.append(f"{doc['source']}_{i}")
        console.print(f"    → {doc['source']}: [green]{len(chunks)} chunks[/green]")

    # Embed and store
    console.print(f"\n  [bold]Embedding & storing {len(all_chunks)} chunks...[/bold]")
    add_documents(all_chunks, all_metadatas, all_ids)

    total = get_chunk_count()
    console.print(
        f"\n  [bold green]✅ Ingested {len(documents)} documents → "
        f"{total} chunks stored in ChromaDB[/bold green]\n"
    )


if __name__ == "__main__":
    main()
