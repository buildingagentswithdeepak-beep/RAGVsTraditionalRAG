# utils/vector_store.py
"""ChromaDB vector store operations"""
import chromadb
from config import CHROMA_PATH, COLLECTION_NAME, TOP_K
from utils.llm import embed


def get_collection():
    """Get or create the ChromaDB collection"""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def add_documents(chunks: list[str], metadatas: list[dict], ids: list[str]):
    """Add document chunks with embeddings to ChromaDB"""
    collection = get_collection()
    # Embed in batches of 20 (API limit consideration)
    batch_size = 20
    for i in range(0, len(chunks), batch_size):
        batch_chunks = chunks[i : i + batch_size]
        batch_metas = metadatas[i : i + batch_size]
        batch_ids = ids[i : i + batch_size]
        embeddings = embed(batch_chunks)
        collection.add(
            documents=batch_chunks,
            embeddings=embeddings,
            metadatas=batch_metas,
            ids=batch_ids,
        )
    return len(chunks)


def search(query: str, top_k: int = TOP_K) -> list[dict]:
    """Search vector store and return top-k results with scores"""
    collection = get_collection()
    query_embedding = embed([query])[0]
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )
    # Convert ChromaDB results to list of dicts
    hits = []
    if results["documents"] and results["documents"][0]:
        for i, doc in enumerate(results["documents"][0]):
            # ChromaDB returns cosine distance; convert to similarity
            distance = results["distances"][0][i]
            similarity = 1 - distance  # cosine distance to similarity
            hits.append(
                {
                    "content": doc,
                    "metadata": results["metadatas"][0][i],
                    "score": round(similarity, 3),
                }
            )
    return hits


def get_chunk_count() -> int:
    """Return total number of chunks in the collection"""
    collection = get_collection()
    return collection.count()


def clear_collection():
    """Delete and recreate the collection"""
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    try:
        client.delete_collection(name=COLLECTION_NAME)
    except Exception:
        pass
    return get_collection()
