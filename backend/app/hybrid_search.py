
from rank_bm25 import BM25Okapi
from .vector_store import collection, query_vector_db


def reciprocal_rank_fusion(dense_results, sparse_results, k=60):
    fused_scores = {}

    # Process semantic search results
    for rank, chunk in enumerate(dense_results, start=1):
        chunk_id = chunk["id"]

        if chunk_id not in fused_scores:
            fused_scores[chunk_id] = {
                "chunk": dict(chunk),
                "score": 0
            }

        fused_scores[chunk_id]["score"] += 1 / (k + rank)

    # Process keyword search results
    for rank, chunk in enumerate(sparse_results, start=1):
        chunk_id = chunk["id"]

        if chunk_id not in fused_scores:
            fused_scores[chunk_id] = {
                "chunk": dict(chunk),
                "score": 0
            }

        fused_scores[chunk_id]["score"] += 1 / (k + rank)

    # Sort chunks by their combined score
    ranked_chunks = sorted(
        fused_scores.values(),
        key=lambda item: item["score"],
        reverse=True
    )

    # Return chunks in ranked order
    return [item["chunk"] for item in ranked_chunks]


def sparse_search(query_text, top_n=5):
    # Get stored document chunks from ChromaDB
    stored_data = collection.get(
        include=["documents", "metadatas"]
    )

    documents = stored_data["documents"]
    chunk_ids = stored_data["ids"]
    metadatas = stored_data["metadatas"]

    # Keep valid documents with their IDs and metadata
    valid_chunks = []

    for index, document in enumerate(documents):
        if document and document.strip():
            valid_chunks.append({
                "id": chunk_ids[index],
                "text": document,
                "metadata": metadatas[index] or {}
            })

    # Handle an empty collection
    if not valid_chunks:
        return []

    # Prepare documents for BM25
    tokenized_corpus = [
        chunk["text"].lower().split()
        for chunk in valid_chunks
    ]

    # Create the BM25 search model
    bm25 = BM25Okapi(tokenized_corpus)

    # Tokenize the user's query
    tokenized_query = query_text.lower().split()

    # Calculate keyword relevance scores
    scores = bm25.get_scores(tokenized_query)

    # Rank documents by score
    ranked_indices = sorted(
        range(len(scores)),
        key=lambda index: scores[index],
        reverse=True
    )

    results = []

    for index in ranked_indices[:top_n]:
        chunk = valid_chunks[index]

        results.append({
            "id": chunk["id"],
            "text": chunk["text"],
            "page_number": chunk["metadata"].get("page_number"),
            "bm25_score": float(scores[index])
        })

    return results


def hybrid_search(query_text, top_n=5):
    # Run semantic (dense) search
    dense_results = query_vector_db(
        query_text,
        n_results=top_n
    )

    # Run keyword (sparse) search
    sparse_results = sparse_search(
        query_text,
        top_n=top_n
    )

    # Combine both rankings using RRF
    fused_results = reciprocal_rank_fusion(
        dense_results,
        sparse_results
    )

    # Return the final top results
    return fused_results[:top_n]
