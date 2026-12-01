
from sentence_transformers import CrossEncoder


# Lightweight cross-encoder for relevance ranking.
reranker_model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)


def rerank_chunks(
    query: str,
    candidate_chunks: list,
    top_k: int = 3,
) -> list:
    """Score query/chunk pairs and return the highest-ranked chunks."""

    if not candidate_chunks:
        return []

    pairs = [
        [query, chunk["text"]]
        for chunk in candidate_chunks
    ]

    scores = reranker_model.predict(pairs)

    scored_chunks = []

    for chunk, score in zip(candidate_chunks, scores):
        # Copy each chunk so we don't unexpectedly mutate
        # the original hybrid-search results.
        scored_chunk = chunk.copy()
        scored_chunk["rerank_score"] = float(score)
        scored_chunks.append(scored_chunk)

    reranked_chunks = sorted(
        scored_chunks,
        key=lambda chunk: chunk["rerank_score"],
        reverse=True,
    )

    return reranked_chunks[:top_k]
