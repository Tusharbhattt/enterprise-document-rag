
import hashlib
import json
import os

import redis


REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

redis_client = redis.Redis.from_url(
    REDIS_URL,
    decode_responses=True,
)

DEFAULT_CACHE_TTL = 3600  # 1 hour


def generate_query_hash(query: str, top_k: int) -> str:
    """Create a cache key for a query and its retrieval setting."""

    normalized_query = query.strip().lower()
    cache_input = f"{normalized_query}:{top_k}"

    query_hash = hashlib.sha256(
        cache_input.encode("utf-8")
    ).hexdigest()

    return f"rag_cache:{query_hash}"


def get_cached_response(query: str, top_k: int):
    """Return a cached RAG response, or None if not found."""

    try:
        cache_key = generate_query_hash(query, top_k)
        cached_data = redis_client.get(cache_key)

        if cached_data:
            return json.loads(cached_data)

    except Exception as error:
        print(f"Redis cache lookup error: {error}")

    return None


def set_cached_response(
    query: str,
    top_k: int,
    response_data: dict,
    ttl: int = DEFAULT_CACHE_TTL,
):
    """Store a RAG response in Redis with an expiration time."""

    try:
        cache_key = generate_query_hash(query, top_k)

        redis_client.setex(
            cache_key,
            ttl,
            json.dumps(response_data),
        )

    except Exception as error:
        print(f"Redis cache storage error: {error}")
