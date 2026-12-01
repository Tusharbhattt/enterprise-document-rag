
import time
import uuid

from fastapi import HTTPException, Request

from .cache import redis_client


def check_rate_limit(
    request: Request,
    max_requests: int = 10,
    window_seconds: int = 60,
):
    """Allow at most max_requests per IP within a sliding time window."""

    client_ip = request.client.host if request.client else "127.0.0.1"
    rate_limit_key = f"rate_limit:{client_ip}"

    current_time = time.time()
    window_start = current_time - window_seconds

    try:
        # Remove requests that have fallen outside the window.
        redis_client.zremrangebyscore(
            rate_limit_key,
            0,
            window_start,
        )

        # Count requests still inside the window.
        request_count = redis_client.zcard(rate_limit_key)

        if request_count >= max_requests:
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Rate limit exceeded. Maximum "
                    f"{max_requests} requests per "
                    f"{window_seconds} seconds allowed."
                ),
            )

        # Use a unique member so requests with identical
        # timestamps don't overwrite each other.
        request_id = f"{current_time}:{uuid.uuid4().hex}"

        redis_client.zadd(
            rate_limit_key,
            {request_id: current_time},
        )

        # Automatically remove the key after the window.
        redis_client.expire(rate_limit_key, window_seconds)

    except HTTPException:
        raise

    except Exception as error:
        # Fail open: if Redis is unavailable, don't block
        # the API request solely because rate limiting failed.
        print(f"Redis rate limiter error: {error}")
