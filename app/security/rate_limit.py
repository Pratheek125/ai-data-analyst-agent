"""Per-client rate limiting (sliding window), as a FastAPI dependency.

Why rate-limit? Each question can cost up to ~14 LLM calls (real money) and
several sandbox runs (CPU). Without limits, one client, or one script stuck
in a loop, can run up the bill or starve everyone else.

Algorithm: sliding-window log. For each client we keep the timestamps of
recent requests; a request is allowed if fewer than `limit` happened in the
last `window` seconds. Unlike a fixed "per calendar minute" counter, it
can't be gamed by bursting at the boundary between two windows.

Limitations (stated on purpose):
- In-memory: limits are per server process and reset on restart. With
  several instances you'd use a shared store (Redis) instead; the
  `RateLimiter.check()` interface would stay the same.
- Clients are identified by IP. Behind a reverse proxy every request comes
  from the proxy's IP, so set TRUST_PROXY_HEADERS=true there to use the
  X-Forwarded-For header. Never trust that header otherwise: clients can
  forge it to dodge the limit.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable

from fastapi import HTTPException, Request, status

MAX_TRACKED_CLIENTS = 10_000


class RateLimiter:
    def __init__(
        self, limit: int, window_seconds: float, clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.limit = limit
        self.window = window_seconds
        self._clock = clock  # injectable, so tests don't have to sleep
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, key: str) -> float | None:
        """Record a request. Returns None if allowed, else seconds until a retry can succeed."""
        now = self._clock()
        with self._lock:
            hits = self._hits.setdefault(key, deque())
            while hits and hits[0] <= now - self.window:
                hits.popleft()  # forget requests that left the window
            if len(hits) >= self.limit:
                return hits[0] + self.window - now
            hits.append(now)
            if len(self._hits) > MAX_TRACKED_CLIENTS:
                self._forget_idle(now)
            return None

    def _forget_idle(self, now: float) -> None:
        """Bound memory: drop clients with no requests in the current window."""
        for key in [k for k, h in self._hits.items() if not h or h[-1] <= now - self.window]:
            del self._hits[key]


def client_key(request: Request, trust_proxy_headers: bool) -> str:
    if trust_proxy_headers:
        forwarded = request.headers.get("x-forwarded-for")
        if forwarded:
            return forwarded.split(",")[0].strip()  # the original client
    return request.client.host if request.client else "unknown"


def rate_limited(limiter_name: str) -> Callable[[Request], None]:
    """Dependency factory: `Depends(rate_limited("ask"))` applies the "ask" limiter."""

    def dependency(request: Request) -> None:
        settings = request.app.state.settings
        if not settings.rate_limit_enabled:
            return
        limiter: RateLimiter = request.app.state.rate_limiters[limiter_name]
        retry_after = limiter.check(client_key(request, settings.trust_proxy_headers))
        if retry_after is not None:
            seconds = max(1, math.ceil(retry_after))
            raise HTTPException(
                status.HTTP_429_TOO_MANY_REQUESTS,
                f"Too many requests. Please wait {seconds} s and try again.",
                headers={"Retry-After": str(seconds)},
            )

    return dependency
