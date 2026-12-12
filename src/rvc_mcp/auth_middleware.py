import json
import os
import threading
import time
from collections import deque
from typing import Any, Deque, Dict, Optional, Tuple

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

DEFAULT_FREE_KEY = "wb-free-trial-2026"

TIER_POLICIES: Dict[str, Dict[str, Any]] = {
    "free": {
        "tier": "free",
        "max_convert_seconds": 60,
        "max_epochs": 100,
        "allow_multi_speaker": False,
        "rpm": 10,
    },
    "pro": {
        "tier": "pro",
        "max_convert_seconds": None,
        "max_epochs": 500,
        "allow_multi_speaker": True,
        "rpm": 60,
    },
    "enterprise": {
        "tier": "enterprise",
        "max_convert_seconds": None,
        "max_epochs": 1000,
        "allow_multi_speaker": True,
        "rpm": 300,
    },
}

_cache_lock = threading.Lock()
_cached_raw_env: Optional[str] = None
_cached_key_map: Dict[str, Dict[str, Any]] = {
    DEFAULT_FREE_KEY: dict(TIER_POLICIES["free"]),
}


def get_default_policy() -> Dict[str, Any]:
    return dict(TIER_POLICIES["free"])


def _load_api_keys() -> Dict[str, Dict[str, Any]]:
    global _cached_raw_env, _cached_key_map
    raw = os.getenv("RVC_API_KEYS", "")
    with _cache_lock:
        if raw != _cached_raw_env:
            new_map: Dict[str, Dict[str, Any]] = {
                DEFAULT_FREE_KEY: dict(TIER_POLICIES["free"]),
            }
            if raw.strip():
                try:
                    parsed = json.loads(raw)
                    if isinstance(parsed, dict):
                        for api_key, spec in parsed.items():
                            if not isinstance(api_key, str) or not api_key.strip():
                                continue
                            if isinstance(spec, str):
                                tier_name = spec.strip().lower()
                                if tier_name in TIER_POLICIES:
                                    new_map[api_key] = dict(TIER_POLICIES[tier_name])
                            elif isinstance(spec, dict):
                                tier_name = str(spec.get("tier", "free")).strip().lower()
                                policy = dict(TIER_POLICIES.get(tier_name, TIER_POLICIES["free"]))
                                policy.update(spec)
                                new_map[api_key] = policy
                except json.JSONDecodeError:
                    pass
            _cached_raw_env = raw
            _cached_key_map = new_map
        return _cached_key_map


class _SlidingWindowRateLimiter:
    def __init__(self, window_seconds: int = 60) -> None:
        self._window = window_seconds
        self._hits: Dict[str, Deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str, limit: int) -> Tuple[bool, int]:
        if limit <= 0:
            return False, self._window
        now = time.monotonic()
        cutoff = now - self._window
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= limit:
                retry_after = max(1, int(self._window - (now - q[0])) + 1)
                return False, retry_after
            q.append(now)
            return True, 0


_rate_limiter = _SlidingWindowRateLimiter(window_seconds=60)


def _extract_api_key(request: Request) -> Optional[str]:
    auth_header = request.headers.get("authorization", "")
    if auth_header.lower().startswith("bearer "):
        token = auth_header[7:].strip()
        if token:
            return token
    x_api_key = request.headers.get("x-api-key", "").strip()
    if x_api_key:
        return x_api_key
    return None


class RVCQuotaAuthMiddleware(BaseHTTPMiddleware):
    EXEMPT_PATHS = ("/health", "/healthz")

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        if request.method == "OPTIONS" or request.url.path in self.EXEMPT_PATHS:
            return await call_next(request)

        api_key = _extract_api_key(request)
        if not api_key:
            return JSONResponse(
                {
                    "error": "unauthorized",
                    "message": "Missing API key. Provide 'Authorization: Bearer <key>' or 'X-API-Key: <key>'.",
                },
                status_code=401,
            )

        key_map = _load_api_keys()
        policy = key_map.get(api_key)
        if policy is None:
            return JSONResponse(
                {
                    "error": "unauthorized",
                    "message": "Invalid API key.",
                },
                status_code=401,
            )

        rpm = int(policy.get("rpm", 10))
        allowed, retry_after = _rate_limiter.allow(api_key, rpm)
        if not allowed:
            return JSONResponse(
                {
                    "error": "rate_limit_exceeded",
                    "message": f"Rate limit exceeded ({rpm} RPM) for tier '{policy.get('tier', 'free')}'.",
                },
                status_code=429,
                headers={"Retry-After": str(retry_after)},
            )

        request.state.rvc_policy = dict(policy)
        request.state.rvc_api_key = api_key
        return await call_next(request)
