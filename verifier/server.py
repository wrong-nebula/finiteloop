"""FastAPI HTTP RPC server exposing the native Apple Silicon ARM64 JIT verifier to Google Colab.

Start locally (auto-generates a per-launch token if VERIFIER_TOKEN is unset):
    VERIFIER_TOKEN=my-secret uvicorn verifier.server:app --host 127.0.0.1 --port 8765

Expose safely to Colab via tunnel (VERIFIER_TOKEN required):
    VERIFIER_TOKEN=my-secret uvicorn verifier.server:app --host 127.0.0.1 --port 8765
    cloudflared tunnel --url http://127.0.0.1:8765
"""

from __future__ import annotations

import hmac
import os
import platform
import secrets
import subprocess
import sys
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Any, Literal

from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field, field_validator

from verifier.client import ARM64VerifierPool

POOL: ARM64VerifierPool | None = None
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

MAX_BATCH_ITEMS = 64
MAX_CODE_HEX_LEN = 8192
MAX_INPUT_VECTORS = 64
MAX_INPUT_ARGS = 8
MAX_BENCH_ITERS = 10_000
MAX_INTERLEAVED_ITERS = 20_000
MAX_INTERLEAVED_ROUNDS = 101


def _resolve_initial_auth_token() -> str:
    env_tok = os.environ.get("VERIFIER_TOKEN", "").strip()
    if env_tok:
        return env_tok
    bind_host = os.environ.get("VERIFIER_HOST", "127.0.0.1").strip()
    if bind_host not in _LOOPBACK_HOSTS:
        raise RuntimeError(
            f"VERIFIER_TOKEN is required when binding verifier/server.py to non-loopback host {bind_host!r}"
        )
    if os.environ.get("VERIFIER_ALLOW_UNAUTHENTICATED_LOOPBACK", "").strip() == "1":
        return ""
    tok = secrets.token_urlsafe(32)
    sys.stderr.write(
        "[verifier.server] VERIFIER_TOKEN was not set; generated ephemeral session token: "
        f"{tok}\n"
    )
    sys.stderr.flush()
    return tok


AUTH_TOKEN = _resolve_initial_auth_token()


class SlidingWindowRateLimiter:
    """Thread-safe per-client sliding window rate limiter (stdlib-only)."""

    def __init__(self, max_requests: int = 60, window_seconds: float = 60.0) -> None:
        self.max_requests = max(1, int(max_requests))
        self.window_seconds = max(1.0, float(window_seconds))
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, client_key: str) -> tuple[bool, float]:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._hits.setdefault(client_key, deque())
            while q and q[0] <= cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                retry_after = max(1.0, (q[0] + self.window_seconds) - now)
                return False, retry_after
            q.append(now)
            # Evict stale keys periodically to bound memory
            if len(self._hits) > 1024:
                stale = [k for k, dq in self._hits.items() if not dq or dq[-1] <= cutoff]
                for k in stale:
                    del self._hits[k]
            return True, 0.0

    def reset(self) -> None:
        with self._lock:
            self._hits.clear()


RATE_LIMITER = SlidingWindowRateLimiter(
    max_requests=int(os.environ.get("VERIFIER_RATE_LIMIT_PER_MIN", "60")),
    window_seconds=60.0,
)


def _chip_brand() -> str:
    try:
        from verifier.toolchain import find_sysctl

        return subprocess.check_output([find_sysctl(), "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.machine()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global POOL, AUTH_TOKEN
    bind_host = os.environ.get("VERIFIER_HOST", "127.0.0.1").strip()
    if bind_host not in _LOOPBACK_HOSTS and not AUTH_TOKEN:
        raise RuntimeError(
            f"VERIFIER_TOKEN is required when binding verifier/server.py to non-loopback host {bind_host!r}"
        )
    POOL = ARM64VerifierPool()
    yield
    if POOL is not None:
        POOL.close()


app = FastAPI(title="Apple Silicon ARM64 Native JIT Verifier", version="0.2.0", lifespan=lifespan)


class VerifyItem(BaseModel):
    code_hex: str = Field(..., min_length=8, max_length=MAX_CODE_HEX_LEN)
    format: Literal["bytes", "u32_words"] = Field(
        default="bytes",
        description="'bytes' (spaced or compact) or 'u32_words'",
    )
    inputs: list[list[int]] = Field(..., min_length=1, max_length=MAX_INPUT_VECTORS)
    expected: list[int] | None = Field(default=None, max_length=MAX_INPUT_VECTORS)
    bench_iters: int = Field(default=400, ge=0, le=MAX_BENCH_ITERS)
    baseline_bytes: int = Field(default=0, ge=0, le=4096)
    baseline_ns: float = Field(default=0.0, ge=0.0, le=1e9)
    require_pure_leaf: bool = True
    return_outputs: bool = False

    @field_validator("inputs")
    @classmethod
    def _validate_input_arity(cls, v: list[list[int]]) -> list[list[int]]:
        for vec in v:
            if len(vec) > MAX_INPUT_ARGS:
                raise ValueError(f"Each input vector may have at most {MAX_INPUT_ARGS} arguments")
        return v


class VerifyBatchRequest(BaseModel):
    items: list[VerifyItem] = Field(..., min_length=1, max_length=MAX_BATCH_ITEMS)


class InterleavedBenchRequest(BaseModel):
    baseline_hex: str = Field(..., min_length=8, max_length=MAX_CODE_HEX_LEN)
    candidate_hex: str = Field(..., min_length=8, max_length=MAX_CODE_HEX_LEN)
    inputs: list[list[int]] = Field(..., min_length=1, max_length=MAX_INPUT_VECTORS)
    expected: list[int] = Field(..., min_length=1, max_length=MAX_INPUT_VECTORS)
    rounds: int = Field(default=9, ge=1, le=MAX_INTERLEAVED_ROUNDS)
    bench_iters: int = Field(default=1200, ge=1, le=MAX_INTERLEAVED_ITERS)

    @field_validator("inputs")
    @classmethod
    def _validate_input_arity(cls, v: list[list[int]]) -> list[list[int]]:
        for vec in v:
            if len(vec) > MAX_INPUT_ARGS:
                raise ValueError(f"Each input vector may have at most {MAX_INPUT_ARGS} arguments")
        return v


def _check_auth(authorization: str | None) -> None:
    if not AUTH_TOKEN:
        return
    expected = f"Bearer {AUTH_TOKEN}"
    if not authorization or not hmac.compare_digest(authorization, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer token")


def _check_rate_limit(request: Request) -> None:
    client_host = request.client.host if request.client else "unknown"
    allowed, retry_after = RATE_LIMITER.check(client_host)
    if not allowed:
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded",
            headers={"Retry-After": str(int(retry_after))},
        )


@app.get("/health")
def health(
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    _check_rate_limit(request)
    _check_auth(authorization)
    return {
        "status": "ok",
        "chip": _chip_brand(),
        "platform": platform.platform(),
        "workers": POOL.num_workers if POOL else 0,
        "auth_enabled": bool(AUTH_TOKEN),
    }


@app.post("/verify_batch")
def verify_batch(
    req: VerifyBatchRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    _check_rate_limit(request)
    _check_auth(authorization)
    assert POOL is not None
    t0 = time.perf_counter()
    results = POOL.verify_batch([item.model_dump() for item in req.items])
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "count": len(results),
        "elapsed_ms": round(elapsed_ms, 2),
        "results": results,
    }


@app.post("/verify_interleaved")
def verify_interleaved(
    req: InterleavedBenchRequest,
    request: Request,
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Two-stage admission + paired alternating anti-noise M1 benchmark."""
    _check_rate_limit(request)
    _check_auth(authorization)
    assert POOL is not None
    admit = POOL.verify_one(req.candidate_hex, req.inputs, req.expected, bench_iters=0)
    if not (admit.ok and admit.passed == admit.total):
        return {"admitted": False, "passed": admit.passed, "total": admit.total, "reason": admit.reason}
    from eval.m1_interleaved_qd import interleaved_benchmark

    bench = interleaved_benchmark(
        POOL,
        req.baseline_hex,
        req.candidate_hex,
        req.inputs,
        req.expected,
        rounds=req.rounds,
        bench_iters=req.bench_iters,
    )
    return {"admitted": True, "passed": admit.passed, "total": admit.total, "bench": bench}
