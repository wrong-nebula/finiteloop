"""FastAPI HTTP RPC server exposing the native Apple Silicon ARM64 JIT verifier to Google Colab.

Start locally:
    uvicorn verifier.server:app --host 127.0.0.1 --port 8765

Expose safely to Colab (optional token):
    VERIFIER_TOKEN=my-secret uvicorn verifier.server:app --host 127.0.0.1 --port 8765
    cloudflared tunnel --url http://127.0.0.1:8765
"""

from __future__ import annotations

import os
import platform
import subprocess
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from eval.m1_interleaved_qd import interleaved_benchmark
from verifier.client import ARM64VerifierPool

POOL: ARM64VerifierPool | None = None
AUTH_TOKEN = os.environ.get("VERIFIER_TOKEN", "").strip()


def _chip_brand() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.machine()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global POOL
    POOL = ARM64VerifierPool()
    yield
    if POOL is not None:
        POOL.close()


app = FastAPI(title="Apple Silicon ARM64 Native JIT Verifier", version="0.1.0", lifespan=lifespan)


class VerifyItem(BaseModel):
    code_hex: str
    format: str = Field(default="bytes", description="'bytes' (spaced or compact) or 'u32_words'")
    inputs: list[list[int]]
    expected: list[int] | None = None
    bench_iters: int = 400
    baseline_bytes: int = 0
    baseline_ns: float = 0.0
    require_pure_leaf: bool = True
    return_outputs: bool = False


class VerifyBatchRequest(BaseModel):
    items: list[VerifyItem]


class InterleavedBenchRequest(BaseModel):
    baseline_hex: str
    candidate_hex: str
    inputs: list[list[int]]
    expected: list[int]
    rounds: int = 9
    bench_iters: int = 1200


def _check_auth(authorization: str | None) -> None:
    if not AUTH_TOKEN:
        return
    if not authorization or authorization != f"Bearer {AUTH_TOKEN}":
        raise HTTPException(status_code=401, detail="Invalid or missing Bearer token")


@app.get("/health")
def health() -> dict[str, Any]:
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
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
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
    authorization: str | None = Header(default=None),
) -> dict[str, Any]:
    """Two-stage admission + paired alternating anti-noise M1 benchmark."""
    _check_auth(authorization)
    assert POOL is not None
    admit = POOL.verify_one(req.candidate_hex, req.inputs, req.expected, bench_iters=0)
    if not (admit.ok and admit.passed == admit.total):
        return {"admitted": False, "passed": admit.passed, "total": admit.total, "reason": admit.reason}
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
