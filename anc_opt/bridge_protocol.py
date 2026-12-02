"""Brain-vs-Hands Local Bridge Protocol Contract (`anc_opt/bridge_protocol.py`).

Borrowed from `nanocode`'s `remote/admission.rs`, `remote/hand.rs`, and `hands/receive.rs`
for CryptoGate Studio Phase 2 (Browser Z3-Wasm Studio = Brain, local Apple Silicon `./anc`
daemon = Hand):

  1. Explicit capability & version handshake (`BridgeHandshake`) with deterministic
     `catalog_sha256` and `max_frame_bytes` fencing.
  2. Bounded payload transfer (`verify_framed_object_payload`) that validates byte size and
     SHA-256 integrity BEFORE touching disk or Apple Silicon `MAP_JIT`.
  3. TigerStyle 3-way error taxonomy (`bad_input` | `resource_exhausted` | `invariant_bug`)
     plus explicit `uncertain_do_not_replay` request tracking so timed-out or dropped
     MLX/`dudect` executions are never silently replayed.
"""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal

BRIDGE_PROTOCOL_VERSION = "anc-bridge-v1"
DEFAULT_MAX_FRAME_BYTES = 4 * 1024 * 1024  # 4 MiB cap for Mach-O `.o` frames

ErrorCategory = Literal["bad_input", "resource_exhausted", "invariant_bug"]
OutcomeState = Literal["ok", "error", "uncertain_do_not_replay"]


def compute_bridge_catalog_sha256(methods: list[str]) -> str:
    canonical = json.dumps(sorted(set(methods)), separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True)
class BridgeHandshake:
    protocol_version: str
    catalog_sha256: str
    max_frame_bytes: int
    chip_isa: str
    methods: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "protocol_version": self.protocol_version,
            "catalog_sha256": self.catalog_sha256,
            "max_frame_bytes": self.max_frame_bytes,
            "chip_isa": self.chip_isa,
            "methods": list(self.methods),
        }

    def check_client_admission(
        self,
        *,
        client_protocol_version: str | None,
        expected_catalog_sha256: str | None = None,
        require_catalog_sha256: bool = False,
    ) -> tuple[bool, str | None, ErrorCategory | None]:
        if not client_protocol_version:
            return (
                False,
                f"Missing client protocol_version (expected {self.protocol_version!r}).",
                "bad_input",
            )
        if client_protocol_version != self.protocol_version:
            return (
                False,
                f"Protocol version mismatch: client={client_protocol_version!r}, server={self.protocol_version!r}",
                "bad_input",
            )
        if require_catalog_sha256 and not expected_catalog_sha256:
            return (
                False,
                "Missing bridge catalog_sha256; complete /handshake before dispatching calls.",
                "bad_input",
            )
        if expected_catalog_sha256 and expected_catalog_sha256 != self.catalog_sha256:
            return (
                False,
                "Bridge catalog_sha256 mismatch; refresh handshake before dispatching calls.",
                "bad_input",
            )
        return True, None, None


@dataclass(frozen=True)
class VerifiedObjectFrame:
    filename: str
    raw_bytes: bytes
    sha256: str


def verify_framed_object_payload(
    *,
    filename: str,
    payload_b64: str,
    declared_sha256: str,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
) -> tuple[VerifiedObjectFrame | None, str | None, ErrorCategory | None]:
    """Decode and verify a bounded Mach-O `.o` frame BEFORE touching disk or `MAP_JIT`."""
    if not filename or "/" in filename or "\\" in filename or ".." in filename:
        return None, f"Invalid object filename: {filename!r}", "bad_input"
    if not declared_sha256 or len(declared_sha256) != 64:
        return None, "declared_sha256 must be a 64-char hex SHA-256 digest", "bad_input"

    # Quick base64 pre-bound check before allocating decoded bytes
    max_b64_len = ((max_frame_bytes + 2) // 3) * 4 + 16
    if len(payload_b64) > max_b64_len:
        return (
            None,
            f"Encoded frame exceeds max_frame_bytes ({max_frame_bytes} bytes)",
            "resource_exhausted",
        )
    try:
        raw = base64.b64decode(payload_b64, validate=True)
    except Exception as exc:
        return None, f"Invalid base64 payload: {exc}", "bad_input"

    if len(raw) == 0:
        return None, "Empty object payload", "bad_input"
    if len(raw) > max_frame_bytes:
        return (
            None,
            f"Decoded frame ({len(raw)}B) exceeds max_frame_bytes ({max_frame_bytes}B)",
            "resource_exhausted",
        )

    actual_sha256 = hashlib.sha256(raw).hexdigest()
    if actual_sha256 != declared_sha256.lower():
        return (
            None,
            f"SHA-256 integrity mismatch: declared={declared_sha256.lower()}, actual={actual_sha256}",
            "bad_input",
        )

    # Check Mach-O 64-bit little-endian magic (`0xfeedfacf` -> `cf fa ed fe`)
    if len(raw) < 32 or raw[:4] != b"\xcf\xfa\xed\xfe":
        return None, "Payload is not a 64-bit little-endian Mach-O object", "bad_input"

    return VerifiedObjectFrame(filename=filename, raw_bytes=raw, sha256=actual_sha256), None, None


@dataclass
class BridgeRequestLedger:
    """Tracks in-flight and finalized request IDs to enforce `uncertain_do_not_replay` semantics."""

    max_entries: int = 512
    _states: dict[str, OutcomeState] = field(default_factory=dict)

    def begin(self, request_id: str) -> tuple[bool, OutcomeState | None]:
        if request_id in self._states:
            return False, self._states[request_id]
        if len(self._states) >= self.max_entries:
            oldest = next(iter(self._states))
            del self._states[oldest]
        self._states[request_id] = "uncertain_do_not_replay"
        return True, None

    def finish(self, request_id: str, state: OutcomeState) -> None:
        self._states[request_id] = state

    def state_of(self, request_id: str) -> OutcomeState | None:
        return self._states.get(request_id)
