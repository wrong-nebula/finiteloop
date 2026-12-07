"""CryptoGate Studio Phase 2 — Local Apple Silicon `./anc bridge` Daemon (`anc_opt/bridge_server.py`).

Implements the `nanocode`-inspired Brain-vs-Hands local bridge:
  - Browser CryptoGate Studio (Z3-Wasm) = Brain
  - Local Apple Silicon `./anc bridge` (`127.0.0.1:8765`) = Hand

Endpoints:
  GET  /handshake  -> BridgeHandshake (`protocol_version`, `catalog_sha256`, `max_frame_bytes`, `chip_isa`, `methods`)
  POST /dudect     -> Live native Apple Silicon MAP_JIT + dudect Welch's t-test + Z3 proof (`cryptogate-cert-v1`)
  POST /opt-obj    -> SHA-256-verified Mach-O `.o` in-place optimization + optional hardware dudect (`anc-opt-manifest-v1`)
  POST /compile    -> Offline MLX `exp52`/`exp51` synthesis (capped at n<=4 for Mac resource hygiene) + MAP_JIT + Z3

Security & Reliability Guardrails:
  - Strictly binds to `127.0.0.1` only (never exposed to LAN).
  - Enforces `BridgeHandshake.check_client_admission(...)` version & catalog fencing.
  - Validates Mach-O `.o` frame size + SHA-256 + magic BEFORE touching disk or `MAP_JIT`.
  - Tracks `request_id` in `BridgeRequestLedger` to enforce `uncertain_do_not_replay`.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import hmac
import json
import os
import secrets
import struct
import sys
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from anc_opt.bridge_protocol import (
    BRIDGE_PROTOCOL_VERSION,
    DEFAULT_MAX_FRAME_BYTES,
    BridgeHandshake,
    BridgeRequestLedger,
    compute_bridge_catalog_sha256,
    verify_framed_object_payload,
)
from anc_opt.diamond_ct import rewrite_symbol_sese_diamonds_ct
from anc_opt.optimizer import optimize_object_file
from cryptogate.engine import _detect_chip, audit_kernel
from verifier.recheck_obj import parse_obj_cleanroom, recheck_object_pair
from verifier.relational_ct import CTPolicy, prove_cfg_relational_ct_z3

BRIDGE_METHODS = ["compile", "dudect", "handshake", "opt_obj", "relational_ct_repair", "sci_audit"]
ALLOWED_SCI_AUDIT_FLAGS = frozenset({
    "-O0", "-O1", "-O2", "-O3", "-Os", "-Oz",
    "-ffast-math", "-fno-fast-math",
    "-ffp-contract=off", "-ffp-contract=on", "-ffp-contract=fast",
    "-fno-math-errno", "-fmath-errno",
    "-funsafe-math-optimizations", "-fno-unsafe-math-optimizations",
    "-ffinite-math-only", "-fno-finite-math-only",
    "-fno-signed-zeros", "-fsigned-zeros",
    "-fno-trapping-math", "-ftrapping-math",
})
MAX_BRIDGE_MLX_N = 4  # Strict Mac resource hygiene cap
MAX_BRIDGE_TEXT_BYTES = 64 * 1024  # 64 KiB cap for c_code / x86_asm / spec / word inputs
DEFAULT_ALLOWED_ORIGINS = frozenset({"https://wrong-nebula.github.io"})


class PayloadTooLargeError(ValueError):
    """Raised when a text field exceeds the bridge size ceiling (maps to HTTP 413)."""


def _check_text_limit(value: Any, field_name: str, limit: int = MAX_BRIDGE_TEXT_BYTES) -> str | None:
    if value is None:
        return None
    text = str(value)
    if len(text.encode("utf-8")) > limit:
        raise PayloadTooLargeError(f"Field {field_name!r} exceeds {limit}-byte limit")
    return text


def _is_allowed_origin(origin: str, extra_allowed: frozenset[str]) -> bool:
    if not origin or origin == "null":
        return False
    if origin in extra_allowed or origin in DEFAULT_ALLOWED_ORIGINS:
        return True
    try:
        parsed = urlparse(origin)
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    if parsed.path not in ("", "/") or parsed.params or parsed.query or parsed.fragment:
        return False
    if parsed.hostname in ("localhost", "127.0.0.1", "::1"):
        return True
    return False


def _is_valid_loopback_host(host_header: str | None) -> bool:
    if not host_header:
        return False
    raw = host_header.strip().lower()
    if raw.startswith("[::1]"):
        rest = raw[5:]
        return rest == "" or (rest.startswith(":") and rest[1:].isdigit())
    if ":" in raw:
        host, port = raw.rsplit(":", 1)
        if not port.isdigit():
            return False
    else:
        host = raw
    return host in ("127.0.0.1", "localhost")


def _parse_u32_words_to_bytes(words_hex: str) -> bytes:
    toks = [t for t in words_hex.replace(",", " ").replace("\n", " ").split() if t]
    if not toks:
        raise ValueError("Empty ARM64 u32_words")
    out = bytearray()
    for t in toks:
        s = t[2:] if t.lower().startswith("0x") else t
        if len(s) != 8:
            raise ValueError(f"Expected 8-hex-digit ARM64 word, got {t!r}")
        out.extend(struct.pack("<I", int(s, 16)))
    return bytes(out)


def _check_mlx_ready() -> bool:
    import importlib.util

    try:
        return (
            importlib.util.find_spec("mlx_lm") is not None
            and (ROOT / "mlx_adapters" / "exp52_r6_x86_to_arm64").exists()
        )
    except Exception:
        return False


class AncBridgeState:
    def __init__(
        self,
        *,
        max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
        session_token: str | None = None,
        allowed_origins: tuple[str, ...] | None = None,
    ) -> None:
        self.chip = _detect_chip()
        self.mlx_ready = _check_mlx_ready()
        self.session_token = (
            session_token
            or os.environ.get("ANC_BRIDGE_TOKEN")
            or secrets.token_urlsafe(32)
        )
        env_origins = [
            o.strip()
            for o in os.environ.get("ANC_BRIDGE_ALLOWED_ORIGINS", "").split(",")
            if o.strip()
        ]
        self.allowed_origins: frozenset[str] = frozenset(
            list(DEFAULT_ALLOWED_ORIGINS) + env_origins + list(allowed_origins or ())
        )
        self.handshake = BridgeHandshake(
            protocol_version=BRIDGE_PROTOCOL_VERSION,
            catalog_sha256=compute_bridge_catalog_sha256(BRIDGE_METHODS),
            max_frame_bytes=max_frame_bytes,
            chip_isa=self.chip,
            methods=tuple(sorted(BRIDGE_METHODS)),
        )
        self.ledger = BridgeRequestLedger()
        self.lock = threading.Lock()
        # Serializes stateful/heavy POST work (warm MLX model, JIT pools, Z3)
        self.exec_lock = threading.Lock()


def make_bridge_handler(state: AncBridgeState):
    class BridgeHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            # Quiet structured stderr logging
            sys.stderr.write(f"[anc-bridge] {self.address_string()} {fmt % args}\n")

        def _origin_check(self) -> tuple[bool, str | None]:
            origin = self.headers.get("Origin")
            if origin is None:
                return True, None
            if _is_allowed_origin(origin, state.allowed_origins):
                return True, origin
            return False, origin

        def _send_cors_headers(self, allowed_origin: str | None = None) -> None:
            self.send_header("Vary", "Origin")
            if allowed_origin:
                self.send_header("Access-Control-Allow-Origin", allowed_origin)
                self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
                self.send_header(
                    "Access-Control-Allow-Headers",
                    "Content-Type, Authorization, X-ANC-Token, X-ANC-Protocol, X-ANC-Catalog-SHA256, X-ANC-Request-ID",
                )
                self.send_header("Access-Control-Allow-Private-Network", "true")

        def _send_json(
            self,
            status: int,
            payload: dict[str, Any],
            *,
            allowed_origin: str | None = None,
        ) -> None:
            raw = (json.dumps(payload) + "\n").encode("utf-8")
            self.send_response(status)
            self._send_cors_headers(allowed_origin=allowed_origin)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _check_host_and_origin(self) -> tuple[bool, str | None]:
            if not _is_valid_loopback_host(self.headers.get("Host")):
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {
                        "ok": False,
                        "outcome": "error",
                        "error_category": "bad_input",
                        "error": "Forbidden Host header (loopback host required).",
                    },
                )
                return False, None
            ok_origin, origin = self._origin_check()
            if not ok_origin:
                self._send_json(
                    HTTPStatus.FORBIDDEN,
                    {
                        "ok": False,
                        "outcome": "error",
                        "error_category": "bad_input",
                        "error": f"Origin {origin!r} is not in the bridge allowlist.",
                    },
                )
                return False, None
            return True, origin

        def _check_token(self, allowed_origin: str | None) -> bool:
            token = self.headers.get("X-ANC-Token") or ""
            if not token:
                auth = self.headers.get("Authorization") or ""
                if auth.startswith("Bearer "):
                    token = auth[7:].strip()
            if not token or not hmac.compare_digest(token, state.session_token):
                self._send_json(
                    HTTPStatus.UNAUTHORIZED,
                    {
                        "ok": False,
                        "outcome": "error",
                        "error_category": "bad_input",
                        "error": "Missing or invalid bridge session token (set X-ANC-Token header).",
                    },
                    allowed_origin=allowed_origin,
                )
                return False
            return True

        def do_OPTIONS(self) -> None:
            ok, allowed_origin = self._check_host_and_origin()
            if not ok:
                return
            self.send_response(HTTPStatus.NO_CONTENT)
            self._send_cors_headers(allowed_origin=allowed_origin)
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            ok, allowed_origin = self._check_host_and_origin()
            if not ok:
                return
            if not self._check_token(allowed_origin):
                return
            if self.path.rstrip("/") in ("", "/handshake", "/health"):
                from mlx_compiler.sink_hygiene import webgpu_sink_contract

                payload = {
                    "ok": True,
                    **state.handshake.to_dict(),
                    "auth_required": True,
                    "mlx_ready": state.mlx_ready,
                    "max_mlx_samples": MAX_BRIDGE_MLX_N,
                    "model_tiers": {
                        "browser_edge": {
                            "base_model": "Qwen/Qwen2.5-Coder-0.5B-Instruct",
                            "quantization": "q4f16-onnx-webgpu",
                            "note": "Compact 0.5B edge tier with hot-swappable compile vs PATCH LoRAs.",
                        },
                        "apple_silicon_bridge": {
                            "recommended_base": "Qwen/Qwen2.5-Coder-1.5B-Instruct",
                            "quantization": "4-bit MLX (~0.9 GB)",
                            "note": "Sits at the Qwen2.5 0.5B->1.5B representation-cleanliness knee (+24.4pp).",
                        },
                    },
                    "pos0_sink_contract": webgpu_sink_contract(),
                }
                self._send_json(HTTPStatus.OK, payload, allowed_origin=allowed_origin)
                return
            self._send_json(
                HTTPStatus.NOT_FOUND,
                {"ok": False, "error_category": "bad_input", "error": f"Unknown path {self.path}"},
                allowed_origin=allowed_origin,
            )

        def _read_json_body(self) -> tuple[dict[str, Any] | None, str | None, str | None]:
            try:
                clen = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return None, "Invalid Content-Length header", "bad_input"
            # Base64 overhead + JSON envelope ceiling
            max_body = ((state.handshake.max_frame_bytes + 2) // 3) * 4 + 65536
            if clen <= 0:
                return None, "Empty request body", "bad_input"
            if clen > max_body:
                return None, f"Body ({clen}B) exceeds bridge frame cap", "resource_exhausted"
            raw = self.rfile.read(clen)
            try:
                data = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                return None, f"Invalid JSON: {exc}", "bad_input"
            if not isinstance(data, dict):
                return None, "Expected JSON object body", "bad_input"
            return data, None, None

        def _check_admission(self, body: dict[str, Any]) -> tuple[bool, str | None, str | None]:
            proto = self.headers.get("X-ANC-Protocol") or body.get("protocol_version")
            cat_sha = self.headers.get("X-ANC-Catalog-SHA256") or body.get("catalog_sha256")
            return state.handshake.check_client_admission(
                client_protocol_version=str(proto) if proto else None,
                expected_catalog_sha256=str(cat_sha) if cat_sha else None,
                require_catalog_sha256=True,
            )

        def do_POST(self) -> None:
            ok, allowed_origin = self._check_host_and_origin()
            if not ok:
                return
            if not self._check_token(allowed_origin):
                return

            body, err, cat = self._read_json_body()
            if body is None:
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE if cat == "resource_exhausted" else HTTPStatus.BAD_REQUEST,
                    {"ok": False, "outcome": "error", "error_category": cat, "error": err},
                    allowed_origin=allowed_origin,
                )
                return

            ok_adm, adm_err, adm_cat = self._check_admission(body)
            if not ok_adm:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "outcome": "error", "error_category": adm_cat, "error": adm_err},
                    allowed_origin=allowed_origin,
                )
                return

            req_id = str(self.headers.get("X-ANC-Request-ID") or body.get("request_id") or "")
            if req_id:
                with state.lock:
                    accepted, prev_state = state.ledger.begin(req_id)
                if not accepted:
                    self._send_json(
                        HTTPStatus.CONFLICT,
                        {
                            "ok": False,
                            "outcome": prev_state or "uncertain_do_not_replay",
                            "error_category": "bad_input",
                            "error": f"Duplicate request_id {req_id!r} (state={prev_state}); do not silently replay.",
                        },
                        allowed_origin=allowed_origin,
                    )
                    return

            path = self.path.rstrip("/")
            try:
                with state.exec_lock:
                    if path == "/dudect":
                        resp = self._handle_dudect(body)
                    elif path == "/opt-obj":
                        resp = self._handle_opt_obj(body)
                    elif path == "/compile":
                        resp = self._handle_compile(body)
                    elif path == "/relational-ct-repair":
                        resp = self._handle_relational_ct_repair(body)
                    elif path == "/sci-audit":
                        resp = self._handle_sci_audit(body)
                    else:
                        if req_id:
                            with state.lock:
                                state.ledger.finish(req_id, "error")
                        self._send_json(
                            HTTPStatus.NOT_FOUND,
                            {"ok": False, "outcome": "error", "error_category": "bad_input", "error": f"Unknown path {path}"},
                            allowed_origin=allowed_origin,
                        )
                        return
            except PayloadTooLargeError as exc:
                if req_id:
                    with state.lock:
                        state.ledger.finish(req_id, "error")
                self._send_json(
                    HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                    {"ok": False, "outcome": "error", "error_category": "resource_exhausted", "error": str(exc)},
                    allowed_origin=allowed_origin,
                )
                return
            except (ValueError, KeyError, TypeError) as exc:
                if req_id:
                    with state.lock:
                        state.ledger.finish(req_id, "error")
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"ok": False, "outcome": "error", "error_category": "bad_input", "error": str(exc)},
                    allowed_origin=allowed_origin,
                )
                return
            except Exception as exc:
                if req_id:
                    with state.lock:
                        state.ledger.finish(req_id, "uncertain_do_not_replay")
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {
                        "ok": False,
                        "outcome": "uncertain_do_not_replay",
                        "error_category": "invariant_bug",
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                    allowed_origin=allowed_origin,
                )
                return

            if req_id:
                with state.lock:
                    state.ledger.finish(req_id, "ok" if resp.get("ok") else "error")
            code = HTTPStatus.OK if resp.get("ok") else HTTPStatus.BAD_REQUEST
            self._send_json(code, resp, allowed_origin=allowed_origin)

        def _handle_dudect(self, body: dict[str, Any]) -> dict[str, Any]:
            cand_words = _check_text_limit(
                body.get("candidate_u32_words") or body.get("u32_words") or "",
                "candidate_u32_words",
            ) or ""
            base_words = _check_text_limit(body.get("baseline_u32_words"), "baseline_u32_words")
            abi = str(body.get("abi") or "mem64")
            if abi not in ("scalar", "neon", "mem64"):
                raise ValueError(f"Unsupported ABI: {abi!r}")
            in_rw = bool(body.get("in_rw", False))
            secret_x2 = bool(body.get("secret_x2", False))
            rounds = max(60, min(int(body.get("dudect_rounds", 240)), 600))
            name = str(body.get("name") or "studio_kernel")[:96]

            cand_raw = _parse_u32_words_to_bytes(cand_words)
            ref_raw = _parse_u32_words_to_bytes(base_words) if base_words else None

            cert = audit_kernel(
                cand_raw,
                abi=abi,
                ref_raw=ref_raw,
                name=name,
                run_dudect=True,
                dudect_rounds=rounds,
                secret_x2=secret_x2,
                in_rw=in_rw,
            )
            return {"ok": True, "outcome": "ok", "certificate": cert}

        def _handle_opt_obj(self, body: dict[str, Any]) -> dict[str, Any]:
            frame, ferr, fcat = verify_framed_object_payload(
                filename=str(body.get("filename") or ""),
                payload_b64=str(body.get("payload_b64") or ""),
                declared_sha256=str(body.get("declared_sha256") or ""),
                max_frame_bytes=state.handshake.max_frame_bytes,
            )
            if frame is None:
                return {"ok": False, "outcome": "error", "error_category": fcat, "error": ferr}

            run_dudect = bool(body.get("run_dudect", True))
            dudect_rounds = max(60, min(int(body.get("dudect_rounds", 120)), 400))

            with tempfile.TemporaryDirectory(prefix="anc_bridge_") as td:
                in_p = Path(td) / frame.filename
                out_name = frame.filename[:-2] + ".opt.o" if frame.filename.endswith(".o") else frame.filename + ".opt.o"
                out_p = Path(td) / out_name
                in_p.write_bytes(frame.raw_bytes)
                manifest = optimize_object_file(
                    in_p,
                    out_p,
                    repair_ct=True,
                    run_dudect=run_dudect,
                    dudect_rounds=dudect_rounds,
                    neural=False,
                )
                out_bytes = out_p.read_bytes() if out_p.exists() else frame.raw_bytes
                out_sha = hashlib.sha256(out_bytes).hexdigest()
                return {
                    "ok": True,
                    "outcome": "ok",
                    "output_filename": out_name,
                    "output_sha256": out_sha,
                    "output_b64": base64.b64encode(out_bytes).decode("ascii"),
                    "manifest": manifest,
                }

        def _handle_compile(self, body: dict[str, Any]) -> dict[str, Any]:
            mode = str(body.get("mode") or "x86")
            n = max(1, min(int(body.get("n", 4)), MAX_BRIDGE_MLX_N))
            tests_json = _check_text_limit(body.get("tests_json"), "tests_json")
            if mode == "spec":
                spec = (_check_text_limit(body.get("spec") or "", "spec") or "").strip()
                verify_c = _check_text_limit(body.get("verify_c"), "verify_c")
                if not spec:
                    raise ValueError("Missing `spec` text")
                c_code = x86_asm = None
            else:
                c_code = _check_text_limit(body.get("c_code"), "c_code")
                x86_asm = _check_text_limit(body.get("x86_asm"), "x86_asm")
                spec = verify_c = None
                if not c_code and not x86_asm:
                    raise ValueError("Provide `c_code` or `x86_asm`")

            if not state.mlx_ready:
                return {
                    "ok": False,
                    "outcome": "error",
                    "error_category": "resource_exhausted",
                    "error": "Offline MLX adapter `exp52_r6_x86_to_arm64` is not installed in this environment.",
                }
            t0 = time.perf_counter()
            from mlx_compiler.mcp_server import anc_compile_spec, anc_compile_x86

            if mode == "spec":
                res = anc_compile_spec(
                    spec=spec or "",
                    verify_c=verify_c,
                    tests_json=tests_json,
                    n_samples=n,
                )
            else:
                res = anc_compile_x86(
                    c_code=c_code,
                    x86_asm=x86_asm,
                    tests_json=tests_json,
                    n_samples=n,
                )
            return {
                "ok": bool(res.get("ok", True)),
                "outcome": "ok",
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "result": res,
            }

        def _handle_relational_ct_repair(self, body: dict[str, Any]) -> dict[str, Any]:
            import shutil

            frame, ferr, fcat = verify_framed_object_payload(
                filename=str(body.get("filename") or ""),
                payload_b64=str(body.get("payload_b64") or ""),
                declared_sha256=str(body.get("declared_sha256") or ""),
                max_frame_bytes=state.handshake.max_frame_bytes,
            )
            if frame is None:
                return {"ok": False, "outcome": "error", "error_category": fcat, "error": ferr}

            policy_preset = str(body.get("policy_preset") or "abi_secret_all_args")
            alias_mode = str(body.get("alias_mode") or "same_or_disjoint")
            target_sym = body.get("symbol")
            strict_cert = bool(body.get("strict_cert", True)) and bool(shutil.which("bitwuzla"))
            t0 = time.perf_counter()

            with tempfile.TemporaryDirectory(prefix="anc_bridge_ct_") as td:
                in_p = Path(td) / frame.filename
                out_name = frame.filename[:-2] + ".ct.o" if frame.filename.endswith(".o") else frame.filename + ".ct.o"
                out_p = Path(td) / out_name
                in_p.write_bytes(frame.raw_bytes)

                _, orig_bytes, syms = parse_obj_cleanroom(in_p)
                pol = CTPolicy.from_preset(policy_preset)
                buf = bytearray(orig_bytes)
                sym_reports: list[dict[str, Any]] = []
                total_diamonds = 0

                for s in syms:
                    if target_sym and s.name != str(target_sym):
                        continue
                    rel_offs = [r - s.text_off for r in s.reloc_offsets]
                    before = prove_cfg_relational_ct_z3(
                        s.active_raw,
                        policy=pol,
                        reloc_offsets=rel_offs,
                        timeout_ms=4000,
                        max_steps=256,
                        max_paths=32,
                    )
                    patched_here = 0
                    after = before
                    if str(before.get("status", "")).startswith("ct_leak_found"):
                        rw = rewrite_symbol_sese_diamonds_ct(
                            s.active_raw,
                            reloc_offsets=rel_offs,
                            strict_cert=strict_cert,
                            timeout_ms=4000,
                        )
                        if rw.get("patch_count", 0) > 0:
                            new_raw = rw["raw"]
                            buf[s.file_off : s.file_off + len(new_raw)] = new_raw
                            patched_here = int(rw["patch_count"])
                            total_diamonds += patched_here
                            after = prove_cfg_relational_ct_z3(
                                new_raw,
                                policy=pol,
                                reloc_offsets=rel_offs,
                                timeout_ms=4000,
                                max_steps=256,
                                max_paths=32,
                            )
                        elif not s.has_relocs:
                            from anc_opt.csel_load_repair import ARM64_NOP_BYTES, repair_csel_load_symbol

                            csel_rw = repair_csel_load_symbol(
                                s.active_raw,
                                slot_bytes=s.slot_bytes,
                                alias_mode=alias_mode,
                                timeout_ms=6000,
                                strict_cert=strict_cert,
                                policy_preset=policy_preset,
                            )
                            if csel_rw.get("repaired") and csel_rw.get("raw"):
                                new_raw = csel_rw["raw"]
                                pad_nops = ARM64_NOP_BYTES * ((s.slot_bytes - len(new_raw)) // 4)
                                buf[s.file_off : s.file_off + s.slot_bytes] = new_raw + pad_nops
                                patched_here = 1
                                total_diamonds += 1
                                after = prove_cfg_relational_ct_z3(
                                    new_raw,
                                    policy=pol,
                                    reloc_offsets=[],
                                    timeout_ms=4000,
                                    max_steps=256,
                                    max_paths=32,
                                )
                    sym_reports.append({
                        "symbol": s.name,
                        "bytes": len(s.active_raw),
                        "before_status": before.get("status"),
                        "before_ct_proved": bool(before.get("ct_proved")),
                        "before_leak": before.get("leak_witness"),
                        "diamonds_patched": patched_here,
                        "after_status": after.get("status"),
                        "after_ct_proved": bool(after.get("ct_proved")),
                    })

                out_bytes = bytes(buf)
                out_p.write_bytes(out_bytes)
                recheck = None
                if total_diamonds > 0:
                    recheck = recheck_object_pair(
                        in_p,
                        out_p,
                        require_ct=True,
                        strict_cert=strict_cert,
                        alias_mode=alias_mode,
                        timeout_ms=8000,
                    )
                out_sha = hashlib.sha256(out_bytes).hexdigest()
                return {
                    "ok": True,
                    "outcome": "ok",
                    "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
                    "output_filename": out_name,
                    "output_sha256": out_sha,
                    "output_b64": base64.b64encode(out_bytes).decode("ascii"),
                    "diamonds_patched": total_diamonds,
                    "strict_cert": strict_cert,
                    "alias_mode": alias_mode,
                    "symbols": sym_reports,
                    "recheck_verdict": recheck["verdict"] if recheck else "NO_PATCH_NEEDED",
                    "recheck_verified": bool(recheck["verified"]) if recheck else True,
                }

        def _handle_sci_audit(self, body: dict[str, Any]) -> dict[str, Any]:
            import subprocess as _sp

            mode = str(body.get("mode") or "check-spec")
            if mode not in ("check-spec", "diff-c"):
                raise ValueError(f"Unsupported sci-audit mode {mode!r} (expected 'check-spec' or 'diff-c')")

            c_code = _check_text_limit(body.get("c_code"), "c_code")
            ref_c = _check_text_limit(body.get("ref_c"), "ref_c")
            tgt_c = _check_text_limit(body.get("tgt_c"), "tgt_c")
            if not c_code and not (ref_c and tgt_c):
                raise ValueError("Provide `c_code` (or both `ref_c` and `tgt_c`)")

            def _sanitize_flags(raw: Any, default_flags: str) -> str:
                toks = str(raw if raw is not None else default_flags).split()
                if not toks or len(toks) > 8:
                    raise ValueError("Compiler flags must contain 1..8 allowlisted options")
                for tok in toks:
                    if tok not in ALLOWED_SCI_AUDIT_FLAGS:
                        raise ValueError(f"Disallowed compiler flag {tok!r}")
                return " ".join(toks)

            n_fp_args = max(1, min(int(body.get("n_fp_args", 2)), 4))
            fp_width = int(body.get("fp_width", 64))
            if fp_width not in (32, 64):
                raise ValueError("fp_width must be 32 or 64")
            n_gpr_args = max(0, min(int(body.get("n_gpr_args", 0)), 4))
            ret_type = str(body.get("ret_type") or ("f64" if fp_width == 64 else "f32"))
            if ret_type not in ("f32", "f64", "i32", "u32", "i64", "u64"):
                raise ValueError(f"Unsupported ret_type {ret_type!r}")
            timeout_ms = max(200, min(int(body.get("timeout_ms", 10000)), 20000))

            cmd = [
                sys.executable,
                str(ROOT / "verifier" / "sci_fp_z3.py"),
                mode,
                "--n-fp-args", str(n_fp_args),
                "--fp-width", str(fp_width),
                "--n-gpr-args", str(n_gpr_args),
                "--ret-type", ret_type,
                "--timeout-ms", str(timeout_ms),
                "--json",
            ]
            if body.get("replay_bitwuzla"):
                cmd.append("--replay-bitwuzla")

            if mode == "diff-c":
                if c_code:
                    cmd.extend(["--c-code", c_code])
                else:
                    cmd.extend(["--ref-c", ref_c or "", "--tgt-c", tgt_c or ""])
                ref_flags = _sanitize_flags(body.get("ref_flags"), "-O2 -fno-fast-math -ffp-contract=off")
                tgt_flags = _sanitize_flags(body.get("tgt_flags"), "-O3 -ffast-math")
                cmp_mode = str(body.get("cmp_mode") or "ieee_val")
                if cmp_mode not in ("ieee_strict", "ieee_val", "exact_bits") and not cmp_mode.startswith("ulp:"):
                    raise ValueError(f"Invalid cmp_mode {cmp_mode!r}")
                cmd.extend([f"--ref-flags={ref_flags}", f"--tgt-flags={tgt_flags}", "--cmp-mode", cmp_mode])
                if body.get("finite_only"):
                    cmd.append("--finite-only")
            else:
                spec = str(body.get("spec") or "")
                if spec not in (
                    "nan_propagates",
                    "symmetric_2",
                    "finite_on_bounded",
                    "unit_interval",
                    "no_nan_to_zero_int",
                    "nonnegative",
                    "monotone_inc",
                ):
                    raise ValueError(f"Unsupported scientific spec {spec!r}")
                flags = _sanitize_flags(body.get("flags"), "-O2")
                bound = float(body.get("bound", 1e150))
                cmd.extend(["--c-code", c_code or "", f"--flags={flags}", "--spec", spec, "--bound", str(bound)])

            t0 = time.perf_counter()
            p = _sp.run(cmd, capture_output=True, text=True, timeout=max(5.0, timeout_ms / 1000.0 + 10.0))
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            if p.stdout.strip():
                try:
                    parsed = json.loads(p.stdout)
                    return {"ok": True, "outcome": "ok", "elapsed_ms": elapsed_ms, "result": parsed}
                except json.JSONDecodeError:
                    pass
            return {
                "ok": False,
                "outcome": "error",
                "error_category": "invariant_bug",
                "error": (p.stderr or p.stdout).strip()[:400] or f"sci_fp_z3 exited {p.returncode}",
                "elapsed_ms": elapsed_ms,
            }

    return BridgeHandler


def create_bridge_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    *,
    max_frame_bytes: int = DEFAULT_MAX_FRAME_BYTES,
    session_token: str | None = None,
    allowed_origins: tuple[str, ...] | None = None,
) -> tuple[ThreadingHTTPServer, AncBridgeState]:
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"Refusing to bind anc-bridge to non-loopback host {host!r}")
    state = AncBridgeState(
        max_frame_bytes=max_frame_bytes,
        session_token=session_token,
        allowed_origins=allowed_origins,
    )
    server = ThreadingHTTPServer((host, port), make_bridge_handler(state))
    return server, state


def main(argv: list[str] | None = None, prog: str = "anc bridge") -> int:
    p = argparse.ArgumentParser(
        prog=prog,
        description="Localhost Brain-vs-Hands Apple Silicon bridge for CryptoGate Studio (127.0.0.1 only).",
    )
    p.add_argument("--host", default="127.0.0.1", help="Loopback bind host (default: 127.0.0.1)")
    p.add_argument("--port", type=int, default=8765, help="Loopback bind port (default: 8765)")
    p.add_argument("--token", default=None, help="Explicit session token (default: random per-launch token)")
    p.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        help="Additional allowed browser Origin (repeatable; localhost/127.0.0.1 and Studio Pages are allowed by default)",
    )
    args = p.parse_args(argv)

    server, state = create_bridge_server(
        host=args.host,
        port=args.port,
        session_token=args.token,
        allowed_origins=tuple(args.allow_origin) if args.allow_origin else None,
    )
    print(
        json.dumps(
            {
                "status": "listening",
                "url": f"http://{args.host}:{args.port}",
                "session_token": state.session_token,
                "token_header": "X-ANC-Token",
                **state.handshake.to_dict(),
                "mlx_ready": state.mlx_ready,
            },
            indent=2,
        ),
        flush=True,
    )
    sys.stderr.write(
        f"[anc-bridge] Session token (paste into Studio or send via X-ANC-Token): {state.session_token}\n"
    )
    sys.stderr.flush()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
