"""Zero-Bloat macOS Seatbelt Code Mode Runner for `anc-mcp` (`anc_run`).

Lets LLM agents run multi-step ARM64 synthesis, peephole superoptimization, Z3 formal proof,
`dudect` constant-time auditing, and batch verification scripts in a SINGLE MCP tool call:

  - Isolated short-lived `python3 -I` child wrapped in macOS `/usr/bin/sandbox-exec` (Seatbelt):
      `(deny network*)` + `(deny file-write*)` + `(deny process-fork)`
  - Zero files created on disk: parent <-> child communicate over an inherited `AF_UNIX`
    `socketpair()` FD carrying newline-delimited JSON-RPC calls to the warm parent server
    (single-slot 8-bit MLX cache + persistent `ARM64VerifierPool`).
  - Hard resource & output guardrails: wall-clock timeout (`<= 60s`), max RPC calls (`<= 256`),
    script-wide MLX sample budget (`<= 24`), and capped stdout/result serialization (`<= 16 KB`).
"""

from __future__ import annotations

import json
import os
import platform
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

from verifier.toolchain import find_sandbox_exec

SANDBOX_EXEC_BIN = Path("/usr/bin/sandbox-exec")

SEATBELT_PROFILE = """(version 1)
(allow default)
(deny network*)
(deny file-write*)
(deny process-fork)
(deny mach-register)
(deny ipc-posix-shm-write*)
(deny sysctl-write)
"""

_ALLOWED_CHILD_ENV_KEYS = ("PATH", "LANG", "LC_ALL", "LC_CTYPE", "TMPDIR")


def _minimal_child_env() -> dict[str, str]:
    """Scrub API keys, GitHub/HF/cloud tokens, and user-site paths from sandboxed child env."""
    env = {k: os.environ[k] for k in _ALLOWED_CHILD_ENV_KEYS if k in os.environ}
    env["PYTHONNOUSERSITE"] = "1"
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env

# Executed inside the isolated child `python3 -I` process.
# Receives RPC FD, user code (base64-encoded via stdin to avoid argv size limits).
_CHILD_BOOTSTRAP = r'''
import base64
import io
import json
import os
import socket
import sys
import textwrap
import traceback

rpc_fd = int(sys.argv[1])
code_b64 = sys.stdin.read()
user_code = base64.b64decode(code_b64).decode("utf-8")

sock = socket.fromfd(rpc_fd, socket.AF_UNIX, socket.SOCK_STREAM)
os.close(rpc_fd)
rfile = sock.makefile("rb")
wfile = sock.makefile("wb")


class _AncProxy:
    def __init__(self):
        self._id = 0

    def _call(self, method: str, kwargs: dict):
        self._id += 1
        req = {"id": self._id, "method": method, "kwargs": kwargs}
        wfile.write((json.dumps(req) + "\n").encode("utf-8"))
        wfile.flush()
        line = rfile.readline()
        if not line:
            raise RuntimeError("Parent ANC RPC channel closed")
        resp = json.loads(line.decode("utf-8"))
        if not resp.get("ok"):
            raise RuntimeError(resp.get("error", f"ANC RPC error in {method}"))
        return resp.get("result")

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        def _fn(*args, **kwargs):
            if args:
                kwargs = {"_args": list(args), **kwargs}
            return self._call(name, kwargs)
        return _fn


def _json_safe(obj):
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, bytes):
        return obj.hex()
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    return repr(obj)


anc = _AncProxy()
stdout_buf = io.StringIO()
orig_stdout = sys.stdout
sys.stdout = stdout_buf

indented = textwrap.indent(user_code, "    ") if user_code.strip() else "    return None"
wrapped_src = f"def __anc_main__(anc):\n{indented}\n"
ns = {"anc": anc, "json": json}

outcome = {"ok": False, "result": None, "error": None, "stdout": ""}
try:
    compiled = compile(wrapped_src, "<anc_run>", "exec")
    exec(compiled, ns, ns)
    ret = ns["__anc_main__"](anc)
    outcome["ok"] = True
    outcome["result"] = _json_safe(ret)
except Exception:
    outcome["ok"] = False
    outcome["error"] = traceback.format_exc(limit=8)
finally:
    sys.stdout = orig_stdout
    outcome["stdout"] = stdout_buf.getvalue()
    try:
        wfile.write((json.dumps({"id": 0, "done": True, "outcome": outcome}) + "\n").encode("utf-8"))
        wfile.flush()
    except Exception:
        pass
    try:
        wfile.close()
        rfile.close()
        sock.close()
    except Exception:
        pass
'''


def _effective_sandbox_exec() -> Path | None:
    if os.environ.get("SANDBOX_EXEC", "").strip():
        return find_sandbox_exec()
    return SANDBOX_EXEC_BIN if SANDBOX_EXEC_BIN.exists() else find_sandbox_exec()


def seatbelt_available() -> bool:
    return platform.system() == "Darwin" and _effective_sandbox_exec() is not None


def _truncate_str(text: str, limit: int) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    return text[:limit] + f"\n... [truncated {len(text) - limit} chars]", True


def run_anc_code(
    code: str,
    handlers: dict[str, Callable[..., Any]],
    *,
    timeout_s: int = 30,
    max_rpc_calls: int = 256,
    max_mlx_samples: int = 24,
    mlx_sample_counter: Callable[[str, dict[str, Any]], int] | None = None,
    max_output_chars: int = 16000,
) -> dict[str, Any]:
    """Execute a Python Code Mode script inside a Seatbelt-sandboxed child with parent RPC."""
    t0 = time.perf_counter()
    timeout = max(1, min(int(timeout_s), 60))
    if not code or not code.strip():
        return {"ok": False, "error": "Empty `code` script.", "elapsed_ms": 0.0}

    sandbox_bin = _effective_sandbox_exec()
    use_seatbelt = platform.system() == "Darwin" and sandbox_bin is not None
    if not use_seatbelt or sandbox_bin is None:
        return {
            "ok": False,
            "error": "Seatbelt sandbox (`sandbox-exec`) is unavailable; refusing unsandboxed `anc_run` execution (fail-closed).",
            "error_category": "sandbox_unavailable",
            "sandboxed": False,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    parent_sock, child_sock = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
    os.set_inheritable(child_sock.fileno(), True)

    cmd = [
        str(sandbox_bin),
        "-p",
        SEATBELT_PROFILE,
        sys.executable,
        "-I",
        "-c",
        _CHILD_BOOTSTRAP,
        str(child_sock.fileno()),
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        pass_fds=(child_sock.fileno(),),
        env=_minimal_child_env(),
    )
    child_sock.close()

    import base64
    stdin_payload = base64.b64encode(code.encode("utf-8"))

    rpc_calls = 0
    mlx_samples_used = 0
    final_outcome: dict[str, Any] | None = None
    rpc_error: str | None = None
    resource_caps_hit: list[str] = []

    def _serve_rpc() -> None:
        nonlocal rpc_calls, mlx_samples_used, final_outcome, rpc_error
        parent_sock.settimeout(timeout + 2.0)
        rfile = parent_sock.makefile("rb")
        wfile = parent_sock.makefile("wb")
        try:
            while True:
                raw_line = rfile.readline()
                if not raw_line:
                    break
                msg = json.loads(raw_line.decode("utf-8"))
                if msg.get("done"):
                    final_outcome = msg.get("outcome")
                    break
                req_id = msg.get("id")
                method = msg.get("method", "")
                kwargs = dict(msg.get("kwargs") or {})
                pos_args = kwargs.pop("_args", [])
                rpc_calls += 1
                if rpc_calls > max_rpc_calls:
                    if "rpc_call_limit" not in resource_caps_hit:
                        resource_caps_hit.append("rpc_call_limit")
                    resp = {
                        "id": req_id,
                        "ok": False,
                        "error_category": "resource_exhausted",
                        "error": f"[resource_exhausted] RPC call limit exceeded ({max_rpc_calls})",
                    }
                elif method not in handlers:
                    resp = {
                        "id": req_id,
                        "ok": False,
                        "error_category": "bad_input",
                        "error": f"[bad_input] Unknown anc method `{method}`. Available: {sorted(handlers.keys())}",
                    }
                else:
                    sample_cost = mlx_sample_counter(method, kwargs) if mlx_sample_counter else 0
                    if sample_cost > 0 and (mlx_samples_used + sample_cost) > max_mlx_samples:
                        if "mlx_sample_budget" not in resource_caps_hit:
                            resource_caps_hit.append("mlx_sample_budget")
                        resp = {
                            "id": req_id,
                            "ok": False,
                            "error_category": "resource_exhausted",
                            "error": (
                                f"[resource_exhausted] Script MLX sample budget exceeded: requested +{sample_cost}, "
                                f"already used {mlx_samples_used}/{max_mlx_samples} (Mac safety cap)."
                            ),
                        }
                    else:
                        try:
                            mlx_samples_used += sample_cost
                            val = handlers[method](*pos_args, **kwargs)
                            resp = {"id": req_id, "ok": True, "result": val}
                        except (ValueError, TypeError, KeyError, FileNotFoundError) as exc:
                            resp = {
                                "id": req_id,
                                "ok": False,
                                "error_category": "bad_input",
                                "error": f"[bad_input] {type(exc).__name__}: {exc}",
                            }
                        except Exception as exc:
                            resp = {
                                "id": req_id,
                                "ok": False,
                                "error_category": "invariant_bug",
                                "error": f"[invariant_bug] {type(exc).__name__}: {exc}",
                            }
                wfile.write((json.dumps(resp) + "\n").encode("utf-8"))
                wfile.flush()
        except Exception as exc:
            rpc_error = f"{type(exc).__name__}: {exc}"
        finally:
            try:
                wfile.close()
                rfile.close()
                parent_sock.close()
            except Exception:
                pass

    srv_thread = threading.Thread(target=_serve_rpc, daemon=True)
    srv_thread.start()

    timed_out = False
    try:
        _, stderr_bytes = proc.communicate(input=stdin_payload, timeout=timeout)
    except subprocess.TimeoutExpired:
        timed_out = True
        resource_caps_hit.append("wall_timeout")
        proc.kill()
        _, stderr_bytes = proc.communicate()

    srv_thread.join(timeout=2.0)
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    if timed_out:
        return {
            "ok": False,
            "error": f"Script timed out after {timeout}s",
            "error_category": "resource_exhausted",
            "resource_caps_hit": resource_caps_hit,
            "rpc_calls": rpc_calls,
            "mlx_samples_used": mlx_samples_used,
            "sandboxed": use_seatbelt,
            "elapsed_ms": elapsed_ms,
        }

    if final_outcome is None:
        err_txt = stderr_bytes.decode("utf-8", errors="replace").strip() if stderr_bytes else ""
        return {
            "ok": False,
            "error": err_txt or rpc_error or f"Sandboxed runner exited with code {proc.returncode}",
            "error_category": "invariant_bug",
            "resource_caps_hit": resource_caps_hit,
            "rpc_calls": rpc_calls,
            "mlx_samples_used": mlx_samples_used,
            "sandboxed": use_seatbelt,
            "elapsed_ms": elapsed_ms,
        }

    stdout_txt, stdout_trunc = _truncate_str(str(final_outcome.get("stdout", "")), max_output_chars)
    result_obj = final_outcome.get("result")
    result_trunc = False
    try:
        encoded = json.dumps(result_obj)
        if len(encoded) > max_output_chars:
            result_obj = {
                "_truncated_preview": encoded[:max_output_chars],
                "_original_chars": len(encoded),
                "_cap_chars": max_output_chars,
                "_error_category": "resource_exhausted",
            }
            result_trunc = True
    except Exception:
        result_obj = repr(result_obj)[:max_output_chars]

    if stdout_trunc:
        resource_caps_hit.append("stdout_output_cap")
    if result_trunc:
        resource_caps_hit.append("result_output_cap")

    ok_flag = bool(final_outcome.get("ok"))
    err_str = final_outcome.get("error")
    err_cat: str | None = None
    if not ok_flag:
        if resource_caps_hit or (isinstance(err_str, str) and "[resource_exhausted]" in err_str):
            err_cat = "resource_exhausted"
        elif isinstance(err_str, str) and (
            "[bad_input]" in err_str or "SyntaxError:" in err_str or "ValueError:" in err_str
        ):
            err_cat = "bad_input"
        else:
            err_cat = "invariant_bug"
    elif stdout_trunc or result_trunc:
        err_cat = "resource_exhausted"

    return {
        "ok": ok_flag,
        "result": result_obj,
        "stdout": stdout_txt,
        "error": err_str,
        "error_category": err_cat,
        "truncated": stdout_trunc or result_trunc,
        "resource_caps_hit": resource_caps_hit,
        "rpc_calls": rpc_calls,
        "mlx_samples_used": mlx_samples_used,
        "mlx_samples_budget": max_mlx_samples,
        "sandboxed": use_seatbelt,
        "elapsed_ms": elapsed_ms,
    }
