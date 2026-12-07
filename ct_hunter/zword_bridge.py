"""Optional, TCB-isolated Zword decompilation & call-graph enrichment (`ct_hunter/zword_bridge.py`).

Strictly OUTSIDE FiniteLoop's Trusted Computing Base (`SPEC_LIMITS.md`):
  - Never modifies CT priority scores, detector signals, or Z3 2-safety verdicts.
  - Never imports or touches `verifier/` proof kernels (uses only stdlib + optional
    `clang` for temporary Mach-O `.o` linking).
  - Degrades cleanly when `zword` is not installed (`available=False`, zero hard dep).

Every enrichment record explicitly sets `tcb: false` and `provenance: "inferred_decompilation"`
so downstream auditors and agents never confuse decompiled C pseudocode with formal Z3 proofs.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent

MH_MAGIC_64 = 0xFEEDFACF
MH_OBJECT = 1
ELF_MAGIC = b"\x7fELF"
ET_REL = 1


def _is_executable_file(path: Path) -> bool:
    try:
        return path.is_file() and os.access(path, os.X_OK)
    except OSError:
        return False


def _find_binary(env_var: str, name: str) -> str | None:
    override = os.environ.get(env_var, "").strip()
    if override:
        p = Path(override)
        if _is_executable_file(p):
            return str(p)
        found = shutil.which(override)
        if found:
            return found
        return None

    found = shutil.which(name)
    if found:
        return found

    # Check common local checkout locations (sibling `../zword/target/{dist,release}/`)
    # and user cargo bin without requiring global PATH mutation.
    candidates = [
        ROOT.parent / "zword" / "target" / "dist" / name,
        ROOT.parent / "zword" / "target" / "release" / name,
        Path.home() / ".cargo" / "bin" / name,
    ]
    for cand in candidates:
        if _is_executable_file(cand):
            return str(cand)
    return None


def find_zword_bin(override: str | None = None) -> str | None:
    """Resolve the optional `zword` CLI binary, or return None if unavailable."""
    if override:
        p = Path(override)
        if _is_executable_file(p):
            return str(p)
        return shutil.which(override)
    return _find_binary("ZWORD_BIN", "zword")


def find_zword_mcp_bin(override: str | None = None) -> str | None:
    """Resolve the optional `zword-mcp` server binary, or return None if unavailable."""
    if override:
        p = Path(override)
        if _is_executable_file(p):
            return str(p)
        return shutil.which(override)
    return _find_binary("ZWORD_MCP_BIN", "zword-mcp")


def _find_clang_for_shim() -> str | None:
    for cand in (
        os.environ.get("CLANG", ""),
        "/Library/Developer/CommandLineTools/usr/bin/clang",
        "/usr/bin/clang",
        "clang",
    ):
        if not cand:
            continue
        if os.path.sep in cand:
            if _is_executable_file(Path(cand)):
                return cand
        else:
            found = shutil.which(cand)
            if found:
                return found
    return None


def _classify_binary_kind(path: Path) -> str:
    """Inspect file header to distinguish Mach-O MH_OBJECT, ELF ET_REL, and linked images."""
    try:
        with path.open("rb") as fh:
            hdr = fh.read(24)
    except OSError:
        return "unreadable"
    if len(hdr) >= 16 and hdr[:4] == struct.pack("<I", MH_MAGIC_64):
        filetype = struct.unpack_from("<I", hdr, 12)[0]
        return "macho_object" if filetype == MH_OBJECT else "macho_image"
    if len(hdr) >= 18 and hdr[:4] == ELF_MAGIC:
        e_type = struct.unpack_from("<H", hdr, 16)[0]
        return "elf_relocatable" if e_type == ET_REL else "elf_image"
    return "other"


def _truncate_pseudocode(text: str, max_lines: int, max_chars: int) -> tuple[str, bool]:
    truncated = False
    lines = text.splitlines()
    if max_lines > 0 and len(lines) > max_lines:
        lines = lines[:max_lines]
        truncated = True
    out = "\n".join(lines)
    if max_chars > 0 and len(out) > max_chars:
        out = out[:max_chars].rstrip()
        truncated = True
    return out, truncated


def _ensure_private_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass
    return path


_SYNTHETIC_SUB_RE = re.compile(r"^sub_(?:0x)?([0-9a-fA-F]+)$")
_HEX_ADDR_RE = re.compile(r"^0x[0-9a-fA-F]+$")
_STUB_EVIDENCE_KINDS = frozenset({
    "macho_symbol_stub",
    "macho_auth_stub",
    "plt_stub",
    "import_stub",
    "import_thunk",
})


def _symbol_candidates(symbol: str, address: str | None = None) -> list[str]:
    """Return ordered lookup keys handling Mach-O underscores and stripped `sub_0x...` names."""
    cands: list[str] = []

    def _add(val: str | None) -> None:
        if val and val not in cands:
            cands.append(val)

    m_sub = _SYNTHETIC_SUB_RE.match(symbol)
    if _HEX_ADDR_RE.match(symbol):
        _add(symbol)
        _add(address)
        return cands
    if m_sub:
        _add(address or f"0x{m_sub.group(1)}")
        _add(symbol)
        return cands

    _add(symbol)
    if symbol.startswith("_") and len(symbol) > 1:
        _add(symbol[1:])
    elif not symbol.startswith("_"):
        _add(f"_{symbol}")
    _add(address)
    return cands


def _parse_int_addr(val: Any) -> int | None:
    if isinstance(val, int):
        return val
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return None
        try:
            return int(s, 16) if s.lower().startswith("0x") else int(s)
        except ValueError:
            return None
    return None


def _trim_arm64_padding(raw: bytes) -> bytes:
    """Trim trailing 4-byte ARM64 NOP (0xD503201F) and zero/UDF alignment padding."""
    end = len(raw) - (len(raw) % 4)
    while end >= 8:
        word = raw[end - 4 : end]
        if word in (b"\x1f\x20\x03\xd5", b"\x00\x00\x00\x00"):
            end -= 4
        else:
            break
    return raw[:end]


class ZwordSession:
    """Reusable session managing a private `0700` Zword store and cached Mach-O `.o` shims."""

    def __init__(
        self,
        *,
        zword_bin: str | None = None,
        store_dir: Path | str | None = None,
        timeout_s: float = 15.0,
        budget_ms: int = 4000,
    ) -> None:
        self.zword_bin = find_zword_bin(zword_bin)
        self.timeout_s = max(1.0, float(timeout_s))
        self.budget_ms = max(250, int(budget_ms))
        self._explicit_store = Path(store_dir) if store_dir else None
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._store_path: Path | None = None
        self._shim_dir: Path | None = None
        # Maps source file path -> (target_path_or_id, target_mode, error_reason)
        self._target_cache: dict[str, tuple[str | None, str, str | None]] = {}
        # Maps (cache_path, image_query) -> pinned binary_id (sparse or in-place view)
        self._dyld_view_cache: dict[tuple[str, str], str | None] = {}
        self._version_cache: str | None = None

    @property
    def available(self) -> bool:
        return self.zword_bin is not None

    def __enter__(self) -> ZwordSession:
        # Prefer `/tmp` on POSIX so private `0700` stores and temp-linked shims work
        # reliably inside macOS Seatbelt sandboxes as well as normal shells and Linux CI.
        tmp_base = os.environ.get("ZWORD_TMPDIR", "").strip() or (
            "/tmp" if os.name == "posix" and Path("/tmp").is_dir() else None
        )
        self._tmpdir = tempfile.TemporaryDirectory(prefix="finiteloop-zword-", dir=tmp_base)
        tmp_root = _ensure_private_dir(Path(self._tmpdir.name))
        self._shim_dir = _ensure_private_dir(tmp_root / "shims")
        if self._explicit_store is not None:
            self._store_path = _ensure_private_dir(self._explicit_store)
        else:
            self._store_path = _ensure_private_dir(tmp_root / "store")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None

    def version(self) -> str | None:
        if self._version_cache is not None:
            return self._version_cache
        if not self.zword_bin:
            return None
        try:
            proc = subprocess.run(
                [self.zword_bin, "--version"],
                capture_output=True,
                text=True,
                timeout=min(5.0, self.timeout_s),
            )
            if proc.returncode == 0 and proc.stdout.strip():
                self._version_cache = proc.stdout.strip().splitlines()[0]
        except Exception:
            return None
        return self._version_cache

    def _run_json(
        self,
        args: list[str],
        *,
        retry_preparing: int = 3,
        include_store: bool = True,
        timeout_s: float | None = None,
    ) -> dict[str, Any]:
        if not self.zword_bin:
            return {"status": "unavailable", "message": "zword binary not found"}
        if include_store and self._store_path is None:
            raise RuntimeError("ZwordSession must be entered as a context manager")

        cmd = [self.zword_bin, *args]
        if include_store:
            cmd.extend(["--store", str(self._store_path)])
        eff_timeout = self.timeout_s if timeout_s is None else max(1.0, float(timeout_s))
        last_payload: dict[str, Any] = {"status": "error", "message": "no response"}
        for attempt in range(max(1, retry_preparing)):
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=eff_timeout,
                )
            except subprocess.TimeoutExpired:
                return {"status": "timeout", "message": f"zword exceeded {eff_timeout:.1f}s"}
            except OSError as exc:
                return {"status": "error", "message": str(exc)}

            raw_out = proc.stdout.strip()
            if not raw_out:
                err_msg = proc.stderr.strip() or f"exit code {proc.returncode}"
                return {"status": "error", "message": err_msg[:300]}

            try:
                # Some commands emit one JSON object per line; take the last complete JSON object.
                payload = json.loads(raw_out)
            except json.JSONDecodeError:
                parsed: dict[str, Any] | None = None
                for ln in reversed(raw_out.splitlines()):
                    ln = ln.strip()
                    if ln.startswith("{") and ln.endswith("}"):
                        try:
                            parsed = json.loads(ln)
                            break
                        except json.JSONDecodeError:
                            continue
                if parsed is None:
                    return {"status": "error", "message": f"non-JSON stdout: {raw_out[:240]}"}
                payload = parsed

            last_payload = payload
            status = str(payload.get("status", ""))
            if status == "preparing" and attempt + 1 < retry_preparing:
                continue
            if status == "busy" and attempt + 1 < retry_preparing:
                retry_ms = min(500, int(payload.get("retry_after_ms", 100) or 100))
                time.sleep(retry_ms / 1000.0)
                continue
            return payload

        return last_payload

    def _prepare_target(self, binary_path: str | Path) -> tuple[str | None, str, str | None]:
        """Resolve an input `.o` or linked binary to a Zword-analyzable target path."""
        src = Path(binary_path)
        key = str(src.resolve()) if src.exists() else str(src)
        if key in self._target_cache:
            return self._target_cache[key]

        if not src.exists():
            res = (None, "missing", f"file not found: {src}")
            self._target_cache[key] = res
            return res

        kind = _classify_binary_kind(src)
        if kind == "macho_object":
            # Zword lays out ELF ET_REL & COFF objects natively, but Mach-O MH_OBJECT
            # must be linked into an image before decompilation. A fast nostdlib dylib
            # link with dynamic_lookup preserves every symbol without needing -lSystem.
            clang = _find_clang_for_shim()
            if not clang or self._shim_dir is None:
                res = (
                    None,
                    "macho_object_unlinked",
                    "relocatable Mach-O .o requires clang to temp-link a dylib for zword",
                )
                self._target_cache[key] = res
                return res
            h = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
            out_dylib = self._shim_dir / f"{src.stem}_{h}.dylib"
            env = dict(os.environ)
            if Path("/Library/Developer/CommandLineTools").exists():
                env.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
            if os.name == "posix" and Path("/tmp").is_dir():
                env.setdefault("TMPDIR", "/tmp")
            try:
                proc = subprocess.run(
                    [
                        clang,
                        "-nostdlib",
                        "-shared",
                        "-Wl,-undefined,dynamic_lookup",
                        "-o",
                        str(out_dylib),
                        str(src),
                    ],
                    capture_output=True,
                    text=True,
                    timeout=min(10.0, self.timeout_s),
                    env=env,
                )
            except Exception as exc:
                res = (None, "macho_object_link_failed", str(exc)[:240])
                self._target_cache[key] = res
                return res
            if proc.returncode != 0 or not out_dylib.exists():
                err = (proc.stderr or proc.stdout or f"clang exit {proc.returncode}").strip()
                res = (None, "macho_object_link_failed", err[:240])
                self._target_cache[key] = res
                return res
            res = (str(out_dylib), "macho_temp_dylib", None)
            self._target_cache[key] = res
            return res

        mode = "elf_relocatable" if kind == "elf_relocatable" else "native_image"
        res = (str(src), mode, None)
        self._target_cache[key] = res
        return res

    def select_dyld_image(
        self,
        cache_path: str | Path,
        image: str,
        *,
        sparse: bool = True,
    ) -> str | None:
        """Pin a `dyld_shared_cache` image once in the session store and return its `binary_id`."""
        key = (str(cache_path), str(image))
        if key in self._dyld_view_cache:
            return self._dyld_view_cache[key]

        args = ["dyld-cache", str(cache_path), "select", "--image", str(image)]
        if sparse:
            args.append("--sparse")
        res = self._run_json(args, retry_preparing=1, timeout_s=max(self.timeout_s, 90.0))
        bid = res.get("binary_id")
        if not bid and sparse:
            # Retry without --sparse in case image exceeds sparse capture budget
            res2 = self._run_json(
                ["dyld-cache", str(cache_path), "select", "--image", str(image)],
                retry_preparing=1,
                timeout_s=max(self.timeout_s, 90.0),
            )
            bid = res2.get("binary_id")
        self._dyld_view_cache[key] = str(bid) if bid else None
        return self._dyld_view_cache[key]

    def _discover_dyld_functions(
        self,
        cache_path: Path,
        image: str,
        *,
        symbol_filter: str | None = None,
        max_functions: int = 4000,
        max_func_bytes: int = 65536,
    ) -> dict[str, Any]:
        info = self._run_json(
            ["dyld-cache", str(cache_path), "info"], include_store=False
        )
        if info.get("status") != "complete":
            return {
                "status": str(info.get("status", "error")),
                "mode": "dyld_shared_cache",
                "message": str(info.get("message", "failed to inspect dyld shared cache")),
                "functions": [],
            }

        img_index: int | None = None
        install_name: str = image
        if image.isdigit():
            img_index = int(image)
        else:
            imgs = self._run_json(
                ["dyld-cache", str(cache_path), "images", "--query", image, "--limit", "32"],
                include_store=False,
            )
            rows = imgs.get("images") or []
            if not rows:
                return {
                    "status": "not_found",
                    "mode": "dyld_shared_cache",
                    "message": f"no dyld_shared_cache image matching {image!r}",
                    "functions": [],
                }
            # Prefer exact basename or install_name match, else shortest install_name match
            exact = [
                r
                for r in rows
                if r.get("install_name") == image
                or Path(str(r.get("install_name", ""))).name in (image, f"{image}.dylib")
            ]
            chosen = exact[0] if exact else sorted(rows, key=lambda r: len(str(r.get("install_name", ""))))[0]
            img_index = int(chosen["index"])
            install_name = str(chosen.get("install_name", image))

        img_meta = self._run_json(
            ["dyld-cache", str(cache_path), "image", "--image", str(img_index)],
            include_store=False,
        )
        if img_meta.get("status") != "complete":
            return {
                "status": str(img_meta.get("status", "error")),
                "mode": "dyld_shared_cache",
                "message": str(img_meta.get("message", "failed to inspect dyld image")),
                "functions": [],
            }
        install_name = str((img_meta.get("image") or {}).get("install_name", install_name))

        text_start = text_end = 0
        for sect in img_meta.get("sections") or []:
            if sect.get("segment") == "__TEXT" and sect.get("name") == "__text":
                s_addr = _parse_int_addr(sect.get("address"))
                s_size = int(sect.get("size", 0) or 0)
                if s_addr is not None and s_size > 0:
                    text_start = s_addr
                    text_end = s_addr + s_size
                    break
        if text_start == 0 or text_end <= text_start:
            return {
                "status": "unsupported",
                "mode": "dyld_shared_cache",
                "install_name": install_name,
                "message": "image has no __TEXT,__text section",
                "functions": [],
            }

        # Build VM -> (file_path, file_offset) mapping table from `dyld-cache info`
        files_by_idx = {int(f["source_index"]): Path(f["path"]) for f in info.get("files") or []}
        mappings: list[tuple[int, int, int, Path]] = []
        for m in info.get("mappings") or []:
            m_addr = _parse_int_addr(m.get("address"))
            m_size = int(m.get("size", 0) or 0)
            m_off = int(m.get("file_offset", 0) or 0)
            src_p = files_by_idx.get(int(m.get("source_index", -1)))
            if m_addr is not None and m_size > 0 and src_p is not None:
                mappings.append((m_addr, m_addr + m_size, m_off, src_p))

        # Locate the mapping containing __TEXT,__text and read the whole section in ONE positional read
        text_bytes: bytes | None = None
        for vm_s, vm_e, f_off, src_p in mappings:
            if vm_s <= text_start and text_end <= vm_e:
                with src_p.open("rb") as fh:
                    fh.seek(f_off + (text_start - vm_s))
                    text_bytes = fh.read(text_end - text_start)
                break
        if not text_bytes:
            return {
                "status": "error",
                "mode": "dyld_shared_cache",
                "install_name": install_name,
                "message": "could not map __TEXT,__text bytes from dyld cache files",
                "functions": [],
            }

        # Page all named code symbols in the image
        addr_to_name: dict[int, str] = {}
        offset = 0
        while True:
            page = self._run_json(
                [
                    "dyld-cache",
                    str(cache_path),
                    "symbols",
                    "--image",
                    str(img_index),
                    "--offset",
                    str(offset),
                    "--limit",
                    "512",
                ],
                include_store=False,
            )
            syms = page.get("symbols") or []
            for row in syms:
                if not row.get("in_code"):
                    continue
                addr = _parse_int_addr(row.get("address"))
                name = str(row.get("name", "")).strip()
                if addr is None or not name:
                    continue
                if text_start <= addr < text_end:
                    # Prefer export_trie / non-empty name; keep first seen
                    if addr not in addr_to_name or row.get("source") == "export_trie":
                        addr_to_name[addr] = name
            nxt = page.get("next_offset")
            if nxt is None or not syms:
                break
            offset = int(nxt)

        sorted_addrs = sorted(addr_to_name.keys())
        sym_re = re.compile(symbol_filter, re.IGNORECASE) if symbol_filter else None
        functions: list[dict[str, Any]] = []
        for idx, addr in enumerate(sorted_addrs):
            if len(functions) >= max_functions:
                break
            name = addr_to_name[addr]
            if sym_re and not sym_re.search(name):
                continue
            nxt_addr = sorted_addrs[idx + 1] if (idx + 1) < len(sorted_addrs) else text_end
            size = min(nxt_addr - addr, max_func_bytes)
            if size < 4:
                continue
            rel = addr - text_start
            raw = _trim_arm64_padding(text_bytes[rel : rel + size])
            if len(raw) < 4:
                continue
            functions.append({
                "name": name,
                "base_addr": addr,
                "address": hex(addr),
                "raw": raw,
                "size": len(raw),
                "has_relocs": False,
                "obj_path": str(cache_path),
                "image": str(img_index),
                "fmt": "dyld_arm64",
            })

        return {
            "status": "complete",
            "mode": "dyld_shared_cache",
            "architecture": str(info.get("architecture", "arm64e")),
            "image_index": img_index,
            "install_name": install_name,
            "total_discovered": len(sorted_addrs),
            "functions": functions,
        }

    def discover_binary_functions(
        self,
        binary_path: str | Path,
        *,
        image: str | None = None,
        symbol_filter: str | None = None,
        max_functions: int = 4000,
        max_func_bytes: int = 65536,
    ) -> dict[str, Any]:
        """Discover functions and extract raw ARM64 bytes from a linked/stripped binary or dyld cache."""
        if not self.available:
            return {"status": "unavailable", "message": "zword binary not found", "functions": []}

        src = Path(binary_path)
        if not src.exists():
            return {"status": "missing", "message": f"file not found: {src}", "functions": []}

        if image is not None and str(image).strip():
            return self._discover_dyld_functions(
                src,
                str(image).strip(),
                symbol_filter=symbol_filter,
                max_functions=max_functions,
                max_func_bytes=max_func_bytes,
            )

        target, target_mode, prep_err = self._prepare_target(src)
        if not target:
            return {
                "status": target_mode,
                "mode": target_mode,
                "message": prep_err or "target could not be prepared",
                "functions": [],
            }

        target_path = Path(target)
        insp = self._run_json(["inspect", str(target_path)], include_store=False)
        img_info = insp.get("image") or {}
        arch = str(img_info.get("architecture") or "").lower()
        if arch and arch not in ("aarch64", "arm64", "arm64e"):
            return {
                "status": "unsupported_arch",
                "mode": target_mode,
                "architecture": arch,
                "message": f"ct_hunter expects AArch64/ARM64 binary, got {arch!r}",
                "functions": [],
            }

        # Map executable segments for direct zero-copy byte slicing
        exec_segs: list[tuple[int, int, int, int]] = []
        for seg in img_info.get("segments") or []:
            if not seg.get("executable"):
                continue
            vm_s = _parse_int_addr(seg.get("address"))
            f_off = int(seg.get("file_offset", 0) or 0)
            f_sz = int(seg.get("file_size", 0) or 0)
            if vm_s is not None and f_sz > 0:
                exec_segs.append((vm_s, vm_s + f_sz, f_off, f_sz))

        sweep = self._run_json(
            ["sweep-prepare", str(target_path)],
            timeout_s=max(self.timeout_s, 60.0),
        )
        binary_id = sweep.get("binary_id")
        sweep_id = sweep.get("sweep_id")
        if not binary_id or not sweep_id:
            return {
                "status": str(sweep.get("status", "error")),
                "mode": target_mode,
                "message": str(sweep.get("message", "sweep-prepare failed")),
                "functions": [],
            }

        # Collect optional symbol names (returns empty cleanly on fully stripped binaries)
        addr_to_name: dict[int, str] = {}
        sym_off = 0
        while True:
            spage = self._run_json(
                ["symbols", str(binary_id), "--offset", str(sym_off), "--limit", "256"]
            )
            rows = spage.get("symbols") or []
            for row in rows:
                role = str(row.get("role", ""))
                kind = str(row.get("kind", ""))
                if role in ("debug", "import") or kind in ("debug", "undefined"):
                    continue
                addr = _parse_int_addr(row.get("address"))
                name = str(row.get("name", "")).strip()
                if addr is not None and name and not name.startswith("__mh_"):
                    if addr not in addr_to_name:
                        addr_to_name[addr] = name
            nxt = spage.get("next_offset")
            if nxt is None or not rows:
                break
            sym_off = int(nxt)

        # Page all discovered function candidates from sweep-prepare
        candidates: list[tuple[int, int]] = []
        offset = 0
        while True:
            page = self._run_json(
                [
                    "sweep-page",
                    str(binary_id),
                    str(sweep_id),
                    "--offset",
                    str(offset),
                    "--limit",
                    "128",
                ]
            )
            entries = page.get("entries") or []
            for ent in entries:
                cand = ent.get("candidate") or {}
                ev_kinds = {str(e.get("kind", "")) for e in (cand.get("evidence") or [])}
                if ev_kinds & _STUB_EVIDENCE_KINDS:
                    continue
                addr = _parse_int_addr(cand.get("address"))
                end = _parse_int_addr((cand.get("extent") or {}).get("end"))
                if addr is None:
                    continue
                if end is None or end <= addr:
                    end = addr + 256
                candidates.append((addr, end))
            nxt = page.get("next_offset")
            if nxt is None or not entries:
                break
            offset = int(nxt)

        candidates.sort(key=lambda t: t[0])
        file_bytes = target_path.read_bytes() if exec_segs else b""

        def _read_vm_bytes(addr: int, length: int) -> bytes:
            for vm_s, vm_e, f_off, _ in exec_segs:
                if vm_s <= addr < vm_e:
                    avail = min(length, vm_e - addr)
                    start = f_off + (addr - vm_s)
                    return file_bytes[start : start + avail]
            # Fallback via Zword CLI (handles laid-out ELF ET_REL / virtual views)
            rb = self._run_json(
                [
                    "read-native-bytes",
                    str(binary_id),
                    hex(addr),
                    "--length",
                    str(min(length, 4096)),
                    "--allow-short",
                ]
            )
            b64 = rb.get("data_base64")
            return base64.b64decode(b64) if b64 else b""

        sym_re = re.compile(symbol_filter, re.IGNORECASE) if symbol_filter else None
        functions: list[dict[str, Any]] = []
        for addr, end in candidates:
            if len(functions) >= max_functions:
                break
            name = addr_to_name.get(addr, f"sub_{hex(addr)}")
            if sym_re and not sym_re.search(name):
                continue
            span = min(end - addr, max_func_bytes)
            if span < 8:
                continue
            raw = _trim_arm64_padding(_read_vm_bytes(addr, span))
            if len(raw) < 8:
                continue
            functions.append({
                "name": name,
                "base_addr": addr,
                "address": hex(addr),
                "raw": raw,
                "size": len(raw),
                "has_relocs": False,
                "obj_path": str(src),
                "binary_id": str(binary_id),
                "fmt": target_mode,
            })

        return {
            "status": "complete",
            "mode": target_mode,
            "architecture": arch or "aarch64",
            "binary_id": str(binary_id),
            "candidate_count": int(sweep.get("candidate_count", len(candidates))),
            "total_discovered": len(candidates),
            "functions": functions,
        }

    def diff_binaries(
        self,
        old_path: str | Path,
        new_path: str | Path,
        *,
        include_added: bool = True,
        no_names: bool = False,
        name_contains: str | None = None,
        max_rows: int = 512,
    ) -> dict[str, Any]:
        """Compare two ARM64 binaries/objects using `zword diff` and return changed/added pairs."""
        if not self.available:
            return {"status": "unavailable", "message": "zword binary not found", "changed": [], "added": []}

        old_target, old_mode, old_err = self._prepare_target(old_path)
        if not old_target:
            return {"status": old_mode, "message": old_err or "old target preparation failed", "changed": [], "added": []}
        new_target, new_mode, new_err = self._prepare_target(new_path)
        if not new_target:
            return {"status": new_mode, "message": new_err or "new target preparation failed", "changed": [], "added": []}

        def _collect_view(view: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
            rows: list[dict[str, Any]] = []
            offset = 0
            first_meta: dict[str, Any] = {}
            while len(rows) < max_rows:
                page_limit = min(256, max_rows - len(rows))
                args = [
                    "diff",
                    old_target,
                    new_target,
                    "--view",
                    view,
                    "--offset",
                    str(offset),
                    "--limit",
                    str(page_limit),
                    "--budget-ms",
                    str(self.budget_ms),
                ]
                if no_names:
                    args.append("--no-names")
                if name_contains:
                    args.extend(["--name-contains", name_contains])
                res = self._run_json(args, retry_preparing=6, timeout_s=max(self.timeout_s, 60.0))
                if not first_meta:
                    first_meta = res
                if res.get("status") not in ("complete", "partial"):
                    return res, rows
                page_rows = res.get("rows") or []
                rows.extend(page_rows)
                nxt = res.get("next_offset")
                if nxt is None or not page_rows:
                    break
                offset = int(nxt)
            return first_meta, rows

        meta, changed_rows = _collect_view("changed")
        if meta.get("status") not in ("complete", "partial"):
            return {
                "status": str(meta.get("status", "error")),
                "message": str(meta.get("message", "zword diff failed")),
                "old_mode": old_mode,
                "new_mode": new_mode,
                "changed": [],
                "added": [],
            }

        added_rows: list[dict[str, Any]] = []
        if include_added and len(changed_rows) < max_rows:
            _, added_rows = _collect_view("added")

        return {
            "status": str(meta.get("status", "complete")),
            "diff_id": meta.get("diff_id"),
            "counts": meta.get("counts") or {},
            "old_mode": old_mode,
            "new_mode": new_mode,
            "old_binary_id": (meta.get("old") or {}).get("binary_id"),
            "new_binary_id": (meta.get("new") or {}).get("binary_id"),
            "changed": changed_rows,
            "added": added_rows,
        }

    def diff_pair_detail(
        self,
        old_target: str | Path,
        new_target: str | Path,
        function_ref: str,
        *,
        side: str = "new",
        no_names: bool = False,
        max_lines: int = 64,
    ) -> dict[str, Any]:
        """Fetch Zword block/instruction/pseudocode diff summary for one matched pair (non-TCB)."""
        args = [
            "diff",
            str(old_target),
            str(new_target),
            "--view",
            "pair",
            "--function",
            str(function_ref),
            "--side",
            side,
            "--limit",
            str(max(1, min(256, max_lines))),
            "--budget-ms",
            str(self.budget_ms),
        ]
        if no_names:
            args.append("--no-names")
        res = self._run_json(args, retry_preparing=4)
        code = res.get("code") or {}
        blocks = code.get("blocks") or {}
        insns = code.get("instructions") or {}
        calls = code.get("calls") or {}
        return {
            "tcb": False,
            "provenance": "inferred_diff",
            "status": str(res.get("status", "error")),
            "old_blocks": blocks.get("old_blocks"),
            "new_blocks": blocks.get("new_blocks"),
            "blocks_added": blocks.get("added_total"),
            "blocks_removed": blocks.get("removed_total"),
            "old_instructions": insns.get("old"),
            "new_instructions": insns.get("new"),
            "calls_added": [c for c in ((calls.get("added") or {}).get("items") or [])[:8]],
            "calls_removed": [c for c in ((calls.get("removed") or {}).get("items") or [])[:8]],
        }

    def _call_with_symbol_fallback(
        self,
        subcmd: str,
        target: str,
        symbol: str,
        *,
        address: str | None = None,
        image: str | None = None,
        extra_args: list[str] | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Invoke a symbol-addressed zword subcommand, trying `_sym`, `sym`, and hex `address`."""
        base_extra = list(extra_args or [])
        if image:
            base_extra.extend(["--image", image])

        last_sym = symbol
        last_res: dict[str, Any] = {}
        for cand in _symbol_candidates(symbol, address=address):
            args = [subcmd, target, cand, "--budget-ms", str(self.budget_ms), *base_extra]
            res = self._run_json(args)
            last_sym, last_res = cand, res
            if res.get("status") != "not_found":
                return cand, res
            # If Zword suggested an exact case-insensitive or underscore match in `similar`, try it once.
            similar = res.get("similar") or []
            for row in similar:
                sname = str(row.get("name", ""))
                if sname and sname.lstrip("_") == symbol.lstrip("_") and sname != cand:
                    args2 = [subcmd, target, sname, "--budget-ms", str(self.budget_ms), *base_extra]
                    res2 = self._run_json(args2)
                    if res2.get("status") != "not_found":
                        return sname, res2
        return last_sym, last_res

    def enrich_symbol(
        self,
        binary_path: str | Path,
        symbol: str,
        *,
        address: str | None = None,
        image: str | None = None,
        binary_id: str | None = None,
        max_lines: int = 80,
        max_chars: int = 4096,
        max_callers: int = 12,
        include_callees: bool = True,
    ) -> dict[str, Any]:
        """Decompile `symbol` and fetch callers/callees via Zword (non-TCB triage context)."""
        base: dict[str, Any] = {
            "tcb": False,
            "provenance": "inferred_decompilation",
        }
        if not self.available:
            return {**base, "status": "unavailable", "message": "zword binary not found"}

        eff_image = image
        if binary_id:
            target = str(binary_id)
            target_mode = "dyld_shared_cache" if image else "native_image"
            eff_image = None
        elif image:
            # Pin the dyld image once per session (sparse V3 pack preferred) for fast warm reads
            pinned_id = self.select_dyld_image(binary_path, image, sparse=True)
            if pinned_id:
                target = pinned_id
                target_mode = "dyld_shared_cache"
                eff_image = None
            else:
                target = str(binary_path)
                target_mode = "dyld_shared_cache"
        else:
            target, target_mode, prep_err = self._prepare_target(binary_path)
            if not target:
                return {
                    **base,
                    "status": target_mode,
                    "target_mode": target_mode,
                    "message": prep_err or "target could not be prepared",
                }

        resolved_sym, dec = self._call_with_symbol_fallback(
            "decompile", target, symbol, address=address, image=eff_image
        )
        dec_status = str(dec.get("status", "error"))
        out: dict[str, Any] = {
            **base,
            "status": dec_status,
            "target_mode": target_mode,
            "queried_symbol": resolved_sym,
        }

        if dec_status in ("error", "timeout", "unavailable", "unsupported", "not_found"):
            if dec.get("message"):
                out["message"] = str(dec["message"])[:300]
            if dec.get("binary_id"):
                out["binary_id"] = dec["binary_id"]
            return out

        binary_id = dec.get("binary_id")
        if binary_id:
            out["binary_id"] = binary_id
        if dec.get("address"):
            out["address"] = dec["address"]
        if dec.get("analysis_status"):
            out["analysis_status"] = dec["analysis_status"]
        if dec.get("inferred"):
            out["inferred"] = dec["inferred"]
        if dec.get("partial"):
            out["partial"] = dec["partial"]

        dec_meta = dec.get("decompilation") or {}
        if isinstance(dec_meta, dict):
            if dec_meta.get("status"):
                out["decompile_status"] = dec_meta["status"]
            if dec_meta.get("ir_status"):
                out["ir_status"] = dec_meta["ir_status"]
            if "line_count" in dec_meta:
                out["line_count"] = dec_meta["line_count"]
            conf = dec_meta.get("confidence") or {}
            if isinstance(conf, dict) and conf.get("min"):
                out["confidence_min"] = conf["min"]
            unmodeled = dec_meta.get("unmodeled_instructions") or []
            out["unmodeled_count"] = len(unmodeled)

        pseudocode = str(dec.get("pseudocode", ""))
        if pseudocode:
            clipped, was_trunc = _truncate_pseudocode(pseudocode, max_lines, max_chars)
            out["pseudocode"] = clipped
            out["pseudocode_truncated"] = was_trunc

        # Reuse `binary_id` (if returned) for fast follow-up caller/callee lookups.
        followup_target = str(binary_id) if binary_id and not eff_image else target
        followup_image = None if (binary_id and not eff_image) else eff_image

        _, callers_res = self._call_with_symbol_fallback(
            "callers",
            followup_target,
            resolved_sym,
            address=address,
            image=followup_image,
            extra_args=["--limit", str(max_callers)],
        )
        if isinstance(callers_res.get("callers"), list):
            out["callers"] = [
                {
                    "name": row.get("name"),
                    "address": row.get("address"),
                    "via": row.get("via"),
                    "call_sites": (row.get("call_sites") or [])[:6],
                }
                for row in callers_res["callers"][:max_callers]
            ]
            out["callers_total"] = int(callers_res.get("total", len(callers_res["callers"])))
        else:
            out["callers"] = []
            out["callers_total"] = 0

        if include_callees:
            _, callees_res = self._call_with_symbol_fallback(
                "callees",
                followup_target,
                resolved_sym,
                address=address,
                image=followup_image,
                extra_args=["--limit", str(max_callers)],
            )
            if isinstance(callees_res.get("callees"), list):
                out["callees"] = [
                    {
                        "name": row.get("name"),
                        "address": row.get("address"),
                        "via": row.get("via"),
                        "call_sites": (row.get("call_sites") or [])[:6],
                    }
                    for row in callees_res["callees"][:max_callers]
                ]
                out["callees_total"] = int(
                    callees_res.get("total", len(callees_res["callees"]))
                )
            else:
                out["callees"] = []
                out["callees_total"] = 0

        return out


def enrich_findings(
    findings: list[dict[str, Any]],
    *,
    top_k: int = 10,
    zword_bin: str | None = None,
    store_dir: Path | str | None = None,
    max_lines: int = 80,
    max_chars: int = 4096,
    timeout_s: float = 15.0,
    include_callees: bool = True,
    session: ZwordSession | None = None,
) -> dict[str, Any]:
    """Attach optional Zword decompilation & caller context to the top-K `ct_hunter` findings.

    Mutates only `finding["zword"]` on the top-K entries; never modifies scores, signals,
    or Z3 verdicts. Returns a structured report summary block.
    """
    resolved_bin = session.zword_bin if session is not None else find_zword_bin(zword_bin)
    summary: dict[str, Any] = {
        "enabled": top_k > 0,
        "available": resolved_bin is not None,
        "tcb": False,
        "provenance": "inferred_decompilation",
        "zword_bin": resolved_bin,
        "zword_version": None,
        "attempted": 0,
        "enriched": 0,
        "failed": 0,
    }
    if top_k <= 0 or not resolved_bin or not findings:
        return summary

    def _run_with(active: ZwordSession) -> None:
        summary["zword_version"] = active.version()
        for f in findings[:top_k]:
            obj_path = f.get("obj_path", "")
            symbol = f.get("symbol", "")
            if not obj_path or not symbol:
                continue
            summary["attempted"] += 1
            info = active.enrich_symbol(
                obj_path,
                symbol,
                address=f.get("address"),
                image=f.get("image"),
                binary_id=f.get("binary_id"),
                max_lines=max_lines,
                max_chars=max_chars,
                include_callees=include_callees,
            )
            f["zword"] = info
            if info.get("pseudocode"):
                summary["enriched"] += 1
            else:
                summary["failed"] += 1

    if session is not None:
        _run_with(session)
    else:
        with ZwordSession(
            zword_bin=resolved_bin,
            store_dir=store_dir,
            timeout_s=timeout_s,
        ) as own_session:
            _run_with(own_session)

    return summary
