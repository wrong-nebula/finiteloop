"""Drop-in `CC=./anc-cc` Clang wrapper running Z3+M1 verified `anc-opt` on every compiled `.o`.

Environment flags:
  - `ANC_REAL_CC` / `CLANG`   Underlying C/C++ compiler binary
  - `ANC_CC_VERBOSE=1`        Print per-object optimization summary to stderr
  - `ANC_CC_DUDECT=1`         Also run live Apple Silicon `dudect` on patched symbols
  - `ANC_CC_NEURAL=1`         Enable offline MLX neural scalar superoptimization
  - `ANC_CC_MANIFEST=1`       Write `<obj>.anc-proof.json` alongside every compiled `.o`
  - `ANC_CC_BACKUP_ORIG=1`    Save `<obj>.orig.o` whenever a symbol is patched
  - `ANC_CC_STRICT=1`         Fail the build (non-zero exit) if the optimizer raises an error
  - `ANC_CC_ALIAS_MODE=...`   Alias soundness mode (default: `partitions`)
  - `ANC_CC_CACHE_DIR=...`    Directory for SHA-256 input-object optimization cache
  - `ANC_CC_NO_CACHE=1`       Disable SHA-256 optimization cache
  - `ANC_CC_DISABLE=1`        Pass directly through to clang without patching
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from verifier.toolchain import find_clang


def _find_compile_obj_output(argv: list[str]) -> Path | None:
    """If this clang invocation compiles a single translation unit with `-c`, return its `.o` path."""
    if "-c" not in argv:
        return None
    if any(f in argv for f in ("-E", "-S", "-fsyntax-only", "--version", "-v")):
        return None
    out_path: str | None = None
    src_files: list[str] = []
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "-o" and i + 1 < len(argv):
            out_path = argv[i + 1]
            i += 2
            continue
        if a.startswith("-o") and len(a) > 2:
            out_path = a[2:]
            i += 1
            continue
        if a in ("-I", "-isystem", "-include", "-D", "-U", "-arch", "-target", "--target", "-x", "-MF", "-MT", "-MQ"):
            i += 2
            continue
        if not a.startswith("-") and Path(a).suffix.lower() in (".c", ".cc", ".cpp", ".cxx", ".m", ".mm", ".s", ".S"):
            src_files.append(a)
        i += 1
    if out_path is not None:
        p = Path(out_path)
        return p if p.exists() and p.suffix == ".o" else None
    if len(src_files) == 1:
        p = Path(Path(src_files[0]).stem + ".o")
        return p if p.exists() else None
    return None


def _resolve_real_cc() -> str:
    env_cc = os.environ.get("ANC_REAL_CC", "").strip()
    if env_cc:
        return env_cc
    return find_clang()


def _cache_dir() -> Path | None:
    if os.environ.get("ANC_CC_NO_CACHE") == "1":
        return None
    raw = os.environ.get("ANC_CC_CACHE_DIR", "").strip()
    if raw:
        return Path(raw)
    return Path(tempfile.gettempdir()) / "anc_cc_cache"


def _compute_cache_key(
    orig_bytes: bytes,
    *,
    run_dudect: bool,
    use_neural: bool,
    alias_mode: str,
) -> str:
    in_sha = hashlib.sha256(orig_bytes).hexdigest()
    meta = json.dumps(
        {
            "v": 1,
            "in_sha256": in_sha,
            "repair_ct": True,
            "run_dudect": run_dudect,
            "use_neural": use_neural,
            "alias_mode": alias_mode,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(meta).hexdigest()


def _atomic_write_bytes(dst: Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.parent / f".{dst.name}.{os.getpid()}.tmp"
    tmp.write_bytes(data)
    os.replace(tmp, dst)


def main(argv: list[str] | None = None) -> int:
    cli_argv = list(sys.argv[1:] if argv is None else argv)
    rc = subprocess.call([_resolve_real_cc(), *cli_argv])
    if rc != 0 or os.environ.get("ANC_CC_DISABLE") == "1":
        return rc

    obj = _find_compile_obj_output(cli_argv)
    if obj is None or obj.name.startswith("conftest"):
        return 0

    strict = os.environ.get("ANC_CC_STRICT") == "1"
    verbose = os.environ.get("ANC_CC_VERBOSE") == "1"
    run_dudect = os.environ.get("ANC_CC_DUDECT") == "1"
    use_neural = os.environ.get("ANC_CC_NEURAL") == "1"
    backup_orig = os.environ.get("ANC_CC_BACKUP_ORIG") == "1"
    want_manifest = os.environ.get("ANC_CC_MANIFEST") == "1"
    alias_mode = os.environ.get("ANC_CC_ALIAS_MODE", "partitions").strip() or "partitions"

    try:
        orig_bytes = obj.read_bytes()
        orig_backup = Path(f"{obj}.orig.o") if backup_orig else None
        manifest_p = Path(f"{obj}.anc-proof.json") if want_manifest else None

        cdir = _cache_dir()
        cache_key = _compute_cache_key(
            orig_bytes,
            run_dudect=run_dudect,
            use_neural=use_neural,
            alias_mode=alias_mode,
        )
        cached_obj = (cdir / f"{cache_key}.o") if cdir is not None else None
        cached_manifest = (cdir / f"{cache_key}.json") if cdir is not None else None

        rep: dict[str, Any] | None = None
        cache_hit = False
        if (
            cached_obj is not None
            and cached_manifest is not None
            and cached_obj.exists()
            and cached_manifest.exists()
        ):
            try:
                rep = json.loads(cached_manifest.read_text(encoding="utf-8"))
                out_bytes = cached_obj.read_bytes()
                if orig_backup is not None and rep.get("summary", {}).get("patched_symbols", 0) > 0:
                    orig_backup.write_bytes(orig_bytes)
                _atomic_write_bytes(obj, out_bytes)
                if manifest_p is not None:
                    _atomic_write_bytes(manifest_p, cached_manifest.read_bytes())
                cache_hit = True
            except Exception:
                rep = None
                cache_hit = False

        if rep is None:
            from anc_opt.optimizer import optimize_object_file

            if orig_backup is not None:
                shutil.copy2(obj, orig_backup)
            rep = optimize_object_file(
                obj,
                obj,
                repair_ct=True,
                run_dudect=run_dudect,
                neural=use_neural,
                alias_mode=alias_mode,
                manifest_out=manifest_p,
            )
            if orig_backup is not None and rep["summary"]["patched_symbols"] == 0:
                orig_backup.unlink(missing_ok=True)
            if cached_obj is not None and cached_manifest is not None:
                try:
                    _atomic_write_bytes(cached_obj, obj.read_bytes())
                    _atomic_write_bytes(cached_manifest, (json.dumps(rep, indent=2) + "\n").encode("utf-8"))
                except Exception:
                    pass

        if verbose:
            s = rep["summary"]
            tag = " [cache-hit]" if cache_hit else ""
            sys.stderr.write(
                f"[anc-cc]{tag} {obj}: patched {s['patched_symbols']}/{s['total_symbols']} symbols "
                f"(ct_repaired={s['ct_leaks_repaired']}, superopt={s['superopt_wins']}, "
                f"saved={s['active_code_bytes_saved']}B)\n"
            )
    except Exception as exc:
        if strict or verbose:
            sys.stderr.write(f"[anc-cc] error on {obj}: {exc}\n")
        if strict:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
