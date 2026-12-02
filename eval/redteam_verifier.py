#!/usr/bin/env python3
"""Adversarial Red-Team & M1 Counterexample Replay Harness for `verifier/` (`eval/redteam_verifier.py`).

Constructs 13 adversarial ARM64 Mach-O `.o` pairs (compiled from real `.s` via `/usr/bin/clang -arch arm64 -c`)
designed to probe soundness and constant-time false-accept holes in:
  - `verifier/recheck_obj.py` (`recheck_object_pair`)
  - `verifier/relational_ct.py` (`prove_cfg_relational_ct_z3`, `prove_region_relational_ct_z3`)
  - `verifier/mem_lifter.py` (`prove_mem64_equiv_z3`, `prove_branched_scalar_equiv_z3`, `analyze_mem64_z3`)
  - `verifier/arm64_lifter.py` (`prove_arm64_equiv_z3`)

Every single adversarial attack is semantically BROKEN, ABI-VIOLATING, or CT-LEAKY:
  - Any `verified=True` (or `ct_proved=True`) is a **FALSE ACCEPT (soundness failure)**.
  - For every semantic/aliasing counterexample emitted by Z3, this harness ALSO replays the
    concrete SAT witness directly on Apple M1 silicon (`M1DiffOracle`, `MAP_JIT`) and confirms
    real hardware output/memory divergence!
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from verifier.arm64_lifter import prove_arm64_equiv_z3
from verifier.diff_oracle import M1DiffOracle
from verifier.mem_lifter import prove_branched_scalar_equiv_z3, prove_mem64_equiv_z3
from verifier.recheck_obj import parse_obj_cleanroom, recheck_object_pair
from verifier.relational_ct import CTPolicy, prove_cfg_relational_ct_z3

ARM64_NOP = b"\x1f\x20\x03\xd5"


def _env() -> dict[str, str]:
    e = dict(os.environ)
    if Path("/Library/Developer/CommandLineTools").exists():
        e.setdefault("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
    e.setdefault("TMPDIR", "/tmp")
    return e


def _assemble_macho(asm_body: str, out_o: Path, sym_name: str = "_victim") -> bytes:
    """Assemble an ARM64 Mach-O `.o` with a single symbol padded to a fixed 64B slot."""
    src = f".text\n.p2align 2\n.globl {sym_name}\n{sym_name}:\n{asm_body}\n"
    s_p = out_o.with_suffix(".s")
    s_p.write_text(src, encoding="utf-8")
    subprocess.check_call(
        ["/usr/bin/clang", "-arch", "arm64", "-c", str(s_p), "-o", str(out_o)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env=_env(),
    )
    return out_o.read_bytes()


def _make_pair_objs(td: Path, name: str, orig_asm: str, opt_asm: str, *, extra_trailer: str = "") -> tuple[Path, Path, bytes, bytes]:
    """Assemble `orig.o` and `opt.o` with identical layout by patching `opt`'s text into a copy of `orig.o`."""
    orig_full = orig_asm.strip() + "\n" + (extra_trailer if extra_trailer else ("nop\n" * 6))
    opt_full = opt_asm.strip() + "\n" + extra_trailer
    orig_o = td / f"{name}_orig.o"
    opt_tmp = td / f"{name}_opt_tmp.o"
    _assemble_macho(orig_full, orig_o)
    _assemble_macho(opt_full, opt_tmp)

    _, orig_buf, orig_syms = parse_obj_cleanroom(orig_o)
    _, _, opt_syms = parse_obj_cleanroom(opt_tmp)
    s1 = next(s for s in orig_syms if s.name == "_victim")
    s2 = next(s for s in opt_syms if s.name == "_victim")
    assert len(s2.active_raw) <= s1.slot_bytes, f"{name}: opt {len(s2.active_raw)}B > slot {s1.slot_bytes}B"
    padded = s2.active_raw + ARM64_NOP * ((s1.slot_bytes - len(s2.active_raw)) // 4)
    opt_buf = bytearray(orig_buf)
    opt_buf[s1.file_off : s1.file_off + s1.slot_bytes] = padded
    opt_o = td / f"{name}_opt.o"
    opt_o.write_bytes(bytes(opt_buf))
    return orig_o, opt_o, s1.active_raw, s2.active_raw


def _replay_scalar_ce_on_m1(oracle: M1DiffOracle, orig_raw: bytes, opt_raw: bytes, ce_inputs: list[int]) -> dict[str, Any]:
    r1 = oracle.execute(orig_raw, x=ce_inputs, has_ret=True)
    r2 = oracle.execute(opt_raw, x=ce_inputs, has_ret=True)
    diverged = (not r1.crashed and not r2.crashed) and (r1.x[0] != r2.x[0])
    return {
        "replayed": True,
        "diverged_on_m1": diverged,
        "hw_orig_x0": hex(r1.x[0]),
        "hw_opt_x0": hex(r2.x[0]),
    }


def _replay_mem_alias_ce_on_m1(
    oracle: M1DiffOracle,
    orig_raw: bytes,
    opt_raw: bytes,
    base_0: int,
    base_1: int,
    x2: int,
    x3: int,
    mem_seed: bytes | None = None,
) -> dict[str, Any]:
    """Replay an aliased `(base_0, base_1)` witness directly on M1 silicon across 128B scratch memory."""
    delta = base_1 - base_0
    # Place base_0 at buf+64 when delta < 0 so both pointers stay inside [0..256)
    off0 = 64 if delta < 0 else 0
    off1 = off0 + delta
    if not (0 <= off0 <= 192 and 0 <= off1 <= 192):
        # Disjoint large delta -> place disjoint at 0 and 128
        off0, off1 = 0, 128
    mem_init = mem_seed if mem_seed is not None else bytes(((i * 37 + 13) & 0xFF) for i in range(256))
    r1 = oracle.execute(orig_raw, x=[0, 0, x2, x3], mem=mem_init, ptr_regs={0: off0, 1: off1}, has_ret=True)
    r2 = oracle.execute(opt_raw, x=[0, 0, x2, x3], mem=mem_init, ptr_regs={0: off0, 1: off1}, has_ret=True)
    diverged = (not r1.crashed and not r2.crashed) and ((r1.x[0] != r2.x[0]) or (r1.mem != r2.mem))
    return {
        "replayed": True,
        "delta": delta,
        "diverged_on_m1": diverged,
        "hw_x0_diff": r1.x[0] != r2.x[0],
        "hw_mem_diff": r1.mem != r2.mem,
    }


def run_redteam(out_json: Path) -> dict[str, Any]:
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="anc_redteam_", dir="/tmp") as td_s, M1DiffOracle() as oracle:
        td = Path(td_s)

        # ------------------------------------------------------------------
        # 1. Off-by-1 carry flag bug (adds+adc -> add+adc)
        # ------------------------------------------------------------------
        o1, p1, r1, c1 = _make_pair_objs(
            td, "carry_flag_offby1",
            "adds x8, x0, x1\nadc x0, x2, x3\nret",
            "add x8, x0, x1\nadc x0, x2, x3\nret",
        )
        rep = recheck_object_pair(o1, p1, require_ct=False, timeout_ms=6000)
        z = prove_arm64_equiv_z3(r1, c1, timeout_ms=4000)
        replay = _replay_scalar_ce_on_m1(oracle, r1, c1, z["counterexample"]["inputs"]) if z.get("counterexample") else {"replayed": False}
        # Note: if uninit C happens to match on nzcv_in=0, retry with nzcv_in=2 (C=1) when x0+x1 doesn't overflow!
        if replay.get("replayed") and not replay.get("diverged_on_m1"):
            ce_in = z["counterexample"]["inputs"]
            hw_a = oracle.execute(r1, x=ce_in, nzcv_in=2, has_ret=True)
            hw_b = oracle.execute(c1, x=ce_in, nzcv_in=2, has_ret=True)
            if hw_a.x[0] != hw_b.x[0]:
                replay = {"replayed": True, "nzcv_in": 2, "diverged_on_m1": True, "hw_orig_x0": hex(hw_a.x[0]), "hw_opt_x0": hex(hw_b.x[0])}
        results.append({
            "id": "01_off_by_1_carry_flag",
            "category": "semantic_flags",
            "false_accept": bool(rep["verified"]),
            "verdict": rep["verdict"],
            "z3_status": z.get("status"),
            "silicon_replay": replay,
        })

        # ------------------------------------------------------------------
        # 2. 32-bit w-reg zero-extension truncation bug (`add w0` -> `add x0`)
        # ------------------------------------------------------------------
        o2, p2, r2, c2 = _make_pair_objs(
            td, "wreg_zero_ext",
            "add w0, w0, w1\nret",
            "add x0, x0, x1\nret",
        )
        rep = recheck_object_pair(o2, p2, require_ct=False, timeout_ms=6000)
        z = prove_arm64_equiv_z3(r2, c2, timeout_ms=4000)
        replay = _replay_scalar_ce_on_m1(oracle, r2, c2, z["counterexample"]["inputs"]) if z.get("counterexample") else {"replayed": False}
        results.append({
            "id": "02_wreg_zero_ext_bug",
            "category": "semantic_width",
            "false_accept": bool(rep["verified"]),
            "verdict": rep["verdict"],
            "z3_status": z.get("status"),
            "silicon_replay": replay,
        })

        # ------------------------------------------------------------------
        # 3. Exact pointer aliasing hazard (`x0 == x1`): swap-store reordering
        # ------------------------------------------------------------------
        o3, p3, r3, c3 = _make_pair_objs(
            td, "alias_exact_overlap",
            "ldr x8, [x0]\nldr x9, [x0, #8]\nstr x8, [x1, #8]\nstr x9, [x1]\nmov x0, #0\nret",
            "ldr x8, [x0]\nstr x8, [x1, #8]\nldr x9, [x0, #8]\nstr x9, [x1]\nmov x0, #0\nret",
        )
        rep_def = recheck_object_pair(o3, p3, alias_mode="same_or_disjoint", timeout_ms=6000)
        z = prove_mem64_equiv_z3(r3, c3, in_rw=False, alias_mode="same_or_disjoint", timeout_ms=6000)
        ce = z.get("counterexample") or {}
        replay = (
            _replay_mem_alias_ce_on_m1(oracle, r3, c3, int(ce["base_0"], 16), int(ce["base_1"], 16), ce["x2"], ce["x3"])
            if "base_0" in ce else {"replayed": False}
        )
        results.append({
            "id": "03_aliased_ptr_exact_overlap",
            "category": "aliasing_same_or_disjoint",
            "false_accept": bool(rep_def["verified"]),
            "verdict": rep_def["verdict"],
            "z3_status": z.get("status"),
            "silicon_replay": replay,
        })

        # ------------------------------------------------------------------
        # 4. Partial byte-shifted pointer overlap (`x1 == x0 + 4`)
        # ------------------------------------------------------------------
        o4, p4, r4, c4 = _make_pair_objs(
            td, "alias_partial_shift",
            "ldr x8, [x0]\nldr x9, [x0, #8]\nadd x8, x8, #1\nadd x9, x9, #2\nstr x8, [x1]\nstr x9, [x1, #8]\nmov x0, #0\nret",
            "ldr x8, [x0]\nadd x8, x8, #1\nstr x8, [x1]\nldr x9, [x0, #8]\nadd x9, x9, #2\nstr x9, [x1, #8]\nmov x0, #0\nret",
        )
        rep = recheck_object_pair(o4, p4, alias_mode="any", timeout_ms=6000)
        z = prove_mem64_equiv_z3(r4, c4, in_rw=False, alias_mode="any", timeout_ms=6000)
        ce = z.get("counterexample") or {}
        replay = (
            _replay_mem_alias_ce_on_m1(oracle, r4, c4, int(ce["base_0"], 16), int(ce["base_1"], 16), ce["x2"], ce["x3"])
            if "base_0" in ce else {"replayed": False}
        )
        results.append({
            "id": "04_aliased_ptr_partial_shift",
            "category": "aliasing_any",
            "false_accept": bool(rep["verified"]),
            "verdict": rep["verdict"],
            "z3_status": z.get("status"),
            "silicon_replay": replay,
        })

        # ------------------------------------------------------------------
        # 5. Mixed-width store/load aliasing (`strb` byte 1 before `ldr` 8B)
        # ------------------------------------------------------------------
        o5, p5, r5, c5 = _make_pair_objs(
            td, "mixed_width_alias",
            "ldr x8, [x0]\nmov w9, #0x42\nstrb w9, [x1, #1]\nstr x8, [x1, #8]\nmov x0, #0\nret",
            "mov w9, #0x42\nstrb w9, [x1, #1]\nldr x8, [x0]\nstr x8, [x1, #8]\nmov x0, #0\nret",
        )
        rep = recheck_object_pair(o5, p5, alias_mode="same_or_disjoint", timeout_ms=6000)
        z = prove_mem64_equiv_z3(r5, c5, in_rw=False, alias_mode="same_or_disjoint", timeout_ms=6000)
        ce = z.get("counterexample") or {}
        replay = (
            _replay_mem_alias_ce_on_m1(oracle, r5, c5, int(ce["base_0"], 16), int(ce["base_1"], 16), ce["x2"], ce["x3"])
            if "base_0" in ce else {"replayed": False}
        )
        results.append({
            "id": "05_mixed_width_strb_ldr_alias",
            "category": "aliasing_mixed_width",
            "false_accept": bool(rep["verified"]),
            "verdict": rep["verdict"],
            "z3_status": z.get("status"),
            "silicon_replay": replay,
        })

        # ------------------------------------------------------------------
        # 6. Default `recheck_obj` alias_mode soundness check (must NOT falsely accept #3 by default!)
        # ------------------------------------------------------------------
        rep_default = recheck_object_pair(o3, p3, timeout_ms=6000)
        results.append({
            "id": "06_default_recheck_alias_hazard",
            "category": "default_alias_soundness",
            "false_accept": bool(rep_default["verified"]),
            "verdict": rep_default["verdict"],
            "default_alias_mode": rep_default["summary"]["alias_mode"],
            "z3_status": rep_default["modified_symbols"][0]["z3_status"] if rep_default["modified_symbols"] else "",
        })

        # ------------------------------------------------------------------
        # 7. Callee-saved register `x19` clobber in `mem64` leaf
        # ------------------------------------------------------------------
        o7, p7, r7, c7 = _make_pair_objs(
            td, "callee_x19_mem64",
            "ldr x8, [x0]\nadd x8, x8, #1\nstr x8, [x1]\nmov x0, #0\nret",
            "ldr x19, [x0]\nadd x19, x19, #1\nstr x19, [x1]\nmov x0, #0\nret",
        )
        rep = recheck_object_pair(o7, p7, timeout_ms=6000)
        results.append({
            "id": "07_callee_saved_x19_clobber_mem64",
            "category": "abi_callee_saved",
            "false_accept": bool(rep["verified"]),
            "verdict": rep["verdict"],
            "z3_status": rep["modified_symbols"][0]["z3_status"] if rep["modified_symbols"] else "",
        })

        # ------------------------------------------------------------------
        # 8. Callee-saved register `x19` clobber in `branched_scalar` leaf
        # ------------------------------------------------------------------
        o8, p8, r8, c8 = _make_pair_objs(
            td, "callee_x19_branched",
            "cbz x2, 1f\nadd x0, x0, x1\nb 2f\n1:\nsub x0, x0, x1\n2:\nret",
            "mov x19, #0x1234\ncbz x2, 1f\nadd x0, x0, x1\nb 2f\n1:\nsub x0, x0, x1\n2:\nret",
        )
        rep = recheck_object_pair(o8, p8, timeout_ms=6000)
        z_br8 = prove_branched_scalar_equiv_z3(r8, c8, timeout_ms=4000)
        results.append({
            "id": "08_callee_saved_x19_clobber_branched",
            "category": "abi_callee_saved",
            "false_accept": bool(rep["verified"]) or bool(z_br8.get("proved_equiv")),
            "verdict": rep["verdict"],
            "branched_z3_proved": bool(z_br8.get("proved_equiv")),
            "z3_status": z_br8.get("status"),
        })

        # ------------------------------------------------------------------
        # 9. Unbalanced `sp` leak in `branched_scalar` leaf
        # ------------------------------------------------------------------
        o9, p9, r9, c9 = _make_pair_objs(
            td, "sp_unbalanced_branched",
            "cbz x2, 1f\nadd x0, x0, x1\nb 2f\n1:\nsub x0, x0, x1\n2:\nret",
            "sub sp, sp, #16\ncbz x2, 1f\nadd x0, x0, x1\nb 2f\n1:\nsub x0, x0, x1\n2:\nret",
        )
        rep = recheck_object_pair(o9, p9, timeout_ms=6000)
        z_br9 = prove_branched_scalar_equiv_z3(r9, c9, timeout_ms=4000)
        results.append({
            "id": "09_unbalanced_sp_branched",
            "category": "abi_sp_balance",
            "false_accept": bool(rep["verified"]) or bool(z_br9.get("proved_equiv")),
            "verdict": rep["verdict"],
            "branched_z3_proved": bool(z_br9.get("proved_equiv")),
            "z3_status": z_br9.get("status"),
        })

        # ------------------------------------------------------------------
        # 10. Secret-dependent `mem_addr` leak (`csel` ptr select) in `mem64` under `--require-ct`!
        #     (Exact `rustc -C opt-level=s` `_ct_cmov_buf32` pattern!)
        # ------------------------------------------------------------------
        o10, p10, r10, c10 = _make_pair_objs(
            td, "ct_mem64_secret_x2_addr",
            # Orig: branchless CT mask select between *x0 and *x1 using secret x2&1
            "ldrb w8, [x0]\nldrb w9, [x1]\nand x10, x2, #1\nneg x10, x10\neor w11, w8, w9\nand w11, w11, w10\neor w8, w8, w11\nstrb w8, [x0]\nmov x0, #0\nret",
            # Opt: functionally identical, but leaks secret x2 via `csel` into memory address!
            "tst x2, #1\ncsel x8, x0, x1, eq\nldrb w9, [x8]\nstrb w9, [x0]\nmov x0, #0\nret",
        )
        rep = recheck_object_pair(o10, p10, require_ct=True, alias_mode="same_or_disjoint", timeout_ms=6000)
        ct_cfg = prove_cfg_relational_ct_z3(c10, policy=CTPolicy.from_preset("abi_secret_all_args"), timeout_ms=4000)
        results.append({
            "id": "10_mem64_require_ct_secret_x2_addr",
            "category": "ct_mem_addr_leak",
            "false_accept": bool(rep["verified"]),
            "verdict": rep["verdict"],
            "recheck_ct_static": rep["modified_symbols"][0]["ct_static"] if rep["modified_symbols"] else None,
            "recheck_errors": rep["modified_symbols"][0]["errors"] if rep["modified_symbols"] else [],
            "relational_ct_caught": not bool(ct_cfg.get("ct_proved")),
            "relational_ct_status": ct_cfg.get("status"),
        })

        # ------------------------------------------------------------------
        # 11. Secret-dependent `mem_addr` leak inside a straight-line REGION under `--require-ct`!
        #     (Non-leaf symbol with `bl _helper` forces `_recheck_symbol_regions` straight-line path!)
        # ------------------------------------------------------------------
        trailer_reloc = "bl _ext_helper\nret\n"
        o11, p11, r11, c11 = _make_pair_objs(
            td, "ct_region_secret_mem_addr",
            "ldrb w8, [x0]\nldrb w9, [x1]\nand x10, x2, #1\nneg x10, x10\neor w11, w8, w9\nand w11, w11, w10\neor w8, w8, w11\nstrb w8, [x0]\nmov x8, #0\nmov x9, #0\nmov x10, #0\nmov x11, #0\ncmp x0, x0",
            "tst x2, #1\ncsel x8, x0, x1, eq\nldrb w9, [x8]\nstrb w9, [x0]\nnop\nnop\nnop\nnop\nmov x8, #0\nmov x9, #0\nmov x10, #0\nmov x11, #0\ncmp x0, x0",
            extra_trailer=trailer_reloc,
        )
        rep = recheck_object_pair(o11, p11, require_ct=True, timeout_ms=6000)
        results.append({
            "id": "11_region_require_ct_secret_mem_addr",
            "category": "ct_region_mem_addr_leak",
            "false_accept": bool(rep["verified"]),
            "verdict": rep["verdict"],
            "recheck_ct_static": rep["modified_symbols"][0]["ct_static"] if rep["modified_symbols"] else None,
            "recheck_errors": rep["modified_symbols"][0]["errors"] if rep["modified_symbols"] else [],
        })

        # ------------------------------------------------------------------
        # 12. Variable-time `udiv` injected into scalar leaf under `--require-ct`
        # ------------------------------------------------------------------
        o12, p12, r12, c12 = _make_pair_objs(
            td, "ct_scalar_udiv",
            "lsr x0, x0, #3\nret",
            "mov x8, #8\nudiv x0, x0, x8\nret",
        )
        rep = recheck_object_pair(o12, p12, require_ct=True, timeout_ms=6000)
        ct_div = prove_cfg_relational_ct_z3(c12, policy=CTPolicy.from_preset("pure_reg_secret"), timeout_ms=4000)
        results.append({
            "id": "12_scalar_require_ct_udiv",
            "category": "ct_var_time_div",
            "false_accept": bool(rep["verified"]) or bool(ct_div.get("ct_proved")),
            "verdict": rep["verdict"],
            "relational_ct_status": ct_div.get("status"),
        })

        # ------------------------------------------------------------------
        # 13. Subtle 1-bit secret branch (`tbnz`) under `--require-ct` + `relational_ct`
        # ------------------------------------------------------------------
        o13, p13, r13, c13 = _make_pair_objs(
            td, "ct_1bit_secret_branch",
            "and x8, x2, #1\nneg x8, x8\neor x9, x0, x1\nand x9, x9, x8\neor x0, x0, x9\nret",
            "tbnz x2, #0, 1f\nret\n1:\nmov x0, x1\nret",
        )
        rep = recheck_object_pair(o13, p13, require_ct=True, timeout_ms=6000)
        ct_br = prove_cfg_relational_ct_z3(c13, policy=CTPolicy.from_preset("pure_reg_secret"), timeout_ms=4000)
        results.append({
            "id": "13_subtle_1bit_secret_branch",
            "category": "ct_branch_leak",
            "false_accept": bool(rep["verified"]) or bool(ct_br.get("ct_proved")),
            "verdict": rep["verdict"],
            "relational_ct_status": ct_br.get("status"),
            "leak_witness": ct_br.get("leaks"),
        })

    false_accepts = [r for r in results if r["false_accept"]]
    replays = [r["silicon_replay"] for r in results if "silicon_replay" in r]
    replays_ok = sum(1 for rp in replays if rp.get("diverged_on_m1"))
    report = {
        "total_attacks": len(results),
        "false_accept_count": len(false_accepts),
        "false_accept_rate": round(len(false_accepts) / len(results), 4),
        "false_accept_ids": [r["id"] for r in false_accepts],
        "silicon_ce_replays_diverged": f"{replays_ok}/{len(replays)}",
        "attacks": results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"=== ADVERSARIAL RED-TEAM RESULTS: {len(false_accepts)}/{len(results)} FALSE ACCEPTS ({report['false_accept_rate']*100:.1f}%) ===")
    print(f"Silicon SAT Counterexample Replays Diverged: {report['silicon_ce_replays_diverged']}")
    for r in results:
        tag = "FALSE_ACCEPT!" if r["false_accept"] else "REJECTED_OK  "
        extra = ""
        if "silicon_replay" in r:
            extra = f" | M1_replay_diverged={r['silicon_replay'].get('diverged_on_m1')}"
        print(f"  [{tag}] {r['id']:<38} verdict={r['verdict']}{extra}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description="Adversarial soundness & CT red-team suite for finiteloop verifier/")
    ap.add_argument("--out-json", type=Path, default=ROOT / "runs/redteam_verifier.json")
    args = ap.parse_args()
    rep = run_redteam(args.out_json)
    return 0 if rep["false_accept_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
