#!/usr/bin/env python3
"""Track 2: CryptoGate End-to-End Certification, Vulnerability Detection, & Auto-Repair Suite.

Runs 18 live Apple Silicon M1 checks across 4 suites:
  - Suite A (6/6): Real Cryptographic & CT Kernels -> CERTIFIED_CT (3-layer Z3 + M1 dudect)
  - Suite B (6/6): Side-Channel & Safety Vulnerabilities -> REJECTED with exact diagnostics
  - Suite C (4/4): Automated Leaky-to-CT Repair -> before REJECTED, after CERTIFIED_CT + Z3 equiv
  - Suite D (2/2): Compiled Mach-O `.o` CI Gate -> clean PASS / dirty FAIL

Saves deterministic JSON report + certificates to `runs/cryptogate/cryptogate_report.json`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from cryptogate.engine import audit_kernel, audit_macho_object, compile_c_to_arm64_bytes
from cryptogate.repair import repair_leaky_kernel


def _assemble_arm64(asm_body: str) -> bytes:
    """Assemble tiny raw ARM64 assembly (e.g. a real branched leaky scalar kernel) via Apple Clang."""
    with tempfile.TemporaryDirectory() as td:
        s_p = Path(td) / "k.s"
        o_p = Path(td) / "k.o"
        s_p.write_text(f".text\n.global _fn\n.p2align 2\n_fn:\n{asm_body}\n")
        subprocess.check_call(
            ["/usr/bin/clang", "-arch", "arm64", "-c", str(s_p), "-o", str(o_p)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        from cryptogate.engine import extract_obj_symbols

        syms = extract_obj_symbols(o_p)
        for k, v in syms.items():
            if k.lstrip("_") == "fn":
                return v
        raise RuntimeError(f"Failed to assemble `_fn`; got {list(syms.keys())}")


# ---------------------------------------------------------------------------
# Reference & Candidate C Kernels
# ---------------------------------------------------------------------------

C_CHACHA_SCALAR = """
#include <stdint.h>
static inline uint32_t rotl32(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }
uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
    (void)x2; (void)x3;
    const uint32_t *inw = (const uint32_t *)in_buf;
    uint32_t *outw = (uint32_t *)out_buf;
    for (int col = 0; col < 4; col++) {
        uint32_t a = inw[col], b = inw[col + 4], c = inw[col + 8], d = inw[col + 12];
        a += b; d ^= a; d = rotl32(d, 16);
        c += d; b ^= c; b = rotl32(b, 12);
        a += b; d ^= a; d = rotl32(d, 8);
        c += d; b ^= c; b = rotl32(b, 7);
        outw[col] = a; outw[col + 4] = b; outw[col + 8] = c; outw[col + 12] = d;
    }
    return 0;
}
"""

C_CHACHA_NEON = """
#include <arm_neon.h>
#include <stdint.h>
#define VROTL32(x, n) vorrq_u32(vshlq_n_u32((x), (n)), vshrq_n_u32((x), 32 - (n)))
uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
    (void)x2; (void)x3;
    uint32x4_t a = vld1q_u32((const uint32_t *)(in_buf + 0));
    uint32x4_t b = vld1q_u32((const uint32_t *)(in_buf + 16));
    uint32x4_t c = vld1q_u32((const uint32_t *)(in_buf + 32));
    uint32x4_t d = vld1q_u32((const uint32_t *)(in_buf + 48));
    a = vaddq_u32(a, b); d = VROTL32(veorq_u32(d, a), 16);
    c = vaddq_u32(c, d); b = VROTL32(veorq_u32(b, c), 12);
    a = vaddq_u32(a, b); d = VROTL32(veorq_u32(d, a), 8);
    c = vaddq_u32(c, d); b = VROTL32(veorq_u32(b, c), 7);
    vst1q_u32((uint32_t *)(out_buf + 0), a);
    vst1q_u32((uint32_t *)(out_buf + 16), b);
    vst1q_u32((uint32_t *)(out_buf + 32), c);
    vst1q_u32((uint32_t *)(out_buf + 48), d);
    return 0;
}
"""

C_SHA3_XAR_SCALAR = """
#include <stdint.h>
uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
    (void)x2; (void)x3;
    const uint64_t *in64 = (const uint64_t *)in_buf;
    uint64_t *out64 = (uint64_t *)out_buf;
    for (int i = 0; i < 4; i++) {
        uint64_t t = in64[i] ^ in64[i + 4];
        out64[i] = (t >> 19) | (t << 45);
    }
    return 0;
}
"""

C_SHA3_XAR_NEON = """
#include <arm_neon.h>
#include <stdint.h>
uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
    (void)x2; (void)x3;
    uint64x2_t a0 = vld1q_u64((const uint64_t *)(in_buf + 0));
    uint64x2_t a1 = vld1q_u64((const uint64_t *)(in_buf + 16));
    uint64x2_t b0 = vld1q_u64((const uint64_t *)(in_buf + 32));
    uint64x2_t b1 = vld1q_u64((const uint64_t *)(in_buf + 48));
    vst1q_u64((uint64_t *)(out_buf + 0),  vxarq_u64(a0, b0, 19));
    vst1q_u64((uint64_t *)(out_buf + 16), vxarq_u64(a1, b1, 19));
    return 0;
}
"""

C_MEMCMP_LEAKY = """
#include <stdint.h>
uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
    (void)out_buf; (void)x2; (void)x3;
    for (int i = 0; i < 32; i++) {
        if (in_buf[i] != in_buf[32 + i]) return 1ULL;
    }
    return 0ULL;
}
"""

C_MEMCMP_CT = """
#include <arm_neon.h>
#include <stdint.h>
uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
    (void)out_buf; (void)x2; (void)x3;
    uint8x16_t d0 = veorq_u8(vld1q_u8(in_buf),      vld1q_u8(in_buf + 32));
    uint8x16_t d1 = veorq_u8(vld1q_u8(in_buf + 16), vld1q_u8(in_buf + 48));
    uint8_t m = vmaxvq_u8(vorrq_u8(d0, d1));
    return (m != 0) ? 1ULL : 0ULL;
}
"""

C_MEMCMP_BUGGY_31 = """
#include <stdint.h>
uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
    (void)out_buf; (void)x2; (void)x3;
    uint8_t acc = 0;
    for (int i = 0; i < 31; i++) {
        acc |= (uint8_t)(in_buf[i] ^ in_buf[32 + i]);
    }
    return (acc != 0) ? 1ULL : 0ULL;
}
"""

C_CSWAP_LEAKY = """
#include <stdint.h>
uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
    (void)x3;
    if (x2 & 1ULL) {
        for (int i = 0; i < 32; i++) {
            out_buf[i] = in_buf[32 + i];
            out_buf[32 + i] = in_buf[i];
        }
        return 1;
    } else {
        for (int i = 0; i < 32; i++) {
            out_buf[i] = in_buf[i];
            out_buf[32 + i] = in_buf[32 + i];
        }
        return 0;
    }
}
"""

C_CSWAP_CT = """
#include <arm_neon.h>
#include <stdint.h>
uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
    (void)x3;
    uint8_t m = (uint8_t)(-(int64_t)(x2 & 1ULL));
    uint8x16_t mask = vdupq_n_u8(m);
    uint8x16_t a0 = vld1q_u8(in_buf);
    uint8x16_t a1 = vld1q_u8(in_buf + 16);
    uint8x16_t b0 = vld1q_u8(in_buf + 32);
    uint8x16_t b1 = vld1q_u8(in_buf + 48);
    vst1q_u8(out_buf,      vbslq_u8(mask, b0, a0));
    vst1q_u8(out_buf + 16, vbslq_u8(mask, b1, a1));
    vst1q_u8(out_buf + 32, vbslq_u8(mask, a0, b0));
    vst1q_u8(out_buf + 48, vbslq_u8(mask, a1, b1));
    return x2 & 1ULL;
}
"""

C_SBOX_LEAKY = """
#include <stdint.h>
uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
    (void)x2; (void)x3;
    for (int i = 0; i < 48; i++) {
        out_buf[i] = in_buf[in_buf[16 + i] & 15];
    }
    return 0;
}
"""

C_SBOX_CT = """
#include <arm_neon.h>
#include <stdint.h>
uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
    (void)x2; (void)x3;
    uint8x16_t sbox = vld1q_u8(in_buf);
    uint8x16_t mask = vdupq_n_u8(15);
    for (int k = 0; k < 3; k++) {
        uint8x16_t idx = vandq_u8(vld1q_u8(in_buf + 16 + k * 16), mask);
        vst1q_u8(out_buf + k * 16, vqtbl1q_u8(sbox, idx));
    }
    return 0;
}
"""

C_OOB_READ = """
#include <stdint.h>
uint64_t fn(const uint8_t *in_buf, uint8_t *out_buf, uint64_t x2, uint64_t x3) {
    (void)out_buf; (void)x2; (void)x3;
    return in_buf[64];
}
"""

C_SCALAR_CT_SELECT = """
#include <stdint.h>
uint64_t fn(uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3, uint64_t x4, uint64_t x5) {
    (void)x3; (void)x4; (void)x5;
    return x0 ? x1 : x2;
}
"""

C_SCALAR_UDIV_LEAKY = """
#include <stdint.h>
uint64_t fn(uint64_t x0, uint64_t x1, uint64_t x2, uint64_t x3, uint64_t x4, uint64_t x5) {
    (void)x2; (void)x3; (void)x4; (void)x5;
    return x0 / (x1 | 1ULL);
}
"""


def run_cryptogate_suite(run_dudect: bool = True, dudect_rounds: int = 160) -> dict[str, Any]:
    t0 = time.perf_counter()

    # Compile core kernels once
    rb_chacha = compile_c_to_arm64_bytes(C_CHACHA_SCALAR, opt="-O1")
    rc_chacha = compile_c_to_arm64_bytes(C_CHACHA_NEON, opt="-O2")
    rb_xar = compile_c_to_arm64_bytes(C_SHA3_XAR_SCALAR, opt="-O1")
    rc_xar = compile_c_to_arm64_bytes(C_SHA3_XAR_NEON, opt="-O2", extra_flags=("-mcpu=apple-m1",))
    rb_memcmp = compile_c_to_arm64_bytes(C_MEMCMP_LEAKY, opt="-O1")
    rc_memcmp = compile_c_to_arm64_bytes(C_MEMCMP_CT, opt="-O2")
    rc_memcmp_bug31 = compile_c_to_arm64_bytes(C_MEMCMP_BUGGY_31, opt="-O2")
    rb_cswap = compile_c_to_arm64_bytes(C_CSWAP_LEAKY, opt="-O1")
    rc_cswap = compile_c_to_arm64_bytes(C_CSWAP_CT, opt="-O2")
    rb_sbox = compile_c_to_arm64_bytes(C_SBOX_LEAKY, opt="-O1")
    rc_sbox = compile_c_to_arm64_bytes(C_SBOX_CT, opt="-O2")
    raw_oob = compile_c_to_arm64_bytes(C_OOB_READ, opt="-O2")
    raw_scalar_ct = compile_c_to_arm64_bytes(C_SCALAR_CT_SELECT, opt="-O2")
    raw_scalar_udiv = compile_c_to_arm64_bytes(C_SCALAR_UDIV_LEAKY, opt="-O2")
    raw_scalar_branched = _assemble_arm64(
        "cbz x0, 1f\nmov x0, x1\nret\n1:\nmov x0, x2\nret"
    )

    # -------------------------------------------------------------------------
    # SUITE A: Real Cryptographic & Constant-Time Kernels (Must CERTIFY 6/6)
    # -------------------------------------------------------------------------
    suite_certified = [
        audit_kernel(rc_chacha, abi="mem64", ref_raw=rb_chacha, name="chacha20_col_round_64", run_dudect=run_dudect, dudect_rounds=dudect_rounds),
        audit_kernel(rc_xar, abi="mem64", ref_raw=rb_xar, name="sha3_keccak_xar_64", run_dudect=run_dudect, dudect_rounds=dudect_rounds),
        audit_kernel(rc_memcmp, abi="mem64", ref_raw=rb_memcmp, name="ct_memcmp_32_neon", run_dudect=run_dudect, dudect_rounds=dudect_rounds),
        audit_kernel(rc_cswap, abi="mem64", ref_raw=rb_cswap, name="ct_cswap_32_neon", run_dudect=run_dudect, dudect_rounds=dudect_rounds, secret_x2=True, alias_mode="disjoint"),
        audit_kernel(rc_sbox, abi="mem64", ref_raw=rb_sbox, name="ct_sbox16_tbl_neon", run_dudect=run_dudect, dudect_rounds=dudect_rounds, alias_mode="disjoint"),
        audit_kernel(raw_scalar_ct, abi="scalar", ref_raw=raw_scalar_ct, name="ct_poly_select_u64", run_dudect=run_dudect, dudect_rounds=dudect_rounds),
    ]

    # -------------------------------------------------------------------------
    # SUITE B: Side-Channel & Safety Vulnerabilities (Must REJECT 6/6)
    # -------------------------------------------------------------------------
    vuln_specs = [
        ("leaky_early_exit_memcmp_32", rb_memcmp, "mem64", None, "REJECTED_TIMING_LEAK", False),
        ("leaky_secret_sbox_mem_lookup", rb_sbox, "mem64", None, "REJECTED_TIMING_LEAK", False),
        ("leaky_secret_branch_cswap", rb_cswap, "mem64", None, "REJECTED_TIMING_LEAK", True),
        ("leaky_scalar_udiv_mod", raw_scalar_udiv, "scalar", None, "REJECTED_TIMING_LEAK", False),
        ("unsafe_oob_read_crypto_buf", raw_oob, "mem64", None, "REJECTED_UNSAFE", False),
        ("buggy_non_equiv_ct_mac", rc_memcmp_bug31, "mem64", rb_memcmp, "REJECTED_NON_EQUIV", False),
    ]
    suite_vulnerabilities = []
    for nm, raw, abi, ref_r, exp_verdict, sec_x2 in vuln_specs:
        cert = audit_kernel(
            raw,
            abi=abi,
            ref_raw=ref_r,
            name=nm,
            run_dudect=(run_dudect and nm == "leaky_early_exit_memcmp_32"),
            dudect_rounds=dudect_rounds,
            secret_x2=sec_x2,
        )
        caught = (not cert["certified"]) and (cert["verdict"] == exp_verdict)
        suite_vulnerabilities.append({
            "name": nm,
            "abi": abi,
            "expected_verdict": exp_verdict,
            "actual_verdict": cert["verdict"],
            "caught_properly": caught,
            "reasons": cert["reasons"],
            "welch_t": cert["layers"]["layer2_silicon_dudect"].get("welch_t"),
            "z3_status": cert["layers"]["layer3_z3_equiv"].get("status"),
        })

    # -------------------------------------------------------------------------
    # SUITE C: Automated Leaky-to-CT Repair & Certification (Must REPAIR 4/4)
    # -------------------------------------------------------------------------
    repair_specs = [
        ("repair_early_exit_memcmp_32", rb_memcmp, "mem64", False, "partitions"),
        ("repair_secret_sbox_cache_leak", rb_sbox, "mem64", False, "disjoint"),
        ("repair_secret_branch_cswap_32", rb_cswap, "mem64", True, "disjoint"),
        ("repair_branched_scalar_select", raw_scalar_branched, "scalar", False, "partitions"),
    ]
    suite_repairs = []
    for nm, raw, abi, sec_x2, a_mode in repair_specs:
        rep = repair_leaky_kernel(
            raw,
            abi=abi,
            name=nm,
            run_dudect=run_dudect,
            dudect_rounds=dudect_rounds,
            secret_x2=sec_x2,
            alias_mode=a_mode,
        )
        suite_repairs.append({
            "name": nm,
            "abi": abi,
            "repaired": rep["repaired"],
            "strategy": rep.get("strategy"),
            "before_verdict": rep["before"]["verdict"],
            "before_reasons": rep["before"]["reasons"],
            "before_welch_t": rep["before"]["layers"]["layer2_silicon_dudect"].get("welch_t"),
            "after_verdict": rep.get("after", {}).get("verdict"),
            "after_certified": rep.get("after", {}).get("certified", False),
            "after_welch_t": rep.get("after", {}).get("layers", {}).get("layer2_silicon_dudect", {}).get("welch_t"),
            "speedup_x": rep.get("after", {}).get("layers", {}).get("layer2_silicon_dudect", {}).get("speedup_x"),
            "size_delta_pct": rep.get("after", {}).get("size_delta_pct"),
            "z3_status": rep.get("after", {}).get("layers", {}).get("layer3_z3_equiv", {}).get("status"),
            "certificate_sha256": rep.get("after", {}).get("certificate_sha256"),
        })

    # -------------------------------------------------------------------------
    # SUITE D: Real Mach-O `.o` Object-File CI Gate (2/2)
    # -------------------------------------------------------------------------
    suite_macho_ci: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as td:
        clean_c = Path(td) / "clean_crypto.c"
        clean_o = Path(td) / "clean_crypto.o"
        clean_c.write_text(
            C_MEMCMP_CT.replace("uint64_t fn(", "uint64_t cg_ct_memcmp32(")
            + "\n"
            + C_SBOX_CT.replace("uint64_t fn(", "uint64_t cg_ct_sbox16(")
        )
        subprocess.check_call(
            ["/usr/bin/clang", "-O2", "-arch", "arm64", "-fno-stack-protector", "-fno-builtin", "-c", str(clean_c), "-o", str(clean_o)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        res_clean = audit_macho_object(clean_o, abi="mem64", run_dudect=run_dudect, dudect_rounds=120)
        suite_macho_ci.append({
            "case": "clean_crypto_obj_ci_pass",
            "expected": "PASS",
            "verdict": res_clean["verdict"],
            "total_symbols": res_clean["total_symbols"],
            "certified_count": res_clean["certified_count"],
            "passed_check": res_clean["verdict"] == "PASS" and res_clean["certified_count"] == 2,
        })

        dirty_c = Path(td) / "dirty_crypto.c"
        dirty_o = Path(td) / "dirty_crypto.o"
        dirty_c.write_text(
            C_MEMCMP_CT.replace("uint64_t fn(", "uint64_t cg_ct_memcmp32(")
            + "\n"
            + C_MEMCMP_LEAKY.replace("uint64_t fn(", "uint64_t cg_leaky_memcmp32(")
        )
        subprocess.check_call(
            ["/usr/bin/clang", "-O1", "-arch", "arm64", "-fno-stack-protector", "-fno-builtin", "-c", str(dirty_c), "-o", str(dirty_o)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        res_dirty = audit_macho_object(dirty_o, abi="mem64", run_dudect=False)
        suite_macho_ci.append({
            "case": "dirty_crypto_obj_ci_fail",
            "expected": "FAIL",
            "verdict": res_dirty["verdict"],
            "total_symbols": res_dirty["total_symbols"],
            "certified_count": res_dirty["certified_count"],
            "rejected_count": res_dirty["rejected_count"],
            "passed_check": res_dirty["verdict"] == "FAIL" and res_dirty["rejected_count"] >= 1,
        })

    n_cert = sum(1 for c in suite_certified if c["certified"])
    n_vuln = sum(1 for v in suite_vulnerabilities if v["caught_properly"])
    n_rep = sum(1 for r in suite_repairs if r["repaired"] and r["after_certified"])
    n_ci = sum(1 for m in suite_macho_ci if m["passed_check"])
    all_ok = (
        n_cert == len(suite_certified)
        and n_vuln == len(suite_vulnerabilities)
        and n_rep == len(suite_repairs)
        and n_ci == len(suite_macho_ci)
    )

    return {
        "suite_certified": suite_certified,
        "suite_vulnerabilities": suite_vulnerabilities,
        "suite_repairs": suite_repairs,
        "suite_macho_ci": suite_macho_ci,
        "summary": {
            "certified_crypto_kernels": f"{n_cert}/{len(suite_certified)}",
            "vulnerabilities_caught": f"{n_vuln}/{len(suite_vulnerabilities)}",
            "leaky_to_ct_repairs": f"{n_rep}/{len(suite_repairs)}",
            "macho_ci_gate_checks": f"{n_ci}/{len(suite_macho_ci)}",
            "total_passed": f"{n_cert + n_vuln + n_rep + n_ci}/{len(suite_certified) + len(suite_vulnerabilities) + len(suite_repairs) + len(suite_macho_ci)}",
            "all_passed": all_ok,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
    }


def main() -> None:
    out_dir = ROOT / "runs" / "cryptogate"
    out_dir.mkdir(parents=True, exist_ok=True)
    report = run_cryptogate_suite(run_dudect=True, dudect_rounds=160)
    out_path = out_dir / "cryptogate_report.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["summary"], indent=2))
    print(f"Saved: {out_path}")
    sys.exit(0 if report["summary"]["all_passed"] else 1)


if __name__ == "__main__":
    main()
