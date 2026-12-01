"""Tests for Direction #10 deterministic ARM64 encoder and pure-MLX Ouro + Floodgates engine."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlx_compiler.arm64_asm_encoder import (
    canonicalize_arm64_asm,
    encode_arm64_asm,
    encode_logical_immediate,
    format_split_asm_prompt,
    format_z3_xor_diff_repair_prompt,
)
from verifier.arm64_lifter import prove_arm64_equiv_z3


def test_logical_immediate_encoder_valid_and_invalid() -> None:
    # Valid 32-bit and 64-bit bitmasks
    for val in (0xFF, 0xFFFF, 0x55555555, 0x0F0F0F0F, 0x80000000, 0x7FFFFFFF):
        enc32 = encode_logical_immediate(val, is_64bit=False)
        assert enc32 is not None, f"expected valid 32-bit imm for 0x{val:x}"
    for val in (0xFF, 0x0F0F0F0F0F0F0F0F, 0xFFFFFFFF00000000, 0x5555555555555555):
        enc64 = encode_logical_immediate(val, is_64bit=True)
        assert enc64 is not None, f"expected valid 64-bit imm for 0x{val:x}"
    # Invalid bitmasks
    assert encode_logical_immediate(0, is_64bit=False) is None
    assert encode_logical_immediate(0xFFFFFFFF, is_64bit=False) is None
    assert encode_logical_immediate(0xFFFFFFFFFFFFFFFF, is_64bit=True) is None
    assert encode_logical_immediate(0x10101, is_64bit=False) is None


def test_fast_python_encoder_matches_expected_machine_code_and_z3() -> None:
    asm = """
    <asm>
    ; byte-swap 16-bit halfwords
    rev16 w0, w0
    ret
    </asm>
    """
    res = encode_arm64_asm(asm, require_ret=True)
    assert res.ok
    assert res.backend == "fast_python"
    assert res.u32_words == "5ac00400 d65f03c0"

    # Branchless conditional select + logical imm + shifts
    asm2 = """
    cmp x1, x0
    cset w8, lo
    cmp x0, x1
    csinv w0, w8, wzr, hs
    ret
    """
    res2 = encode_arm64_asm(asm2, require_ret=True)
    assert res2.ok
    assert res2.backend == "fast_python"
    assert res2.u32_words == "eb00003f 1a9f27e8 eb01001f 5a9f2100 d65f03c0"

    # Verify via Z3 against alternative equivalent implementation
    asm_alt = "add x0, x0, #0x20\nret"
    r_alt = encode_arm64_asm(asm_alt, require_ret=True)
    assert r_alt.ok and r_alt.backend == "fast_python"
    z3_res = prove_arm64_equiv_z3(bytes.fromhex("00800091c0035fd6"), r_alt.raw, timeout_ms=1500)
    assert z3_res["proved_equiv"] is True


def test_clang_fallback_branches_ccmp_and_objdump_targets() -> None:
    # Labeled branch + ccmp (exercises Clang integrated assembler fallback)
    asm = """
    ```arm64
    cmp w0, #0
    b.eq .Lzero
    add w0, w0, #1
    ret
    .Lzero:
    mov w0, #42
    ret
    ```
    """
    res = encode_arm64_asm(asm, require_ret=True)
    assert res.ok
    assert res.backend == "clang"
    assert len(res.raw) == 24

    # Real objdump-style branch target rewriting from val.jsonl if present
    val_path = ROOT / "data" / "colab_bundle" / "val.jsonl"
    if val_path.exists():
        rows = [json.loads(ln) for ln in val_path.read_text(encoding="utf-8").splitlines()[:24] if ln.strip()]
        for r in rows:
            enc = encode_arm64_asm(r["arm64_asm"], require_ret=True)
            assert enc.ok, f"Failed on {r['id']}: {enc.error}"
            assert enc.raw == bytes.fromhex(r["arm64_hex"]), f"Bit mismatch on {r['id']}"


def test_split_and_z3_xor_diff_repair_prompts() -> None:
    row = {
        "id": "demo",
        "x86_64_asm": "rolw $8, %di\nmovzwl %di, %eax\nret",
        "arm64_hex": "0004c05ac0035fd6",
    }
    p1 = format_split_asm_prompt(row)
    assert len(p1) == 2 and "<asm>" in p1[1]["content"]

    bad = encode_arm64_asm("rev w0, w0\nret", require_ret=True)
    assert bad.ok
    z3_res = prove_arm64_equiv_z3(bytes.fromhex(row["arm64_hex"]), bad.raw, timeout_ms=1500)
    assert z3_res["proved_equiv"] is False

    rep = format_z3_xor_diff_repair_prompt(row, bad.lines, z3_res)
    assert "Z3_COUNTEREXAMPLE" in rep[1]["content"]
    assert "xor_diff:" in rep[1]["content"]
    assert "[0] rev w0, w0" in rep[1]["content"]


def test_canonicalize_strips_noise() -> None:
    lines = canonicalize_arm64_asm("00000000: 5ac00400  rev16 w0, w0 ; comment\n[1] ret // end")
    assert lines == ["rev16 w0, w0", "ret"]


def test_ouro_floodgates_synthetic_lossless_parity() -> None:
    try:
        import mlx.core as mx
    except ImportError as exc:
        pytest.skip(f"MLX/Metal unavailable in this environment: {exc}")

    from mlx_compiler.ouro_floodgates_mlx import (
        LORA_TARGETS,
        FloodgatesDrafterMLX,
        OuroConfig,
        OuroForCausalLMMLX,
        generate_floodgates_ouro,
        generate_plain_ouro,
    )

    cfg = OuroConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=8,
        total_ut_steps=4,
    )
    mx.random.seed(7)
    model = OuroForCausalLMMLX(cfg)
    mx.eval(model.parameters())

    lora_layers = [
        {
            name: (
                mx.zeros((64 if name == "down_proj" else 32, 4), dtype=mx.float32),
                mx.zeros((4, 64 if name in ("gate_proj", "up_proj") else 32), dtype=mx.float32),
            )
            for name in LORA_TARGETS
        }
        for _ in range(2)
    ]
    drafter = FloodgatesDrafterMLX(
        k=6,
        mask_emb=mx.zeros((32,), dtype=mx.float32),
        time_emb_clean=mx.zeros((32,), dtype=mx.float32),
        time_emb_mask=mx.zeros((32,), dtype=mx.float32),
        lora_layers=lora_layers,
        dtype=mx.float32,
    )
    prompt = [1, 5, 12, 3, 9, 17]
    for loops in (2, 4):
        plain = generate_plain_ouro(model, prompt, max_tokens=18, num_loops=loops)
        fg = generate_floodgates_ouro(model, drafter, prompt, max_tokens=18, k_active=4, num_loops=loops)
        assert fg.token_ids == plain.token_ids, f"Lossless mismatch at R={loops}"
        assert fg.n_tokens == 18
