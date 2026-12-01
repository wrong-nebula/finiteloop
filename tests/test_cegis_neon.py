"""CPU-only unit tests for Neural & Deterministic NEON / `mem64` CEGIS Synthesizer (`mlx_compiler/cegis_neon.py`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mlx_compiler.cegis_neon import (  # noqa: E402
    build_cegis_training_rows,
    cegis_synthesize_mem64,
    cegis_synthesize_neon,
    raw_to_words_hex,
    words_to_raw,
)


def test_neon_cegis_repairs_xar_rotation_immediate() -> None:
    # Reference: `xar v0.2d, v0.2d, v1.2d, #32; ret`
    base_raw = words_to_raw("ce818000 d65f03c0")
    # Buggy draft: wrong rotation `#31` (`ce817c00`)
    draft_raw = words_to_raw("ce817c00 d65f03c0")

    res = cegis_synthesize_neon(base_raw, draft_raw, max_rounds=2, strict_cert=True)
    assert res.proved is True, res.to_dict()
    assert res.rounds_used >= 1
    assert len(res.counterexamples) >= 1
    assert res.repaired_words_hex == "ce818000 d65f03c0"
    assert res.strict_cert is not None and res.strict_cert["ok"] is True


def test_neon_cegis_repairs_sub_vs_add_and_q_width() -> None:
    # Reference: `add v0.4s, v0.4s, v1.4s; ret` (`4ea18400 d65f03c0`)
    base_raw = words_to_raw("4ea18400 d65f03c0")
    # Buggy draft 1: `sub v0.4s, v0.4s, v1.4s` (U-bit flipped: `6ea18400`)
    draft_sub = words_to_raw("6ea18400 d65f03c0")
    res1 = cegis_synthesize_neon(base_raw, draft_sub, max_rounds=2)
    assert res1.proved is True
    assert res1.repaired_words_hex == "4ea18400 d65f03c0"

    # Buggy draft 2: `add v0.2s, v0.2s, v1.2s` (Q-bit cleared: `0ea18400`)
    draft_q = words_to_raw("0ea18400 d65f03c0")
    res2 = cegis_synthesize_neon(base_raw, draft_q, max_rounds=2)
    assert res2.proved is True
    assert res2.repaired_words_hex == "4ea18400 d65f03c0"


def test_neon_cegis_repairs_ext_byte_index() -> None:
    # Reference: `ext v0.16b, v0.16b, v1.16b, #8; ret` (`6e014000 d65f03c0`)
    base_raw = words_to_raw("6e014000 d65f03c0")
    # Buggy draft: `ext v0.16b, v0.16b, v1.16b, #4` (`6e012000`)
    draft_raw = words_to_raw("6e012000 d65f03c0")
    res = cegis_synthesize_neon(base_raw, draft_raw, max_rounds=2)
    assert res.proved is True
    assert res.repaired_words_hex == "6e014000 d65f03c0"


def test_mem64_cegis_repairs_chacha20_qr_wrong_rotation() -> None:
    # Optimal 68B ChaCha20 quarter-round
    opt_hex = (
        "29402408 29412c0a 0b090108 4a08016b 138b416b 0b0b014a 4a0a0129 13895129 "
        "0b090108 4a08016b 138b616b 0b0b014a 4a0a0129 13896529 29002408 29012c0a d65f03c0"
    )
    # Corrupt the `ror w11, w11, #16` (`138b416b`) -> `#15` (`138b3d6b`)
    buggy_hex = opt_hex.replace("138b416b", "138b3d6b")
    res = cegis_synthesize_mem64(
        words_to_raw(opt_hex),
        words_to_raw(buggy_hex),
        in_rw=True,
        require_ct=True,
        strict_cert=True,
        max_rounds=2,
    )
    assert res.proved is True, res.to_dict()
    assert res.ct_static_ok is True
    assert res.strict_cert is not None and res.strict_cert["ok"] is True
    assert res.patch is not None and res.patch.start_idx == 4 and res.patch.end_idx == 5


def test_mem64_cegis_repairs_u256_add_carry_bug_3buf() -> None:
    # Optimal 48B 3-buffer `u256_add` (`adds`/`adcs` carry chain)
    opt_hex = (
        "a9402428 a9402c4a ab0a0108 ba0b0129 a9002408 "
        "a9412428 a9412c4a ba0a0108 ba0b0129 a9012408 9a9f37e0 d65f03c0"
    )
    # Classic bug: `add x8, x8, x10` (`8b0a0108`) instead of `adds x8, x8, x10` (`ab0a0108`) — forgets carry-out!
    buggy_hex = opt_hex.replace("ab0a0108", "8b0a0108")
    res = cegis_synthesize_mem64(
        words_to_raw(opt_hex),
        words_to_raw(buggy_hex),
        in_rw=True,
        x2_is_buf=True,
        require_ct=True,
        strict_cert=True,
        max_rounds=2,
    )
    assert res.proved is True, res.to_dict()
    assert res.ct_static_ok is True
    assert res.strict_cert is not None and res.strict_cert["ok"] is True


def test_mem64_cegis_repairs_aead_init_djb_stur_offset_3buf() -> None:
    # Optimal 28B Monocypher `crypto_aead_init_djb`
    opt_hex = "ad400420 f9400048 f900001f 3c808000 3c818001 f9001408 d65f03c0"
    # Buggy draft: `stur q0, [x0, #16]` (`3c810000`) instead of `stur q0, [x0, #8]` (`3c808000`)
    buggy_hex = opt_hex.replace("3c808000", "3c810000")
    res = cegis_synthesize_mem64(
        words_to_raw(opt_hex),
        words_to_raw(buggy_hex),
        in_rw=True,
        x2_is_buf=True,
        require_ct=True,
        max_rounds=2,
    )
    assert res.proved is True, res.to_dict()
    assert res.ct_static_ok is True


def test_pluggable_neural_proposer_receives_z3_counterexample_and_patches() -> None:
    # Reference: `ct_verify16` NEON (`3dc00000 3dc00021 6e211c00 6eb0a800 1e260008 7100011f 1a9f17e0 d65f03c0`)
    opt_hex = "3dc00000 3dc00021 6e211c00 6eb0a800 1e260008 7100011f 1a9f17e0 d65f03c0"
    # Corrupt BOTH `eor` -> `and` (`4e211c00`) AND `cset w0, ne` -> `cset w0, eq` (`1a9f07e0`)
    # so single-step deterministic Stage 1 cannot fix both at once, testing the neural proposer!
    buggy_hex = "3dc00000 3dc00021 4e211c00 6eb0a800 1e260008 7100011f 1a9f07e0 d65f03c0"
    seen_prompts: list[str] = []

    def mock_neural(prompt: str, round_idx: int, n_samples: int) -> list[str]:
        seen_prompts.append(prompt)
        if round_idx == 1:
            # First round: fix only `cset` (still wrong -> triggers Z3 SAT round 2!)
            return ["PATCH 6 7\n1a9f17e0\nEND"]
        # Second round: emit full surgical fix across [2, 7)
        return ["PATCH 2 7\n6e211c00 6eb0a800 1e260008 7100011f 1a9f17e0\nEND"]

    res = cegis_synthesize_mem64(
        words_to_raw(opt_hex),
        words_to_raw(buggy_hex),
        in_rw=False,
        require_ct=True,
        max_rounds=3,
        max_deterministic_cands=0,
        neural_proposer=mock_neural,
    )
    assert res.proved is True, res.to_dict()
    assert res.status == "proved_mem64_cegis_neural"
    assert res.repair_source.startswith("neural_round")
    assert len(seen_prompts) >= 1
    assert "OBSERVATION 1 (Z3 SAT" in seen_prompts[0]


def test_build_cegis_training_rows_and_cli() -> None:
    rows = build_cegis_training_rows(
        [
            {
                "name": "xar32",
                "abi": "neon128",
                "baseline_words": "ce818000 d65f03c0",
                "target_words": "ce818000 d65f03c0",
            },
            {
                "name": "u256_add",
                "abi": "mem64",
                "in_rw": True,
                "x2_is_buf": True,
                "baseline_words": (
                    "a9402428 a9402c4a ab0a0108 ba0b0129 a9002408 "
                    "a9412428 a9412c4a ba0a0108 ba0b0129 a9012408 9a9f37e0 d65f03c0"
                ),
                "target_words": (
                    "a9402428 a9402c4a ab0a0108 ba0b0129 a9002408 "
                    "a9412428 a9412c4a ba0a0108 ba0b0129 a9012408 9a9f37e0 d65f03c0"
                ),
            },
        ],
        mutations_per_kernel=2,
    )
    assert len(rows) >= 3
    for r in rows:
        assert r["messages"][0]["role"] == "system"
        assert "OBSERVATION 1 (Z3 SAT" in r["messages"][1]["content"]
        assert r["target_patch"].startswith("PATCH ")

    # CLI smoke test (`./anc cegis-neon --abi neon ... --json`)
    r_cli = subprocess.run(
        [
            str(ROOT / "anc"),
            "cegis-neon",
            "--abi",
            "neon",
            "--baseline-words",
            "ce818000 d65f03c0",
            "--draft-words",
            "ce817c00 d65f03c0",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    payload = json.loads(r_cli.stdout)
    assert payload["verified"] is True
    assert payload["repaired_words_hex"] == "ce818000 d65f03c0"
