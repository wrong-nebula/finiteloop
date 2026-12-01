"""Tests for opt-in System One DecisionClient (`liquid/d1.3-ultra`),
ARM64 binary triage router (`anc_opt/triage_router.py`), and
spec/paraphrase/DPO QA filter (`pipeline/qa_filter_decisions.py`).
"""

from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from anc_opt.triage_router import triage_object_files
from mlx_compiler.decision_client import (
    DEFAULT_DECISION_MODEL,
    HeuristicDecisionClient,
    OpenRouterDecisionClient,
    UsageTotals,
    choice_question,
    noul_question,
    parse_choice,
    parse_noul,
    parse_score,
    score_question,
)
from pipeline.qa_filter_decisions import format_dpo_qa_state, qa_filter_rows

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "studio" / "public" / "samples"
DPO_VAL_PATH = ROOT / "data" / "verified_brevity_dpo_val.jsonl"


class _FakeHTTPResponse:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._body = json.dumps(payload).encode("utf-8")

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        return False


class _StubDecisionClient:
    def __init__(self, resp_fn: Any, *, model: str = "liquid/d1.3-ultra") -> None:
        self.model = model
        self.backend = "openrouter"
        self.usage = UsageTotals()
        self._resp_fn = resp_fn

    def decide(self, state: Any, questions: dict[str, dict[str, Any]]) -> dict[str, Any]:
        resp = self._resp_fn(state, questions)
        self.usage.record(resp)
        return resp


def test_openrouter_decision_client_payload_and_budget_cap() -> None:
    captured: list[dict[str, Any]] = []

    def fake_urlopen(req: Any, timeout: float = 30.0) -> _FakeHTTPResponse:
        assert req.full_url == "https://openrouter.ai/api/alpha/decisions"
        assert req.get_header("Authorization") == "Bearer test-key"
        body = json.loads(req.data.decode("utf-8"))
        captured.append(body)
        return _FakeHTTPResponse(
            {
                "id": "dec_1",
                "model": DEFAULT_DECISION_MODEL,
                "answers": {
                    "q_noul": {"type": "noul", "noul": 0.91, "confidence": 0.91},
                    "q_choice": {
                        "type": "choice",
                        "choice": "feat_sha3_keccak",
                        "probabilities": {"feat_sha3_keccak": 0.85, "none": 0.15},
                        "confidence": 0.85,
                    },
                    "q_score": {"type": "score", "score": 2.7, "probabilities": {}, "confidence": 0.8},
                },
                "usage": {"input_tokens": 500, "output_tokens": 0, "cost": 0.002},
            }
        )

    client = OpenRouterDecisionClient(api_key="test-key", max_usd=0.0015)
    questions = {
        "q_noul": noul_question("Is this crypto?"),
        "q_choice": choice_question("Pick family", {"feat_sha3_keccak": "sha3", "none": "none"}),
        "q_score": score_question("Rate priority", ["low", "mid", "high"]),
    }

    with patch("urllib.request.urlopen", side_effect=fake_urlopen):
        resp = client.decide("symbol: _keccak_round", questions)

    assert len(captured) == 1
    assert captured[0]["model"] == DEFAULT_DECISION_MODEL
    assert captured[0]["state"] == "symbol: _keccak_round"
    assert set(captured[0]["questions"].keys()) == {"q_noul", "q_choice", "q_score"}
    assert client.usage.input_tokens == 500
    assert client.usage.output_tokens == 0

    p, conf, ok = parse_noul(resp, "q_noul")
    assert ok and p == pytest.approx(0.91) and conf == pytest.approx(0.91)
    ch, probs, ch_conf, ch_ok = parse_choice(resp, "q_choice", allowed=("feat_sha3_keccak", "none"))
    assert ch_ok and ch == "feat_sha3_keccak" and probs["feat_sha3_keccak"] == pytest.approx(0.85) and ch_conf == pytest.approx(0.85)
    sc, _, sc_conf, sc_ok = parse_score(resp, "q_score")
    assert sc_ok and sc == pytest.approx(2.7) and sc_conf == pytest.approx(0.8)

    # Budget cap is enforced before making a second network call
    with pytest.raises(RuntimeError, match="budget cap"):
        client.decide("second", questions)


def test_openrouter_decision_client_retry_and_refusal_failclosed() -> None:
    attempts = {"n": 0}

    def flaky_urlopen(req: Any, timeout: float = 30.0) -> _FakeHTTPResponse:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise urllib.error.HTTPError(
                req.full_url, 429, "rate limited", hdrs=None, fp=io.BytesIO(b"rate limit")
            )
        return _FakeHTTPResponse(
            {
                "id": "dec_refusal",
                "model": DEFAULT_DECISION_MODEL,
                "answers": {
                    "q_noul": {"type": "refusal", "reason": "insufficient_context"},
                },
                "usage": {"input_tokens": 100, "output_tokens": 0, "cost": 0.00001},
            }
        )

    client = OpenRouterDecisionClient(api_key="test-key", max_retries=2)
    with patch("urllib.request.urlopen", side_effect=flaky_urlopen), patch("time.sleep", return_value=None):
        resp = client.decide("state", {"q_noul": noul_question("check")})

    assert attempts["n"] == 2
    assert client.usage.refusals == 1
    p, conf, ok = parse_noul(resp, "q_noul")
    assert not ok and p is None and conf is None


def test_triage_router_real_macho_and_elf64_objects() -> None:
    objs = [
        SAMPLES_DIR / "monocypher_O2.o",
        SAMPLES_DIR / "monocypher_linux_arm64_O2.o",
        SAMPLES_DIR / "secp256k1_O2.o",
        SAMPLES_DIR / "tweetnacl_O2.o",
    ]
    for p in objs:
        assert p.exists(), f"Missing sample object: {p}"

    client = HeuristicDecisionClient()
    report = triage_object_files(objs, client)

    assert report["schema"] == "finiteloop-triage-router-v1"
    assert report["files_scanned"] == 4
    assert report["total_symbols"] >= 20
    assert report["escalated_symbols"] > 0
    assert report["deprioritized_symbols"] > 0
    assert report["failclosed_refusals"] == 0

    fams = report["family_histogram"]
    for expected_fam in ("neon_simd_memcmp", "feat_sha3_keccak", "carry_chain_bignum", "ct_branchless_cmov", "none"):
        assert fams.get(expected_fam, 0) > 0, f"Expected family {expected_fam!r} in histogram: {fams}"

    by_name = {row["symbol"]: row for row in report["symbols"]}
    # Real crypto symbols from both Mach-O and ELF64 should be parsed and escalated
    assert any("fe_cswap" in name for name in by_name)
    assert any("crypto_verify_32" in name for name in by_name)
    for name, row in by_name.items():
        if "crypto_verify_32" in name:
            assert row["escalate"] is True
            assert row["decisions"]["opt_family"] == "neon_simd_memcmp"
        if name == "_crypto_blake2b":
            assert row["escalate"] is False
            assert row["decisions"]["opt_family"] == "none"


def test_triage_router_refusal_fails_closed_to_escalate() -> None:
    stub = _StubDecisionClient(
        lambda state, qs: {
            "id": "stub",
            "answers": {k: {"type": "refusal"} for k in qs},
            "usage": {"input_tokens": 50, "output_tokens": 0, "cost": 0.0},
        }
    )
    report = triage_object_files([SAMPLES_DIR / "secp256k1_O2.o"], stub, max_symbols=2)
    assert report["total_symbols"] == 2
    assert report["failclosed_refusals"] == 2
    assert report["escalated_symbols"] == 2
    assert all(r["decision_status"] == "refusal_failclosed" for r in report["symbols"])
    assert all(r["recommended_action"] == "manual_or_formal_review_refusal_failclosed" for r in report["symbols"])


def test_qa_filter_decisions_spec_and_dpo_modes() -> None:
    client = HeuristicDecisionClient()

    # 1) Spec/paraphrase mode: crisp row passes, vague & duplicate rows rejected
    spec_rows = [
        {
            "id": "good_1",
            "symbol": "_add_u32_zeroext",
            "seen_prompt": "Compute the 32-bit unsigned sum of w0 and w1, returning the zero-extended uint32_t result in x0.",
            "paraphrase_prompts": [
                "Add the lower 32 bits of the first two arguments modulo 2^32 and zero-extend into 64-bit x0.",
                "Return (uint64_t)(uint32_t)(x0 + x1) using 32-bit modular addition.",
            ],
            "c_body": "return (uint32_t)x0 + (uint32_t)x1;",
            "arm64_asm": "add w0, w0, w1\nret",
        },
        {
            "id": "bad_vague",
            "symbol": "_mystery",
            "seen_prompt": "do stuff etc.",
            "paraphrase_prompts": ["do stuff etc."],
            "c_body": "return (uint32_t)(x0 ^ x1);",
            "arm64_asm": "eor w0, w0, w1\nret",
        },
        {
            "id": "bad_w0_omitted",
            "symbol": "_trunc_w0",
            "seen_prompt": "Return the xor of the two arguments.",
            "paraphrase_prompts": [
                "Return the xor of the two arguments!",
            ],
            "c_body": "return (uint32_t)(x0 ^ x1);",
            "arm64_asm": "eor w0, w0, w1\nret",
        },
    ]
    kept, rejected, rep = qa_filter_rows(spec_rows, client, mode="spec")
    assert rep["mode"] == "spec"
    assert [r["id"] for r in kept] == ["good_1"]
    assert {r["id"] for r in rejected} == {"bad_vague", "bad_w0_omitted"}

    # 2) Real verified DPO validation file + hard z3_proved_both invariant
    dpo_rows = [json.loads(ln) for ln in DPO_VAL_PATH.read_text().splitlines() if ln.strip()][:8]
    assert len(dpo_rows) >= 4
    tampered = dict(dpo_rows[0])
    tampered["id"] = "tampered_no_z3"
    tampered["z3_proved_both"] = False
    dpo_kept, dpo_rej, dpo_rep = qa_filter_rows(dpo_rows + [tampered], client, mode="dpo")
    assert dpo_rep["mode"] == "dpo"
    assert len(dpo_kept) == len(dpo_rows)
    assert [r["id"] for r in dpo_rej] == ["tampered_no_z3"]
    assert "z3_proved_both_false" in dpo_rej[0]["decision_qa"]["reject_reasons"]

    # 3) Long (>1600 char) lifted-C prompts must not be truncated mid-expression,
    # and CT-hardening pairs (`chosen_ct=True, rejected_ct=False, bytes_saved < 0`) must pass.
    long_tail = "RETURN_SENTINEL_END_OF_LIFTED_C"
    ct_long_row = {
        "id": "ct_long_1",
        "symbol": "_ct_unrolled",
        "task": "superopt",
        "pair_kind": "model_over_clang_o2",
        "z3_proved_both": True,
        "bytes_saved": -44,
        "chosen_bytes": 100,
        "rejected_bytes": 56,
        "chosen_ct": True,
        "rejected_ct": False,
        "prompt": [{"role": "user", "content": ("r[8] = r[0] ^ r[1];\n" * 150) + long_tail}],
        "chosen": "d2800000 d65f03c0",
        "rejected": "d2800000 d65f03c0",
    }
    dpo_state = format_dpo_qa_state(ct_long_row)
    assert long_tail in dpo_state
    assert "[preview truncated]" not in dpo_state
    ct_kept, ct_rej, _ = qa_filter_rows([ct_long_row], client, mode="dpo")
    assert len(ct_kept) == 1 and ct_rej == []

    # 4) Refusal on spec QA fails CLOSED (row is rejected, never silently kept)
    refusal_stub = _StubDecisionClient(
        lambda state, qs: {
            "id": "ref",
            "answers": {k: {"type": "refusal"} for k in qs},
            "usage": {"input_tokens": 40, "output_tokens": 0, "cost": 0.0},
        }
    )
    k_ref, r_ref, _ = qa_filter_rows([spec_rows[0]], refusal_stub, mode="spec")
    assert k_ref == []
    assert len(r_ref) == 1
    assert "decision_refusal_or_malformed" in r_ref[0]["decision_qa"]["reject_reasons"]
