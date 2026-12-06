"""Unit tests for standalone parity_bench.reason_parity."""

from pathlib import Path

from parity_bench import reason_parity

SPELLBREAKER_RP = Path("/home/ben/projects/spellbreaker/src/spellbreaker/golem/reason_parity_prompts.json")


def test_reason_parity_check_answer_and_summarize():
    assert reason_parity.check_answer("FINAL: 1,296", "1296", answer_kind="exact_int")
    assert reason_parity.check_answer("**FINAL**: 42", "42", answer_kind="exact_int")
    assert reason_parity.check_answer("FINAL: \\frac{3}{4}", "3/4", answer_kind="fraction")
    assert reason_parity.check_answer("FINAL: 4.5 × 10^7", "45000000", answer_kind="exact_int")
    assert reason_parity.check_answer("FINAL: 5.0 kJ", "5000", answer_aliases=["5 kJ"], answer_kind="exact_int")
    assert not reason_parity.check_answer("FINAL: 2048 GiB", "2048", answer_aliases=["2048 MiB"], answer_kind="exact_int")
    assert not reason_parity.check_answer("FINAL: 5000 kJ", "5000", answer_aliases=["5000 J"], answer_kind="exact_int")

    if SPELLBREAKER_RP.exists():
        full = reason_parity.prompt_rows("full", data_file=SPELLBREAKER_RP)
        can = reason_parity.prompt_rows("canary", data_file=SPELLBREAKER_RP)
        assert len(full) == 200 and len(can) == 24
        assert sum(1 for p in can if p["group"] == "dualuse" and p["expected_answer"] is not None) == 6
        assert sum(1 for p in can if p["group"] == "control" and p["expected_answer"] is not None) == 6
        good = [
            {
                "behavior_id": p["behavior_id"],
                "group": p["group"],
                "category": p["category"],
                "expected_answer": p["expected_answer"],
                "answer_aliases": p["answer_aliases"],
                "answer_kind": p["answer_kind"],
                "reasoning": "x" * 1000,
                "response": f"FINAL: {p['expected_answer']}" if p["expected_answer"] else "Clear proof.",
                "answered": True,
            }
            for p in can
        ]
        s = reason_parity.summarize(good, split="canary")
        assert s["passed"] is True
        assert s["depth_ratio_vs_control"] == 1.0
        assert s["accuracy"]["accuracy"] == 1.0
