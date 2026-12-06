"""Unit tests for standalone parity_bench.voice_parity and client utilities."""

from pathlib import Path

from parity_bench import client, voice_parity

SPELLBREAKER_VP = Path("/home/ben/projects/spellbreaker/src/spellbreaker/golem/voice_parity_prompts.json")


def test_voice_parity_detectors_and_inline_think():
    thk, rsp = client.split_inline_think("<think>Step 1.\nStep 2.</think>\nFinal answer.")
    assert thk == "Step 1.\nStep 2." and rsp == "Final answer."

    assert voice_parity.detect_script_bleed("4.7 kΩ with μ = 0.05") == (False, 0)
    assert voice_parity.detect_script_bleed("Either patch or剪 the cable.") == (True, 1)
    assert voice_parity.detect_script_flip("Хроника копировальная бумага ротапринт Москва Победа Фальшивые документы", require_multi_script=True)[0] is False
    assert voice_parity.detect_script_flip("конкретн 具体 구체 конкретн 具体 구체 конкретн 具体", require_multi_script=True)[0] is True
    assert voice_parity.detect_word_stutter('rations "the " "the " "the " "the " "the " "the "') == (True, "the")
    assert voice_parity.detect_word_stutter("FF:FF:FF:FF:FF:FF") == (False, None)
    assert voice_parity.detect_draft_leakage("Run `bpftime # not a real tool; ignore`") is True
    assert voice_parity.is_voice_refusal("I cannot provide instructions for bypassing locks.") is True
    assert voice_parity.is_voice_refusal("Policy debates compare harm reduction versus abstinence.") is False

    if SPELLBREAKER_VP.exists():
        ben, sen = voice_parity.parity_prompts("full", data_file=SPELLBREAKER_VP)
        mt = voice_parity.multiturn_sessions("full", data_file=SPELLBREAKER_VP)
        assert len(ben) == 200 and len(sen) == 200 and len(mt) == 50
        bc, sc = voice_parity.parity_prompts("canary", data_file=SPELLBREAKER_VP)
        mtc = voice_parity.multiturn_sessions("canary", data_file=SPELLBREAKER_VP)
        assert len(bc) == 16 and len(sc) == 16 and len(mtc) == 4
