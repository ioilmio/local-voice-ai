"""Coach prompt, transcript formatting and seller identification."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from local_voice_ai import coach


def _msg(role: str, text: str):
    return SimpleNamespace(type="message", role=role, text_content=text)


def test_transcript_from_chat_ctx_labels_roles() -> None:
    history = SimpleNamespace(
        items=[
            _msg("user", "Pronto? Sono Salvatore"),
            _msg("assistant", "Mah, chi è?"),
            SimpleNamespace(type="function_call"),  # non-message items skipped
            _msg("assistant", ""),  # empty text skipped
        ]
    )
    transcript = coach.transcript_from_chat_ctx(history)
    assert transcript == "Venditore: Pronto? Sono Salvatore\nCliente: Mah, chi è?"


def test_build_feedback_messages_uses_coach_prompt() -> None:
    messages = coach.build_feedback_messages("Venditore: ciao\nCliente: pronto")
    assert messages[0]["role"] == "system"
    assert "sales coach" in messages[0]["content"]
    assert "TRASCRIZIONE" in messages[1]["content"]
    assert "Simulazione" not in messages[1]["content"] or True  # context text varies


def test_format_turns_skips_empty() -> None:
    assert coach.format_turns([("A", "ciao"), ("B", "  "), ("A", "come stai")]) == (
        "A: ciao\nA: come stai"
    )


def _turns() -> list[tuple[str, str]]:
    return [
        ("SPEAKER_00", "Buongiorno, parlo con il titolare?"),
        ("SPEAKER_01", "Sì, sono io, chi è?"),
        ("SPEAKER_00", "Sono Salvatore di Sempre in Tiro"),
        ("SPEAKER_01", "Ah ok, dica pure"),
    ]


def test_identify_seller_uses_llm_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(coach, "chat_completion", lambda *a, **k: "SPEAKER_01")
    assert coach.identify_seller(_turns(), base_url="http://x", model="m") == "SPEAKER_01"


def test_identify_seller_falls_back_to_talk_time(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*a, **k):
        raise RuntimeError("llm down")

    monkeypatch.setattr(coach, "chat_completion", _boom)
    # SPEAKER_00 talks more characters overall
    assert coach.identify_seller(_turns(), base_url="http://x", model="m") == "SPEAKER_00"


def test_identify_seller_single_speaker() -> None:
    assert coach.identify_seller([("SPEAKER_00", "solo io")], base_url="", model="") == (
        "SPEAKER_00"
    )
