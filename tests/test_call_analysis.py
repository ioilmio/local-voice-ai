"""Recorded-call analysis: merge, formatting, file discovery."""

from __future__ import annotations

from pathlib import Path

from local_voice_ai.call_analysis import (
    SpeakerTurn,
    WhisperSegment,
    _fmt_timestamp,
    format_transcript,
    iter_audio_files,
    merge_turns,
)


def _wseg(start: float, end: float, text: str) -> WhisperSegment:
    return WhisperSegment(start=start, end=end, text=text)


def _sturn(start: float, end: float, speaker: str) -> SpeakerTurn:
    return SpeakerTurn(start=start, end=end, speaker=speaker)


def test_merge_turns_assigns_dominant_speaker() -> None:
    segments = [_wseg(0.0, 4.0, "pronto?"), _wseg(4.5, 9.0, "sono salvatore")]
    speakers = [_sturn(0.0, 4.2, "SPEAKER_00"), _sturn(4.2, 10.0, "SPEAKER_01")]
    turns = merge_turns(segments, speakers)
    assert [(t.speaker, t.text) for t in turns] == [
        ("SPEAKER_00", "pronto?"),
        ("SPEAKER_01", "sono salvatore"),
    ]


def test_merge_turns_groups_consecutive_same_speaker() -> None:
    segments = [
        _wseg(0.0, 2.0, "buongiorno"),
        _wseg(2.5, 4.0, "parlo con il titolare?"),
        _wseg(5.0, 7.0, "sì sono io"),
    ]
    speakers = [_sturn(0.0, 4.5, "SPEAKER_00"), _sturn(4.5, 8.0, "SPEAKER_01")]
    turns = merge_turns(segments, speakers)
    assert len(turns) == 2
    assert turns[0].speaker == "SPEAKER_00"
    assert turns[0].text == "buongiorno parlo con il titolare?"
    assert turns[0].end == 4.0


def test_merge_turns_carries_speaker_when_no_overlap() -> None:
    segments = [_wseg(0.0, 1.0, "ciao"), _wseg(50.0, 51.0, "ancora io")]
    speakers = [_sturn(0.0, 2.0, "SPEAKER_00")]
    turns = merge_turns(segments, speakers)
    assert all(t.speaker == "SPEAKER_00" for t in turns)


def test_merge_turns_empty_speakers_uses_fallback() -> None:
    turns = merge_turns([_wseg(0.0, 1.0, "solo testo")], [])
    assert turns[0].speaker == "SPEAKER_??"


def test_format_transcript_labels_seller() -> None:
    from local_voice_ai.call_analysis import CallTurn

    turns = [
        CallTurn(start=0.0, end=2.0, speaker="SPEAKER_00", text="pronto"),
        CallTurn(start=65.0, end=70.0, speaker="SPEAKER_01", text="chi è"),
    ]
    transcript = format_transcript(turns, seller="SPEAKER_00")
    assert transcript == "[00:00] Venditore: pronto\n[01:05] Cliente: chi è"


def test_fmt_timestamp_hours() -> None:
    assert _fmt_timestamp(3725) == "1:02:05"
    assert _fmt_timestamp(65) == "01:05"


def test_iter_audio_files_filters_and_sorts(tmp_path: Path) -> None:
    (tmp_path / "b.mp3").write_bytes(b"x")
    (tmp_path / "a.wav").write_bytes(b"x")
    (tmp_path / "notes.txt").write_text("no")
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "c.mp3").write_bytes(b"x")

    files = iter_audio_files([str(tmp_path)])
    assert [p.name for p in files] == ["a.wav", "b.mp3"]

    nested = iter_audio_files([str(tmp_path / "a.wav"), str(tmp_path / "missing.mp3")])
    assert [p.name for p in nested] == ["a.wav"]
