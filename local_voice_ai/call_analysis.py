"""Batch analysis of recorded sales calls.

Pipeline per audio file (mp3/wav/m4a/ogg/flac):
  1. faster-whisper transcription (Italian)
  2. ffmpeg → 16 kHz mono WAV, then pyannote speaker diarization
  3. merge the two timelines into speaker-labelled turns
  4. LLM identifies which speaker is the salesperson
  5. shared coach prompt → ``<name>.feedback.md`` report

Usage::

    python -m local_voice_ai.call_analysis calls/ --out feedback/

Heavy deps (faster-whisper, pyannote.audio, torch) live behind the ``analysis``
extra: ``uv sync --extra ml --extra analysis``. ``HF_TOKEN`` must point at a
Hugging Face token that accepted the pyannote model terms.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from . import coach

logger = logging.getLogger("call_analysis")

_AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac", ".opus", ".aac", ".wma"}


@dataclass(frozen=True)
class WhisperSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class SpeakerTurn:
    start: float
    end: float
    speaker: str


@dataclass
class CallTurn:
    start: float
    end: float
    speaker: str
    text: str


def iter_audio_files(paths: list[str]) -> list[Path]:
    """Expand files/dirs into a sorted list of supported audio files."""
    files: list[Path] = []
    for raw in paths:
        path = Path(raw).expanduser()
        if path.is_dir():
            files.extend(
                p for p in sorted(path.iterdir()) if p.suffix.lower() in _AUDIO_EXTENSIONS
            )
        elif path.is_file():
            files.append(path)
        else:
            logger.warning("skipping missing path: %s", path)
    return files


def _default_device() -> str:
    try:
        import ctranslate2  # type: ignore[import-not-found]

        return "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    except Exception:
        return "cpu"


def transcribe(
    audio_path: Path,
    *,
    model_name: str,
    device: str,
    language: str,
) -> list[WhisperSegment]:
    """Transcribe with faster-whisper; returns timestamped segments."""
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    compute_type = "float16" if device == "cuda" else "int8"
    logger.info("loading whisper model %s (device=%s)", model_name, device)
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    segments, _info = model.transcribe(
        str(audio_path), language=language, vad_filter=True
    )
    return [
        WhisperSegment(start=float(s.start), end=float(s.end), text=s.text.strip())
        for s in segments
        if s.text.strip()
    ]


def to_wav_16k(src: Path, dst_dir: Path) -> Path:
    """Convert to 16 kHz mono WAV for pyannote via ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError("ffmpeg is required for diarization prep (apt install ffmpeg)")
    dst = dst_dir / f"{src.stem}.16k.wav"
    subprocess.run(
        [ffmpeg, "-y", "-i", str(src), "-ac", "1", "-ar", "16000", str(dst)],
        check=True,
        capture_output=True,
    )
    return dst


def diarize(
    wav_path: Path,
    *,
    model_name: str,
    hf_token: str,
    device: str,
) -> list[SpeakerTurn]:
    """Speaker diarization with pyannote; returns speaker turns."""
    from pyannote.audio import Pipeline  # type: ignore[import-not-found]

    logger.info("loading diarization model %s", model_name)
    try:
        pipeline = Pipeline.from_pretrained(model_name, token=hf_token)
    except TypeError:
        pipeline = Pipeline.from_pretrained(model_name, use_auth_token=hf_token)

    if device == "cuda":
        try:
            import torch

            if torch.cuda.is_available():
                pipeline.to(torch.device("cuda"))
        except ImportError:
            pass

    diarization = pipeline(str(wav_path))
    return [
        SpeakerTurn(start=float(seg.start), end=float(seg.end), speaker=label)
        for seg, _track, label in diarization.itertracks(yield_label=True)
    ]


def _overlap(a_start: float, a_end: float, b_start: float, b_end: float) -> float:
    return max(0.0, min(a_end, b_end) - max(a_start, b_start))


def _speaker_for_segment(
    segment: WhisperSegment,
    speaker_turns: list[SpeakerTurn],
    fallback: str,
) -> str:
    """Pick the diarized speaker with maximum overlap for a whisper segment."""
    best_speaker, best_overlap = fallback, 0.0
    for turn in speaker_turns:
        overlap = _overlap(segment.start, segment.end, turn.start, turn.end)
        if overlap > best_overlap:
            best_speaker, best_overlap = turn.speaker, overlap
    return best_speaker


def merge_turns(
    segments: list[WhisperSegment],
    speaker_turns: list[SpeakerTurn],
) -> list[CallTurn]:
    """Assign each whisper segment a speaker and merge consecutive same-speaker runs."""
    turns: list[CallTurn] = []
    last_speaker = speaker_turns[0].speaker if speaker_turns else "SPEAKER_??"
    for segment in segments:
        speaker = _speaker_for_segment(segment, speaker_turns, last_speaker)
        last_speaker = speaker
        if turns and turns[-1].speaker == speaker:
            turns[-1].end = segment.end
            turns[-1].text = f"{turns[-1].text} {segment.text}".strip()
        else:
            turns.append(
                CallTurn(start=segment.start, end=segment.end, speaker=speaker, text=segment.text)
            )
    return turns


def _fmt_timestamp(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def format_transcript(turns: list[CallTurn], seller: str) -> str:
    """Render turns as ``[mm:ss] Venditore/Cliente: text`` lines."""
    lines = []
    for turn in turns:
        role = "Venditore" if turn.speaker == seller else "Cliente"
        lines.append(f"[{_fmt_timestamp(turn.start)}] {role}: {turn.text}")
    return "\n".join(lines)


def analyze_file(
    audio_path: Path,
    *,
    whisper_model: str,
    diarization_model: str,
    hf_token: str,
    device: str,
    language: str,
    llm_base_url: str,
    llm_model: str,
    llm_api_key: str,
) -> tuple[str, str, float]:
    """Full pipeline for one file; returns ``(transcript, feedback, duration_s)``."""
    segments = transcribe(
        audio_path, model_name=whisper_model, device=device, language=language
    )
    if not segments:
        raise RuntimeError("transcription produced no segments")

    with tempfile.TemporaryDirectory(prefix="call_analysis_") as tmp:
        wav = to_wav_16k(audio_path, Path(tmp))
        speaker_turns = diarize(
            wav, model_name=diarization_model, hf_token=hf_token, device=device
        )

    turns = merge_turns(segments, speaker_turns)
    labelled = [(turn.speaker, turn.text) for turn in turns]
    seller = coach.identify_seller(
        labelled, base_url=llm_base_url, model=llm_model, api_key=llm_api_key
    )
    transcript = format_transcript(turns, seller)
    feedback = coach.generate_feedback(
        transcript,
        context="chiamata telefonica reale registrata",
        base_url=llm_base_url,
        model=llm_model,
        api_key=llm_api_key,
    )
    duration = turns[-1].end if turns else 0.0
    return transcript, feedback, duration


def _report_markdown(
    audio_path: Path,
    transcript: str,
    feedback: str,
    *,
    duration: float,
    whisper_model: str,
    diarization_model: str,
) -> str:
    return (
        f"# Analisi chiamata: {audio_path.name}\n\n"
        f"- File: `{audio_path}`\n"
        f"- Durata: {_fmt_timestamp(duration)}\n"
        f"- STT: {whisper_model} · Diarizzazione: {diarization_model}\n\n"
        f"## Trascrizione\n\n{transcript}\n\n"
        f"## Feedback del coach\n\n{feedback}\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="local_voice_ai.call_analysis",
        description="Analyze recorded sales calls and produce coach feedback.",
    )
    parser.add_argument("paths", nargs="+", help="audio files or directories")
    parser.add_argument("--out", help="output directory (default: next to each file)")
    parser.add_argument(
        "--whisper-model",
        default=os.getenv(
            "CALL_WHISPER_MODEL", os.getenv("WHISPER_MODEL", "Systran/faster-whisper-large-v3")
        ),
    )
    parser.add_argument(
        "--diarization-model",
        default=os.getenv("DIARIZATION_MODEL", "pyannote/speaker-diarization-3.1"),
    )
    parser.add_argument("--language", default=os.getenv("CALL_LANGUAGE", "it"))
    parser.add_argument("--device", default=None, help="cpu|cuda (default: auto)")
    parser.add_argument("--log-level", default=os.getenv("LOG_LEVEL", "INFO"))
    args = parser.parse_args(argv)

    logging.basicConfig(level=args.log_level.upper(), format="%(levelname)s %(name)s: %(message)s")
    load_dotenv(".env.local", override=False)
    load_dotenv(".env", override=False)

    hf_token = os.getenv("HF_TOKEN", "")
    if not hf_token:
        logger.error("HF_TOKEN is required for pyannote diarization (see README)")
        return 2

    device = args.device or _default_device()
    llm_base_url = os.getenv("LLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
    llm_model = os.getenv("LLAMA_MODEL", "gemma-4-e2b")
    llm_api_key = os.getenv("LLAMA_API_KEY", "no-key-needed")

    files = iter_audio_files(args.paths)
    if not files:
        logger.error("no audio files found in: %s", " ".join(args.paths))
        return 2

    out_dir = Path(args.out).expanduser() if args.out else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)

    failures = 0
    for audio_path in files:
        logger.info("=== analyzing %s ===", audio_path)
        try:
            transcript, feedback, duration = analyze_file(
                audio_path,
                whisper_model=args.whisper_model,
                diarization_model=args.diarization_model,
                hf_token=hf_token,
                device=device,
                language=args.language,
                llm_base_url=llm_base_url,
                llm_model=llm_model,
                llm_api_key=llm_api_key,
            )
            report = _report_markdown(
                audio_path,
                transcript,
                feedback,
                duration=duration,
                whisper_model=args.whisper_model,
                diarization_model=args.diarization_model,
            )
            target_dir = out_dir or audio_path.parent
            report_path = target_dir / f"{audio_path.stem}.feedback.md"
            report_path.write_text(report, encoding="utf-8")
            logger.info("feedback written to %s", report_path)
        except Exception:
            failures += 1
            logger.exception("analysis failed for %s", audio_path)

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
