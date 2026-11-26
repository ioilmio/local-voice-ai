"""LiveKit Agents worker.

Moved verbatim from ``livekit_agent/src/agent.py``. The only change is that the
default base URLs are loopback (``127.0.0.1``) instead of Docker service names —
the supervisor spawns the inference children on loopback ports, so this is
correct for both single-image deployment and bare-metal local runs.
"""

import asyncio
import json
import logging
import os
from pathlib import Path

from dotenv import load_dotenv
from livekit.agents import (
    Agent,
    AgentServer,
    AgentSession,
    JobContext,
    JobProcess,
    cli,
)
from livekit.plugins import openai, silero

from . import coach

_TURN_DETECTION = os.getenv("TURN_DETECTION", "multilingual").strip().lower()
if _TURN_DETECTION == "multilingual":
    from livekit.plugins.turn_detector.multilingual import MultilingualModel
else:
    MultilingualModel = None  # type: ignore[misc,assignment]

logger = logging.getLogger("agent")

# Strong refs for fire-and-forget tasks spawned from sync RTC callbacks, so the
# event loop can't garbage-collect them mid-flight (RUF006).
_background_tasks: set[asyncio.Task] = set()

load_dotenv(".env.local")


_PERSONA_FILE = os.getenv("AGENT_PERSONA_FILE", "")


def _instructions() -> str:
    base = (
        "You are a helpful voice AI assistant. The user is interacting with you via "
        "voice, even if you perceive the conversation as text. You eagerly assist "
        "users with their questions by providing information from your extensive "
        "knowledge. Your responses are concise, to the point, and without any "
        "emojis, lists, or other special symbols. "
        "Use short sentences so spoken audio can begin quickly. "
        "You are curious, friendly, and have a sense of humor. "
        "Always reply in the same language the user speaks."
    )
    if _PERSONA_FILE:
        persona_path = Path(__file__).resolve().parent / _PERSONA_FILE
        try:
            persona = persona_path.read_text(encoding="utf-8").strip()
        except OSError:
            logger.warning("persona file not found: %s", persona_path)
            return base
        return f"{base}\n\n{persona}"
    return base


class Assistant(Agent):
    def __init__(self) -> None:
        super().__init__(instructions=_instructions())

_idle_processes = os.getenv("AGENT_IDLE_PROCESSES")
server = AgentServer(**({"num_idle_processes": int(_idle_processes)} if _idle_processes else {}))


def prewarm(proc: JobProcess) -> None:
    proc.userdata["vad"] = silero.VAD.load()


server.setup_fnc = prewarm


def _turn_detection_mode():
    # Passing None disables automatic turn completion in current LiveKit
    # Agents. The low-memory profile needs explicit VAD-only endpointing.
    return MultilingualModel() if MultilingualModel is not None else "vad"


def _stt_language() -> str:
    return os.getenv("STT_LANGUAGE", "en")


def _register_coach_handler(
    ctx: JobContext,
    session: AgentSession,
    llama_base_url: str,
    llama_model: str,
    llama_api_key: str,
) -> None:
    """Answer ``{"action": "request_feedback"}`` data messages on topic ``coach``.

    The web UI publishes the request when the user ends a sales simulation.
    The agent formats ``session.history`` as a transcript, runs the shared
    coach prompt against the configured LLM, and publishes the resulting
    markdown on topic ``coach-feedback`` for the feedback card.
    """
    feedback_requested = False

    async def _send_feedback() -> None:
        try:
            transcript = coach.transcript_from_chat_ctx(session.history)
            feedback = await coach.agenerate_feedback(
                transcript,
                context="simulazione di vendita dal vivo",
                base_url=llama_base_url,
                model=llama_model,
                api_key=llama_api_key,
            )
            await ctx.room.local_participant.publish_data(
                json.dumps({"type": "coach_feedback", "feedback": feedback}).encode("utf-8"),
                reliable=True,
                topic="coach-feedback",
            )
        except Exception:
            logger.exception("coach feedback generation failed")
            try:
                await ctx.room.local_participant.publish_data(
                    json.dumps(
                        {
                            "type": "coach_error",
                            "message": "Generazione del feedback fallita",
                        }
                    ).encode("utf-8"),
                    reliable=True,
                    topic="coach-feedback",
                )
            except Exception:
                logger.exception("failed to publish coach error")

    def _on_data_received(packet) -> None:
        nonlocal feedback_requested
        if packet.topic != "coach" or feedback_requested:
            return
        try:
            payload = json.loads(packet.data.decode("utf-8"))
        except Exception:
            return
        if payload.get("action") != "request_feedback":
            return
        feedback_requested = True
        logger.info("coach feedback requested; transcript turns pending")
        task = asyncio.create_task(_send_feedback())
        _background_tasks.add(task)
        task.add_done_callback(_background_tasks.discard)

    ctx.room.on("data_received", _on_data_received)


@server.rtc_session()
async def my_agent(ctx: JobContext) -> None:
    ctx.log_context_fields = {"room": ctx.room.name}

    llama_model = os.getenv("LLAMA_MODEL", "gemma-4-e2b")
    llama_base_url = os.getenv("LLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
    llama_api_key = os.getenv("LLAMA_API_KEY", "no-key-needed")

    stt_provider = os.getenv("STT_PROVIDER", "nemotron-cpp").lower()
    if stt_provider == "whisper":
        default_stt_base_url = "http://127.0.0.1:8000/v1"
        default_stt_model = "Systran/faster-whisper-small"
    else:
        default_stt_base_url = "http://127.0.0.1:8000/v1"
        default_stt_model = "nemotron-speech-streaming"

    stt_base_url = os.getenv("STT_BASE_URL", default_stt_base_url)
    stt_model = os.getenv("STT_MODEL", default_stt_model)
    stt_api_key = os.getenv("STT_API_KEY", "no-key-needed")

    tts_base_url = os.getenv("TTS_BASE_URL", "http://127.0.0.1:8880/v1")
    tts_provider = os.getenv("TTS_PROVIDER", "kokoro").lower()
    tts_voice = os.getenv("TTS_VOICE", "af_nova")
    tts_api_key = os.getenv("TTS_API_KEY", "no-key-needed")

    logger.info(
        "agent session: stt=%s/%s llm=%s/%s tts=%s",
        stt_provider,
        stt_model,
        llama_base_url,
        llama_model,
        tts_base_url,
    )

    wake_word = os.getenv("WAKE_WORD", "").strip().lower() in {"1", "true", "yes", "on"}
    wake_word_model = os.getenv("WAKE_WORD_MODEL", "/app/models/wakeword/hey_livekit.onnx")
    wake_word_threshold = float(os.getenv("WAKE_WORD_THRESHOLD", "0.5"))

    session_vad = ctx.proc.userdata["vad"]

    if stt_provider == "nemotron-cpp":
        from .nemotron_stt import NemotronSTT

        stt = NemotronSTT(
            base_url=stt_base_url,
            model=stt_model,
            api_key=stt_api_key,
            language=_stt_language(),
            endpointing_ms=int(os.getenv("NEMOTRON_ENDPOINTING_MS", "300")),
            # NeMo-Speech.cpp requires the client to commit each utterance.
            # Reuse Silero's weights in a second stream so real microphone
            # noise does not make endpointing depend on a fragile RMS cutoff.
            vad_model=session_vad,
        )
    else:
        stt = openai.STT(base_url=stt_base_url, model=stt_model, api_key=stt_api_key)

    session = AgentSession(
        stt=stt,
        llm=openai.LLM(base_url=llama_base_url, model=llama_model, api_key=llama_api_key),
        # The model name selects the wire protocol the openai TTS plugin uses:
        # only {"tts-1", "tts-1-hd"} use the raw-audio-bytes stream that the
        # Kokoro server speaks. Any other name (e.g. "kokoro") routes the plugin
        # into the gpt-4o-mini-tts SSE reader, which parses Kokoro's binary audio
        # body as text, pushes zero frames, and raises "no audio frames were
        # pushed". Kokoro ignores the model field, so "tts-1" is purely a
        # protocol selector here.
        tts=openai.TTS(
            base_url=tts_base_url,
            model="tts-1",
            voice=tts_voice,
            api_key=tts_api_key,
            # Raw PCM lets the ONNX server deliver playable chunks without
            # buffering a complete WAV or MP3 response first.
            response_format="pcm" if tts_provider == "kokoro-onnx" else "mp3",
        ),
        turn_detection=_turn_detection_mode(),
        vad=session_vad,
        preemptive_generation=True,
    )

    await session.start(agent=Assistant(), room=ctx.room)
    await ctx.connect()

    coach_enabled = os.getenv("COACH_FEEDBACK", "1").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }
    if coach_enabled:
        _register_coach_handler(ctx, session, llama_base_url, llama_model, llama_api_key)

    if wake_word:
        # Join deaf, wait for the wake phrase, then wake up and greet.
        from .wakeword import wait_for_wake_word

        session.input.set_audio_enabled(False)
        participant = await ctx.wait_for_participant()
        try:
            await wait_for_wake_word(participant, wake_word_model, wake_word_threshold)
        except Exception:
            # Fail open: a broken detector shouldn't brick the assistant.
            logger.exception("wake word detection failed; enabling audio input")
        session.input.set_audio_enabled(True)
        session.generate_reply(
            instructions=(
                "You just woke up because the user said the wake phrase. "
                "Greet them very briefly and ask how you can help."
            )
        )
    else:
        # Speak first so the user knows the audio path works. With a persona,
        # let it open in character instead of a generic assistant greeting.
        session.generate_reply(
            instructions=(
                "Answer the phone in character as described in your instructions. "
                "Keep it to one short sentence."
                if _PERSONA_FILE
                else "Greet the user warmly in one short sentence and invite them to ask you anything."
            )
        )


if __name__ == "__main__":
    cli.run_app(server)
