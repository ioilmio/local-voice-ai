"""Shared sales-coach feedback: prompt loading, transcript formatting, LLM call.

Used by both feedback paths:
  - ``call_analysis`` (batch MP3 → diarized transcript → feedback file)
  - ``agent`` (live simulation → session history → feedback over data channel)

The coach prompt lives in ``coach_sales_it.txt`` next to this module; override
with ``COACH_PROMPT_FILE``. The LLM endpoint reuses the ``LLAMA_*`` env vars so
it targets whatever backend the stack is already configured for (Ollama,
llama.cpp, …).
"""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import httpx

logger = logging.getLogger("coach")

_SELLER_NAME = "Salvatore"
_SELLER_COMPANY = "Sempre in Tiro"


def load_coach_prompt() -> str:
    """Read the coach system prompt, resolved relative to this package."""
    prompt_file = os.getenv("COACH_PROMPT_FILE", "coach_sales_it.txt")
    path = Path(__file__).resolve().parent / prompt_file
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        logger.warning("coach prompt file not found: %s", path)
        return ""


def transcript_from_chat_ctx(history: Any) -> str:
    """Format a LiveKit ``ChatContext`` as a labelled transcript.

    In the sales simulation the human user is the salesperson ("user" role) and
    the agent plays the customer ("assistant" role).
    """
    lines: list[str] = []
    for item in getattr(history, "items", []) or []:
        if getattr(item, "type", None) != "message":
            continue
        role = getattr(item, "role", "")
        text = (getattr(item, "text_content", "") or "").strip()
        if not text:
            continue
        speaker = "Venditore" if role == "user" else "Cliente" if role == "assistant" else role
        lines.append(f"{speaker}: {text}")
    return "\n".join(lines)


def format_turns(turns: Iterable[tuple[str, str]]) -> str:
    """Format ``(speaker_label, text)`` pairs as transcript lines."""
    return "\n".join(f"{speaker}: {text.strip()}" for speaker, text in turns if text.strip())


def build_feedback_messages(
    transcript: str,
    *,
    context: str = "simulazione di vendita",
) -> list[dict[str, str]]:
    """Chat messages for the coach LLM: system prompt + transcript user turn."""
    system = load_coach_prompt()
    user = (
        f"Contesto: {context}.\n"
        f"Venditore analizzato: {_SELLER_NAME} ({_SELLER_COMPANY}).\n\n"
        f"TRASCRIZIONE DELLA CHIAMATA:\n{transcript}"
    )
    messages = [{"role": "system", "content": system}]
    messages.append({"role": "user", "content": user})
    return messages


async def achat_completion(
    messages: list[dict[str, str]],
    *,
    base_url: str,
    model: str,
    api_key: str = "no-key-needed",
    temperature: float = 0.3,
    timeout: float = 300.0,
) -> str:
    """OpenAI-compatible chat completion; returns the assistant message text."""
    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }
    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            json=payload,
        )
    if response.status_code != 200:
        raise RuntimeError(f"LLM {response.status_code}: {response.text[:500]}")
    data = response.json()
    return data["choices"][0]["message"]["content"]


def chat_completion(
    messages: list[dict[str, str]],
    *,
    base_url: str,
    model: str,
    api_key: str = "no-key-needed",
    temperature: float = 0.3,
    timeout: float = 300.0,
) -> str:
    """Synchronous wrapper around :func:`achat_completion`."""
    import asyncio

    return asyncio.run(
        achat_completion(
            messages,
            base_url=base_url,
            model=model,
            api_key=api_key,
            temperature=temperature,
            timeout=timeout,
        )
    )


async def agenerate_feedback(
    transcript: str,
    *,
    context: str = "simulazione di vendita",
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> str:
    """Generate the coach feedback markdown for a transcript."""
    return await achat_completion(
        build_feedback_messages(transcript, context=context),
        base_url=base_url or os.getenv("LLAMA_BASE_URL", "http://127.0.0.1:11434/v1"),
        model=model or os.getenv("LLAMA_MODEL", "gemma-4-e2b"),
        api_key=api_key or os.getenv("LLAMA_API_KEY", "no-key-needed"),
    )


def generate_feedback(
    transcript: str,
    *,
    context: str = "simulazione di vendita",
    base_url: str | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> str:
    """Synchronous feedback generation for batch/offline use."""
    return chat_completion(
        build_feedback_messages(transcript, context=context),
        base_url=base_url or os.getenv("LLAMA_BASE_URL", "http://127.0.0.1:11434/v1"),
        model=model or os.getenv("LLAMA_MODEL", "gemma-4-e2b"),
        api_key=api_key or os.getenv("LLAMA_API_KEY", "no-key-needed"),
    )


def identify_seller(
    turns: list[tuple[str, str]],
    *,
    base_url: str,
    model: str,
    api_key: str = "no-key-needed",
) -> str:
    """Decide which diarized speaker label is the salesperson.

    ``turns`` are ``(speaker_label, text)`` pairs with raw labels like
    ``SPEAKER_00``. Returns the winning raw label. Falls back to the speaker
    with the most talk time when the LLM answer can't be parsed.
    """
    labels = sorted({speaker for speaker, _ in turns})
    if len(labels) <= 1:
        return labels[0] if labels else ""

    excerpt: list[str] = []
    budget = 6000
    for speaker, text in turns:
        line = f"{speaker}: {text.strip()}"
        if len("\n".join(excerpt)) + len(line) > budget:
            break
        excerpt.append(line)

    prompt = (
        "Questa è la trascrizione di una chiamata in cui un venditore (Salvatore, "
        "di 'Sempre in Tiro', software di prenotazioni per barbieri) propone il "
        "prodotto a un potenziale cliente.\n\n"
        f"TRASCRIZIONE:\n{chr(10).join(excerpt)}\n\n"
        f"Quale etichetta speaker ({', '.join(labels)}) è il VENDITORE? "
        "Rispondi SOLO con l'etichetta esatta, nient'altro."
    )
    try:
        answer = chat_completion(
            [{"role": "user", "content": prompt}],
            base_url=base_url,
            model=model,
            api_key=api_key,
            temperature=0.0,
        )
        match = re.search(r"SPEAKER_\d+|Speaker\s*\d+", answer)
        if match:
            candidate = match.group(0).replace(" ", "_").upper()
            if candidate in labels:
                return candidate
    except Exception:
        logger.warning("seller identification via LLM failed; using talk time", exc_info=True)

    # Fallback: the salesperson usually talks more than a reluctant customer.
    talk: dict[str, int] = dict.fromkeys(labels, 0)
    for speaker, text in turns:
        talk[speaker] = talk.get(speaker, 0) + len(text)
    return max(talk, key=talk.get)  # type: ignore[arg-type]
