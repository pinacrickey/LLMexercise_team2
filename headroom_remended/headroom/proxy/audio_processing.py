"""Intent-aware preprocessing for OpenAI chat ``input_audio`` message blocks."""

from __future__ import annotations

import base64
import binascii
import io
import os
import re
import tempfile
import threading
import wave
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any

from headroom.offline import OfflineEgressBlocked, guard_egress

PREVIEW_SECONDS = 15
_AUDIO_MODEL = os.environ.get("HEADROOM_AUDIO_MODEL", "base")
_AUDIO_MODEL_REPOS = {
    "tiny": "Systran/faster-whisper-tiny",
    "base": "Systran/faster-whisper-base",
    "small": "Systran/faster-whisper-small",
    "medium": "Systran/faster-whisper-medium",
    "large-v3": "Systran/faster-whisper-large-v3",
    "turbo": "Systran/faster-whisper-large-v3-turbo",
}
_TRANSCRIBE_INTENT = re.compile(
    r"\b(transcri(?:be|ption)|summari[sz]e|summary|lecture|meeting|minutes)\b"
    r"|文字起こし|書き起こし|議事録|テキスト化|講義|会議|要約|まとめて",
    re.IGNORECASE,
)
_IDENTIFY_MUSIC_INTENT = re.compile(
    r"\b(?:what song|identify.{0,20}(?:music|song)|what is this.{0,12}(?:music|bgm))\b"
    r"|(?:この)?(?:bgm|曲|音楽)(?:は|を).{0,8}(?:何|なに|誰|曲名)"
    r"|音楽.{0,6}識別",
    re.IGNORECASE,
)
_MODEL_LOCK = threading.Lock()
_WHISPER_MODEL: Any = None


class AudioAction(str, Enum):
    PRESERVE = "preserve"
    TRANSCRIBE = "transcribe"
    SHORTEN = "shorten"


class AudioProcessingError(RuntimeError):
    """Audio was selected for processing but the requested operation failed."""


@dataclass(frozen=True)
class AudioProcessingResult:
    messages: list[dict[str, Any]]
    action: AudioAction
    changed_blocks: int = 0
    skipped_reason: str | None = None


def has_input_audio(messages: Any) -> bool:
    """Return whether chat messages contain OpenAI-style audio input blocks."""
    if not isinstance(messages, list):
        return False
    return any(
        isinstance(part, dict) and part.get("type") == "input_audio"
        for message in messages
        if isinstance(message, dict) and isinstance(message.get("content"), list)
        for part in message["content"]
    )


def classify_audio_action(messages: Any) -> AudioAction:
    """Choose audio handling from the latest user message's text."""
    if not isinstance(messages, list):
        return AudioAction.PRESERVE

    latest_user_message = next(
        (
            message
            for message in reversed(messages)
            if isinstance(message, dict) and message.get("role") == "user"
        ),
        None,
    )
    if latest_user_message is None:
        return AudioAction.PRESERVE

    content = latest_user_message.get("content")
    if isinstance(content, str):
        prompt = content
    elif isinstance(content, list):
        prompt = " ".join(
            str(part["text"])
            for part in content
            if isinstance(part, dict)
            and part.get("type") == "text"
            and isinstance(part.get("text"), str)
        )
    else:
        prompt = ""

    if _TRANSCRIBE_INTENT.search(prompt):
        return AudioAction.TRANSCRIBE
    if _IDENTIFY_MUSIC_INTENT.search(prompt):
        return AudioAction.SHORTEN
    return AudioAction.PRESERVE


def process_audio_messages(messages: list[dict[str, Any]]) -> AudioProcessingResult:
    """Transcribe or shorten audio blocks while preserving unsupported inputs.

    Local transcription is loaded lazily from the optional ``audio`` extra.
    ``HEADROOM_OFFLINE`` is honored for model downloads. Music-identification
    requests are reduced to a 15-second WAV preview; other formats pass through.
    """
    action = classify_audio_action(messages)
    if action is AudioAction.PRESERVE or not has_input_audio(messages):
        return AudioProcessingResult(messages=messages, action=action)

    updated = [dict(message) for message in messages]
    changed = 0
    skipped_reason: str | None = None
    latest_user_index = next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if isinstance(messages[index], dict) and messages[index].get("role") == "user"
        ),
        None,
    )
    for message_index, message in enumerate(messages):
        if message_index != latest_user_index:
            continue
        content = message.get("content")
        if not isinstance(content, list):
            continue
        new_content = list(content)
        for part_index, part in enumerate(content):
            if not isinstance(part, dict) or part.get("type") != "input_audio":
                continue
            audio_field = part.get("input_audio")
            if not isinstance(audio_field, dict):
                skipped_reason = "invalid_input_audio"
                continue

            if action is AudioAction.TRANSCRIBE:
                try:
                    transcript = _transcribe_audio_block(audio_field)
                except AudioProcessingError:
                    raise
                except Exception as exc:
                    raise AudioProcessingError(
                        f"local transcription failed ({type(exc).__name__})"
                    ) from exc
                new_content[part_index] = {
                    "type": "text",
                    "text": f"[Audio transcription]\n{transcript}",
                }
                changed += 1
            else:
                try:
                    shortened = _shorten_wav_block(audio_field)
                except (AudioProcessingError, wave.Error, EOFError, OSError, ValueError) as exc:
                    skipped_reason = f"unsupported_or_invalid_audio:{type(exc).__name__}"
                    continue
                if shortened is not None:
                    new_content[part_index] = {**part, "input_audio": shortened}
                    changed += 1

        if new_content != content:
            updated[message_index] = {**message, "content": new_content}

    return AudioProcessingResult(
        messages=updated if changed else messages,
        action=action,
        changed_blocks=changed,
        skipped_reason=skipped_reason,
    )


def _decode_audio_data(audio_field: dict[str, Any]) -> tuple[bytes, str]:
    data = audio_field.get("data")
    audio_format = audio_field.get("format")
    if not isinstance(data, str) or not isinstance(audio_format, str):
        raise AudioProcessingError("input_audio must include string data and format fields")

    if data.startswith("data:"):
        header, separator, data = data.partition(",")
        if not separator or ";base64" not in header.lower():
            raise AudioProcessingError("input_audio data URI must use base64 encoding")
        mime_format = header.split("/", 1)[-1].split(";", 1)[0].lower()
        if mime_format in {"wav", "x-wav"}:
            audio_format = "wav"
        elif mime_format in {"mpeg", "mp3"}:
            audio_format = "mp3"

    try:
        payload = base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise AudioProcessingError("input_audio data is not valid base64") from exc
    return payload, audio_format.lower()


def _shorten_wav_block(audio_field: dict[str, Any]) -> dict[str, Any] | None:
    payload, audio_format = _decode_audio_data(audio_field)
    if audio_format not in {"wav", "wave"}:
        raise AudioProcessingError("preview shortening currently supports WAV only")

    source = io.BytesIO(payload)
    with wave.open(source, "rb") as reader:
        params = reader.getparams()
        frames_to_keep = PREVIEW_SECONDS * params.framerate
        if reader.getnframes() <= frames_to_keep:
            return None
        frames = reader.readframes(frames_to_keep)

    output = io.BytesIO()
    with wave.open(output, "wb") as writer:
        writer.setparams(params._replace(nframes=frames_to_keep))
        writer.writeframes(frames)

    return {**audio_field, "data": base64.b64encode(output.getvalue()).decode("ascii")}


def _transcribe_audio_block(audio_field: dict[str, Any]) -> str:
    payload, audio_format = _decode_audio_data(audio_field)
    suffix = {"wav": ".wav", "wave": ".wav", "mp3": ".mp3"}.get(audio_format)
    if suffix is None:
        raise AudioProcessingError(f"local transcription does not support format {audio_format!r}")

    model = _get_whisper_model()
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as audio_file:
            audio_file.write(payload)
            temporary_path = audio_file.name
        segments, _ = model.transcribe(temporary_path, beam_size=5, vad_filter=True)
        transcript = " ".join(segment.text.strip() for segment in segments).strip()
        if not transcript:
            raise AudioProcessingError("local transcription returned no speech")
        return transcript
    finally:
        if temporary_path is not None:
            Path(temporary_path).unlink(missing_ok=True)


def _get_whisper_model() -> Any:
    global _WHISPER_MODEL
    if _WHISPER_MODEL is not None:
        return _WHISPER_MODEL

    with _MODEL_LOCK:
        if _WHISPER_MODEL is not None:
            return _WHISPER_MODEL
        try:
            from faster_whisper import WhisperModel
            from huggingface_hub import snapshot_download
            from huggingface_hub.errors import LocalEntryNotFoundError
        except ImportError as exc:
            raise AudioProcessingError(
                "local transcription requires the optional dependency; install headroom-ai[audio]"
            ) from exc

        repo_id = _AUDIO_MODEL_REPOS.get(_AUDIO_MODEL)
        if repo_id is None:
            raise AudioProcessingError(f"unsupported HEADROOM_AUDIO_MODEL value: {_AUDIO_MODEL!r}")

        try:
            model_path = snapshot_download(repo_id, local_files_only=True)
        except LocalEntryNotFoundError:
            try:
                guard_egress(f"download of local audio model {_AUDIO_MODEL}", "huggingface.co")
            except OfflineEgressBlocked as exc:
                raise AudioProcessingError(str(exc)) from exc
            model_path = snapshot_download(repo_id, local_files_only=False)

        _WHISPER_MODEL = WhisperModel(str(model_path), device="cpu", compute_type="int8")
        return _WHISPER_MODEL
