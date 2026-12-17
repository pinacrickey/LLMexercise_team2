from __future__ import annotations

import base64
import io
import wave
from types import SimpleNamespace

import pytest

from headroom.proxy import audio_processing
from headroom.proxy.audio_processing import (
    AudioAction,
    AudioProcessingError,
    classify_audio_action,
    process_audio_messages,
)


def _wav_audio(seconds: int = 20) -> dict[str, str]:
    sample_rate = 1000
    data = io.BytesIO()
    with wave.open(data, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate)
        writer.writeframes(b"\0\0" * sample_rate * seconds)
    return {
        "format": "wav",
        "data": base64.b64encode(data.getvalue()).decode("ascii"),
    }


def _audio_messages(prompt: str, audio: dict[str, str] | None = None) -> list[dict]:
    return [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "input_audio", "input_audio": audio or _wav_audio()},
            ],
        }
    ]


@pytest.mark.parametrize(
    ("prompt", "expected"),
    [
        ("講義の内容をまとめて", AudioAction.TRANSCRIBE),
        ("Please transcribe this meeting", AudioAction.TRANSCRIBE),
        ("このBGMはなに", AudioAction.SHORTEN),
        ("What song is this?", AudioAction.SHORTEN),
        ("What does the speaker sound like?", AudioAction.PRESERVE),
    ],
)
def test_classifies_audio_intent_from_latest_user_prompt(prompt, expected) -> None:
    assert classify_audio_action(_audio_messages(prompt)) is expected


def test_transcription_intent_replaces_audio_block(monkeypatch) -> None:
    class FakeModel:
        def transcribe(self, path, **kwargs):
            with wave.open(path, "rb") as audio_file:
                assert audio_file.getnframes() > 0
            return iter([SimpleNamespace(text=" The important point. ")]), None

    monkeypatch.setattr(audio_processing, "_WHISPER_MODEL", FakeModel())
    messages = _audio_messages("講義の内容をまとめて")

    result = process_audio_messages(messages)

    assert result.action is AudioAction.TRANSCRIBE
    assert result.changed_blocks == 1
    assert result.messages[0]["content"][1] == {
        "type": "text",
        "text": "[Audio transcription]\nThe important point.",
    }
    assert messages[0]["content"][1]["type"] == "input_audio"


def test_music_identification_shortens_long_wav_to_preview() -> None:
    messages = _audio_messages("このBGMはなに")

    result = process_audio_messages(messages)

    assert result.action is AudioAction.SHORTEN
    assert result.changed_blocks == 1
    shortened = base64.b64decode(result.messages[0]["content"][1]["input_audio"]["data"])
    with wave.open(io.BytesIO(shortened), "rb") as audio_file:
        assert (
            audio_file.getnframes() / audio_file.getframerate() == audio_processing.PREVIEW_SECONDS
        )
    assert result.messages[0]["content"][1]["input_audio"]["format"] == "wav"


def test_non_wav_music_audio_is_preserved_with_reason() -> None:
    messages = _audio_messages("このBGMはなに", {"format": "mp3", "data": "AA=="})

    result = process_audio_messages(messages)

    assert result.messages is messages
    assert result.changed_blocks == 0
    assert result.skipped_reason == "unsupported_or_invalid_audio:AudioProcessingError"


def test_does_not_reprocess_audio_from_older_user_messages() -> None:
    messages = _audio_messages("講義の内容をまとめて")
    messages.append({"role": "assistant", "content": "Previous summary."})
    messages.append({"role": "user", "content": "Can you make it shorter?"})

    result = process_audio_messages(messages)

    assert result.action is AudioAction.PRESERVE
    assert result.messages is messages
    assert result.changed_blocks == 0


def test_missing_local_asr_reports_actionable_error(monkeypatch) -> None:
    def unavailable():
        raise AudioProcessingError("install headroom-ai[audio]")

    monkeypatch.setattr(audio_processing, "_get_whisper_model", unavailable)

    with pytest.raises(AudioProcessingError, match=r"headroom-ai\[audio\]"):
        process_audio_messages(_audio_messages("文字起こしして"))
