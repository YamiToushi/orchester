from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import wave
from pathlib import Path

logger = logging.getLogger(__name__)

# Model paths relative to project root
_MODEL_DIR = Path(__file__).parent.parent / "models"
_MODEL_PATHS = {
    "en": _MODEL_DIR / "vosk-model-small-en-us-0.15",
    "ru": _MODEL_DIR / "vosk-model-small-ru-0.22",
    "uz": _MODEL_DIR / "vosk-model-small-uz-0.22",
}

# Loaded Vosk models (populated at startup)
_models: dict[str, object] = {}


def load_models() -> None:
    """Load all available Vosk models at startup. Call once from main.py or bot startup."""
    try:
        import vosk
        vosk.SetLogLevel(-1)  # Suppress verbose Vosk logs
    except ImportError:
        logger.error("vosk not installed — voice messages will not work. Run: pip install vosk")
        return

    for lang, path in _MODEL_PATHS.items():
        if path.exists():
            try:
                _models[lang] = vosk.Model(str(path))
                logger.info("Vosk model loaded: %s (%s)", lang, path.name)
            except Exception as e:
                logger.warning("Failed to load Vosk model %s: %s", lang, e)
        else:
            logger.warning("Vosk model not found for '%s' at %s — skipping", lang, path)

    if not _models:
        logger.error("No Vosk models loaded. Voice transcription disabled.")
    elif "en" not in _models:
        logger.warning("No English Vosk model — will use first available as fallback.")


async def _convert_ogg_to_wav(ogg_path: str, wav_path: str) -> bool:
    """Convert OGG Opus (Telegram voice) to 16kHz mono WAV via ffmpeg."""
    proc = await asyncio.create_subprocess_exec(
        "ffmpeg", "-y", "-i", ogg_path,
        "-ar", "16000", "-ac", "1", "-f", "wav", wav_path,
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    await proc.wait()
    return proc.returncode == 0


def _transcribe_wav(wav_path: str, model) -> str:
    """Run Vosk KaldiRecognizer on WAV file. Returns transcribed text."""
    import vosk, json
    rec = vosk.KaldiRecognizer(model, 16000)
    rec.SetWords(False)

    with wave.open(wav_path, "rb") as wf:
        while True:
            data = wf.readframes(4000)
            if not data:
                break
            rec.AcceptWaveform(data)

    result = json.loads(rec.FinalResult())
    return result.get("text", "").strip()


async def transcribe(ogg_bytes: bytes) -> tuple[str, str]:
    """
    Transcribe Telegram voice message (OGG Opus bytes).
    Returns (transcribed_text, detected_lang).
    detected_lang is 'en', 'ru', or 'uz' based on langdetect of the transcript.
    Returns ("", "en") on failure.
    """
    if not _models:
        logger.warning("No Vosk models available — cannot transcribe.")
        return "", "en"

    with tempfile.TemporaryDirectory() as tmp:
        ogg_path = os.path.join(tmp, "voice.ogg")
        wav_path = os.path.join(tmp, "voice.wav")

        with open(ogg_path, "wb") as f:
            f.write(ogg_bytes)

        converted = await _convert_ogg_to_wav(ogg_path, wav_path)
        if not converted:
            logger.warning("ffmpeg conversion failed for voice message")
            return "", "en"

        # Try each available model, pick the one with the longest result
        # (heuristic: more words = better match for the language)
        best_text = ""
        best_lang = "en"
        priority = ["ru", "uz", "en"]  # try non-English first

        for lang in priority:
            model = _models.get(lang)
            if model is None:
                continue
            try:
                text = await asyncio.get_event_loop().run_in_executor(
                    None, _transcribe_wav, wav_path, model
                )
                if len(text) > len(best_text):
                    best_text = text
                    best_lang = lang
            except Exception as e:
                logger.warning("Vosk transcription error (%s): %s", lang, e)

        # Refine language detection using langdetect on the transcript text
        if best_text:
            from bot.i18n import detect_lang
            detected = detect_lang(best_text)
            if detected in _models or detected == "en":
                best_lang = detected

        return best_text, best_lang
