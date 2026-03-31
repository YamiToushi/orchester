from __future__ import annotations

import logging

from infrastructure.ollama_client import OllamaClient, OllamaMessage

logger = logging.getLogger(__name__)

SUPPORTED = {"en", "ru", "uz"}

_LANG_NAMES = {"en": "English", "ru": "Russian", "uz": "Uzbek"}

# Uzbek Latin script markers — words and suffixes unique to Uzbek
_UZBEK_WORD_MARKERS = {
    "salom", "xayr", "yaxshi", "rahmat", "qanday", "qanda", "nima",
    "kerak", "bilan", "uchun", "lekin", "albatta", "hozir", "qani",
    "menga", "sizga", "bizga", "ular", "bular", "endi", "yana",
    "bormi", "qiling", "jo'nat", "yuborol", "yuborish", "mumkin",
    "qilasiz", "olasiz", "berasiz", "ko'ring", "qarang", "ko'rish",
    "faylni", "filenmi", "fileni", "yuborib", "jo'natib", "yuboring",
    "menga", "sizga", "senga", "unga", "bizga", "ularga",
    "qila", "bera", "olasanmi", "olasizmi", "berasanmi",
}

# Uzbek grammatical suffixes (high-confidence Uzbek indicators)
_UZBEK_SUFFIXES = (
    "misiz", "misam", "mikin", "sizmi", "sanmi", "masmi",
    "olasanmi", "olasizmi", "berasanmi", "berasizmi",
    "qilasanmi", "qilasizmi", "yuborasanmi", "yuborasizmi",
    "lasanmi", "lasizmi", "lasami", "lasizmi",
    "yordam", "jo'nat", "yuborol",
)


def detect_lang(text: str) -> str:
    """
    Detect language from text. Returns 'en', 'ru', or 'uz'.
    Strategy:
      1. Count Cyrillic chars → if majority, it's Russian (ru)
      2. Check for Uzbek Latin markers → uz
      3. Fall back to langdetect → map to closest supported or 'en'
    """
    stripped = text.strip()
    if not stripped:
        return "en"

    letters = [c for c in stripped if c.isalpha()]
    if not letters:
        return "en"

    cyrillic = sum(1 for c in letters if "\u0400" <= c <= "\u04FF")
    cyrillic_ratio = cyrillic / len(letters)

    if cyrillic_ratio > 0.4:
        # Cyrillic script — likely Russian or Uzbek Cyrillic
        # Use langdetect to distinguish but map everything to ru/uz
        try:
            from langdetect import detect
            lang = detect(stripped)
            # Central Asian languages with Cyrillic script → treat as uz
            if lang in ("uz", "kk", "ky", "tg"):
                return "uz"
        except Exception:
            pass
        return "ru"  # default Cyrillic to Russian

    # Latin script — check for Uzbek-specific words and suffixes
    lower = stripped.lower()
    words = set(lower.split())
    if words & _UZBEK_WORD_MARKERS:
        return "uz"
    # Check suffixes on any word (more robust than exact word match)
    if any(word.endswith(suffix) for word in words for suffix in _UZBEK_SUFFIXES):
        return "uz"

    # Try langdetect for Latin
    try:
        from langdetect import detect, LangDetectException
        lang = detect(stripped)
        if lang == "uz":
            return "uz"
        if lang in ("ru", "mk", "bg", "uk", "sr"):
            return "ru"
        return "en"
    except Exception:
        return "en"


async def translate(text: str, target_lang: str, ollama: OllamaClient) -> str:
    """Translate text to target_lang using qwen2.5:7b. Returns original text on failure."""
    if target_lang == "en" or not text.strip():
        return text
    target_name = _LANG_NAMES.get(target_lang, target_lang)
    system = (
        f"You are a translator. Translate the user's message to {target_name}. "
        f"Output ONLY the translated text. Do not add explanations, notes, quotes, or any other content. "
        f"Keep proper nouns, filenames, code, and technical terms unchanged."
    )
    try:
        result = await ollama.chat(
            "qwen2.5:7b",
            [
                OllamaMessage(role="system", content=system),
                OllamaMessage(role="user", content=text),
            ],
            options={"temperature": 0},
        )
        translated = result.strip()
        # Sanity check: if result contains non-target-language characters suspiciously,
        # or is longer than 3x the input, fall back to original
        if not translated or len(translated) > len(text) * 4:
            return text
        return translated
    except Exception as e:
        logger.warning("Translation failed (%s): %s", target_lang, e)
        return text
