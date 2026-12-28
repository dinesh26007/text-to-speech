"""Centralized configuration and language-to-engine mapping for VoxLingua AI.

Maps all 12 supported languages to verified neural Text-to-Speech (TTS)
engines, model identifiers, official language codes, available voices,
voice-reference conditioning support, and model loading configurations.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
MODULES_DIR: Path = BASE_DIR / "modules"
DATABASE_DIR: Path = BASE_DIR / "database"
DATABASE_PATH: Path = DATABASE_DIR / "history.db"
GENERATED_AUDIO_DIR: Path = BASE_DIR / "generated_audio"
UPLOADED_VOICES_DIR: Path = BASE_DIR / "uploaded_voices"
ASSETS_DIR: Path = BASE_DIR / "assets"
LOGO_PATH: Path = ASSETS_DIR / "logo.png"
STYLES_PATH: Path = ASSETS_DIR / "styles.css"
DOCS_DIR: Path = BASE_DIR / "documentation"
DIAGRAMS_DIR: Path = DOCS_DIR / "diagrams"

# Ensure essential runtime directories exist
for _dir in (DATABASE_DIR, GENERATED_AUDIO_DIR, UPLOADED_VOICES_DIR, ASSETS_DIR, DOCS_DIR, DIAGRAMS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Application Metadata & Limits
# ---------------------------------------------------------------------------
APP_NAME: str = "VoxLingua AI"
APP_TITLE: str = "AI-Based Multilingual Text-to-Speech Converter"
APP_SUBTITLE: str = "Neural Speech Synthesis Across 12 Verified Global & Indian Languages"
APP_VERSION: str = "1.0.0"

# Text processing limits
MIN_TEXT_CHARS: int = 1
MAX_TEXT_CHARS: int = 5000
MAX_PREVIEW_CHARS: int = 120
XTTS_SEGMENT_MAX_CHARS: int = 180
MMS_SEGMENT_MAX_CHARS: int = 200

# Audio & Speech rate settings
DEFAULT_SPEED: float = 1.0
MIN_SPEED: float = 0.5
MAX_SPEED: float = 2.0
SPEED_STEP: float = 0.05
SEGMENT_PAUSE_SECONDS: float = 0.22

# Voice-reference settings (for engines supporting speaker conditioning)
ALLOWED_VOICE_EXTENSIONS: tuple[str, ...] = (".wav", ".mp3", ".flac", ".ogg")
MIN_VOICE_REF_SECONDS: float = 3.0
MAX_VOICE_REF_SECONDS: float = 60.0
RECOMMENDED_VOICE_REF_SECONDS: tuple[float, float] = (6.0, 15.0)
MAX_VOICE_REF_FILE_MB: float = 25.0
VOICE_REF_TARGET_SR: int = 24000

VOICE_CONSENT_NOTICE: str = (
    "Ethical Use & Consent Confirmation: I confirm that I own this voice recording "
    "or have explicit authorization from the speaker to use it for academic/non-commercial "
    "AI speech conditioning. Impersonating or cloning another person's voice without "
    "permission is strictly prohibited."
)

# Model caching configuration (memory-safe for 8 GB systems)
MAX_CACHED_MMS_MODELS: int = 2
MAX_CACHED_XTTS_MODELS: int = 1
DEFAULT_RANDOM_SEED: int = 42

# ---------------------------------------------------------------------------
# Curated Built-in Studio Voices for Coqui XTTS-v2 (verified against XTTS-v2)
# ---------------------------------------------------------------------------
XTTS_CURATED_VOICES: list[dict[str, str]] = [
    {"id": "Claribel Dervla", "label": "Claribel Dervla (Warm Female)", "gender": "Female", "style": "Clear & Expressive"},
    {"id": "Daisy Studious", "label": "Daisy Studious (Articulate Female)", "gender": "Female", "style": "Academic & Crisp"},
    {"id": "Gracie Wise", "label": "Gracie Wise (Calm Female)", "gender": "Female", "style": "Narration"},
    {"id": "Tammie Ema", "label": "Tammie Ema (Bright Female)", "gender": "Female", "style": "Conversational"},
    {"id": "Alison Dietlinde", "label": "Alison Dietlinde (Studio Female)", "gender": "Female", "style": "Neutral"},
    {"id": "Andrew Chipper", "label": "Andrew Chipper (Clear Male)", "gender": "Male", "style": "Upbeat & Natural"},
    {"id": "Badr Odhiambo", "label": "Badr Odhiambo (Deep Male)", "gender": "Male", "style": "Warm & Rich"},
    {"id": "Craig Gutsy", "label": "Craig Gutsy (Confident Male)", "gender": "Male", "style": "Presentation"},
    {"id": "Damien Black", "label": "Damien Black (Steady Male)", "gender": "Male", "style": "Documentary"},
    {"id": "Gilberto Mathias", "label": "Gilberto Mathias (Smooth Male)", "gender": "Male", "style": "Multilingual"},
]

# ---------------------------------------------------------------------------
# Engine Metadata Registry
# ---------------------------------------------------------------------------
ENGINE_METADATA: dict[str, dict[str, Any]] = {
    "xtts_v2": {
        "engine_key": "xtts_v2",
        "display_name": "Coqui XTTS-v2",
        "model_id": "tts_models/multilingual/multi-dataset/xtts_v2",
        "architecture": "GPT-2 Autoregressive Acoustic LM + HiFi-GAN Vocoder + Perceiver Speaker Encoder",
        "license": "Coqui Public Model License 1.0.0 (CPML — Non-Commercial / Academic Use)",
        "docs_url": "https://docs.coqui.ai/en/latest/models/xtts.html",
        "official_languages": ["en", "es", "fr", "de", "it", "pt", "pl", "tr", "ru", "nl", "cs", "ar", "zh-cn", "ja", "hu", "ko", "hi"],
        "sample_rate": 24000,
        "voice_reference_supported": True,
        "speed_control_supported": True,
        "min_ram_gb": 4.0,
        "approx_disk_mb": 1870,
    },
    "mms_tts": {
        "engine_key": "mms_tts",
        "display_name": "Meta MMS-TTS (VITS)",
        "model_id": "facebook/mms-tts-{iso639_3}",
        "architecture": "VITS (Variational Inference with Adversarial Learning for End-to-End TTS)",
        "license": "CC-BY-NC-4.0 (Creative Commons Attribution-NonCommercial 4.0)",
        "docs_url": "https://huggingface.co/facebook/mms-tts",
        "official_languages": ["en", "ta", "hi", "te", "ml", "kn", "bn", "mr", "es", "fr", "de"],
        "sample_rate": 16000,
        "voice_reference_supported": False,
        "speed_control_supported": True,
        "min_ram_gb": 1.0,
        "approx_disk_mb": 145,
    },
}


def _xtts_entry(lang_code: str, available: bool = True, reason: str = "") -> dict[str, Any]:
    """Build an XTTS-v2 engine mapping entry for a language."""
    if not available:
        return {
            "available": False,
            "status": f"Unavailable — {reason}",
            "engine_key": "xtts_v2",
            "engine_name": ENGINE_METADATA["xtts_v2"]["display_name"],
            "model_id": ENGINE_METADATA["xtts_v2"]["model_id"],
            "language_code": None,
            "voices": [],
            "voice_reference_supported": False,
            "speed_control_supported": False,
            "sample_rate": 24000,
            "license": ENGINE_METADATA["xtts_v2"]["license"],
            "loading_config": {},
        }
    return {
        "available": True,
        "status": "Available (Verified Official Support)",
        "engine_key": "xtts_v2",
        "engine_name": ENGINE_METADATA["xtts_v2"]["display_name"],
        "model_id": ENGINE_METADATA["xtts_v2"]["model_id"],
        "language_code": lang_code,
        "voices": XTTS_CURATED_VOICES,
        "voice_reference_supported": True,
        "speed_control_supported": True,
        "sample_rate": 24000,
        "license": ENGINE_METADATA["xtts_v2"]["license"],
        "loading_config": {
            "requires_tos_agreement": True,
            "requires_japanese_tokenizer": lang_code == "ja",
            "max_segment_chars": XTTS_SEGMENT_MAX_CHARS,
        },
    }


def _mms_entry(iso3: str, lang_name: str, available: bool = True, reason: str = "") -> dict[str, Any]:
    """Build a Meta MMS-TTS engine mapping entry for a language."""
    if not available:
        return {
            "available": False,
            "status": f"Unavailable — {reason}",
            "engine_key": "mms_tts",
            "engine_name": ENGINE_METADATA["mms_tts"]["display_name"],
            "model_id": None,
            "language_code": None,
            "voices": [],
            "voice_reference_supported": False,
            "speed_control_supported": False,
            "sample_rate": 16000,
            "license": ENGINE_METADATA["mms_tts"]["license"],
            "loading_config": {},
        }
    model_id = f"facebook/mms-tts-{iso3}"
    return {
        "available": True,
        "status": "Available (Verified Official Native-Script Support)",
        "engine_key": "mms_tts",
        "engine_name": ENGINE_METADATA["mms_tts"]["display_name"],
        "model_id": model_id,
        "language_code": iso3,
        "voices": [
            {
                "id": f"mms_{iso3}_default",
                "label": f"MMS {lang_name} Neural Voice (Standard)",
                "gender": "Neutral / Trained Speaker",
                "style": "Natural VITS Native Prosody",
            }
        ],
        "voice_reference_supported": False,
        "speed_control_supported": True,
        "sample_rate": 16000,
        "license": ENGINE_METADATA["mms_tts"]["license"],
        "loading_config": {
            "is_uroman": False,
            "max_segment_chars": MMS_SEGMENT_MAX_CHARS,
            "normalize_numbers": True,
        },
    }


# ---------------------------------------------------------------------------
# Centralized 12-Language Configuration Mapping
# ---------------------------------------------------------------------------
LANGUAGE_CONFIGS: dict[str, dict[str, Any]] = {
    "English": {
        "order": 1,
        "name": "English",
        "native_name": "English",
        "code": "en",
        "iso_639_3": "eng",
        "script_name": "Latin",
        "unicode_ranges": [(0x0041, 0x007A), (0x00C0, 0x024F)],
        "default_engine": "xtts_v2",
        "available": True,
        "sample_text": (
            "Welcome to VoxLingua AI. This multilingual neural speech converter transforms "
            "written text into clear, natural human speech."
        ),
        "engines": {
            "xtts_v2": _xtts_entry("en", available=True),
            "mms_tts": _mms_entry("eng", "English", available=True),
        },
    },
    "Tamil": {
        "order": 2,
        "name": "Tamil",
        "native_name": "தமிழ்",
        "code": "ta",
        "iso_639_3": "tam",
        "script_name": "Tamil",
        "unicode_ranges": [(0x0B80, 0x0BFF)],
        "default_engine": "mms_tts",
        "available": True,
        "sample_text": (
            "வணக்கம். இது செயற்கை நுண்ணறிவு மூலம் இயங்கும் பன்மொழி உரை முதல் பேச்சு மாற்றி ஆகும்."
        ),
        "engines": {
            "mms_tts": _mms_entry("tam", "Tamil", available=True),
            "xtts_v2": _xtts_entry(
                "ta",
                available=False,
                reason="Tamil is not in Coqui XTTS-v2's 17 officially supported languages.",
            ),
        },
    },
    "Hindi": {
        "order": 3,
        "name": "Hindi",
        "native_name": "हिन्दी",
        "code": "hi",
        "iso_639_3": "hin",
        "script_name": "Devanagari",
        "unicode_ranges": [(0x0900, 0x097F)],
        "default_engine": "xtts_v2",
        "available": True,
        "sample_text": (
            "नमस्ते। यह एक आधुनिक कृत्रिम बुद्धिमत्ता आधारित बहुभाषी टेक्स्ट टू स्पीच प्रणाली है।"
        ),
        "engines": {
            "xtts_v2": _xtts_entry("hi", available=True),
            "mms_tts": _mms_entry("hin", "Hindi", available=True),
        },
    },
    "Telugu": {
        "order": 4,
        "name": "Telugu",
        "native_name": "తెలుగు",
        "code": "te",
        "iso_639_3": "tel",
        "script_name": "Telugu",
        "unicode_ranges": [(0x0C00, 0x0C7F)],
        "default_engine": "mms_tts",
        "available": True,
        "sample_text": (
            "నమస్కారం. ఇది కృత్రిమ మేధస్సు ఆధారిత బహుభాషా టెక్స్ట్ టు స్పీచ్ వ్యవస్థ."
        ),
        "engines": {
            "mms_tts": _mms_entry("tel", "Telugu", available=True),
            "xtts_v2": _xtts_entry(
                "te",
                available=False,
                reason="Telugu is not in Coqui XTTS-v2's 17 officially supported languages.",
            ),
        },
    },
    "Malayalam": {
        "order": 5,
        "name": "Malayalam",
        "native_name": "മലയാളം",
        "code": "ml",
        "iso_639_3": "mal",
        "script_name": "Malayalam",
        "unicode_ranges": [(0x0D00, 0x0D7F)],
        "default_engine": "mms_tts",
        "available": True,
        "sample_text": (
            "നമസ്കാരം. ഇത് നിർമ്മിത ബുദ്ധി ഉപയോഗിക്കുന്ന ബഹുഭാഷാ ടെക്സ്റ്റ് ടു സ്പീച്ച് സംവിധാനമാണ്."
        ),
        "engines": {
            "mms_tts": _mms_entry("mal", "Malayalam", available=True),
            "xtts_v2": _xtts_entry(
                "ml",
                available=False,
                reason="Malayalam is not in Coqui XTTS-v2's 17 officially supported languages.",
            ),
        },
    },
    "Kannada": {
        "order": 6,
        "name": "Kannada",
        "native_name": "ಕನ್ನಡ",
        "code": "kn",
        "iso_639_3": "kan",
        "script_name": "Kannada",
        "unicode_ranges": [(0x0C80, 0x0CFF)],
        "default_engine": "mms_tts",
        "available": True,
        "sample_text": (
            "ನಮಸ್ಕಾರ. ಇದು ಕೃತಕ ಬುದ್ಧಿಮತ್ತೆ ಆಧಾರಿತ ಬಹುಭಾಷಾ ಪಠ್ಯದಿಂದ ಧ್ವನಿ ಪರಿವರ್ತಕವಾಗಿದೆ."
        ),
        "engines": {
            "mms_tts": _mms_entry("kan", "Kannada", available=True),
            "xtts_v2": _xtts_entry(
                "kn",
                available=False,
                reason="Kannada is not in Coqui XTTS-v2's 17 officially supported languages.",
            ),
        },
    },
    "Bengali": {
        "order": 7,
        "name": "Bengali",
        "native_name": "বাংলা",
        "code": "bn",
        "iso_639_3": "ben",
        "script_name": "Bengali",
        "unicode_ranges": [(0x0980, 0x09FF)],
        "default_engine": "mms_tts",
        "available": True,
        "sample_text": (
            "নমস্কার। এটি কৃত্রিম বুদ্ধিমত্তাভিত্তিক একটি বহুভাষিক টেক্সট টু স্পিচ সিস্টেম।"
        ),
        "engines": {
            "mms_tts": _mms_entry("ben", "Bengali", available=True),
            "xtts_v2": _xtts_entry(
                "bn",
                available=False,
                reason="Bengali is not in Coqui XTTS-v2's 17 officially supported languages.",
            ),
        },
    },
    "Marathi": {
        "order": 8,
        "name": "Marathi",
        "native_name": "मराठी",
        "code": "mr",
        "iso_639_3": "mar",
        "script_name": "Devanagari",
        "unicode_ranges": [(0x0900, 0x097F)],
        "default_engine": "mms_tts",
        "available": True,
        "sample_text": (
            "नमस्कार. ही कृत्रिम बुद्धिमत्तेवर आधारित बहुभाषिक मजकूर ते ध्वनी प्रणाली आहे."
        ),
        "engines": {
            "mms_tts": _mms_entry("mar", "Marathi", available=True),
            "xtts_v2": _xtts_entry(
                "mr",
                available=False,
                reason="Marathi is not in Coqui XTTS-v2's 17 officially supported languages.",
            ),
        },
    },
    "Spanish": {
        "order": 9,
        "name": "Spanish",
        "native_name": "Español",
        "code": "es",
        "iso_639_3": "spa",
        "script_name": "Latin",
        "unicode_ranges": [(0x0041, 0x007A), (0x00C0, 0x024F)],
        "default_engine": "xtts_v2",
        "available": True,
        "sample_text": (
            "Hola, bienvenido a VoxLingua AI. Este sistema neuronal convierte texto escrito en voz natural."
        ),
        "engines": {
            "xtts_v2": _xtts_entry("es", available=True),
            "mms_tts": _mms_entry("spa", "Spanish", available=True),
        },
    },
    "French": {
        "order": 10,
        "name": "French",
        "native_name": "Français",
        "code": "fr",
        "iso_639_3": "fra",
        "script_name": "Latin",
        "unicode_ranges": [(0x0041, 0x007A), (0x00C0, 0x024F)],
        "default_engine": "xtts_v2",
        "available": True,
        "sample_text": (
            "Bonjour et bienvenue sur VoxLingua AI. Ce convertisseur neuronal transforme le texte en parole naturelle."
        ),
        "engines": {
            "xtts_v2": _xtts_entry("fr", available=True),
            "mms_tts": _mms_entry("fra", "French", available=True),
        },
    },
    "German": {
        "order": 11,
        "name": "German",
        "native_name": "Deutsch",
        "code": "de",
        "iso_639_3": "deu",
        "script_name": "Latin",
        "unicode_ranges": [(0x0041, 0x007A), (0x00C0, 0x024F), (0x1E9E, 0x1E9E)],
        "default_engine": "xtts_v2",
        "available": True,
        "sample_text": (
            "Hallo und willkommen bei VoxLingua AI. Dieses neuronale System wandelt Text in natürliche Sprache um."
        ),
        "engines": {
            "xtts_v2": _xtts_entry("de", available=True),
            "mms_tts": _mms_entry("deu", "German", available=True),
        },
    },
    "Japanese": {
        "order": 12,
        "name": "Japanese",
        "native_name": "日本語",
        "code": "ja",
        "iso_639_3": "jpn",
        "script_name": "Japanese (Hiragana/Katakana/Kanji)",
        "unicode_ranges": [(0x3040, 0x309F), (0x30A0, 0x30FF), (0x4E00, 0x9FFF)],
        "default_engine": "xtts_v2",
        "available": True,
        "sample_text": (
            "こんにちは。ボクスリングアAIへようこそ。自然な音声合成を体験してください。"
        ),
        "engines": {
            "xtts_v2": _xtts_entry("ja", available=True),
            "mms_tts": _mms_entry(
                "jpn",
                "Japanese",
                available=False,
                reason="Meta MMS-TTS does not publish an official Japanese checkpoint.",
            ),
        },
    },
}

SUPPORTED_LANGUAGE_NAMES: list[str] = [
    lang["name"] for lang in sorted(LANGUAGE_CONFIGS.values(), key=lambda x: x["order"])
]
