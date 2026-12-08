"""Application configuration loaded from environment variables (Render Free Tier ready)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from dotenv import load_dotenv

load_dotenv()


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _parse_list(value: str | None, default: List[str]) -> List[str]:
    if not value or not value.strip():
        return list(default)
    items = [item.strip() for item in value.split(",") if item.strip()]
    return items if items else list(default)


def _parse_float(value: str | None, default: float) -> float:
    if value is None or not value.strip():
        return default
    try:
        return float(value.strip())
    except ValueError:
        return default


def _parse_int(value: str | None, default: int) -> int:
    if value is None or not value.strip():
        return default
    try:
        return int(value.strip())
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Centralized immutable configuration for Araya."""

    # Required credentials
    discord_token: str = ""
    gemini_api_key: str = ""

    # Bot identity & wake word
    bot_name: str = "Araya"
    bot_name_ko: str = "아라야"
    wake_word: str = "아라야"
    wake_word_similarity_threshold: float = 0.76
    wake_word_followup_timeout: float = 6.5
    voice_language: str = "ko-KR"

    # Gemini text generation models (priority order, free-tier eligible only by default)
    gemini_models: List[str] = field(
        default_factory=lambda: [
            "gemini-3.8-flash",
            "gemini-3.6-flash",
            "gemini-3.5-flash-lite",
            "gemini-3.1-flash-lite",
        ]
    )
    allow_paid_models: bool = False
    gemini_temperature: float = 0.8
    # Gemini 3.x는 기본적으로 thinking이 켜져 있고, max_output_tokens는
    # thinking 토큰까지 포함합니다. 320처럼 작으면 MAX_TOKENS로 잘려서
    # 빈 응답이 돌아오므로 넉넉히 잡고 thinking_level로 지연을 줄입니다.
    gemini_max_output_tokens: int = 1024
    gemini_thinking_level: str = "low"
    gemini_timeout_seconds: float = 25.0
    gemini_max_transient_retries: int = 2
    model_rate_limit_cooldown_seconds: float = 65.0
    model_daily_quota_cooldown_seconds: float = 3600.0

    # Gemini TTS models & voice settings
    gemini_tts_models: List[str] = field(
        default_factory=lambda: [
            "gemini-3.8-flash-tts",
            "gemini-3.8-flash-lite-tts",
        ]
    )
    gemini_tts_voice: str = "Leda"
    gemini_tts_timeout_seconds: float = 30.0
    tts_fallback_enabled: bool = True
    edge_tts_voice: str = "ko-KR-SunHiNeural"
    edge_tts_pitch: str = "+10Hz"
    edge_tts_rate: str = "+4%"

    # STT configuration: "google" (lightweight default for Render Free 512MB RAM),
    # "faster_whisper", or "gemini"
    stt_engine: str = "google"
    stt_fallback_to_gemini: bool = False
    whisper_model_size: str = "base"
    stt_timeout_seconds: float = 12.0

    # VAD & real-time audio settings
    vad_aggressiveness: int = 2  # 0..3 for WebRTC VAD
    vad_energy_threshold: float = 550.0  # RMS fallback threshold on 16-bit PCM
    vad_silence_duration_ms: int = 750
    vad_min_speech_ms: int = 320
    vad_max_speech_ms: int = 15000
    vad_preroll_ms: int = 300

    # Echo & duplicate prevention
    duplicate_utterance_cooldown_seconds: float = 3.0
    echo_suppression_window_seconds: float = 4.0
    echo_similarity_threshold: float = 0.72

    # Conversation memory persistence
    conversation_db_path: str = "data/conversations.db"
    max_history_turns: int = 16  # 16 messages = 8 user/assistant pairs
    summarize_overflow: bool = True

    # Render Free Web Service HTTP health check server
    enable_health_server: bool = True
    health_host: str = "0.0.0.0"
    health_port: int = 10000

    # Runtime & storage
    temp_audio_dir: str = "tmp/audio"
    log_level: str = "INFO"
    guild_sync_id: int | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        guild_raw = os.getenv("DISCORD_GUILD_ID", "").strip()
        guild_id = int(guild_raw) if guild_raw.isdigit() else None

        # Auto-enable health server when PORT is injected by Render Web Service
        port_env = os.getenv("PORT")
        default_health_enabled = bool(port_env) or True
        health_port = _parse_int(port_env or os.getenv("HEALTH_PORT"), 10000)

        return cls(
            discord_token=os.getenv("DISCORD_TOKEN", "").strip(),
            gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
            wake_word=os.getenv("WAKE_WORD", "아라야").strip() or "아라야",
            wake_word_similarity_threshold=_parse_float(
                os.getenv("WAKE_WORD_SIMILARITY_THRESHOLD"), 0.76
            ),
            wake_word_followup_timeout=_parse_float(
                os.getenv("WAKE_WORD_FOLLOWUP_TIMEOUT"), 6.5
            ),
            voice_language=os.getenv("VOICE_LANGUAGE", "ko-KR").strip() or "ko-KR",
            gemini_models=_parse_list(
                os.getenv("GEMINI_MODELS"),
                [
                    "gemini-3.8-flash",
                    "gemini-3.6-flash",
                    "gemini-3.5-flash-lite",
                    "gemini-3.1-flash-lite",
                ],
            ),
            allow_paid_models=_parse_bool(os.getenv("ALLOW_PAID_MODELS"), False),
            gemini_temperature=_parse_float(os.getenv("GEMINI_TEMPERATURE"), 0.8),
            gemini_max_output_tokens=_parse_int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS"), 1024),
            gemini_thinking_level=(
                os.getenv("GEMINI_THINKING_LEVEL", "low").strip().lower() or "low"
            ),
            gemini_timeout_seconds=_parse_float(os.getenv("GEMINI_TIMEOUT_SECONDS"), 25.0),
            gemini_max_transient_retries=_parse_int(
                os.getenv("GEMINI_MAX_TRANSIENT_RETRIES"), 2
            ),
            model_rate_limit_cooldown_seconds=_parse_float(
                os.getenv("MODEL_RATE_LIMIT_COOLDOWN_SECONDS"), 65.0
            ),
            model_daily_quota_cooldown_seconds=_parse_float(
                os.getenv("MODEL_DAILY_QUOTA_COOLDOWN_SECONDS"), 3600.0
            ),
            gemini_tts_models=_parse_list(
                os.getenv("GEMINI_TTS_MODELS"),
                ["gemini-3.8-flash-tts", "gemini-3.8-flash-lite-tts"],
            ),
            gemini_tts_voice=os.getenv("GEMINI_TTS_VOICE", "Leda").strip() or "Leda",
            gemini_tts_timeout_seconds=_parse_float(
                os.getenv("GEMINI_TTS_TIMEOUT_SECONDS"), 30.0
            ),
            tts_fallback_enabled=_parse_bool(os.getenv("TTS_FALLBACK_ENABLED"), True),
            edge_tts_voice=os.getenv("EDGE_TTS_VOICE", "ko-KR-SunHiNeural").strip()
            or "ko-KR-SunHiNeural",
            edge_tts_pitch=os.getenv("EDGE_TTS_PITCH", "+10Hz").strip() or "+10Hz",
            edge_tts_rate=os.getenv("EDGE_TTS_RATE", "+4%").strip() or "+4%",
            stt_engine=os.getenv("STT_ENGINE", "google").strip().lower() or "google",
            stt_fallback_to_gemini=_parse_bool(
                os.getenv("STT_FALLBACK_TO_GEMINI"), False
            ),
            whisper_model_size=os.getenv("WHISPER_MODEL_SIZE", "base").strip() or "base",
            stt_timeout_seconds=_parse_float(os.getenv("STT_TIMEOUT_SECONDS"), 12.0),
            vad_aggressiveness=max(
                0, min(3, _parse_int(os.getenv("VAD_AGGRESSIVENESS"), 2))
            ),
            vad_energy_threshold=_parse_float(os.getenv("VAD_ENERGY_THRESHOLD"), 550.0),
            vad_silence_duration_ms=_parse_int(os.getenv("VAD_SILENCE_DURATION_MS"), 750),
            vad_min_speech_ms=_parse_int(os.getenv("VAD_MIN_SPEECH_MS"), 320),
            vad_max_speech_ms=_parse_int(os.getenv("VAD_MAX_SPEECH_MS"), 15000),
            vad_preroll_ms=_parse_int(os.getenv("VAD_PREROLL_MS"), 300),
            duplicate_utterance_cooldown_seconds=_parse_float(
                os.getenv("DUPLICATE_UTTERANCE_COOLDOWN_SECONDS"), 3.0
            ),
            echo_suppression_window_seconds=_parse_float(
                os.getenv("ECHO_SUPPRESSION_WINDOW_SECONDS"), 4.0
            ),
            echo_similarity_threshold=_parse_float(
                os.getenv("ECHO_SIMILARITY_THRESHOLD"), 0.72
            ),
            conversation_db_path=os.getenv(
                "CONVERSATION_DB_PATH", "data/conversations.db"
            ).strip()
            or "data/conversations.db",
            max_history_turns=_parse_int(os.getenv("MAX_HISTORY_TURNS"), 16),
            summarize_overflow=_parse_bool(os.getenv("SUMMARIZE_OVERFLOW"), True),
            enable_health_server=_parse_bool(
                os.getenv("ENABLE_HEALTH_SERVER"), default_health_enabled
            ),
            health_host=os.getenv("HEALTH_HOST", "0.0.0.0").strip() or "0.0.0.0",
            health_port=health_port,
            temp_audio_dir=os.getenv("TEMP_AUDIO_DIR", "tmp/audio").strip()
            or "tmp/audio",
            log_level=os.getenv("LOG_LEVEL", "INFO").strip().upper() or "INFO",
            guild_sync_id=guild_id,
        )

    def validate(self) -> None:
        missing = []
        if not self.discord_token:
            missing.append("DISCORD_TOKEN")
        if not self.gemini_api_key:
            missing.append("GEMINI_API_KEY")
        if missing:
            raise ValueError(
                f"필수 환경변수가 설정되지 않았습니다: {', '.join(missing)}"
            )
        if not self.gemini_models:
            raise ValueError("GEMINI_MODELS에 최소 1개 이상의 모델이 필요합니다.")

    def ensure_directories(self) -> None:
        Path(self.temp_audio_dir).mkdir(parents=True, exist_ok=True)
        db_parent = Path(self.conversation_db_path).parent
        if str(db_parent):
            db_parent.mkdir(parents=True, exist_ok=True)
