"""Korean Speech-to-Text engine optimized for Render Free Tier (512MB RAM)."""

from __future__ import annotations

import asyncio
import io
from typing import Optional

from google import genai
from google.genai import types

from ai.model_manager import GeminiModelManager, classify_api_error
from config import Settings
from utils.audio_utils import pcm_to_wav_bytes
from utils.logger import get_logger

logger = get_logger("araya.audio.stt")

# 음성 전사는 지연이 생명입니다. Gemini 3.x는 thinking이 기본 ON이라 그대로 두면
# 몇 초짜리 발화가 10초 이상 걸려 타임아웃되므로 thinking을 최소화합니다.
_STT_THINKING_LEVEL = "low"


def _build_stt_config() -> Optional[types.GenerateContentConfig]:
    try:
        return types.GenerateContentConfig(
            thinking_config=types.ThinkingConfig(thinking_level=_STT_THINKING_LEVEL)
        )
    except Exception:
        return None


def _looks_like_thinking_rejection(exc: Exception) -> bool:
    msg = str(exc).upper()
    return any(
        key in msg
        for key in ("THINKING", "INVALID_ARGUMENT", "400", "UNSUPPORTED", "INVALID VALUE")
    )


class SpeechToTextEngine:
    """Converts 16kHz 16-bit mono PCM audio into Korean text.

    Supported backends (`STT_ENGINE`):
    - 'google' (default): Lightweight SpeechRecognition Google Speech API
      (ideal for Render Free 512MB RAM; zero Gemini quota used on non-wake-word speech).
    - 'faster_whisper': Local CTranslate2 Whisper (for self-hosted >=2GB RAM servers).
    - 'gemini': Uses Gemini multimodal audio transcription directly via Google Gen AI SDK.
    """

    def __init__(
        self,
        settings: Settings,
        gemini_client: Optional[genai.Client] = None,
        model_manager: Optional[GeminiModelManager] = None,
    ) -> None:
        self.settings = settings
        self.engine = settings.stt_engine
        self.language = settings.voice_language
        self._gemini_client = gemini_client
        self._model_manager = model_manager
        self._whisper_model = None

        if self.engine == "faster_whisper":
            self._init_faster_whisper()

        logger.info("STT 엔진 초기화 완료: backend=%s, language=%s", self.engine, self.language)

    def _init_faster_whisper(self) -> None:
        try:
            from faster_whisper import WhisperModel  # type: ignore

            self._whisper_model = WhisperModel(
                self.settings.whisper_model_size,
                device="cpu",
                compute_type="int8",
            )
            logger.info("faster-whisper 모델 로드 완료: %s", self.settings.whisper_model_size)
        except Exception as exc:
            logger.warning(
                "faster-whisper 로드 실패(%s), 'google' STT 엔진으로 자동 전환합니다.",
                exc,
            )
            self.engine = "google"

    async def transcribe(self, pcm16k_mono: bytes) -> Optional[str]:
        if not pcm16k_mono:
            return None

        wav_bytes = pcm_to_wav_bytes(pcm16k_mono, sample_rate=16000, channels=1, sample_width=2)

        text: Optional[str] = None
        if self.engine == "faster_whisper" and self._whisper_model is not None:
            text = await self._transcribe_faster_whisper(wav_bytes)
        elif self.engine == "gemini":
            text = await self._transcribe_gemini(wav_bytes)
        else:
            text = await self._transcribe_google_sr(wav_bytes)

        if not text and self.settings.stt_fallback_to_gemini and self.engine != "gemini":
            text = await self._transcribe_gemini(wav_bytes)

        return text.strip() if text and text.strip() else None

    async def _transcribe_google_sr(self, wav_bytes: bytes) -> Optional[str]:
        def _run() -> Optional[str]:
            import speech_recognition as sr  # type: ignore

            recognizer = sr.Recognizer()
            with sr.AudioFile(io.BytesIO(wav_bytes)) as source:
                audio_data = recognizer.record(source)
            try:
                return recognizer.recognize_google(audio_data, language=self.language)
            except sr.UnknownValueError:
                return None
            except sr.RequestError as exc:
                logger.warning("Google Speech STT 요청 오류: %s", exc)
                return None

        try:
            return await asyncio.wait_for(
                asyncio.to_thread(_run),
                timeout=self.settings.stt_timeout_seconds,
            )
        except asyncio.TimeoutError:
            logger.warning("Google Speech STT 타임아웃 (%.1f초)", self.settings.stt_timeout_seconds)
            return None
        except Exception as exc:
            logger.warning("Google Speech STT 처리 예외: %s", exc)
            return None

    async def _transcribe_faster_whisper(self, wav_bytes: bytes) -> Optional[str]:
        def _run() -> Optional[str]:
            lang_code = self.language.split("-")[0]
            segments, _ = self._whisper_model.transcribe(
                io.BytesIO(wav_bytes),
                language=lang_code,
                vad_filter=False,
                beam_size=1,
            )
            joined = " ".join(seg.text.strip() for seg in segments if seg.text.strip())
            return joined or None

        try:
            return await asyncio.wait_for(
                asyncio.to_thread(_run),
                timeout=self.settings.stt_timeout_seconds,
            )
        except asyncio.TimeoutError:
            logger.warning("faster-whisper STT 타임아웃")
            return None
        except Exception as exc:
            logger.warning("faster-whisper STT 처리 예외: %s", exc)
            return None

    async def _transcribe_gemini(self, wav_bytes: bytes) -> Optional[str]:
        if self._gemini_client is None or self._model_manager is None:
            return None

        prompt = (
            "다음 한국어 음성을 들리는 그대로 정확하게 받아적어 줘. "
            "설명이나 따옴표 없이 받아쓴 문장만 출력해. 알아들을 수 없으면 빈 문자열만 출력해."
        )
        contents = [
            types.Part.from_text(text=prompt),
            types.Part.from_bytes(data=wav_bytes, mime_type="audio/wav"),
        ]
        config = _build_stt_config()

        attempted: set[str] = set()
        revived = False
        while True:
            model_name = self._model_manager.get_next_available_model(exclude=attempted)
            if model_name is None:
                if not revived and self._model_manager.revive_if_all_dead():
                    revived = True
                    continue
                return None
            attempted.add(model_name)

            async def _request(
                cfg: Optional[types.GenerateContentConfig],
                _model: str = model_name,
            ) -> object:
                return await asyncio.wait_for(
                    self._gemini_client.aio.models.generate_content(
                        model=_model,
                        contents=contents,
                        config=cfg,
                    ),
                    timeout=self.settings.stt_timeout_seconds,
                )

            try:
                try:
                    response = await _request(config)
                except Exception as exc:
                    # thinking 설정을 거부하는 모델/구버전 SDK는 설정 없이 1회 재시도
                    if config is None or not _looks_like_thinking_rejection(exc):
                        raise
                    logger.warning(
                        "STT 모델이 thinking 설정을 거부 → 설정 없이 재시도: %s", exc
                    )
                    response = await _request(None)
                self._model_manager.record_success(model_name)
                return (getattr(response, "text", None) or "").strip() or None
            except Exception as exc:
                category, retry_hint = classify_api_error(exc)
                self._model_manager.record_failure(model_name, exc, category, retry_hint)
                # 다음 가용 모델로 계속 시도
                continue
