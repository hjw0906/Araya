"""Gemini TTS primary synthesizer with multi-model failover and optional Edge TTS fallback."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from google import genai
from google.genai import types

from ai.model_manager import ErrorCategory, classify_api_error
from ai.tts_manager import TTSModelManager
from config import Settings
from utils.audio_utils import (
    clean_text_for_tts,
    parse_sample_rate_from_mime,
    pcm_to_wav_bytes,
    write_temp_audio_file,
)
from utils.logger import get_logger

logger = get_logger("araya.audio.tts")

ARAYA_TTS_STYLE_INSTRUCTION = (
    "다음 한국어 대사를 밝고 명랑하며 귀엽고 사랑스러운 젊은 여성 캐릭터(성인 성우 연기 스타일)의 "
    "목소리로 자연스럽게 말해 줘. 음높이는 약간 높고 부드러우며 한국어 발음이 또렷해야 해. "
    "지나치게 날카롭거나 과장하지 말고, 문장의 감정에 맞춰 자연스러운 대화 속도로 읽어 줘.\n\n"
)


@dataclass(frozen=True)
class SynthesizedAudio:
    file_path: Path
    engine: str
    model_or_voice: str


class ArayaTTSEngine:
    """Synthesizes Araya's Korean character voice via Gemini TTS with Edge TTS fallback."""

    def __init__(
        self,
        settings: Settings,
        tts_manager: TTSModelManager,
        client: Optional[genai.Client] = None,
    ) -> None:
        self.settings = settings
        self.tts_manager = tts_manager
        self.client = client or genai.Client(api_key=settings.gemini_api_key)

    async def synthesize_to_file(self, text: str) -> Optional[SynthesizedAudio]:
        """Synthesize spoken audio for `text` into a temporary audio file."""
        cleaned = clean_text_for_tts(text)
        if not cleaned:
            return None

        attempted: set[str] = set()
        previous_model: Optional[str] = None

        while True:
            available = [
                m
                for m in self.tts_manager.get_available_gemini_tts_models()
                if m not in attempted
            ]
            if not available:
                break

            model_name = available[0]
            attempted.add(model_name)

            if previous_model is None:
                logger.info(
                    "TTS 모델 선택: %s (voice=%s)",
                    model_name,
                    self.settings.gemini_tts_voice,
                )
            else:
                logger.warning("TTS 모델 자동 전환: %s -> %s", previous_model, model_name)
            previous_model = model_name

            try:
                audio_bytes, mime_type = await self._call_gemini_tts(model_name, cleaned)
                wav_bytes, ext = self._normalize_audio_payload(audio_bytes, mime_type)
                file_path = write_temp_audio_file(
                    wav_bytes,
                    temp_dir=self.settings.temp_audio_dir,
                    suffix=ext,
                    prefix="araya_gemini_",
                )
                self.tts_manager.record_gemini_success(model_name)
                return SynthesizedAudio(
                    file_path=file_path,
                    engine="gemini-tts",
                    model_or_voice=f"{model_name}:{self.settings.gemini_tts_voice}",
                )
            except Exception as exc:
                category, retry_hint = classify_api_error(exc)
                self.tts_manager.record_gemini_failure(model_name, exc, category, retry_hint)
                if category == ErrorCategory.NON_RECOVERABLE:
                    logger.error("Gemini TTS 복구 불가 오류: %s", exc)
                    break

        if not self.tts_manager.edge_fallback_enabled:
            logger.error("모든 Gemini TTS 모델 사용 불가 및 Edge TTS 대체 비활성화 상태입니다.")
            return None

        logger.warning(
            "모든 Gemini TTS 모델 실패 -> Edge TTS 대체 엔진 사용 (%s)",
            self.settings.edge_tts_voice,
        )
        return await self._synthesize_edge_tts(cleaned)

    async def _call_gemini_tts(self, model_name: str, text: str) -> tuple[bytes, str]:
        prompt = f"{ARAYA_TTS_STYLE_INSTRUCTION}{text}"
        config = types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=self.settings.gemini_tts_voice
                    )
                )
            ),
        )

        response = await asyncio.wait_for(
            self.client.aio.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            ),
            timeout=self.settings.gemini_tts_timeout_seconds,
        )

        for candidate in getattr(response, "candidates", None) or []:
            content = getattr(candidate, "content", None)
            if not content:
                continue
            for part in getattr(content, "parts", None) or []:
                inline_data = getattr(part, "inline_data", None)
                if inline_data and getattr(inline_data, "data", None):
                    raw_data = inline_data.data
                    if isinstance(raw_data, str):
                        raw_data = base64.b64decode(raw_data)
                    mime = getattr(inline_data, "mime_type", None) or "audio/L16;codec=pcm;rate=24000"
                    return bytes(raw_data), mime

        raise RuntimeError(f"Gemini TTS 모델 {model_name} 응답에 오디오 데이터가 없습니다.")

    def _normalize_audio_payload(self, audio_bytes: bytes, mime_type: str) -> tuple[bytes, str]:
        lower_mime = (mime_type or "").lower()
        if audio_bytes.startswith(b"RIFF"):
            return audio_bytes, ".wav"
        if "mpeg" in lower_mime or "mp3" in lower_mime:
            return audio_bytes, ".mp3"
        if "ogg" in lower_mime or "opus" in lower_mime:
            return audio_bytes, ".ogg"

        sample_rate = parse_sample_rate_from_mime(mime_type, default=24000)
        wav_bytes = pcm_to_wav_bytes(
            audio_bytes,
            sample_rate=sample_rate,
            channels=1,
            sample_width=2,
        )
        return wav_bytes, ".wav"

    async def _synthesize_edge_tts(self, text: str) -> Optional[SynthesizedAudio]:
        try:
            import edge_tts  # type: ignore

            communicate = edge_tts.Communicate(
                text=text,
                voice=self.settings.edge_tts_voice,
                pitch=self.settings.edge_tts_pitch,
                rate=self.settings.edge_tts_rate,
            )
            file_path = write_temp_audio_file(
                b"",
                temp_dir=self.settings.temp_audio_dir,
                suffix=".mp3",
                prefix="araya_edge_",
            )
            await asyncio.wait_for(
                communicate.save(str(file_path)),
                timeout=self.settings.gemini_tts_timeout_seconds,
            )
            if not file_path.exists() or file_path.stat().st_size == 0:
                raise RuntimeError("Edge TTS가 빈 오디오 파일을 생성했습니다.")

            self.tts_manager.record_edge_success()
            return SynthesizedAudio(
                file_path=file_path,
                engine="edge-tts",
                model_or_voice=self.settings.edge_tts_voice,
            )
        except Exception as exc:
            self.tts_manager.record_edge_failure(exc)
            return None
