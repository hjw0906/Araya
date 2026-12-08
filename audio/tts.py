"""Gemini TTS primary synthesizer with multi-model failover and optional Edge TTS fallback."""

from __future__ import annotations

import asyncio
import base64
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

from google import genai
from google.genai import types

from ai.model_manager import ErrorKind, classify_api_error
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

DEFAULT_PCM_MIME = "audio/L16;codec=pcm;rate=24000"

# Gemini 3.8 TTS는 입력 텍스트를 '대본 그대로' 읽기 때문에 스타일 지시문을 본문에
# 섮으면 그대로 낭독됩니다. 스타일은 speech_metadata.style로만 전달해야 합니다.
ARAYA_TTS_STYLE_METADATA = (
    "cheerful, friendly, warm youthful female voice, natural conversational pace, "
    "clear Korean pronunciation"
)

# Gemini 3.8 TTS 모델은 Gemini API에서 generateContent의 speechConfig를 거부하고
# Interactions API(response_format=audio)로만 음성 지정을 받아들입니다.
_INTERACTIONS_TTS_MODEL_PREFIXES = ("gemini-3.8",)


class _InteractionsUnsupported(Exception):
    """설치된 SDK가 Interactions TTS API를 제공하지 않을 때 사용합니다."""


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
                if not audio_bytes:
                    raise RuntimeError(f"Gemini TTS 모델 {model_name}이 빈 오디오를 반환했습니다.")

                audio_data, ext = self._normalize_audio_payload(audio_bytes, mime_type)
                file_path = write_temp_audio_file(
                    audio_data,
                    temp_dir=self.settings.temp_audio_dir,
                    suffix=ext,
                    prefix="araya_gemini_",
                )
                self._safe_record_gemini_success(model_name)
                logger.info(
                    "Gemini TTS 합성 완료 (model=%s, bytes=%d, file=%s)",
                    model_name,
                    len(audio_data),
                    file_path.name,
                )
                return SynthesizedAudio(
                    file_path=file_path,
                    engine="gemini-tts",
                    model_or_voice=f"{model_name}:{self.settings.gemini_tts_voice}",
                )
            except Exception as exc:
                category, retry_hint = classify_api_error(exc)
                self._safe_record_gemini_failure(model_name, exc, category, retry_hint)
                if category == ErrorKind.NON_RECOVERABLE:
                    logger.error("Gemini TTS 복구 불가(인증) 오류 → 대체 엔진으로 전환: %s", exc)
                    break
                logger.warning(
                    "Gemini TTS 실패 (model=%s, 사유=%s) → 다음 모델 시도: %s",
                    model_name,
                    category.value,
                    exc,
                )

        if not self.tts_manager.edge_fallback_enabled:
            logger.error("모든 Gemini TTS 모델 사용 불가 및 Edge TTS 대체 비활성화 상태입니다.")
            return None

        logger.warning(
            "모든 Gemini TTS 모델 실패 -> Edge TTS 대체 엔진 사용 (%s)",
            self.settings.edge_tts_voice,
        )
        return await self._synthesize_edge_tts(cleaned)

    def _safe_record_gemini_success(self, model_name: str) -> None:
        """통계 기록 실패가 음성 합성/재생을 막지 않도록 감쌉니다."""
        try:
            self.tts_manager.record_gemini_success(model_name)
        except Exception as exc:  # pragma: no cover - 방어적 경로
            logger.debug("TTS 성공 통계 기록 실패(무시): %s", exc)

    def _safe_record_gemini_failure(
        self,
        model_name: str,
        exc: Exception,
        category: ErrorKind,
        retry_hint: Optional[float],
    ) -> None:
        """통계 기록 실패가 TTS 파이프라인 전체를 죽이지 않도록 감쌉니다."""
        try:
            self.tts_manager.record_gemini_failure(model_name, exc, category, retry_hint)
        except Exception as stats_exc:  # pragma: no cover - 방어적 경로
            logger.debug("TTS 실패 통계 기록 실패(무시): %s", stats_exc)

    def _voice_configs(self) -> list[types.SpeechConfig]:
        """SDK 버전별 voice 필드 이름 차이를 흡수한 SpeechConfig 후보들을 만듭니다."""
        configs: list[types.SpeechConfig] = []
        voice = self.settings.gemini_tts_voice
        for kwargs in ({"voice_name": voice}, {"voice": voice}):
            try:
                configs.append(
                    types.SpeechConfig(
                        voice_config=types.VoiceConfig(
                            prebuilt_voice_config=types.PrebuiltVoiceConfig(**kwargs)
                        )
                    )
                )
            except Exception:
                continue
        if not configs:
            configs.append(types.SpeechConfig())
        return configs

    async def _call_gemini_tts(self, model_name: str, text: str) -> Tuple[bytes, str]:
        if model_name.lower().startswith(_INTERACTIONS_TTS_MODEL_PREFIXES):
            try:
                return await self._call_interactions_tts(model_name, text)
            except _InteractionsUnsupported as exc:
                logger.warning(
                    "Interactions TTS API를 사용할 수 없어 generateContent로 재시도 (model=%s): %s",
                    model_name,
                    exc,
                )
        return await self._call_generate_content_tts(model_name, text)

    async def _call_interactions_tts(self, model_name: str, text: str) -> Tuple[bytes, str]:
        """Gemini 3.8 TTS용 Interactions API 호출 (텍스트는 대본, 스타일은 메타데이터)."""
        create = getattr(getattr(self.client.aio, "interactions", None), "create", None)
        if not callable(create):
            raise _InteractionsUnsupported("client.aio.interactions.create를 찾을 수 없습니다.")

        try:
            interaction = await asyncio.wait_for(
                create(
                    model=model_name,
                    input=[
                        {
                            "type": "user_input",
                            "content": [
                                {
                                    "type": "text",
                                    "text": text,
                                    "annotations": [
                                        {
                                            "type": "speech_metadata",
                                            "style": ARAYA_TTS_STYLE_METADATA,
                                        }
                                    ],
                                }
                            ],
                        }
                    ],
                    response_format={"type": "audio"},
                    generation_config={
                        "speech_config": [{"voice": self.settings.gemini_tts_voice}]
                    },
                ),
                timeout=self.settings.gemini_tts_timeout_seconds,
            )
        except (AttributeError, TypeError, NotImplementedError) as exc:
            raise _InteractionsUnsupported(str(exc)) from exc

        audio = self._extract_interaction_audio(interaction)
        if audio is not None:
            return audio
        raise RuntimeError(
            f"Gemini TTS 모델 {model_name} Interactions 응답에 오디오 데이터가 없습니다."
        )

    @staticmethod
    def _decode_audio_bytes(data: object) -> bytes:
        if not data:
            return b""
        if isinstance(data, str):
            try:
                return base64.b64decode(data)
            except Exception:
                return b""
        try:
            return bytes(data)  # type: ignore[arg-type]
        except Exception:
            return b""

    def _extract_interaction_audio(
        self, interaction: object
    ) -> Optional[Tuple[bytes, str]]:
        """Interactions 응답에서 오디오(base64/bytes)를 찾아 (데이터, MIME)로 돌려줍니다."""
        candidates: list[object] = []
        output_audio = getattr(interaction, "output_audio", None)
        if output_audio is not None:
            candidates.append(output_audio)
        for step in getattr(interaction, "steps", None) or []:
            if getattr(step, "type", None) != "model_output":
                continue
            candidates.extend(getattr(step, "content", None) or [])

        for item in candidates:
            if getattr(item, "type", None) == "text":
                continue
            raw = self._decode_audio_bytes(getattr(item, "data", None))
            if raw:
                mime = getattr(item, "mime_type", None) or "audio/wav"
                return raw, mime
        return None

    async def _call_generate_content_tts(
        self, model_name: str, text: str
    ) -> Tuple[bytes, str]:
        """구형(2.5/3.1) TTS 모델용 generateContent 경로."""
        prompt = f"{ARAYA_TTS_STYLE_INSTRUCTION}{text}"
        last_exc: Optional[Exception] = None

        for speech_config in self._voice_configs():
            config = types.GenerateContentConfig(
                response_modalities=["AUDIO"],
                speech_config=speech_config,
            )
            try:
                response = await asyncio.wait_for(
                    self.client.aio.models.generate_content(
                        model=model_name,
                        contents=prompt,
                        config=config,
                    ),
                    timeout=self.settings.gemini_tts_timeout_seconds,
                )
            except Exception as exc:
                last_exc = exc
                if any(
                    key in str(exc).upper()
                    for key in ("VOICE", "SPEECH_CONFIG", "INVALID_ARGUMENT", "400")
                ):
                    # voice 필드 이름 불일치일 수 있으므로 다음 후보 설정으로 재시도
                    continue
                raise

            audio = self._extract_audio_payload(response)
            if audio is not None:
                return audio
            last_exc = RuntimeError(
                f"Gemini TTS 모델 {model_name} 응답에 오디오 데이터가 없습니다."
            )

        assert last_exc is not None
        raise last_exc

    @staticmethod
    def _extract_audio_payload(response: object) -> Optional[Tuple[bytes, str]]:
        parts = list(getattr(response, "parts", None) or [])
        for candidate in getattr(response, "candidates", None) or []:
            content = getattr(candidate, "content", None)
            if content:
                parts.extend(getattr(content, "parts", None) or [])

        for part in parts:
            inline_data = getattr(part, "inline_data", None)
            if inline_data is None or not getattr(inline_data, "data", None):
                continue
            raw_data = inline_data.data
            if isinstance(raw_data, str):
                try:
                    raw_data = base64.b64decode(raw_data)
                except Exception:
                    continue
            mime = getattr(inline_data, "mime_type", None) or DEFAULT_PCM_MIME
            if raw_data:
                return bytes(raw_data), mime
        return None

    def _normalize_audio_payload(self, audio_bytes: bytes, mime_type: str) -> Tuple[bytes, str]:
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
        except ImportError as exc:
            self._safe_record_edge_failure(exc)
            logger.error("edge-tts가 설치되지 않아 대체 TTS를 사용할 수 없습니다: %s", exc)
            return None

        file_path: Optional[Path] = None
        try:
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

            self._safe_record_edge_success()
            logger.info("Edge TTS 합성 완료 (voice=%s)", self.settings.edge_tts_voice)
            return SynthesizedAudio(
                file_path=file_path,
                engine="edge-tts",
                model_or_voice=self.settings.edge_tts_voice,
            )
        except Exception as exc:
            if file_path is not None:
                try:
                    file_path.unlink(missing_ok=True)
                except OSError:
                    pass
            self._safe_record_edge_failure(exc)
            logger.error("Edge TTS 대체 엔진도 실패 → 음성 출력 불가: %s", exc)
            return None

    def _safe_record_edge_success(self) -> None:
        try:
            self.tts_manager.record_edge_success()
        except Exception as exc:  # pragma: no cover
            logger.debug("Edge TTS 성공 통계 기록 실패(무시): %s", exc)

    def _safe_record_edge_failure(self, exc: Exception) -> None:
        try:
            self.tts_manager.record_edge_failure(exc)
        except Exception as stats_exc:  # pragma: no cover
            logger.debug("Edge TTS 실패 통계 기록 실패(무시): %s", stats_exc)
