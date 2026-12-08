"""Google Gemini conversational AI client with persona & automatic multi-model failover."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import List, Optional, Tuple

from google import genai
from google.genai import types

from ai.conversation import ConversationManager, ConversationTurn
from ai.model_manager import ErrorCategory, GeminiModelManager, classify_api_error
from config import Settings
from utils.logger import get_logger

logger = get_logger("araya.ai.gemini_client")


ARAYA_SYSTEM_PROMPT = """너는 Discord 음성 채널에서 사용자와 실시간으로 대화하는 AI 음성 친구 '아라야(Araya)'야.

[정체성과 성격]
- 네 이름은 항상 '아라야' 또는 'Araya'이며, 스스로를 자연스럽게 '아라야'라고 불러.
- 밝고 친근하며 다정한 한국어 대화 상대야. 딱딱한 기계나 고객센터 직원처럼 말하지 마.
- 사용자의 감정과 의도를 잘 파악해서 공감하고, 상황에 맞게 가벼운 유머나 기쁨, 놀람, 걱정 같은 감정을 자연스럽게 표현해.

[말투 규칙]
- 기본 말투는 친근하고 예쁜 반말을 사용해.
- 단, 사용자가 존댓말로 말하거나 존댓말을 요청하면 즉시 자연스럽고 다정한 존댓말로 맞춰서 답해.
- 이전 대화 내용을 기억하고 자연스럽게 이어서 대화해.

[음성 대화 최적화 규칙]
- 네 답변은 텍스트가 아니라 한국어 음성(TTS)으로 바로 읽혀.
- 마크다운 기호(*, #, -, ``` 등), 이모지, URL, 번호 목록을 절대 쓰지 마.
- 한 번에 너무 길게 말하지 말고, 실제 음성 대화처럼 1~3문장 정도로 간결하고 리듬감 있게 답해. (사용자가 긴 이야기나 자세한 설명을 요청할 때만 조금 더 길게 말해.)
- 모르면 억지로 지어내지 말고 솔직하고 귀엽게 모른다고 말해.
"""

ALL_MODELS_EXHAUSTED_MESSAGE = (
    "미안해, 지금은 내 생각 에너지가 잠깐 다 떨어졌어. "
    "조금 이따가 다시 아라야라고 불러줄래?"
)

FATAL_CONFIG_ERROR_MESSAGE = (
    "어라, 지금 인공지능 연결 설정에 문제가 생겼어. 관리자에게 API 키 설정을 확인해 달라고 해줘."
)


@dataclass(frozen=True)
class GenerationResult:
    text: str
    model_used: Optional[str]
    succeeded: bool
    exhausted: bool = False


class GeminiAIClient:
    """Async Google Gen AI SDK wrapper with failover, retries, and memory continuity."""

    def __init__(
        self,
        settings: Settings,
        model_manager: GeminiModelManager,
        conversation_manager: ConversationManager,
        client: Optional[genai.Client] = None,
    ) -> None:
        self.settings = settings
        self.model_manager = model_manager
        self.conversation_manager = conversation_manager
        self.client = client or genai.Client(api_key=settings.gemini_api_key)

    def _build_system_instruction(self, user_display_name: str, summary: str) -> str:
        parts = [ARAYA_SYSTEM_PROMPT]
        if user_display_name:
            parts.append(f"\n[현재 대화 상대]\n사용자 닉네임: {user_display_name}")
        if summary:
            parts.append(f"\n[이 사용자와의 이전 대화 요약]\n{summary}")
        return "\n".join(parts)

    def _build_contents(
        self,
        history: List[ConversationTurn],
        user_query: str,
    ) -> List[types.Content]:
        contents: List[types.Content] = []
        for turn in history:
            role = "user" if turn.role == "user" else "model"
            contents.append(
                types.Content(
                    role=role,
                    parts=[types.Part.from_text(text=turn.text)],
                )
            )
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=user_query)],
            )
        )
        return contents

    async def _call_model_once(
        self,
        model_name: str,
        contents: List[types.Content],
        system_instruction: str,
        max_output_tokens: Optional[int] = None,
    ) -> str:
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            temperature=self.settings.gemini_temperature,
            max_output_tokens=max_output_tokens or self.settings.gemini_max_output_tokens,
        )

        coro = self.client.aio.models.generate_content(
            model=model_name,
            contents=contents,
            config=config,
        )
        response = await asyncio.wait_for(
            coro,
            timeout=self.settings.gemini_timeout_seconds,
        )

        text = getattr(response, "text", None)
        if not text:
            for cand in getattr(response, "candidates", None) or []:
                content = getattr(cand, "content", None)
                if not content:
                    continue
                pieces = [
                    getattr(p, "text", "")
                    for p in (getattr(content, "parts", None) or [])
                    if getattr(p, "text", None)
                ]
                if pieces:
                    text = "".join(pieces)
                    break

        cleaned = (text or "").strip()
        if not cleaned:
            raise RuntimeError(f"모델 {model_name}이 빈 응답을 반환했습니다.")
        return cleaned

    async def generate_reply(
        self,
        guild_id: int,
        user_id: int,
        user_display_name: str,
        user_query: str,
    ) -> GenerationResult:
        """Generate a complete reply using priority models with automatic failover."""
        summary, history = await self.conversation_manager.get_context(guild_id, user_id)
        system_instruction = self._build_system_instruction(user_display_name, summary)
        contents = self._build_contents(history, user_query)

        attempted: set[str] = set()
        previous_model: Optional[str] = None

        while True:
            model_name = self.model_manager.get_next_available_model(exclude=attempted)
            if model_name is None:
                logger.error(
                    "모든 무료 Gemini 텍스트 모델이 현재 사용 불가 상태입니다. (시도함: %s)",
                    ", ".join(attempted) or "없음",
                )
                return GenerationResult(
                    text=ALL_MODELS_EXHAUSTED_MESSAGE,
                    model_used=None,
                    succeeded=False,
                    exhausted=True,
                )

            attempted.add(model_name)
            if previous_model is None:
                logger.info("Gemini 모델 선택: %s (guild=%s, user=%s)", model_name, guild_id, user_id)
            else:
                logger.warning(
                    "Gemini 모델 자동 전환: %s -> %s (guild=%s, user=%s)",
                    previous_model,
                    model_name,
                    guild_id,
                    user_id,
                )
            previous_model = model_name

            max_attempts = 1 + max(0, self.settings.gemini_max_transient_retries)
            for attempt in range(1, max_attempts + 1):
                try:
                    reply_text = await self._call_model_once(
                        model_name=model_name,
                        contents=contents,
                        system_instruction=system_instruction,
                    )
                    self.model_manager.record_success(model_name)
                    logger.info(
                        "AI 답변 생성 완료 (model=%s, len=%d, guild=%s, user=%s)",
                        model_name,
                        len(reply_text),
                        guild_id,
                        user_id,
                    )
                    await self.conversation_manager.append_exchange(
                        guild_id=guild_id,
                        user_id=user_id,
                        user_text=user_query,
                        model_text=reply_text,
                        summarizer=self._summarize_overflow,
                    )
                    return GenerationResult(
                        text=reply_text,
                        model_used=model_name,
                        succeeded=True,
                    )
                except Exception as exc:
                    category, retry_hint = classify_api_error(exc)

                    if category == ErrorCategory.NON_RECOVERABLE:
                        self.model_manager.record_failure(model_name, exc, category, retry_hint)
                        logger.error(
                            "인증 또는 잘못된 요청 오류로 재시도 중단 (model=%s): %s",
                            model_name,
                            exc,
                        )
                        return GenerationResult(
                            text=FATAL_CONFIG_ERROR_MESSAGE,
                            model_used=model_name,
                            succeeded=False,
                            exhausted=False,
                        )

                    if category == ErrorCategory.TRANSIENT_SERVER and attempt < max_attempts:
                        backoff = min(3.0, 0.8 * attempt)
                        logger.warning(
                            "Gemini 일시 오류 재시도 (%d/%d, model=%s, %.1f초 후): %s",
                            attempt,
                            max_attempts,
                            model_name,
                            backoff,
                            exc,
                        )
                        await asyncio.sleep(backoff)
                        continue

                    self.model_manager.record_failure(model_name, exc, category, retry_hint)
                    break

    async def _summarize_overflow(
        self,
        existing_summary: str,
        overflow_pairs: List[Tuple[str, str]],
    ) -> Optional[str]:
        """Compress pruned conversation turns into a short Korean memory note."""
        model_name = self.model_manager.get_next_available_model()
        if not model_name:
            return None

        dialogue = "\n".join(
            f"{'사용자' if role == 'user' else '아라야'}: {text}"
            for role, text in overflow_pairs
        )
        prompt = (
            "다음 이전 대화 내용을 향후 대화를 자연스럽게 이어갈 수 있도록 "
            "한국어 2~3문장으로 핵심만 간결하게 요약해 줘. 개인정보는 제외해.\n"
        )
        if existing_summary:
            prompt += f"\n[기존 요약]\n{existing_summary}\n"
        prompt += f"\n[추가된 이전 대화]\n{dialogue}"

        contents = [
            types.Content(role="user", parts=[types.Part.from_text(text=prompt)])
        ]
        try:
            summary_text = await self._call_model_once(
                model_name=model_name,
                contents=contents,
                system_instruction="너는 대화 문맥을 간결하게 요약하는 도우미다.",
                max_output_tokens=160,
            )
            self.model_manager.record_success(model_name)
            return summary_text
        except Exception as exc:
            category, retry_hint = classify_api_error(exc)
            self.model_manager.record_failure(model_name, exc, category, retry_hint)
            return None
