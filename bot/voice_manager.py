"""Guild voice session manager coordinating receiver, STT, wake-word, AI, and TTS."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import discord
from discord.ext import voice_recv

from ai.gemini_client import GeminiAIClient
from audio.dave_patch import apply_voice_recv_dave_patch
from audio.player import GuildAudioPlayer
from audio.receiver import ArayaAudioSink, CapturedUtterance
from audio.stt import SpeechToTextEngine
from audio.tts import ArayaTTSEngine
from audio.wake_word import WakeWordDetector
from config import Settings
from utils.logger import get_logger

logger = get_logger("araya.bot.voice_manager")


@dataclass
class UserDialogueState:
    awaiting_followup_until: float = 0.0
    last_processed_query: str = ""
    last_processed_at: float = 0.0
    processing_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class GuildVoiceSession:
    guild_id: int
    voice_client: voice_recv.VoiceRecvClient
    sink: ArayaAudioSink
    player: GuildAudioPlayer
    user_states: Dict[int, UserDialogueState] = field(default_factory=dict)
    active_tasks: set[asyncio.Task] = field(default_factory=set)

    def get_user_state(self, user_id: int) -> UserDialogueState:
        state = self.user_states.get(user_id)
        if state is None:
            state = UserDialogueState()
            self.user_states[user_id] = state
        return state


class VoiceSessionManager:
    """Manages active Discord voice connections across guilds."""

    def __init__(
        self,
        bot: discord.Client,
        settings: Settings,
        stt_engine: SpeechToTextEngine,
        ai_client: GeminiAIClient,
        tts_engine: ArayaTTSEngine,
    ) -> None:
        self.bot = bot
        self.settings = settings
        self.stt_engine = stt_engine
        self.ai_client = ai_client
        self.tts_engine = tts_engine
        self.wake_word_detector = WakeWordDetector(
            wake_word=settings.wake_word,
            similarity_threshold=settings.wake_word_similarity_threshold,
        )

        self._sessions: Dict[int, GuildVoiceSession] = {}
        self._guild_locks: Dict[int, asyncio.Lock] = {}

    @property
    def active_session_count(self) -> int:
        return len(self._sessions)

    def _get_guild_lock(self, guild_id: int) -> asyncio.Lock:
        lock = self._guild_locks.get(guild_id)
        if lock is None:
            lock = asyncio.Lock()
            self._guild_locks[guild_id] = lock
        return lock

    def is_connected(self, guild_id: int) -> bool:
        session = self._sessions.get(guild_id)
        return bool(session and session.voice_client.is_connected())

    async def join_channel(self, channel: discord.VoiceChannel) -> Tuple[bool, str]:
        guild_id = channel.guild.id
        lock = self._get_guild_lock(guild_id)

        async with lock:
            existing = self._sessions.get(guild_id)
            if existing is not None:
                vc = existing.voice_client
                if vc.is_connected() and vc.channel and vc.channel.id == channel.id:
                    if not vc.is_listening():
                        vc.listen(existing.sink)
                        existing.sink.start_flusher()
                    return True, f"이미 **{channel.name}** 음성 채널에 들어가 있어! '{self.settings.wake_word}'라고 불러줘."

                logger.info(
                    "음성 채널 이동 준비 (guild=%s, %s -> %s)",
                    guild_id,
                    vc.channel.name if vc.channel else "없음",
                    channel.name,
                )
                await self._teardown_session_unlocked(guild_id, disconnect=False)
                if vc.is_connected():
                    try:
                        await vc.move_to(channel)
                        self._attach_pipeline(guild_id, vc)
                        logger.info("음성 채널 이동 완료 (guild=%s, channel=%s)", guild_id, channel.name)
                        return True, f"**{channel.name}** 채널로 이동했어! '{self.settings.wake_word}'라고 부르면 대답할게."
                    except Exception as exc:
                        logger.warning("채널 이동 실패, 재연결 시도: %s", exc)
                        try:
                            await vc.disconnect(force=True)
                        except Exception:
                            pass

            stray_vc = channel.guild.voice_client
            if stray_vc is not None:
                try:
                    await stray_vc.disconnect(force=True)
                except Exception:
                    pass

            try:
                vc = await channel.connect(cls=voice_recv.VoiceRecvClient, reconnect=True)
                self._attach_pipeline(guild_id, vc)
                logger.info("음성 채널 입장 완료 (guild=%s, channel=%s)", guild_id, channel.name)
                return True, f"**{channel.name}** 채널에 입장했어! '{self.settings.wake_word}'라고 부르고 말을 걸어줘."
            except Exception as exc:
                logger.exception("음성 채널 입장 실패 (guild=%s, channel=%s): %s", guild_id, channel.name, exc)
                return False, f"음성 채널에 입장하지 못했어. 권한이나 연결 상태를 확인해 줘. ({exc})"

    def _attach_pipeline(self, guild_id: int, vc: voice_recv.VoiceRecvClient) -> None:
        apply_voice_recv_dave_patch()
        loop = asyncio.get_running_loop()
        bot_user_id = self.bot.user.id if self.bot.user else None

        sink = ArayaAudioSink(
            guild_id=guild_id,
            bot_user_id=bot_user_id,
            settings=self.settings,
            loop=loop,
            on_utterance=self._handle_utterance,
        )
        player = GuildAudioPlayer(
            guild_id=guild_id,
            voice_client=vc,
            tts_engine=self.tts_engine,
            settings=self.settings,
            loop=loop,
        )
        player.start()
        vc.listen(sink)
        sink.start_flusher()

        self._sessions[guild_id] = GuildVoiceSession(
            guild_id=guild_id,
            voice_client=vc,
            sink=sink,
            player=player,
        )

    async def leave_channel(self, guild_id: int) -> Tuple[bool, str]:
        lock = self._get_guild_lock(guild_id)
        async with lock:
            if guild_id not in self._sessions:
                guild = self.bot.get_guild(guild_id)
                if guild and guild.voice_client:
                    try:
                        await guild.voice_client.disconnect(force=True)
                        return True, "음성 채널에서 퇴장했어! 다음에 또 불러줘."
                    except Exception:
                        pass
                return False, "지금은 음성 채널에 들어가 있지 않아."

            await self._teardown_session_unlocked(guild_id, disconnect=True)
            logger.info("음성 채널 퇴장 완료 (guild=%s)", guild_id)
            return True, "음성 채널에서 퇴장했어! 다음에 또 '아라야' 불러줘."

    async def handle_external_disconnect(self, guild_id: int) -> None:
        lock = self._get_guild_lock(guild_id)
        async with lock:
            if guild_id in self._sessions:
                logger.info("외부 연결 해제 감지 -> 세션 정리 (guild=%s)", guild_id)
                await self._teardown_session_unlocked(guild_id, disconnect=False)

    async def shutdown_all(self) -> None:
        for guild_id in list(self._sessions.keys()):
            try:
                await self.leave_channel(guild_id)
            except Exception as exc:
                logger.warning("종료 중 길드 세션 정리 오류 (guild=%s): %s", guild_id, exc)

    async def _teardown_session_unlocked(self, guild_id: int, disconnect: bool) -> None:
        session = self._sessions.pop(guild_id, None)
        if session is None:
            return

        try:
            if session.voice_client.is_listening():
                session.voice_client.stop_listening()
        except Exception as exc:
            logger.warning("stop_listening 오류 (guild=%s): %s", guild_id, exc)

        session.sink.cleanup()

        for task in list(session.active_tasks):
            if not task.done():
                task.cancel()
        if session.active_tasks:
            await asyncio.gather(*session.active_tasks, return_exceptions=True)
        session.active_tasks.clear()

        await session.player.stop()

        if disconnect and session.voice_client.is_connected():
            try:
                await session.voice_client.disconnect(force=False)
            except Exception as exc:
                logger.warning("voice disconnect 오류 (guild=%s): %s", guild_id, exc)
                try:
                    await session.voice_client.disconnect(force=True)
                except Exception:
                    pass

    async def _handle_utterance(self, utterance: CapturedUtterance) -> None:
        session = self._sessions.get(utterance.guild_id)
        if session is None or not session.voice_client.is_connected():
            return

        logger.info(
            "음성 발화 감지됨 -> STT 전송 (guild=%s, user=%s, 길이=%dms)",
            utterance.guild_id,
            utterance.user_id,
            utterance.duration_ms,
        )

        current_task = asyncio.current_task()
        if current_task is not None:
            session.active_tasks.add(current_task)

        try:
            transcript = await self.stt_engine.transcribe(utterance.pcm16k_mono)
            logger.info(
                "STT 변환 결과 (guild=%s, user=%s): %r",
                utterance.guild_id,
                utterance.user_id,
                transcript,
            )
            if not transcript:
                return

            if session.player.is_probable_echo(transcript):
                logger.debug(
                    "에코로 판단된 발화 무시 (guild=%s, user=%s): %s",
                    utterance.guild_id,
                    utterance.user_id,
                    transcript,
                )
                return

            user_state = session.get_user_state(utterance.user_id)
            async with user_state.processing_lock:
                now = time.monotonic()
                wake = self.wake_word_detector.detect(transcript)
                query_to_answer: Optional[str] = None

                if wake.detected:
                    logger.info(
                        "호출어 감지 성공 (guild=%s, user=%s, token='%s', score=%.2f, wake_only=%s)",
                        utterance.guild_id,
                        utterance.user_id,
                        wake.matched_token,
                        wake.score,
                        wake.wake_word_only,
                    )
                    if wake.wake_word_only:
                        user_state.awaiting_followup_until = (
                            now + self.settings.wake_word_followup_timeout
                        )
                        logger.info(
                            "후속 발화 대기 시작 (guild=%s, user=%s, %.1f초)",
                            utterance.guild_id,
                            utterance.user_id,
                            self.settings.wake_word_followup_timeout,
                        )
                        return
                    user_state.awaiting_followup_until = 0.0
                    query_to_answer = wake.query
                elif now <= user_state.awaiting_followup_until:
                    user_state.awaiting_followup_until = 0.0
                    query_to_answer = transcript.strip()
                    logger.info(
                        "후속 발화 수신 완료 (guild=%s, user=%s): %s",
                        utterance.guild_id,
                        utterance.user_id,
                        query_to_answer,
                    )
                else:
                    return

                if not query_to_answer:
                    return

                if (
                    query_to_answer == user_state.last_processed_query
                    and (now - user_state.last_processed_at)
                    < self.settings.duplicate_utterance_cooldown_seconds
                ):
                    logger.debug(
                        "중복 발화 무시 (guild=%s, user=%s): %s",
                        utterance.guild_id,
                        utterance.user_id,
                        query_to_answer,
                    )
                    return

                user_state.last_processed_query = query_to_answer
                user_state.last_processed_at = now

                logger.info(
                    "사용자 질문 처리 시작 (guild=%s, user=%s): %s",
                    utterance.guild_id,
                    utterance.user_id,
                    query_to_answer,
                )

                result = await self.ai_client.generate_reply(
                    guild_id=utterance.guild_id,
                    user_id=utterance.user_id,
                    user_display_name=utterance.user_display_name,
                    user_query=query_to_answer,
                )

                if utterance.guild_id not in self._sessions:
                    return
                if result.text:
                    await session.player.enqueue_text(result.text)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.exception(
                "발화 파이프라인 처리 중 예외 (guild=%s, user=%s): %s",
                utterance.guild_id,
                utterance.user_id,
                exc,
            )
        finally:
            if current_task is not None:
                session.active_tasks.discard(current_task)
