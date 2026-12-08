"""Discord bot client wiring voice reception, Gemini AI, TTS, and slash commands."""

from __future__ import annotations
from audio.dave_patch import apply_voice_recv_dave_patch

import ctypes.util
from typing import Dict

import discord
from discord.ext import commands
from google import genai

from ai.conversation import ConversationManager
from ai.gemini_client import GeminiAIClient
from ai.model_manager import GeminiModelManager
from ai.tts_manager import TTSModelManager
from audio.stt import SpeechToTextEngine
from audio.tts import ArayaTTSEngine
from bot.commands import register_slash_commands
from bot.voice_manager import VoiceSessionManager
from config import Settings
from utils.audio_utils import cleanup_temp_dir
from utils.logger import get_logger

logger = get_logger("araya.bot.client")


def ensure_opus_loaded() -> None:
    """Ensure libopus is loaded for Discord voice encoding/decoding."""
    if discord.opus.is_loaded():
        return

    candidates = [
        ctypes.util.find_library("opus"),
        "libopus.so.0",
        "libopus.so",
        "libopus.0.dylib",
        "libopus.dylib",
        "opus",
    ]
    for candidate in candidates:
        if not candidate:
            continue
        try:
            discord.opus.load_opus(candidate)
            if discord.opus.is_loaded():
                logger.info("Opus 라이브러리 로드 완료: %s", candidate)
                return
        except OSError:
            continue
    logger.warning("Opus 라이브러리를 자동으로 찾지 못했습니다. 시스템 libopus 설치를 확인하세요.")


class ArayaBot(commands.Bot):
    """Main Discord bot client for Araya (아라야)."""

    def __init__(self, settings: Settings) -> None:
        intents = discord.Intents.default()
        intents.guilds = True
        intents.voice_states = True

        super().__init__(command_prefix="!", intents=intents, help_command=None)
        self.settings = settings
        self._commands_synced = False

        self.genai_client = genai.Client(api_key=settings.gemini_api_key)

        self.text_model_manager = GeminiModelManager(
            models=settings.gemini_models,
            allow_paid_models=settings.allow_paid_models,
            rate_limit_cooldown_seconds=settings.model_rate_limit_cooldown_seconds,
            daily_quota_cooldown_seconds=settings.model_daily_quota_cooldown_seconds,
            manager_label="TEXT",
        )

        self.tts_model_manager = TTSModelManager(
            tts_models=settings.gemini_tts_models,
            allow_paid_models=settings.allow_paid_models,
            rate_limit_cooldown_seconds=settings.model_rate_limit_cooldown_seconds,
            daily_quota_cooldown_seconds=settings.model_daily_quota_cooldown_seconds,
            edge_fallback_enabled=settings.tts_fallback_enabled,
        )

        self.conversation_manager = ConversationManager(
            db_path=settings.conversation_db_path,
            max_history_turns=settings.max_history_turns,
            summarize_overflow=settings.summarize_overflow,
        )

        self.ai_client = GeminiAIClient(
            settings=settings,
            model_manager=self.text_model_manager,
            conversation_manager=self.conversation_manager,
            client=self.genai_client,
        )

        self.stt_engine = SpeechToTextEngine(
            settings=settings,
            gemini_client=self.genai_client,
            model_manager=self.text_model_manager,
        )

        self.tts_engine = ArayaTTSEngine(
            settings=settings,
            tts_manager=self.tts_model_manager,
            client=self.genai_client,
        )

        self.voice_manager = VoiceSessionManager(
            bot=self,
            settings=settings,
            stt_engine=self.stt_engine,
            ai_client=self.ai_client,
            tts_engine=self.tts_engine,
        )

    def get_health_status(self) -> Dict[str, object]:
        """Lightweight status snapshot for Render Free Web Service health endpoint."""
        return {
            "discord_ready": self.is_ready(),
            "guild_count": len(self.guilds),
            "active_voice_sessions": self.voice_manager.active_session_count,
            "available_text_models": self.text_model_manager.get_available_models(),
            "available_tts_models": self.tts_model_manager.get_available_gemini_tts_models(),
            "edge_tts_fallback_enabled": self.tts_model_manager.edge_fallback_enabled,
        }

    async def setup_hook(self) -> None:
        ensure_opus_loaded()
        apply_voice_recv_dave_patch()
        removed = cleanup_temp_dir(self.settings.temp_audio_dir)
        if removed:
            logger.info("시작 전 잔여 임시 오디오 파일 %d개 정리 완료", removed)

        register_slash_commands(self.tree, self.voice_manager)

        if self.settings.guild_sync_id:
            guild_obj = discord.Object(id=self.settings.guild_sync_id)
            self.tree.copy_global_to(guild=guild_obj)
            synced = await self.tree.sync(guild=guild_obj)
            logger.info(
                "길드 전용 슬래시 명령어 동기화 완료 (guild=%s): %s",
                self.settings.guild_sync_id,
                [c.name for c in synced],
            )
        else:
            synced = await self.tree.sync()
            logger.info("글로벌 슬래시 명령어 동기화 완료: %s", [c.name for c in synced])
        self._commands_synced = True

    async def on_ready(self) -> None:
        logger.info(
            "아라야(Araya) 로그인 완료: %s (ID: %s, 참여 서버 수: %d)",
            self.user,
            self.user.id if self.user else "N/A",
            len(self.guilds),
        )
        await self.change_presence(
            activity=discord.Activity(
                type=discord.ActivityType.listening,
                name=f"'{self.settings.wake_word}' 호출 대기 중",
            )
        )

    async def on_voice_state_update(
        self,
        member: discord.Member,
        before: discord.VoiceState,
        after: discord.VoiceState,
    ) -> None:
        if self.user is None:
            return
        if member.id == self.user.id and before.channel is not None and after.channel is None:
            await self.voice_manager.handle_external_disconnect(member.guild.id)

    async def close(self) -> None:
        logger.info("아라야(Araya) 종료 절차 시작...")
        await self.voice_manager.shutdown_all()
        cleanup_temp_dir(self.settings.temp_audio_dir)
        await super().close()
        logger.info("아라야(Araya) 정상 종료 완료")
