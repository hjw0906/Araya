"""Real-time Discord per-user voice receiver built on discord-ext-voice-recv."""

from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass
from typing import Awaitable, Callable, Dict, Optional

import discord
from discord.ext import voice_recv

from audio.vad import UserUtteranceSegmenter, UtteranceSegment, VoiceActivityDetector
from config import Settings
from utils.audio_utils import pcm48k_stereo_to_16k_mono
from utils.logger import get_logger

logger = get_logger("araya.audio.receiver")


@dataclass(frozen=True)
class CapturedUtterance:
    guild_id: int
    user_id: int
    user_display_name: str
    pcm16k_mono: bytes
    duration_ms: int


class ArayaAudioSink(voice_recv.AudioSink):
    """Per-user PCM sink that runs VAD and dispatches complete utterances to asyncio."""

    def __init__(
        self,
        guild_id: int,
        bot_user_id: Optional[int],
        settings: Settings,
        loop: asyncio.AbstractEventLoop,
        on_utterance: Callable[[CapturedUtterance], Awaitable[None]],
    ) -> None:
        super().__init__()
        self.guild_id = guild_id
        self.bot_user_id = bot_user_id
        self.settings = settings
        self.loop = loop
        self.on_utterance = on_utterance

        self._detector = VoiceActivityDetector(
            aggressiveness=settings.vad_aggressiveness,
            energy_threshold=settings.vad_energy_threshold,
        )
        self._lock = threading.Lock()
        self._segmenters: Dict[int, UserUtteranceSegmenter] = {}
        self._last_packet_at: Dict[int, float] = {}
        self._user_names: Dict[int, str] = {}
        self._stopped = False
        self._flusher_task: Optional[asyncio.Task] = None

        logger.info(
            "음성 수신 Sink 초기화 완료 (guild=%s, vad=%s)",
            self.guild_id,
            self._detector.backend_name,
        )

    def wants_opus(self) -> bool:
        return False

    def start_flusher(self) -> None:
        if self._flusher_task is None or self._flusher_task.done():
            self._flusher_task = self.loop.create_task(self._flush_loop())

    async def _flush_loop(self) -> None:
        try:
            while not self._stopped:
                await asyncio.sleep(0.15)
                now = time.monotonic()
                ready: list[CapturedUtterance] = []

                with self._lock:
                    for user_id, segmenter in list(self._segmenters.items()):
                        last_ts = self._last_packet_at.get(user_id, now)
                        elapsed_ms = (now - last_ts) * 1000.0
                        seg = segmenter.flush_if_silent(elapsed_ms)
                        if seg is not None:
                            ready.append(
                                CapturedUtterance(
                                    guild_id=self.guild_id,
                                    user_id=user_id,
                                    user_display_name=self._user_names.get(user_id, str(user_id)),
                                    pcm16k_mono=seg.pcm16k_mono,
                                    duration_ms=seg.duration_ms,
                                )
                            )

                for utterance in ready:
                    self._schedule_utterance(utterance)
        except asyncio.CancelledError:
            return
        except Exception as exc:
            logger.exception("VAD 플러시 루프 오류 (guild=%s): %s", self.guild_id, exc)

    def write(
        self,
        user: Optional[discord.User | discord.Member],
        data: voice_recv.VoiceData,
    ) -> None:
        if self._stopped or user is None:
            return

        if getattr(user, "bot", False):
            return
        if self.bot_user_id is not None and user.id == self.bot_user_id:
            return

        pcm_48k = getattr(data, "pcm", None)
        if not pcm_48k:
            return

        pcm_16k = pcm48k_stereo_to_16k_mono(pcm_48k)
        if not pcm_16k:
            return

        display_name = getattr(user, "display_name", None) or getattr(user, "name", str(user.id))
        now = time.monotonic()
        completed_segments: list[UtteranceSegment] = []

        with self._lock:
            if self._stopped:
                return
            segmenter = self._segmenters.get(user.id)
            if segmenter is None:
                segmenter = UserUtteranceSegmenter(
                    user_id=user.id,
                    detector=self._detector,
                    silence_duration_ms=self.settings.vad_silence_duration_ms,
                    min_speech_ms=self.settings.vad_min_speech_ms,
                    max_speech_ms=self.settings.vad_max_speech_ms,
                    preroll_ms=self.settings.vad_preroll_ms,
                )
                self._segmenters[user.id] = segmenter

            self._last_packet_at[user.id] = now
            self._user_names[user.id] = display_name
            completed_segments = segmenter.feed(pcm_16k)

        for seg in completed_segments:
            utterance = CapturedUtterance(
                guild_id=self.guild_id,
                user_id=seg.user_id,
                user_display_name=display_name,
                pcm16k_mono=seg.pcm16k_mono,
                duration_ms=seg.duration_ms,
            )
            self._schedule_utterance(utterance)

    def _schedule_utterance(self, utterance: CapturedUtterance) -> None:
        if self._stopped or self.loop.is_closed():
            return

        def _spawn() -> None:
            if not self._stopped:
                self.loop.create_task(self._safe_dispatch(utterance))

        self.loop.call_soon_threadsafe(_spawn)

    async def _safe_dispatch(self, utterance: CapturedUtterance) -> None:
        try:
            await self.on_utterance(utterance)
        except Exception as exc:
            logger.exception(
                "발화 핸들러 오류 (guild=%s, user=%s): %s",
                utterance.guild_id,
                utterance.user_id,
                exc,
            )

    def cleanup(self) -> None:
        self._stopped = True
        with self._lock:
            self._segmenters.clear()
            self._last_packet_at.clear()
            self._user_names.clear()

        if self._flusher_task is not None and not self._flusher_task.done():
            if not self.loop.is_closed():
                self.loop.call_soon_threadsafe(self._flusher_task.cancel)
        logger.info("음성 수신 Sink 정리 완료 (guild=%s)", self.guild_id)
