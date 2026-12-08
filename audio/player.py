"""Pipelined Discord voice player with sentence chunking, echo tracking, and cleanup."""

from __future__ import annotations

import asyncio
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

import discord

from audio.tts import ArayaTTSEngine, SynthesizedAudio
from audio.wake_word import hangul_phonetic_similarity
from config import Settings
from utils.audio_utils import safe_remove_file, split_korean_sentences
from utils.logger import get_logger

logger = get_logger("araya.audio.player")


@dataclass(frozen=True)
class SpokenEntry:
    text: str
    spoken_at: float


class GuildAudioPlayer:
    """Manages ordered TTS synthesis and playback for one Discord guild voice connection."""

    def __init__(
        self,
        guild_id: int,
        voice_client: discord.VoiceClient,
        tts_engine: ArayaTTSEngine,
        settings: Settings,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        self.guild_id = guild_id
        self.voice_client = voice_client
        self.tts_engine = tts_engine
        self.settings = settings
        self.loop = loop

        self._queue: asyncio.Queue[Optional[str]] = asyncio.Queue()
        self._worker_task: Optional[asyncio.Task] = None
        self._stopped = False
        self._is_speaking = False
        self._recent_spoken: Deque[SpokenEntry] = deque(maxlen=12)

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking or bool(
            self.voice_client and self.voice_client.is_connected() and self.voice_client.is_playing()
        )

    def start(self) -> None:
        if self._worker_task is None or self._worker_task.done():
            self._stopped = False
            self._worker_task = self.loop.create_task(self._playback_worker())

    async def enqueue_text(self, text: str) -> None:
        if self._stopped or not text or not text.strip():
            return
        await self._queue.put(text.strip())

    def is_probable_echo(self, transcript: str) -> bool:
        if not transcript:
            return False
        now = time.monotonic()
        window = self.settings.echo_suppression_window_seconds
        threshold = self.settings.echo_similarity_threshold

        while self._recent_spoken and (now - self._recent_spoken[0].spoken_at) > (window + 10.0):
            self._recent_spoken.popleft()

        for entry in reversed(self._recent_spoken):
            if not self.is_speaking and (now - entry.spoken_at) > window:
                continue
            sim = hangul_phonetic_similarity(transcript, entry.text)
            if sim >= threshold:
                return True
            if len(transcript) >= 5 and transcript in entry.text:
                return True
        return False

    async def _playback_worker(self) -> None:
        try:
            while not self._stopped:
                text = await self._queue.get()
                if text is None or self._stopped:
                    break
                try:
                    await self._speak_pipelined(text)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    logger.exception("TTS 재생 파이프라인 오류 (guild=%s): %s", self.guild_id, exc)
                finally:
                    self._queue.task_done()
        except asyncio.CancelledError:
            return

    async def _speak_pipelined(self, full_text: str) -> None:
        chunks = split_korean_sentences(full_text)
        if not chunks:
            return

        logger.info("TTS 재생 시작 (guild=%s, 문장 수=%d)", self.guild_id, len(chunks))
        self._is_speaking = True
        self._recent_spoken.append(SpokenEntry(text=full_text, spoken_at=time.monotonic()))

        synth_queue: asyncio.Queue[Optional[Tuple[str, SynthesizedAudio]]] = asyncio.Queue(maxsize=2)

        async def _producer() -> None:
            try:
                for chunk in chunks:
                    if self._stopped or not self.voice_client.is_connected():
                        break
                    audio = await self.tts_engine.synthesize_to_file(chunk)
                    if audio is not None:
                        await synth_queue.put((chunk, audio))
            finally:
                await synth_queue.put(None)

        producer_task = self.loop.create_task(_producer())
        try:
            while True:
                item = await synth_queue.get()
                if item is None:
                    break
                chunk_text, audio = item
                if self._stopped or not self.voice_client.is_connected():
                    safe_remove_file(audio.file_path)
                    continue

                if not self._has_playable_file(audio):
                    logger.warning(
                        "TTS 파일이 비어 있어 재생을 건너뜁니다 (guild=%s, engine=%s)",
                        self.guild_id,
                        audio.engine,
                    )
                    safe_remove_file(audio.file_path)
                    continue

                self._recent_spoken.append(
                    SpokenEntry(text=chunk_text, spoken_at=time.monotonic())
                )
                await self._play_single_file(audio)
        finally:
            if not producer_task.done():
                producer_task.cancel()
                try:
                    await producer_task
                except asyncio.CancelledError:
                    pass

            while not synth_queue.empty():
                leftover = synth_queue.get_nowait()
                if leftover is not None:
                    safe_remove_file(leftover[1].file_path)

            self._is_speaking = False
            logger.info("TTS 재생 완료 (guild=%s)", self.guild_id)

    @staticmethod
    def _has_playable_file(audio: SynthesizedAudio) -> bool:
        try:
            return audio.file_path.exists() and audio.file_path.stat().st_size > 0
        except OSError:
            return False

    async def _play_single_file(self, audio: SynthesizedAudio) -> None:
        if not self.voice_client or not self.voice_client.is_connected():
            safe_remove_file(audio.file_path)
            return

        # 다른 재생이 끝나기 직전이면 voice_client.play()가 ClientException을 던지며
        # 소리가 통째로 사라지므로, 재생이 끝날 때까지 잠깐 기다립니다.
        for _ in range(20):
            if not self.voice_client.is_playing():
                break
            await asyncio.sleep(0.1)

        finished = asyncio.Event()
        playback_error: list[Optional[Exception]] = [None]

        def _after_play(err: Optional[Exception]) -> None:
            playback_error[0] = err
            safe_remove_file(audio.file_path)
            if not self.loop.is_closed():
                self.loop.call_soon_threadsafe(finished.set)

        try:
            source = discord.FFmpegPCMAudio(
                str(audio.file_path), options="-vn -loglevel error"
            )
            self.voice_client.play(source, after=_after_play)
            await finished.wait()
            if playback_error[0] is not None:
                logger.error(
                    "FFmpeg 재생 오류 (guild=%s, engine=%s): %s",
                    self.guild_id,
                    audio.engine,
                    playback_error[0],
                )
        except Exception as exc:
            safe_remove_file(audio.file_path)
            logger.error("오디오 소스 시작 실패 (guild=%s): %s", self.guild_id, exc)

    async def stop(self) -> None:
        self._stopped = True
        self._is_speaking = False

        if self.voice_client and self.voice_client.is_playing():
            try:
                self.voice_client.stop()
            except Exception:
                pass

        while not self._queue.empty():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except asyncio.QueueEmpty:
                break

        if self._worker_task is not None and not self._worker_task.done():
            self._worker_task.cancel()
            try:
                await self._worker_task
            except asyncio.CancelledError:
                pass
        self._worker_task = None
