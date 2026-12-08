"""Voice Activity Detection (WebRTC VAD with automatic RMS energy fallback)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Optional

from utils.audio_utils import compute_pcm16_rms
from utils.logger import get_logger

logger = get_logger("araya.audio.vad")

try:
    import webrtcvad  # type: ignore
except ImportError:  # pragma: no cover
    webrtcvad = None


FRAME_DURATION_MS = 20
SAMPLE_RATE_HZ = 16000
FRAME_BYTES_16K_MONO = int(SAMPLE_RATE_HZ * (FRAME_DURATION_MS / 1000.0) * 2)  # 640 bytes


@dataclass(frozen=True)
class UtteranceSegment:
    """A single detected speech utterance for one Discord user."""

    user_id: int
    pcm16k_mono: bytes
    duration_ms: int


class VoiceActivityDetector:
    """Detects whether a 20ms 16kHz mono PCM frame contains human speech."""

    def __init__(
        self,
        aggressiveness: int = 2,
        energy_threshold: float = 550.0,
        use_webrtc: bool = True,
    ) -> None:
        self.energy_threshold = energy_threshold
        self._webrtc = None
        if use_webrtc and webrtcvad is not None:
            try:
                self._webrtc = webrtcvad.Vad(max(0, min(3, aggressiveness)))
            except Exception as exc:  # pragma: no cover
                logger.warning("WebRTC VAD 초기화 실패, RMS VAD로 대체합니다: %s", exc)
                self._webrtc = None

    @property
    def backend_name(self) -> str:
        return "webrtcvad" if self._webrtc is not None else "rms-energy"

    def is_speech(self, frame_16k_mono: bytes) -> bool:
        if len(frame_16k_mono) != FRAME_BYTES_16K_MONO:
            return False

        rms = compute_pcm16_rms(frame_16k_mono)
        if rms < self.energy_threshold * 0.45:
            return False

        if self._webrtc is not None:
            try:
                return bool(self._webrtc.is_speech(frame_16k_mono, SAMPLE_RATE_HZ))
            except Exception:
                return rms >= self.energy_threshold

        return rms >= self.energy_threshold


class UserUtteranceSegmenter:
    """Per-user streaming VAD state machine that segments continuous PCM into utterances."""

    def __init__(
        self,
        user_id: int,
        detector: VoiceActivityDetector,
        silence_duration_ms: int = 750,
        min_speech_ms: int = 320,
        max_speech_ms: int = 15000,
        preroll_ms: int = 300,
    ) -> None:
        self.user_id = user_id
        self.detector = detector
        self.silence_frames_limit = max(1, silence_duration_ms // FRAME_DURATION_MS)
        self.min_speech_frames = max(1, min_speech_ms // FRAME_DURATION_MS)
        self.max_speech_frames = max(10, max_speech_ms // FRAME_DURATION_MS)
        self.preroll_frames = max(1, preroll_ms // FRAME_DURATION_MS)

        self._residual = bytearray()
        self._preroll: deque[bytes] = deque(maxlen=self.preroll_frames)
        self._active_frames: list[bytes] = []
        self._in_speech = False
        self._speech_frame_count = 0
        self._silence_frame_count = 0

    def feed(self, pcm_16k_mono: bytes) -> list[UtteranceSegment]:
        if not pcm_16k_mono:
            return []

        completed: list[UtteranceSegment] = []
        self._residual.extend(pcm_16k_mono)

        while len(self._residual) >= FRAME_BYTES_16K_MONO:
            frame = bytes(self._residual[:FRAME_BYTES_16K_MONO])
            del self._residual[:FRAME_BYTES_16K_MONO]

            seg = self._process_frame(frame)
            if seg is not None:
                completed.append(seg)

        return completed

    def _process_frame(self, frame: bytes) -> Optional[UtteranceSegment]:
        speech = self.detector.is_speech(frame)

        if not self._in_speech:
            self._preroll.append(frame)
            if speech:
                self._in_speech = True
                self._active_frames = list(self._preroll)
                self._preroll.clear()
                self._speech_frame_count = 1
                self._silence_frame_count = 0
            return None

        self._active_frames.append(frame)
        if speech:
            self._speech_frame_count += 1
            self._silence_frame_count = 0
        else:
            self._silence_frame_count += 1

        if (
            self._silence_frame_count >= self.silence_frames_limit
            or len(self._active_frames) >= self.max_speech_frames
        ):
            return self._finalize()

        return None

    def flush_if_silent(self, elapsed_ms_since_last_packet: float) -> Optional[UtteranceSegment]:
        if not self._in_speech:
            return None
        threshold_ms = self.silence_frames_limit * FRAME_DURATION_MS
        if elapsed_ms_since_last_packet >= threshold_ms:
            return self._finalize()
        return None

    def _finalize(self) -> Optional[UtteranceSegment]:
        speech_frames = self._speech_frame_count
        frames = self._active_frames
        self.reset()

        if speech_frames < self.min_speech_frames:
            return None

        audio_bytes = b"".join(frames)
        duration_ms = len(frames) * FRAME_DURATION_MS
        if not audio_bytes:
            return None
        return UtteranceSegment(
            user_id=self.user_id,
            pcm16k_mono=audio_bytes,
            duration_ms=duration_ms,
        )

    def reset(self) -> None:
        self._active_frames = []
        self._preroll.clear()
        self._in_speech = False
        self._speech_frame_count = 0
        self._silence_frame_count = 0
