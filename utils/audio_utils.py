"""PCM/WAV audio conversion, resampling, RMS energy, and Korean text utilities."""

from __future__ import annotations

import io
import math
import os
import re
import uuid
import wave
from array import array
from pathlib import Path
from typing import List


def pcm48k_stereo_to_16k_mono(pcm_bytes: bytes) -> bytes:
    """Convert Discord 48kHz 16-bit signed stereo PCM to 16kHz 16-bit signed mono PCM.

    Pure-stdlib implementation (compatible with Python 3.11-3.13 without audioop).
    Discord emits 20ms frames = 960 stereo frames (3840 bytes) -> 320 mono samples (640 bytes).
    """
    if not pcm_bytes:
        return b""

    usable_len = len(pcm_bytes) - (len(pcm_bytes) % 4)
    if usable_len <= 0:
        return b""

    samples = array("h")
    samples.frombytes(pcm_bytes[:usable_len])

    total_ints = len(samples)
    out = array("h")
    usable_groups = total_ints - (total_ints % 6)
    for i in range(0, usable_groups, 6):
        avg = (
            samples[i]
            + samples[i + 1]
            + samples[i + 2]
            + samples[i + 3]
            + samples[i + 4]
            + samples[i + 5]
        ) // 6
        if avg > 32767:
            avg = 32767
        elif avg < -32768:
            avg = -32768
        out.append(avg)
    return out.tobytes()


def compute_pcm16_rms(pcm_bytes: bytes) -> float:
    """Compute Root-Mean-Square amplitude for 16-bit signed mono PCM."""
    usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable_len <= 0:
        return 0.0
    samples = array("h")
    samples.frombytes(pcm_bytes[:usable_len])
    if not samples:
        return 0.0
    sq_sum = 0
    for s in samples:
        sq_sum += s * s
    return math.sqrt(sq_sum / len(samples))


def pcm_to_wav_bytes(
    pcm_bytes: bytes,
    sample_rate: int = 16000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Wrap raw PCM bytes into an in-memory RIFF WAV byte buffer."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


def parse_sample_rate_from_mime(mime_type: str | None, default: int = 24000) -> int:
    """Extract sample rate from MIME strings like 'audio/L16;codec=pcm;rate=24000'."""
    if not mime_type:
        return default
    match = re.search(r"rate=(\d+)", mime_type, flags=re.IGNORECASE)
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            return default
    return default


def write_temp_audio_file(
    data: bytes,
    temp_dir: str,
    suffix: str = ".wav",
    prefix: str = "araya_",
) -> Path:
    """Write audio bytes to a uniquely named temporary file."""
    directory = Path(temp_dir)
    directory.mkdir(parents=True, exist_ok=True)
    ext = suffix if suffix.startswith(".") else f".{suffix}"
    path = directory / f"{prefix}{uuid.uuid4().hex}{ext}"
    path.write_bytes(data)
    return path


def safe_remove_file(path: str | Path | None) -> None:
    """Safely delete a temporary audio file if it exists."""
    if not path:
        return
    try:
        p = Path(path)
        if p.exists() and p.is_file():
            os.remove(p)
    except OSError:
        pass


def cleanup_temp_dir(temp_dir: str) -> int:
    """Remove leftover temporary audio files inside temp_dir."""
    directory = Path(temp_dir)
    if not directory.exists():
        return 0
    removed = 0
    for item in directory.iterdir():
        if item.is_file():
            try:
                item.unlink()
                removed += 1
            except OSError:
                pass
    return removed


def clean_text_for_tts(text: str) -> str:
    """Strip Markdown artifacts, URLs, and symbols unsuitable for spoken TTS output."""
    cleaned = text.strip()
    cleaned = re.sub(r"```[\s\S]*?```", " ", cleaned)
    cleaned = cleaned.replace("`", "")
    # Replace markdown links [label](url) -> label
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", cleaned)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    cleaned = re.sub(r"[*_#>]+", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*[-•]\s+", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def split_korean_sentences(text: str, max_chunk_chars: int = 120) -> List[str]:
    """Split Korean response text into natural sentence chunks for pipelined TTS."""
    cleaned = clean_text_for_tts(text)
    if not cleaned:
        return []

    raw_parts = re.split(r"(?<=[.!?~。！？])\s+", cleaned)
    chunks: List[str] = []

    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if len(part) <= max_chunk_chars:
            if chunks and len(part) < 18 and len(chunks[-1]) + len(part) + 1 <= max_chunk_chars:
                chunks[-1] = f"{chunks[-1]} {part}"
            else:
                chunks.append(part)
        else:
            sub_parts = re.split(r"(?<=[,;:])\s+", part)
            buf = ""
            for sub in sub_parts:
                if not buf:
                    buf = sub
                elif len(buf) + len(sub) + 1 <= max_chunk_chars:
                    buf = f"{buf} {sub}"
                else:
                    chunks.append(buf)
                    buf = sub
            if buf:
                chunks.append(buf)

    return chunks
