"""Unit tests for Araya core modules including Render Free health server and model failover."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import struct
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

from ai.conversation import ConversationManager
from ai.model_manager import (
    ErrorKind,
    GeminiModelManager,
    classify_api_error,
)
from ai.tts_manager import TTSModelManager
from audio.vad import FRAME_BYTES_16K_MONO, UserUtteranceSegmenter, VoiceActivityDetector
from audio.wake_word import WakeWordDetector, decompose_hangul
from utils.audio_utils import (
    clean_text_for_tts,
    compute_pcm16_rms,
    parse_sample_rate_from_mime,
    pcm48k_stereo_to_16k_mono,
    pcm_to_wav_bytes,
    split_korean_sentences,
)
from utils.health_server import HealthCheckServer
from utils.logger import SecretMaskingFilter


class FakeAPIError(Exception):
    def __init__(self, message: str, code: int | None = None, status: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.status = status


class TestWakeWordDetector(unittest.TestCase):
    def setUp(self) -> None:
        self.detector = WakeWordDetector(wake_word="아라야", similarity_threshold=0.76)

    def test_exact_and_punctuation_variants(self) -> None:
        for text, expected_query in [
            ("아라야 오늘 저녁 뭐 먹을까?", "오늘 저녁 뭐 먹을까?"),
            ("아라야, 반가워!", "반가워!"),
            ("아라야! 지금 몇 시야?", "지금 몇 시야?"),
            ("아라야? 내 말 들려?", "내 말 들려?"),
            ("아랴야 노래 추천해줘", "노래 추천해줘"),
            ("아라야아아 기분 어때", "기분 어때"),
            ("아라 야 오늘 날씨 알려줘", "오늘 날씨 알려줘"),
            ("아라야오늘뭐해", "오늘뭐해"),
        ]:
            res = self.detector.detect(text)
            self.assertTrue(res.detected, f"Failed to detect wake word in: {text}")
            self.assertFalse(res.wake_word_only)
            self.assertEqual(res.query, expected_query)

    def test_wake_word_only_followup_trigger(self) -> None:
        for text in ["아라야", "아라야!", "아라야~", "아라야?"]:
            res = self.detector.detect(text)
            self.assertTrue(res.detected, f"Should detect wake-only: {text}")
            self.assertTrue(res.wake_word_only)
            self.assertEqual(res.query, "")

    def test_false_positives_rejected(self) -> None:
        for text in [
            "아니야 그거 말고",
            "알아야 면장을 하지",
            "오늘 점심 뭐 먹지",
            "나라야 안녕",
            "사라야 어디가",
            "방금 아라야라고 했어?",
        ]:
            res = self.detector.detect(text)
            self.assertFalse(res.detected, f"False positive triggered on: {text}")

    def test_hangul_jamo_decomposition(self) -> None:
        self.assertEqual(decompose_hangul("아라야"), "ㅇㅏㄹㅏㅇㅑ")


class TestAudioUtilsAndVAD(unittest.TestCase):
    def _make_sine_pcm16_mono(self, duration_ms: int, amplitude: int, sample_rate: int = 16000) -> bytes:
        n_samples = int(sample_rate * duration_ms / 1000)
        vals = [
            int(amplitude * math.sin(2.0 * math.pi * 440.0 * i / sample_rate))
            for i in range(n_samples)
        ]
        return struct.pack(f"<{n_samples}h", *vals)

    def test_downsample_48k_stereo_to_16k_mono(self) -> None:
        stereo_20ms = struct.pack("<1920h", *([1200] * 1920))
        mono_16k = pcm48k_stereo_to_16k_mono(stereo_20ms)
        self.assertEqual(len(mono_16k), FRAME_BYTES_16K_MONO)
        self.assertAlmostEqual(compute_pcm16_rms(mono_16k), 1200.0, delta=2.0)

    def test_korean_sentence_splitting_keeps_order(self) -> None:
        chunks = split_korean_sentences("안녕! 오늘 뭐 해? 같이 놀자~", max_chunk_chars=120)
        self.assertEqual(chunks, ["안녕! 오늘 뭐 해? 같이 놀자~"])

    def test_wav_wrapping_and_mime_rate(self) -> None:
        pcm = b"\x00\x00" * 160
        wav = pcm_to_wav_bytes(pcm, sample_rate=24000)
        self.assertTrue(wav.startswith(b"RIFF"))
        self.assertEqual(parse_sample_rate_from_mime("audio/L16;codec=pcm;rate=24000"), 24000)
        self.assertEqual(parse_sample_rate_from_mime("audio/pcm", default=24000), 24000)

    def test_vad_segments_speech_and_ignores_silence(self) -> None:
        detector = VoiceActivityDetector(use_webrtc=False, energy_threshold=500.0)
        seg = UserUtteranceSegmenter(
            user_id=101,
            detector=detector,
            silence_duration_ms=200,
            min_speech_ms=160,
            max_speech_ms=5000,
            preroll_ms=60,
        )
        silence = b"\x00\x00" * 320 * 20
        self.assertEqual(seg.feed(silence), [])

        speech = self._make_sine_pcm16_mono(duration_ms=400, amplitude=4000)
        trailing_silence = b"\x00\x00" * 320 * 15
        results = seg.feed(speech + trailing_silence)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0].user_id, 101)
        self.assertGreaterEqual(results[0].duration_ms, 400)

    def test_korean_sentence_splitting_and_cleaning(self) -> None:
        raw = "**안녕!** [여기](https://example.com) 봐줘~ 오늘 정말 좋은 하루야! 같이 게임할까?"
        cleaned = clean_text_for_tts(raw)
        self.assertIn("여기", cleaned)
        self.assertNotIn("**", cleaned)
        self.assertNotIn("https://", cleaned)
        chunks = split_korean_sentences(raw, max_chunk_chars=22)
        self.assertGreaterEqual(len(chunks), 2)


class TestModelAndTTSManagers(unittest.TestCase):
    def test_paid_model_guard(self) -> None:
        mgr = GeminiModelManager(
            models=["gemini-3.8-flash", "gemini-3.1-pro-preview"],
            allow_paid_models=False,
        )
        self.assertEqual(mgr.models[0], "gemini-3.8-flash")
        self.assertNotIn("gemini-3.1-pro-preview", mgr.models)

    def test_legacy_model_migration(self) -> None:
        mgr = GeminiModelManager(models=["gemini-2.5-flash"], free_tier_only=False)
        self.assertEqual(mgr.models, ["gemini-3.5-flash-lite"])

    def test_error_classification(self) -> None:
        err = FakeAPIError("429 RESOURCE_EXHAUSTED retryDelay: '10s'", code=429)
        kind, hint = classify_api_error(err)
        self.assertEqual(kind, ErrorKind.RATE_LIMIT_MINUTE)
        self.assertEqual(hint, 10.0)

        daily = FakeAPIError("429 RESOURCE_EXHAUSTED RequestsPerDay quota exceeded", code=429)
        self.assertEqual(classify_api_error(daily)[0], ErrorKind.RATE_LIMIT_DAILY)

        self.assertEqual(classify_api_error(FakeAPIError("503 UNAVAILABLE"))[0], ErrorKind.SERVER_TRANSIENT)
        self.assertEqual(
            classify_api_error(FakeAPIError("404 NOT_FOUND: model not found"))[0],
            ErrorKind.MODEL_UNAVAILABLE,
        )

        # API 키 오류만 즉시 중단 대상
        self.assertEqual(
            classify_api_error(FakeAPIError("API_KEY_INVALID", code=401))[0],
            ErrorKind.NON_RECOVERABLE,
        )

        # 잘못된 요청(400)은 전체 중단이 아니라 다음 모델로 넘어가야 합니다.
        self.assertEqual(
            classify_api_error(FakeAPIError("400 INVALID_ARGUMENT: bad config"))[0],
            ErrorKind.REQUEST_REJECTED,
        )

    def test_failover_moves_to_next_model_on_bad_request(self) -> None:
        async def _run() -> None:
            mgr = GeminiModelManager(
                models=["model-a", "model-b"],
                free_tier_only=False,
                request_rejected_cooldown_seconds=0.05,
            )
            calls: list[str] = []

            async def call_fn(model_name: str) -> str:
                calls.append(model_name)
                if model_name == "model-a":
                    raise FakeAPIError("400 INVALID_ARGUMENT: bad config", code=400)
                return "정상 응답"

            result, used = await mgr.execute_with_fallback(call_fn)
            self.assertEqual(result, "정상 응답")
            self.assertEqual(used, "model-b")
            self.assertEqual(calls, ["model-a", "model-b"])

        asyncio.run(_run())

    def test_rate_limit_cooldown_rotates_and_recovers(self) -> None:
        mgr = GeminiModelManager(
            models=["model-a", "model-b"],
            free_tier_only=False,
            rate_limit_cooldown_seconds=600.0,
            revive_interval_seconds=0.0,
        )
        self.assertEqual(mgr.get_next_available_model(), "model-a")

        err = FakeAPIError("429 RESOURCE_EXHAUSTED retryDelay: '30s'", code=429)
        kind, hint = classify_api_error(err)
        mgr.record_failure("model-a", err, kind, retry_hint=hint)
        self.assertEqual(mgr.get_next_available_model(), "model-b")

        mgr.reset_all_cooldowns()
        self.assertEqual(mgr.get_next_available_model(), "model-a")

        for name in ("model-a", "model-b"):
            mgr.record_failure(name, err, kind, retry_hint=30.0)
        self.assertIsNone(mgr.get_next_available_model())
        self.assertTrue(mgr.revive_if_all_dead())
        self.assertEqual(mgr.get_next_available_model(), "model-a")

    def test_tts_manager_failure_recording_does_not_raise(self) -> None:
        tts_mgr = TTSModelManager(
            tts_models=["gemini-3.8-flash-tts"],
            edge_fallback_enabled=False,
        )
        self.assertFalse(tts_mgr.edge_fallback_enabled)
        # 지정한 모델이 최우선이고, 무료 티어 TTS 폴백 풀이 뒤에 자동 보강됩니다.
        self.assertEqual(tts_mgr.get_available_gemini_tts_models()[0], "gemini-3.8-flash-tts")

        tts_mgr.record_gemini_success("gemini-3.8-flash-tts")
        err = FakeAPIError("429 RESOURCE_EXHAUSTED", code=429)
        kind, hint = classify_api_error(err)
        # 예전 코드는 여기서 TypeError를 올려 TTS 파이프라인 전체를 죽였습니다.
        recorded = tts_mgr.record_gemini_failure("gemini-3.8-flash-tts", err, kind, hint)
        self.assertEqual(recorded, kind)
        # 실패한 모델만 쿨다운되고 나머지 무료 TTS 모델로 로테이션은 계속됩니다.
        self.assertEqual(tts_mgr.get_available_gemini_tts_models(), ["gemini-3.8-flash-lite-tts"])

        summary = tts_mgr.get_summary()
        self.assertEqual(summary["gemini_tts"][0]["successes"], 1)
        self.assertEqual(summary["gemini_tts"][0]["failures"], 1)
        self.assertEqual(summary["edge_tts"]["enabled"], False)


class TestConversationIsolationAndLogger(unittest.TestCase):
    def test_per_guild_and_user_isolation_and_persistence(self) -> None:
        async def _run() -> None:
            with tempfile.TemporaryDirectory() as tmpdir:
                db_path = str(Path(tmpdir) / "conv.db")
                conv = ConversationManager(db_path=db_path, max_history_turns=4, summarize_overflow=True)

                await conv.append_exchange(1, 100, "안녕 아라야", "안녕! 반가워!")
                await conv.append_exchange(1, 200, "난 민수야", "안녕 민수야!")
                await conv.append_exchange(2, 100, "다른 서버야", "여기도 반가워!")

                _, turns_g1_u100 = await conv.get_context(1, 100)
                _, turns_g1_u200 = await conv.get_context(1, 200)
                _, turns_g2_u100 = await conv.get_context(2, 100)

                self.assertEqual([t.text for t in turns_g1_u100], ["안녕 아라야", "안녕! 반가워!"])
                self.assertEqual([t.text for t in turns_g1_u200], ["난 민수야", "안녕 민수야!"])
                self.assertEqual([t.text for t in turns_g2_u100], ["다른 서버야", "여기도 반가워!"])

                async def fake_summarizer(existing: str, pairs: list[tuple[str, str]]) -> str:
                    return f"요약({len(pairs)}턴)"

                await conv.append_exchange(1, 100, "두번째 질문", "두번째 답변", summarizer=fake_summarizer)
                await conv.append_exchange(1, 100, "세번째 질문", "세번째 답변", summarizer=fake_summarizer)

                conv_reopened = ConversationManager(db_path=db_path, max_history_turns=4)
                summary, turns = await conv_reopened.get_context(1, 100)
                self.assertEqual(len(turns), 4)
                self.assertIn("요약", summary)

        asyncio.run(_run())

    def test_secret_masking_filter(self) -> None:
        flt = SecretMaskingFilter(secrets=["SUPER_SECRET_TOKEN_12345"])
        rec = logging.LogRecord(
            "test",
            logging.INFO,
            "",
            0,
            "Using token SUPER_SECRET_TOKEN_12345 and AIzaSyDummyKey123456789012345",
            (),
            None,
        )
        flt.filter(rec)
        self.assertNotIn("SUPER_SECRET_TOKEN_12345", rec.msg)
        self.assertNotIn("AIzaSyDummyKey", rec.msg)
        self.assertIn("[REDACTED]", rec.msg)


class TestRenderHealthCheckServer(unittest.TestCase):
    def test_health_and_root_endpoints(self) -> None:
        async def _run() -> None:
            srv = HealthCheckServer(
                host="127.0.0.1",
                port=0,
                status_provider=lambda: {"discord_ready": True, "active_voice_sessions": 1},
            )
            await srv.start()
            try:
                port = srv.bound_port

                async def _http_get(path: str) -> tuple[str, str]:
                    reader, writer = await asyncio.open_connection("127.0.0.1", port)
                    writer.write(f"GET {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n".encode())
                    await writer.drain()
                    raw = await reader.read()
                    writer.close()
                    await writer.wait_closed()
                    head, _, body = raw.decode("utf-8").partition("\r\n\r\n")
                    return head.splitlines()[0], body

                status_h, body_h = await _http_get("/health")
                self.assertIn("200 OK", status_h)
                self.assertEqual(body_h, "OK")

                status_r, body_r = await _http_get("/")
                self.assertIn("200 OK", status_r)
                data = json.loads(body_r)
                self.assertEqual(data["status"], "ok")
                self.assertTrue(data["discord_ready"])
                self.assertEqual(data["active_voice_sessions"], 1)

                status_404, _ = await _http_get("/unknown")
                self.assertIn("404 Not Found", status_404)
            finally:
                await srv.stop()

        asyncio.run(_run())


if __name__ == "__main__":
    unittest.main()
