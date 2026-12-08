"""Separate quota & failover manager for Gemini TTS models and optional Edge TTS fallback."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from ai.model_manager import ErrorCategory, GeminiModelManager
from utils.logger import get_logger

logger = get_logger("araya.ai.tts_manager")


@dataclass
class FallbackEngineStats:
    engine_name: str
    enabled: bool
    success_count: int = 0
    failure_count: int = 0
    last_error: Optional[str] = None
    last_used_at: Optional[float] = None

    def to_dict(self) -> dict:
        return {
            "engine_name": self.engine_name,
            "enabled": self.enabled,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "last_error": self.last_error,
            "last_used_at": self.last_used_at,
        }


class TTSModelManager:
    """Manages Gemini TTS models separately from text models, plus optional Edge TTS stats."""

    def __init__(
        self,
        tts_models: List[str],
        allow_paid_models: bool = False,
        rate_limit_cooldown_seconds: float = 65.0,
        daily_quota_cooldown_seconds: float = 3600.0,
        edge_fallback_enabled: bool = True,
    ) -> None:
        self.gemini_manager = GeminiModelManager(
            models=tts_models,
            allow_paid_models=allow_paid_models,
            rate_limit_cooldown_seconds=rate_limit_cooldown_seconds,
            daily_quota_cooldown_seconds=daily_quota_cooldown_seconds,
            manager_label="TTS",
        )
        self.edge_stats = FallbackEngineStats(
            engine_name="edge-tts",
            enabled=edge_fallback_enabled,
        )

    @property
    def edge_fallback_enabled(self) -> bool:
        return self.edge_stats.enabled

    def get_available_gemini_tts_models(self) -> List[str]:
        return self.gemini_manager.get_available_models()

    def record_gemini_success(self, model_name: str) -> None:
        self.gemini_manager.record_success(model_name)

    def record_gemini_failure(
        self,
        model_name: str,
        exc: Exception,
        category: Optional[ErrorCategory] = None,
        retry_hint: Optional[float] = None,
    ) -> ErrorCategory:
        return self.gemini_manager.record_failure(
            model_name=model_name,
            exc=exc,
            category=category,
            retry_hint=retry_hint,
        )

    def record_edge_success(self) -> None:
        self.edge_stats.success_count += 1
        self.edge_stats.last_used_at = time.time()
        self.edge_stats.last_error = None

    def record_edge_failure(self, exc: Exception) -> None:
        self.edge_stats.failure_count += 1
        self.edge_stats.last_used_at = time.time()
        self.edge_stats.last_error = str(exc)[:200]
        logger.error("[TTS] Edge TTS 대체 엔진 오류: %s", self.edge_stats.last_error)

    def get_summary(self) -> Dict[str, object]:
        return {
            "gemini_tts": self.gemini_manager.get_all_stats(),
            "edge_tts": self.edge_stats.to_dict(),
        }
