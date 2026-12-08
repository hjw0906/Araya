"""Priority-based Gemini model manager with automatic free-tier failover and recovery."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple

from utils.logger import get_logger

logger = get_logger("araya.ai.model_manager")


class ErrorCategory(str, Enum):
    """Classification of Gemini API errors for failover decisions."""

    RATE_LIMIT_RPM = "rate_limit_rpm"
    RATE_LIMIT_DAILY = "rate_limit_daily"
    TRANSIENT_SERVER = "transient_server"
    MODEL_UNAVAILABLE = "model_unavailable"
    NON_RECOVERABLE = "non_recoverable"


_PAID_MODEL_MARKERS = (
    "ultra",
    "-pro",
    "pro-preview",
    "imagen",
    "veo",
)


def is_free_tier_eligible_model(model_name: str) -> bool:
    """Guardrail preventing accidental auto-switch to paid-only models."""
    lower = model_name.strip().lower()
    if not lower.startswith("gemini-"):
        return False
    for marker in _PAID_MODEL_MARKERS:
        if marker in lower:
            return False
    return True


@dataclass
class ModelStats:
    """Runtime availability and usage tracking per Gemini model."""

    model_name: str
    success_count: int = 0
    failure_count: int = 0
    rate_limit_count: int = 0
    last_error: Optional[str] = None
    last_used_at: Optional[float] = None
    cooldown_until: float = 0.0
    permanently_disabled: bool = False

    @property
    def is_available(self) -> bool:
        if self.permanently_disabled:
            return False
        return time.time() >= self.cooldown_until

    def remaining_cooldown(self) -> float:
        return max(0.0, self.cooldown_until - time.time())

    def to_dict(self) -> dict:
        return {
            "model_name": self.model_name,
            "success_count": self.success_count,
            "failure_count": self.failure_count,
            "rate_limit_count": self.rate_limit_count,
            "last_error": self.last_error,
            "last_used_at": self.last_used_at,
            "is_available": self.is_available,
            "cooldown_until": self.cooldown_until,
        }


def extract_retry_delay_seconds(error_message: str) -> Optional[float]:
    """Parse retryDelay or Retry-After hint from API error message if present."""
    if not error_message:
        return None
    patterns = [
        r"""retryDelay['"]?\s*[:=]\s*['"]?(\d+(?:\.\d+)?)s""",
        r"""retry\s+in\s+(\d+(?:\.\d+)?)\s*s""",
        r"""retry-after['"]?\s*[:=]\s*['"]?(\d+(?:\.\d+)?)""",
    ]
    for pat in patterns:
        match = re.search(pat, error_message, flags=re.IGNORECASE)
        if match:
            try:
                val = float(match.group(1))
                if val > 0:
                    return val
            except ValueError:
                pass
    return None


def classify_api_error(exc: Exception) -> Tuple[ErrorCategory, Optional[float]]:
    """Classify a Gemini SDK or HTTP exception into a failover category and optional retry hint."""
    status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    status_text = str(getattr(exc, "status", "") or "").upper()
    message = str(exc)
    msg_upper = message.upper()
    retry_hint = extract_retry_delay_seconds(message)

    if status_code in (400, 401, 403) or any(
        token in msg_upper
        for token in (
            "API_KEY_INVALID",
            "INVALID_ARGUMENT",
            "PERMISSION_DENIED",
            "UNAUTHENTICATED",
            "BILLING",
        )
    ):
        return ErrorCategory.NON_RECOVERABLE, None

    if status_code == 404 or "NOT_FOUND" in status_text or "MODEL NOT FOUND" in msg_upper:
        return ErrorCategory.MODEL_UNAVAILABLE, None

    if (
        status_code == 429
        or "RESOURCE_EXHAUSTED" in status_text
        or "RESOURCE_EXHAUSTED" in msg_upper
        or "QUOTA" in msg_upper
        or "RATE LIMIT" in msg_upper
        or "TOO MANY REQUESTS" in msg_upper
    ):
        daily_markers = ("PER DAY", "DAILY", "RPD", "REQUESTSPERDAY", "FREE_TIER_REQUESTS")
        if any(m in msg_upper for m in daily_markers):
            return ErrorCategory.RATE_LIMIT_DAILY, retry_hint
        return ErrorCategory.RATE_LIMIT_RPM, retry_hint

    if (
        status_code in (500, 502, 503, 504)
        or isinstance(exc, (TimeoutError, ConnectionError))
        or any(
            token in msg_upper
            for token in ("UNAVAILABLE", "INTERNAL", "DEADLINE_EXCEEDED", "OVERLOADED", "TIMEOUT")
        )
    ):
        return ErrorCategory.TRANSIENT_SERVER, retry_hint

    return ErrorCategory.TRANSIENT_SERVER, retry_hint


class GeminiModelManager:
    """Manages priority-ordered Gemini models with cooldown tracking and auto-recovery."""

    def __init__(
        self,
        models: List[str],
        allow_paid_models: bool = False,
        rate_limit_cooldown_seconds: float = 65.0,
        daily_quota_cooldown_seconds: float = 3600.0,
        manager_label: str = "TEXT",
    ) -> None:
        self.allow_paid_models = allow_paid_models
        self.rate_limit_cooldown_seconds = rate_limit_cooldown_seconds
        self.daily_quota_cooldown_seconds = daily_quota_cooldown_seconds
        self.manager_label = manager_label

        filtered: List[str] = []
        for model in models:
            clean = model.strip()
            if not clean:
                continue
            if not allow_paid_models and not is_free_tier_eligible_model(clean):
                logger.warning(
                    "[%s] 무료 티어 보호 정책에 따라 유료/미지원 모델 제외: %s",
                    self.manager_label,
                    clean,
                )
                continue
            if clean not in filtered:
                filtered.append(clean)

        if not filtered:
            raise ValueError(
                f"[{self.manager_label}] 사용 가능한 무료 티어 Gemini 모델이 없습니다."
            )

        self._priority_models: List[str] = filtered
        self._stats: Dict[str, ModelStats] = {
            name: ModelStats(model_name=name) for name in filtered
        }
        logger.info(
            "[%s] 모델 우선순위 초기화 완료: %s",
            self.manager_label,
            " -> ".join(self._priority_models),
        )

    @property
    def priority_models(self) -> List[str]:
        return list(self._priority_models)

    def get_available_models(self) -> List[str]:
        return [name for name in self._priority_models if self._stats[name].is_available]

    def get_next_available_model(self, exclude: Optional[set[str]] = None) -> Optional[str]:
        excluded = exclude or set()
        for name in self._priority_models:
            if name in excluded:
                continue
            if self._stats[name].is_available:
                return name
        return None

    def record_success(self, model_name: str) -> None:
        stats = self._stats.get(model_name)
        if not stats:
            return
        stats.success_count += 1
        stats.last_used_at = time.time()
        stats.last_error = None
        stats.cooldown_until = 0.0

    def record_failure(
        self,
        model_name: str,
        exc: Exception,
        category: Optional[ErrorCategory] = None,
        retry_hint: Optional[float] = None,
    ) -> ErrorCategory:
        if category is None:
            category, parsed_hint = classify_api_error(exc)
            retry_hint = retry_hint if retry_hint is not None else parsed_hint

        stats = self._stats.get(model_name)
        now = time.time()
        if not stats:
            return category

        stats.failure_count += 1
        stats.last_used_at = now
        stats.last_error = f"{category.value}: {str(exc)[:200]}"

        if category == ErrorCategory.RATE_LIMIT_RPM:
            stats.rate_limit_count += 1
            cooldown = retry_hint if retry_hint is not None else self.rate_limit_cooldown_seconds
            stats.cooldown_until = now + max(10.0, cooldown)
            logger.warning(
                "[%s] 모델 RPM/TPM 제한 감지: %s (약 %.0f초 후 복구 예정)",
                self.manager_label,
                model_name,
                stats.remaining_cooldown(),
            )
        elif category == ErrorCategory.RATE_LIMIT_DAILY:
            stats.rate_limit_count += 1
            cooldown = (
                retry_hint if retry_hint is not None else self.daily_quota_cooldown_seconds
            )
            stats.cooldown_until = now + max(60.0, cooldown)
            logger.warning(
                "[%s] 모델 일일 사용량 한도 도달: %s (약 %.0f초 건너뜀)",
                self.manager_label,
                model_name,
                stats.remaining_cooldown(),
            )
        elif category == ErrorCategory.MODEL_UNAVAILABLE:
            stats.cooldown_until = now + self.daily_quota_cooldown_seconds
            logger.error(
                "[%s] 모델 이용 불가(404/미지원): %s (일시 제외)",
                self.manager_label,
                model_name,
            )
        elif category == ErrorCategory.TRANSIENT_SERVER:
            cooldown = retry_hint if retry_hint is not None else 20.0
            stats.cooldown_until = now + max(5.0, cooldown)
            logger.warning(
                "[%s] 모델 일시 오류: %s (%.0f초 대기 후 재시도 대상 복귀)",
                self.manager_label,
                model_name,
                stats.remaining_cooldown(),
            )
        else:
            logger.error(
                "[%s] 복구 불가능 오류 발생 (%s): %s",
                self.manager_label,
                model_name,
                stats.last_error,
            )

        return category

    def get_stats(self, model_name: str) -> Optional[ModelStats]:
        return self._stats.get(model_name)

    def get_all_stats(self) -> List[dict]:
        return [self._stats[name].to_dict() for name in self._priority_models]
