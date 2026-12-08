"""
Gemini API 모델 로테이션 및 자동 폴백 관리자 (무료 티어 최적화 버전).

역할:
- 여러 Gemini 무료 티어 모델을 우선순위 리스트로 관리합니다.
- 구버전(2.0/2.5 등) 모델이 설정에서 전달되면 현재 무료 티어 지원 모델로 자동 치환합니다.
- RPM/TPM/RPD(429) 한도 초과, 서버 일시 장애(500/503/504), 모델 미지원(404) 시
  해당 모델을 쿨다운 또는 비활성화하고 다음 가용 모델로 즉시 전환합니다.
- 유료 전용 모델은 무료 티어 모드에서 자동으로 필터링합니다.
"""

import asyncio
import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Awaitable, Callable, Dict, Iterable, List, Optional, Tuple, TypeVar

try:
    from zoneinfo import ZoneInfo
except ImportError:
    ZoneInfo = None  # type: ignore

logger = logging.getLogger(__name__)

T = TypeVar("T")


class ErrorKind(Enum):
    """API 에러 분류."""
    RATE_LIMIT_MINUTE = "rate_limit_minute"   # RPM/TPM 초과 (단기 쿨다운)
    RATE_LIMIT_DAILY = "rate_limit_daily"     # RPD 초과 (태평양 시간 자정까지 쿨다운)
    SERVER_TRANSIENT = "server_transient"     # 500/503/504 일시 장애
    TRANSIENT_SERVER = "server_transient"     # 하위 호환 별칭 (SERVER_TRANSIENT와 동일)
    MODEL_UNAVAILABLE = "model_unavailable"   # 404 / 종료됨 / 무료 티어 미지원 모델
    REQUEST_REJECTED = "request_rejected"     # 400 잘못된 파라미터/미지원 옵션 → 이 모델만 건너뛰고 로테이션 계속
    NON_RECOVERABLE = "non_recoverable"       # 잘못된 API 키/인증 오류만 (즉시 중단)


# 하위 호환 별칭 (다른 모듈에서 ErrorCategory로 import하는 경우 지원)
ErrorCategory = ErrorKind


# 무료 티어에서 사용 불가한 유료 전용 모델 마커
_PAID_MODEL_MARKERS = (
    "ultra",
    "-pro",
    "pro-preview",
    "-carbon",
    "-argon",
    "-neon",
    "nano-banana",
    "omni-",
    "imagen",
    "veo",
    "computer-use",
)

# 무료 티어 기본 모델 풀 (우선순위 순, 실제 존재하는 Gemini 3.x 모델 ID만 사용)
_FREE_TIER_TEXT_MODELS: List[str] = [
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3-flash-preview",
]

_FREE_TIER_TTS_MODELS: List[str] = [
    "gemini-3.8-flash-tts",
    "gemini-3.8-flash-lite-tts",
]

# 종료되었거나 신규/무료 프로젝트 접근이 막힌 구버전 모델 자동 치환 맵
# (Gemini 공식 deprecation 안내의 권장 대체 모델 기준)
_LEGACY_MODEL_REPLACEMENTS: Dict[str, str] = {
    "gemini-2.5-flash": "gemini-3.5-flash-lite",
    "gemini-2.5-flash-lite": "gemini-3.1-flash-lite",
    "gemini-2.5-pro": "gemini-3.8-flash",
    "gemini-2.0-flash": "gemini-3.6-flash",
    "gemini-2.0-flash-lite": "gemini-3.1-flash-lite",
    "gemini-2.0-flash-exp": "gemini-3.6-flash",
    "gemini-1.5-flash": "gemini-3.5-flash-lite",
    "gemini-1.5-pro": "gemini-3.8-flash",
    "gemini-2.5-flash-preview-tts": "gemini-3.8-flash-tts",
    "gemini-2.5-flash-tts": "gemini-3.8-flash-tts",
    "gemini-2.5-flash-lite-preview-tts": "gemini-3.8-flash-lite-tts",
    "gemini-2.5-pro-preview-tts": "gemini-3.8-flash-tts",
    "gemini-3.1-flash-tts-preview": "gemini-3.8-flash-tts",
}


def _extract_retry_after_seconds(message: str) -> Optional[float]:
    """에러 메시지에서 구글이 안내한 재시도 대기 시간(초)을 추출합니다."""
    patterns = [
        r"retry\s+in\s+([\d.]+)\s*s",
        r"retryDelay['\"]?\s*[:=]\s*['\"]?([\d.]+)\s*s",
        r"retry\s+after\s+([\d.]+)\s*s",
    ]
    for pat in patterns:
        m = re.search(pat, message, re.IGNORECASE)
        if m:
            try:
                val = float(m.group(1))
                if 0 < val < 86400:
                    return val
            except ValueError:
                pass
    return None


def _seconds_until_pacific_midnight(fallback_seconds: float = 3600.0) -> float:
    """
    Google AI Studio 무료 티어 일일 할당량(RPD) 초기화 시각인
    미국 태평양 시간(America/Los_Angeles) 자정까지 남은 초를 계산합니다.
    """
    try:
        tz = ZoneInfo("America/Los_Angeles") if ZoneInfo is not None else timezone(timedelta(hours=-8))
    except Exception:
        tz = timezone(timedelta(hours=-8))

    try:
        now = datetime.now(tz)
        next_midnight = (now + timedelta(days=1)).replace(
            hour=0, minute=0, second=0, microsecond=0
        )
        remaining = (next_midnight - now).total_seconds() + 60.0
        return max(60.0, remaining)
    except Exception:
        return fallback_seconds


def classify_api_error(exc: Exception) -> Tuple[ErrorKind, Optional[float]]:
    """
    예외 객체를 분석해 에러 유형과 권장 재시도 대기 시간(초)을 반환합니다.
    """
    msg = str(exc)
    upper = msg.upper()
    retry_hint = _extract_retry_after_seconds(msg)

    # 1. API 키 오류 등 복구 불가한 인증/권한 에러 우선 판별
    if any(k in upper for k in (
        "API_KEY_INVALID",
        "API KEY NOT VALID",
        "INVALID API KEY",
        "UNAUTHENTICATED",
    )):
        return ErrorKind.NON_RECOVERABLE, None

    # 2. 429 / Quota / Rate Limit 계열
    if any(k in upper for k in (
        "429",
        "RESOURCE_EXHAUSTED",
        "QUOTA",
        "RATE LIMIT",
        "RATE_LIMIT",
        "TOO MANY REQUESTS",
    )):
        # 일일 할당량(RPD) 소진 판별 — 일반적인 무료 티어 일일 한도 초과도
        # 여기에 해당하므로, "FREE TIER" 같은 일반 문구보다 먼저 판별합니다.
        if any(k in upper for k in (
            "PERDAY",
            "PER_DAY",
            "PER DAY",
            "DAILY",
            "RPD",
            "REQUESTSPERDAY",
            "REQUESTS_PER_DAY",
            "PER_MODEL_PER_DAY",
            "PER DAY LIMIT",
        )):
            return ErrorKind.RATE_LIMIT_DAILY, retry_hint

        # 무료 티어에서 해당 모델 자체의 할당량이 0인 경우 (유료 전용 모델 등)
        if any(k in upper for k in (
            "LIMIT: 0",
            "LIMIT:0",
            "NOT AVAILABLE ON THE FREE",
            "BILLING ACCOUNT",
        )):
            return ErrorKind.MODEL_UNAVAILABLE, None

        # 무료 티어 일일 할당량(RPD) 소진 판별
        if any(k in upper for k in (
            "FREE TIER",
            "FREE_TIER",
            "FREE-TIER",
            "GENERATE_CONTENT_FREE_TIER",
        )):
            return ErrorKind.RATE_LIMIT_DAILY, retry_hint

        # retryDelay가 매우 길면 일일 할당량 소진으로 간주합니다.
        if retry_hint is not None and retry_hint >= 300.0:
            return ErrorKind.RATE_LIMIT_DAILY, retry_hint

        return ErrorKind.RATE_LIMIT_MINUTE, retry_hint

    # 3. 5xx 서버 일시 장애 / 과부하 / 타임아웃 / 빈 응답
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)) or any(k in upper for k in (
        "500",
        "502",
        "503",
        "504",
        "UNAVAILABLE",
        "OVERLOADED",
        "INTERNAL",
        "DEADLINE_EXCEEDED",
        "TIMEOUT",
        "TIMED OUT",
        "EMPTY RESPONSE",
        "빈 응답",
    )):
        return ErrorKind.SERVER_TRANSIENT, retry_hint

    # 4. 모델 미존재 / 지원 안 함 / 접근 권한 없음 (404, 403) → 해당 모델만 제외
    if any(k in upper for k in (
        "404",
        "NOT_FOUND",
        "IS NOT FOUND",
        "MODEL NOT FOUND",
        "NOT SUPPORTED FOR",
        "DEPRECATED",
        "SHUTDOWN",
        "RETIRED",
        "403",
        "PERMISSION_DENIED",
        "FREE TIER",
        "BILLING ACCOUNT",
    )):
        return ErrorKind.MODEL_UNAVAILABLE, None

    # 5. 요청 파라미터 문제 (400 INVALID_ARGUMENT 등)
    #    → 사람이 개입해야 하는 오류가 아니라 '이 모델이 이 요청을 거부한 것'이므로
    #      로테이션을 멈추지 않고 다음 모델로 계속 넘어갑니다.
    if any(k in upper for k in (
        "400",
        "INVALID_ARGUMENT",
        "BAD_REQUEST",
        "INVALID REQUEST",
        "UNSUPPORTED",
        "INVALID VALUE",
        "SAFETY",
    )):
        return ErrorKind.REQUEST_REJECTED, None

    # 6. 그 외 알 수 없는 오류도 로테이션을 멈추지 않도록 모델 단위로 처리합니다.
    #    (NON_RECOVERABLE은 API 키/인증 오류 전용)
    return ErrorKind.REQUEST_REJECTED, None


@dataclass
class ModelStats:
    """개별 모델의 사용 통계 및 쿨다운 상태."""
    name: str
    requests: int = 0
    successes: int = 0
    failures: int = 0
    rate_limits: int = 0
    cooldown_until: float = 0.0
    last_error: str = ""
    permanently_disabled: bool = False
    daily_exhausted: bool = False

    @property
    def is_available(self) -> bool:
        if self.permanently_disabled:
            return False
        if self.daily_exhausted and time.monotonic() < self.cooldown_until:
            return False
        return time.monotonic() >= self.cooldown_until

    @property
    def cooldown_remaining(self) -> float:
        if self.permanently_disabled:
            return float("inf")
        return max(0.0, self.cooldown_until - time.monotonic())


class GeminiModelManager:
    """
    Gemini 무료 티어 다중 모델 폴백 및 쿨다운 관리자.
    """

    def __init__(
        self,
        models: Optional[List[str]] = None,
        *,
        priority_models: Optional[List[str]] = None,
        primary_cooldown_seconds: float = 65.0,
        rate_limit_cooldown_seconds: Optional[float] = None,
        daily_quota_cooldown_seconds: float = 3600.0,
        daily_limit_cooldown_seconds: Optional[float] = None,
        daily_cooldown_seconds: Optional[float] = None,
        server_error_cooldown_seconds: float = 15.0,
        transient_cooldown_seconds: Optional[float] = None,
        transient_error_cooldown_seconds: Optional[float] = None,
        model_unavailable_cooldown_seconds: float = 21600.0,
        request_rejected_cooldown_seconds: float = 300.0,
        revive_interval_seconds: float = 600.0,
        allow_paid_models: bool = False,
        manager_label: Optional[str] = None,
        label: Optional[str] = None,
        name: Optional[str] = None,
        free_tier_only: bool = True,
        auto_migrate_legacy_models: bool = True,
        **extra_kwargs: Any,
    ):
        self.label = manager_label or label or name or "TEXT"
        self.primary_cooldown_seconds = (
            float(rate_limit_cooldown_seconds)
            if rate_limit_cooldown_seconds is not None
            else float(primary_cooldown_seconds)
        )
        self.daily_quota_cooldown_seconds = float(
            daily_limit_cooldown_seconds
            if daily_limit_cooldown_seconds is not None
            else (
                daily_cooldown_seconds
                if daily_cooldown_seconds is not None
                else daily_quota_cooldown_seconds
            )
        )
        self.server_error_cooldown_seconds = float(
            transient_cooldown_seconds
            if transient_cooldown_seconds is not None
            else (
                transient_error_cooldown_seconds
                if transient_error_cooldown_seconds is not None
                else server_error_cooldown_seconds
            )
        )
        self.model_unavailable_cooldown_seconds = float(model_unavailable_cooldown_seconds)
        self.request_rejected_cooldown_seconds = float(request_rejected_cooldown_seconds)
        self.revive_interval_seconds = float(revive_interval_seconds)
        self._last_revive_at = 0.0
        self.free_tier_only = free_tier_only and not allow_paid_models

        if extra_kwargs:
            logger.debug(
                f"[{self.label}] 호환성을 위해 무시된 추가 초기화 인자: {list(extra_kwargs.keys())}"
            )

        raw_models = models if models is not None else (priority_models or [])

        # TTS 매니저 여부 판별
        is_tts = (
            self.label.upper() == "TTS"
            or any("tts" in (m or "").lower() for m in raw_models)
        )
        default_pool = _FREE_TIER_TTS_MODELS if is_tts else _FREE_TIER_TEXT_MODELS

        cleaned: List[str] = []
        seen = set()

        for raw in raw_models:
            m = raw.strip()
            if not m:
                continue

            lower = m.lower()

            # 1) 구버전(2.0 / 2.5 / 1.5 등) 모델 자동 치환
            if auto_migrate_legacy_models:
                migrated = self._migrate_legacy_model(lower, is_tts=is_tts)
                if migrated != lower:
                    logger.info(
                        f"[{self.label}] 구버전 모델 '{m}' → 무료 티어 호환 모델 '{migrated}'로 자동 치환"
                    )
                    m = migrated
                    lower = m.lower()

            # 2) 무료 티어 모드에서 유료 전용 모델 차단
            if self.free_tier_only and self._is_paid_model(lower):
                logger.warning(
                    f"[{self.label}] 무료 티어 미지원(유료 전용) 모델 '{m}' 제외됨"
                )
                continue

            if m not in seen:
                seen.add(m)
                cleaned.append(m)

        # 3) 무료 티어 모드에서는 가용 무료 모델을 폴백 풀에 자동 보강
        if self.free_tier_only:
            for free_model in default_pool:
                if free_model not in seen:
                    seen.add(free_model)
                    cleaned.append(free_model)

        if not cleaned:
            cleaned = list(default_pool)

        self._models: List[str] = cleaned
        self._stats: Dict[str, ModelStats] = {m: ModelStats(name=m) for m in self._models}
        self._current_index: int = 0

        logger.info(
            f"[{self.label}] 모델 매니저 초기화 완료 (무료 티어 모드={self.free_tier_only}, "
            f"우선순위): {' → '.join(self._models)}"
        )

    @staticmethod
    def _is_paid_model(model_lower: str) -> bool:
        return any(marker in model_lower for marker in _PAID_MODEL_MARKERS)

    @staticmethod
    def _migrate_legacy_model(model_lower: str, *, is_tts: bool) -> str:
        if model_lower in _LEGACY_MODEL_REPLACEMENTS:
            return _LEGACY_MODEL_REPLACEMENTS[model_lower]

        if model_lower.startswith(("gemini-1.5-", "gemini-2.0-", "gemini-2.5-")):
            if is_tts or "tts" in model_lower:
                return "gemini-3.8-flash-lite-tts"
            if "lite" in model_lower:
                return "gemini-3.5-flash-lite"
            return "gemini-3.8-flash"

        return model_lower

    @property
    def models(self) -> List[str]:
        return list(self._models)

    @property
    def current_model(self) -> str:
        """현재 우선 선택되는 가용 모델 이름을 반환합니다."""
        for m in self._models:
            if self._stats[m].is_available:
                return m
        return self._models[self._current_index]

    def get_available_models(self) -> List[str]:
        """현재 호출 가능한 모델 목록을 우선순위 순으로 반환합니다."""
        return [m for m in self._models if self._stats[m].is_available]

    def get_next_available_model(
        self,
        exclude: Optional[Iterable[str]] = None,
    ) -> Optional[str]:
        """현재 호출 가능한 최우선 모델 1개를 반환합니다. (exclude에 포함된 모델 제외)"""
        excluded = set(exclude) if exclude else set()
        for m in self._models:
            if m in excluded:
                continue
            if self._stats[m].is_available:
                return m
        return None

    def get_next_available_wait(self) -> float:
        """모든 모델이 쿨다운 중일 때 가장 빨리 풀리는 모델까지의 대기 시간(초)."""
        active = [s for s in self._stats.values() if not s.permanently_disabled]
        if not active:
            return float("inf")
        return min(s.cooldown_remaining for s in active)

    def record_success(self, model_name: str) -> None:
        stats = self._stats.get(model_name)
        if not stats:
            return
        stats.requests += 1
        stats.successes += 1
        stats.last_error = ""
        stats.daily_exhausted = False
        if model_name in self._models:
            self._current_index = self._models.index(model_name)

    def record_failure(
        self,
        model_name: str,
        exc: Exception,
        kind: Optional[ErrorKind] = None,
        retry_hint: Optional[float] = None,
        **compat_kwargs: Any,
    ) -> ErrorKind:
        """실패를 기록하고 에러 유형에 따라 모델 쿨다운을 설정합니다.

        하위 호환: `category=` (또는 `error_kind=`) 키워드로 호출해도 동작합니다.
        (TTS 매니저가 오랫동안 이 이름으로 호출해 왔습니다.)
        """
        if kind is None:
            for alias in ("category", "error_kind", "error_category"):
                candidate = compat_kwargs.get(alias)
                if isinstance(candidate, ErrorKind):
                    kind = candidate
                    break

        if kind is None:
            kind, retry_hint = classify_api_error(exc)
        elif retry_hint is None:
            retry_hint = _extract_retry_after_seconds(str(exc))

        stats = self._stats.get(model_name)
        if not stats:
            return kind

        stats.requests += 1
        stats.failures += 1
        stats.last_error = f"{kind.value}: {str(exc)[:180]}"

        now = time.monotonic()

        if kind == ErrorKind.RATE_LIMIT_MINUTE:
            stats.rate_limits += 1
            cooldown = (retry_hint + 2.0) if retry_hint else self.primary_cooldown_seconds
            stats.cooldown_until = max(stats.cooldown_until, now + cooldown)
            logger.warning(
                f"[{self.label}] '{model_name}' 분당 한도(RPM/TPM) 초과 → {cooldown:.0f}초 쿨다운"
            )

        elif kind == ErrorKind.RATE_LIMIT_DAILY:
            stats.rate_limits += 1
            stats.daily_exhausted = True
            if retry_hint:
                cooldown = retry_hint + 5.0
            else:
                cooldown = _seconds_until_pacific_midnight(self.daily_quota_cooldown_seconds)
            stats.cooldown_until = max(stats.cooldown_until, now + cooldown)
            logger.warning(
                f"[{self.label}] '{model_name}' 일일 한도(RPD) 소진 → "
                f"{cooldown / 60:.0f}분 후(태평양 자정 초기화)까지 쿨다운"
            )

        elif kind == ErrorKind.SERVER_TRANSIENT:
            cooldown = (retry_hint + 1.0) if retry_hint else self.server_error_cooldown_seconds
            stats.cooldown_until = max(stats.cooldown_until, now + cooldown)
            logger.warning(
                f"[{self.label}] '{model_name}' 서버 일시 장애 → {cooldown:.0f}초 쿨다운"
            )

        elif kind == ErrorKind.MODEL_UNAVAILABLE:
            # 영구 비활성화 대신 긴 쿨다운을 사용해, 모델이 실제로 되살아나면
            # 봇을 재시작하지 않아도 자동으로 로테이션에 복귀하도록 합니다.
            cooldown = self.model_unavailable_cooldown_seconds
            stats.cooldown_until = max(stats.cooldown_until, now + cooldown)
            logger.error(
                f"[{self.label}] '{model_name}' 사용 불가(404/403/무료 티어 제한) → "
                f"{cooldown / 3600:.1f}시간 쿨다운 후 재시도: {exc}"
            )

        elif kind == ErrorKind.REQUEST_REJECTED:
            cooldown = (retry_hint + 1.0) if retry_hint else self.request_rejected_cooldown_seconds
            stats.cooldown_until = max(stats.cooldown_until, now + cooldown)
            logger.warning(
                f"[{self.label}] '{model_name}' 요청 거부(400/파라미터) → "
                f"{cooldown:.0f}초 쿨다운 후 다음 모델로 계속 진행: {exc}"
            )

        else:
            logger.error(f"[{self.label}] '{model_name}' 복구 불가(인증) 에러: {exc}")

        return kind

    async def execute_with_fallback(
        self,
        call_fn: Callable[[str], Awaitable[T]],
        *,
        operation_name: str = "API 호출",
        wait_if_all_cooling: bool = True,
        max_wait_seconds: float = 20.0,
    ) -> Tuple[T, str]:
        """
        가용한 무료 티어 모델을 순회하며 `call_fn(model_name)`을 실행합니다.
        성공 시 `(결과, 실제_사용한_모델명)` 튜플을 반환합니다.
        """
        available = self.get_available_models()

        if not available:
            wait = self.get_next_available_wait()
            if wait == float("inf"):
                raise RuntimeError(
                    f"[{self.label}] 사용 가능한 무료 티어 모델이 모두 비활성화되었습니다. "
                    f"API 키 또는 모델 접근 권한을 확인하세요."
                )
            if wait_if_all_cooling and 0 < wait <= max_wait_seconds:
                logger.info(
                    f"[{self.label}] 모든 모델 쿨다운 중 → {wait:.1f}초 대기 후 {operation_name} 재시도"
                )
                await asyncio.sleep(wait + 0.5)
                available = self.get_available_models()

            if not available:
                raise RuntimeError(
                    f"[{self.label}] 모든 무료 티어 모델의 할당량이 소진되었습니다. "
                    f"가장 빠른 복구까지 약 {wait:.0f}초 남음."
                )

        last_exc: Optional[Exception] = None

        for idx, model_name in enumerate(available):
            try:
                result = await call_fn(model_name)
                self.record_success(model_name)
                if idx > 0:
                    logger.info(
                        f"[{self.label}] {operation_name} 폴백 성공 → '{model_name}' 사용"
                    )
                return result, model_name

            except Exception as exc:
                last_exc = exc
                kind = self.record_failure(model_name, exc)

                if kind == ErrorKind.NON_RECOVERABLE:
                    raise

                remaining = available[idx + 1:]
                if remaining:
                    logger.info(
                        f"[{self.label}] {operation_name} 폴백 전환: "
                        f"'{model_name}' → '{remaining[0]}' (사유: {kind.value})"
                    )

        assert last_exc is not None
        raise last_exc

    def revive_if_all_dead(self) -> bool:
        """모든 모델이 쿨다운에 걸려 아무것도 못 쓰는 상태를 자동 복구합니다.

        일정 간격(기본 10분)으로만 동작하므로 무한 재시도 루프가 되지 않습니다.
        """
        if any(s.is_available for s in self._stats.values()):
            return False

        now = time.monotonic()
        if now < self._last_revive_at + self.revive_interval_seconds:
            return False

        self._last_revive_at = now
        revived_any = False
        for s in self._stats.values():
            if s.daily_exhausted:
                continue
            s.cooldown_until = 0.0
            s.permanently_disabled = False
            revived_any = True
        if not revived_any:
            logger.warning(
                f"[{self.label}] 일일 할당량이 소진된 모델만 남아 자동 복구를 건너뜁니다"
            )
            return False
        logger.warning(
            f"[{self.label}] 쿨다운 모델 자동 복구를 위해 쿨다운을 초기화합니다"
        )
        return True

    def get_all_stats(self) -> List[dict]:
        """`get_detailed_stats`의 하위 호환 별칭 (TTS 매니저 요약용)."""
        return self.get_detailed_stats()

    def get_status_summary(self) -> str:
        """디스코드 명령어(!모델 등)에서 표시할 간결한 상태 문자열."""
        lines = [f"**[{self.label} 무료 티어 모델 상태]**"]
        for m in self._models:
            s = self._stats[m]
            if s.permanently_disabled:
                state = "⛔ 비활성(미지원/404)"
            elif s.is_available:
                state = "🟢 가용"
            else:
                rem = s.cooldown_remaining
                if rem >= 3600:
                    state = f"🟡 쿨다운 ({rem / 3600:.1f}시간 남음)"
                elif rem >= 60:
                    state = f"🟡 쿨다운 ({rem / 60:.1f}분 남음)"
                else:
                    state = f"🟡 쿨다운 ({rem:.0f}초 남음)"
            lines.append(
                f"• `{m}`: {state} (성공 {s.successes} / 실패 {s.failures} / 한도초과 {s.rate_limits})"
            )
        return "\n".join(lines)

    def get_detailed_stats(self) -> List[dict]:
        """프로그래밍 용도로 사용할 상세 통계 리스트."""
        return [
            {
                "name": s.name,
                "available": s.is_available,
                "permanently_disabled": s.permanently_disabled,
                "cooldown_remaining": None if s.permanently_disabled else round(s.cooldown_remaining, 1),
                "requests": s.requests,
                "successes": s.successes,
                "failures": s.failures,
                "rate_limits": s.rate_limits,
                "last_error": s.last_error,
            }
            for s in self._stats.values()
        ]

    def reset_all_cooldowns(self) -> None:
        """모든 모델의 쿨다운 및 비활성화 상태를 초기화합니다."""
        for s in self._stats.values():
            s.cooldown_until = 0.0
            s.permanently_disabled = False
            s.daily_exhausted = False
        logger.info(f"[{self.label}] 모든 모델 쿨다운/비활성화 초기화 완료")
