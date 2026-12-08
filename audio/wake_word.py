"""Korean wake-word detection ('아라야') with Hangul Jamo phonetic similarity matching."""

from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Iterable, Tuple

_HANGUL_BASE = 0xAC00
_HANGUL_END = 0xD7A3
_CHOSEONG = (
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)
_JUNGSEONG = (
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ",
    "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
)
_JONGSEONG = (
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ",
    "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)

DEFAULT_WAKE_ALIASES = (
    "아라야",
    "아랴야",
    "아라야아",
    "아라아",
    "아라야야",
    "어라야",
    "아라양",
    "알아야",
)

_FALSE_POSITIVE_BLOCKLIST = {
    "아니야",
    "알아야",
    "나라야",
    "사라야",
    "가라야",
    "마라야",
    "바라야",
    "하라야",
    "아야",
    "아라",
    "아냐",
}


def decompose_hangul(text: str) -> str:
    """Decompose Hangul syllables into individual Jamo characters for phonetic comparison."""
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if _HANGUL_BASE <= code <= _HANGUL_END:
            offset = code - _HANGUL_BASE
            cho = offset // 588
            jung = (offset % 588) // 28
            jong = offset % 28
            out.append(_CHOSEONG[cho])
            out.append(_JUNGSEONG[jung])
            if jong:
                out.append(_JONGSEONG[jong])
        else:
            out.append(ch)
    return "".join(out)


def hangul_phonetic_similarity(a: str, b: str) -> float:
    """Compute Jamo-level similarity between two Korean strings in [0.0, 1.0]."""
    ja = decompose_hangul(a.strip().lower())
    jb = decompose_hangul(b.strip().lower())
    if not ja or not jb:
        return 0.0
    return SequenceMatcher(None, ja, jb).ratio()


def _normalize_token(token: str) -> str:
    """Strip punctuation and collapse repeated trailing elongation vowels like 아라야아아."""
    cleaned = re.sub(r"[^0-9A-Za-z가-힣]", "", token).strip().lower()
    cleaned = re.sub(r"(.)\1{2,}", r"\1\1", cleaned)
    return cleaned


@dataclass(frozen=True)
class WakeWordResult:
    detected: bool
    matched_token: str = ""
    query: str = ""
    score: float = 0.0
    wake_word_only: bool = False


class WakeWordDetector:
    """Detects '아라야' at the start of transcribed Korean speech and extracts the query."""

    def __init__(
        self,
        wake_word: str = "아라야",
        similarity_threshold: float = 0.76,
        aliases: Iterable[str] = DEFAULT_WAKE_ALIASES,
    ) -> None:
        self.wake_word = _normalize_token(wake_word) or "아라야"
        self.similarity_threshold = similarity_threshold
        self.aliases = {_normalize_token(a) for a in aliases if _normalize_token(a)}
        self.aliases.add(self.wake_word)

    def _score_candidate(self, candidate: str) -> Tuple[bool, float]:
        norm = _normalize_token(candidate)
        if not norm or len(norm) < 2 or len(norm) > len(self.wake_word) + 2:
            return False, 0.0
        if norm in _FALSE_POSITIVE_BLOCKLIST:
            return False, 0.0
        if norm in self.aliases:
            return True, 1.0
        if norm.startswith(self.wake_word) and set(norm[len(self.wake_word):]) <= {"아", "야", "어"}:
            return True, 0.98

        wake_jamo = decompose_hangul(self.wake_word)
        cand_jamo = decompose_hangul(norm)
        if wake_jamo and cand_jamo and wake_jamo[0] != cand_jamo[0]:
            return False, 0.0

        score = hangul_phonetic_similarity(norm, self.wake_word)
        return score >= self.similarity_threshold, score

    def detect(self, transcript: str) -> WakeWordResult:
        """Check whether transcript begins with the wake word and extract the remaining query."""
        raw = (transcript or "").strip()
        if not raw:
            return WakeWordResult(detected=False)

        tokens = raw.split()
        first_token = tokens[0]

        punct_split = re.match(r"^([가-힣A-Za-z]+)([,!?.~\s]*)(.*)$", first_token)
        if punct_split:
            head, sep, tail_in_first = punct_split.groups()
            matched, score = self._score_candidate(head)
            if matched and (sep or not tail_in_first):
                rest_parts = []
                if tail_in_first.strip():
                    rest_parts.append(tail_in_first.strip())
                if len(tokens) > 1:
                    rest_parts.append(" ".join(tokens[1:]))
                query = " ".join(rest_parts).lstrip(" ,!?.~:;").strip()
                return WakeWordResult(
                    detected=True,
                    matched_token=head,
                    query=query,
                    score=score,
                    wake_word_only=(len(query) == 0),
                )

        matched, score = self._score_candidate(first_token)
        if matched:
            query = " ".join(tokens[1:]).lstrip(" ,!?.~:;").strip()
            return WakeWordResult(
                detected=True,
                matched_token=first_token,
                query=query,
                score=score,
                wake_word_only=(len(query) == 0),
            )

        if len(tokens) >= 2 and len(_normalize_token(tokens[0])) <= 2 and len(_normalize_token(tokens[1])) <= 2:
            merged = _normalize_token(tokens[0] + tokens[1])
            matched2, score2 = self._score_candidate(merged)
            if matched2:
                query = " ".join(tokens[2:]).lstrip(" ,!?.~:;").strip()
                return WakeWordResult(
                    detected=True,
                    matched_token=f"{tokens[0]} {tokens[1]}",
                    query=query,
                    score=score2,
                    wake_word_only=(len(query) == 0),
                )

        for alias in sorted(self.aliases, key=len, reverse=True):
            if raw.startswith(alias):
                remainder = raw[len(alias):].lstrip(" ,!?.~:;").strip()
                return WakeWordResult(
                    detected=True,
                    matched_token=alias,
                    query=remainder,
                    score=1.0,
                    wake_word_only=(len(remainder) == 0),
                )

        return WakeWordResult(detected=False)
