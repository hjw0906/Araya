"""DAVE (Discord Audio & Video End-to-End Encryption) decryption patch for discord-ext-voice-recv."""

from __future__ import annotations

from typing import Optional

from discord.ext.voice_recv import opus as _vr_opus
from discord.ext.voice_recv.rtp import OPUS_SILENCE

from utils.logger import get_logger

logger = get_logger("araya.audio.dave_patch")

try:
    import davey  # type: ignore
except ImportError:  # pragma: no cover
    davey = None  # type: ignore

# 20ms of 48kHz 16-bit stereo silence (960 samples * 2 channels * 2 bytes = 3840 bytes)
PCM_SILENCE_20MS = b"\x00" * 3840


def _get_voice_client(decoder: object) -> object:
    router = getattr(decoder, "router", None)
    sink = getattr(router, "sink", None) or getattr(decoder, "sink", None)
    return getattr(sink, "voice_client", None)


def _resolve_user_id(decoder: object, vc: object, state: object) -> Optional[int]:
    cached = getattr(decoder, "_cached_id", None)
    if cached is not None:
        return int(cached)

    ssrc = getattr(decoder, "ssrc", None)
    if ssrc is None:
        return None

    uid = None
    get_id = getattr(vc, "_get_id_from_ssrc", None)
    if callable(get_id):
        try:
            uid = get_id(ssrc)
        except Exception:
            uid = None

    if uid is None and vc is not None:
        vc_ssrc_map = getattr(vc, "_ssrc_to_id", None)
        if isinstance(vc_ssrc_map, dict):
            uid = vc_ssrc_map.get(ssrc)

    if uid is None and state is not None:
        ssrc_map = getattr(state, "_ssrc_to_id", None) or getattr(state, "ssrc_to_id", None)
        if isinstance(ssrc_map, dict):
            uid = ssrc_map.get(ssrc)

    if uid is not None:
        try:
            uid_int = int(uid)
            setattr(decoder, "_cached_id", uid_int)
            return uid_int
        except (TypeError, ValueError):
            return None
    return None


def apply_voice_recv_dave_patch() -> bool:
    """Idempotently patch `PacketDecoder._decode_packet` for DAVE E2EE decryption."""
    if getattr(_vr_opus.PacketDecoder, "_araya_dave_patched", False):
        return True

    orig_decode_packet = _vr_opus.PacketDecoder._decode_packet
    opus_fail_count = 0

    def _safe_dave_decode_packet(self, packet):  # type: ignore[no-untyped-def]
        nonlocal opus_fail_count

        if packet is None:
            return orig_decode_packet(self, packet)

        payload = getattr(packet, "decrypted_data", None)
        if payload and len(payload) > 3 and payload != OPUS_SILENCE:
            vc = _get_voice_client(self)
            state = getattr(vc, "_connection", None) if vc is not None else None
            dave_session = getattr(state, "dave_session", None) if state is not None else None
            dave_version = getattr(state, "dave_protocol_version", 0) if state is not None else 0

            if dave_session is not None and dave_version > 0:
                if davey is None:
                    if not getattr(self, "_logged_missing_davey", False):
                        self._logged_missing_davey = True
                        logger.error(
                            "DAVE 암호화 세션(v%s)이 활성화되어 있지만 'davey' 패키지가 없습니다.",
                            dave_version,
                        )
                    packet.decrypted_data = OPUS_SILENCE
                else:
                    user_id = _resolve_user_id(self, vc, state)
                    if user_id is None:
                        if not getattr(self, "_logged_unmapped_ssrc", False):
                            self._logged_unmapped_ssrc = True
                            logger.debug(
                                "SSRC(%s)에 대한 user_id 매핑 대기 중 -> 무음 대체",
                                getattr(self, "ssrc", None),
                            )
                        packet.decrypted_data = OPUS_SILENCE
                    else:
                        try:
                            decrypted = dave_session.decrypt(
                                user_id,
                                davey.MediaType.audio,
                                bytes(payload),
                            )
                            packet.decrypted_data = bytes(decrypted) if decrypted else OPUS_SILENCE
                            if not getattr(self, "_logged_decrypt_ok", False):
                                self._logged_decrypt_ok = True
                                logger.info("DAVE 오디오 복호화 성공 확인 (user=%s)", user_id)
                        except Exception as exc:
                            if not getattr(self, "_logged_decrypt_err", False):
                                self._logged_decrypt_err = True
                                logger.warning("DAVE 복호화 예외 (user=%s): %s", user_id, exc)
                            packet.decrypted_data = OPUS_SILENCE

        try:
            return orig_decode_packet(self, packet)
        except Exception as exc:
            opus_fail_count += 1
            if opus_fail_count <= 5 or opus_fail_count % 100 == 0:
                logger.warning(
                    "Opus 패킷 디코딩 예외 방어 (PacketRouter 유지, count=%d): %s",
                    opus_fail_count,
                    exc,
                )
            return packet, PCM_SILENCE_20MS

    _vr_opus.PacketDecoder._decode_packet = _safe_dave_decode_packet  # type: ignore[method-assign]
    _vr_opus.PacketDecoder._araya_dave_patched = True  # type: ignore[attr-defined]
    logger.info(
        "discord-ext-voice-recv DAVE 복호화 및 Opus 안전 패치 적용 완료 (davey=%s)",
        "installed" if davey is not None else "missing",
    )
    return True
