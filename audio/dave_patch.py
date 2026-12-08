from __future__ import annotations

import struct
from typing import Optional

from discord.ext.voice_recv import opus as _vr_opus
from discord.ext.voice_recv.rtp import OPUS_SILENCE

from utils.logger import get_logger

logger = get_logger("araya.audio.dave_patch")

try:
    import davey
except ImportError:
    davey = None

PCM_SILENCE_20MS = b"\x00" * 3840
DAVE_MAGIC_FOOTER = b"\xfa\xfa"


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
        uid_int = int(uid)
        setattr(decoder, "_cached_id", uid_int)
        return uid_int
    return None


def _strip_rtp_extension_if_present(payload: bytes) -> bytes:
    """Strip unparsed RFC 5285 RTP header extension prefix if present before DAVE frame."""
    if len(payload) > 4 and payload[:2] in (b"\xbe\xde", b"\x10\x00"):
        ext_words = struct.unpack(">H", payload[2:4])[0]
        offset = 4 + (ext_words * 4)
        if offset < len(payload):
            return payload[offset:]
    return payload


def apply_voice_recv_dave_patch() -> bool:
    if getattr(_vr_opus.PacketDecoder, "_araya_dave_patched", False):
        return True

    orig_decode_packet = _vr_opus.PacketDecoder._decode_packet

    def _safe_dave_decode_packet(self, packet):
        if packet is None:
            return orig_decode_packet(self, packet)

        payload = getattr(packet, "decrypted_data", None)
        if payload and len(payload) > 3 and payload != OPUS_SILENCE:
            vc = _get_voice_client(self)
            state = getattr(vc, "_connection", None) if vc is not None else None
            dave_session = getattr(state, "dave_session", None) if state is not None else None
            dave_version = getattr(state, "dave_protocol_version", 0) if state is not None else 0

            if dave_session is not None and dave_version > 0 and davey is not None:
                user_id = _resolve_user_id(self, vc, state)
                if user_id is None:
                    packet.decrypted_data = OPUS_SILENCE
                else:
                    raw = bytes(payload)
                    candidate = _strip_rtp_extension_if_present(raw)
                    try:
                        decrypted = dave_session.decrypt(
                            user_id,
                            davey.MediaType.audio,
                            candidate,
                        )
                        packet.decrypted_data = bytes(decrypted) if decrypted else OPUS_SILENCE
                        if not getattr(self, "_logged_decrypt_ok", False):
                            self._logged_decrypt_ok = True
                            logger.info(
                                "DAVE 오디오 복호화 성공 확인 (user=%s, stripped=%s)",
                                user_id,
                                len(candidate) != len(raw),
                            )
                    except Exception as exc:
                        err_msg = str(exc)
                        err_count = getattr(self, "_decrypt_err_count", 0) + 1
                        self._decrypt_err_count = err_count
                        last_err = getattr(self, "_last_decrypt_err", None)

                        if err_msg != last_err or err_count % 50 == 1:
                            self._last_decrypt_err = err_msg
                            logger.warning(
                                "DAVE 복호화 예외 (user=%s, count=%d, len=%d, fafa=%s): %s",
                                user_id,
                                err_count,
                                len(candidate),
                                candidate.endswith(DAVE_MAGIC_FOOTER),
                                err_msg,
                            )
                        packet.decrypted_data = OPUS_SILENCE

        try:
            return orig_decode_packet(self, packet)
        except Exception:
            return packet, PCM_SILENCE_20MS

    _vr_opus.PacketDecoder._decode_packet = _safe_dave_decode_packet
    _vr_opus.PacketDecoder._araya_dave_patched = True
    logger.info("DAVE 오디오 복호화 패치 적용 완료 (davey=%s)", davey is not None)
    return True
