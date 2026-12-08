from __future__ import annotations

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

    if uid is None and state is not None:
        ssrc_map = getattr(state, "_ssrc_to_id", None) or getattr(state, "ssrc_to_id", None)
        if isinstance(ssrc_map, dict):
            uid = ssrc_map.get(ssrc)

    if uid is not None:
        uid_int = int(uid)
        setattr(decoder, "_cached_id", uid_int)
        return uid_int
    return None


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
                    try:
                        decrypted = dave_session.decrypt(
                            user_id,
                            davey.MediaType.audio,
                            bytes(payload),
                        )
                        packet.decrypted_data = bytes(decrypted) if decrypted else OPUS_SILENCE
                    except Exception:
                        packet.decrypted_data = OPUS_SILENCE

        try:
            return orig_decode_packet(self, packet)
        except Exception:
            return packet, PCM_SILENCE_20MS

    _vr_opus.PacketDecoder._decode_packet = _safe_dave_decode_packet
    _vr_opus.PacketDecoder._araya_dave_patched = True
    logger.info("DAVE 오디오 복호화 패치 적용 완료 (davey=%s)", davey is not None)
    return True
