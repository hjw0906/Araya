from __future__ import annotations

import inspect
import struct
from typing import Optional

from discord.ext.voice_recv import opus as _vr_opus
from discord.ext.voice_recv.rtp import OPUS_SILENCE
from discord.gateway import DiscordVoiceWebSocket

try:
    from discord.voice_state import VoiceConnectionState
except ImportError:
    VoiceConnectionState = None  # type: ignore[assignment]

try:
    import davey
except ImportError:
    davey = None  # type: ignore[assignment]

from utils.logger import get_logger

logger = get_logger("araya.audio.dave_patch")

PCM_SILENCE_20MS = b"\x00" * 3840
MLS_ANNOUNCE_COMMIT_TRANSITION = 29
MLS_WELCOME = 30
DAVE_MAGIC_MARKER = b"\xfa\xfa"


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
    if len(payload) > 4 and payload[:2] in (b"\xbe\xde", b"\x10\x00"):
        ext_words = struct.unpack(">H", payload[2:4])[0]
        offset = 4 + (ext_words * 4)
        if offset < len(payload):
            return payload[offset:]
    return payload


def _get_protocol_version(state: object, transition_id: int) -> int:
    pending = getattr(state, "dave_pending_transitions", None)
    if isinstance(pending, dict) and transition_id in pending:
        return int(pending[transition_id])
    ver = getattr(state, "dave_protocol_version", None)
    if ver is not None:
        return int(ver)
    dave_session = getattr(state, "dave_session", None)
    return int(getattr(dave_session, "protocol_version", 1) or 1)


def _prepare_dave_transition(state: object, transition_id: int, protocol_version: Optional[int] = None) -> None:
    dave_session = getattr(state, "dave_session", None)
    if dave_session is None:
        return

    prepare_fn = getattr(dave_session, "prepare_transition", None)
    if not callable(prepare_fn):
        return

    prepared: set[tuple[int, int]] = getattr(state, "_araya_prepared_transitions", None)
    if prepared is None:
        prepared = set()
        setattr(state, "_araya_prepared_transitions", prepared)

    key = (id(dave_session), int(transition_id))
    if key in prepared:
        return

    version = _get_protocol_version(state, transition_id) if protocol_version is None else int(protocol_version)
    try:
        try:
            prepare_fn(int(transition_id), version)
        except TypeError:
            prepare_fn(int(transition_id))
        prepared.add(key)
        logger.info(
            "DAVE prepare_transition 완료 (tid=%d, ver=%d, ready=%s, privacy=%s)",
            transition_id,
            version,
            getattr(dave_session, "ready", None),
            getattr(dave_session, "voice_privacy_code", None),
        )
    except Exception as exc:
        logger.warning("DAVE prepare_transition 예외 (tid=%d, ver=%d): %s", transition_id, version, exc)


def _execute_dave_transition(state: object, transition_id: int) -> None:
    dave_session = getattr(state, "dave_session", None)
    if dave_session is None:
        return

    execute_fn = getattr(dave_session, "execute_transition", None)
    if not callable(execute_fn):
        return

    try:
        execute_fn(int(transition_id))
        logger.info(
            "DAVE execute_transition 완료 (tid=%d, ready=%s, can_encrypt=%s, epoch=%s, privacy=%s)",
            transition_id,
            getattr(dave_session, "ready", None),
            getattr(dave_session, "can_encrypt", None),
            getattr(dave_session, "epoch", None),
            getattr(dave_session, "voice_privacy_code", None),
        )
    except Exception as exc:
        logger.warning("DAVE execute_transition 예외 (tid=%d): %s", transition_id, exc)


def _patch_discord_py_dave_transitions() -> None:
    """Fix Rapptz/discord.py#10557: ensure prepare_transition & execute_transition run on davey."""
    if not getattr(DiscordVoiceWebSocket, "_araya_dave_transition_patched", False):
        orig_send_ready = getattr(DiscordVoiceWebSocket, "send_transition_ready", None)
        if callable(orig_send_ready):
            async def _patched_send_transition_ready(self, transition_id: int):
                state = getattr(self, "_connection", None)
                if state is not None:
                    _prepare_dave_transition(state, transition_id)
                return await orig_send_ready(self, transition_id)

            DiscordVoiceWebSocket.send_transition_ready = _patched_send_transition_ready

        orig_recv_binary = getattr(DiscordVoiceWebSocket, "received_binary_message", None)
        if callable(orig_recv_binary):
            async def _patched_received_binary_message(self, msg: bytes):
                op = msg[2] if len(msg) >= 3 else -1
                transition_id = struct.unpack_from(">H", msg, 3)[0] if op in (MLS_ANNOUNCE_COMMIT_TRANSITION, MLS_WELCOME) and len(msg) >= 5 else None

                result = await orig_recv_binary(self, msg)

                if transition_id == 0:
                    state = getattr(self, "_connection", None)
                    dave_session = getattr(state, "dave_session", None) if state is not None else None
                    if state is not None and dave_session is not None:
                        _prepare_dave_transition(state, 0)
                        if not getattr(dave_session, "ready", False):
                            _execute_dave_transition(state, 0)
                return result

            DiscordVoiceWebSocket.received_binary_message = _patched_received_binary_message

        DiscordVoiceWebSocket._araya_dave_transition_patched = True
        logger.info("discord.py DAVE 웹소켓 transition 패치 완료")

    if VoiceConnectionState is not None and not getattr(VoiceConnectionState, "_araya_dave_exec_patched", False):
        orig_exec = getattr(VoiceConnectionState, "_execute_transition", None)
        if callable(orig_exec):
            if inspect.iscoroutinefunction(orig_exec):
                async def _patched_execute_transition(self, transition_id: int):
                    version = _get_protocol_version(self, transition_id)
                    _prepare_dave_transition(self, transition_id, version)
                    result = await orig_exec(self, transition_id)
                    _execute_dave_transition(self, transition_id)
                    return result
            else:
                def _patched_execute_transition(self, transition_id: int):
                    version = _get_protocol_version(self, transition_id)
                    _prepare_dave_transition(self, transition_id, version)
                    result = orig_exec(self, transition_id)
                    _execute_dave_transition(self, transition_id)
                    return result

            VoiceConnectionState._execute_transition = _patched_execute_transition
            VoiceConnectionState._araya_dave_exec_patched = True
            logger.info("discord.py VoiceConnectionState._execute_transition 패치 완료")


def apply_voice_recv_dave_patch() -> bool:
    _patch_discord_py_dave_transitions()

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
                                "DAVE 오디오 복호화 성공 확인 (user=%s, privacy=%s)",
                                user_id,
                                getattr(dave_session, "voice_privacy_code", None),
                            )
                    except Exception as exc:
                        # Unencrypted passthrough frame (no 0xFAFA DAVE footer)
                        if "Unencrypted" in str(exc) and not candidate.endswith(DAVE_MAGIC_MARKER):
                            packet.decrypted_data = candidate
                        else:
                            err_count = getattr(self, "_decrypt_err_count", 0) + 1
                            self._decrypt_err_count = err_count
                            if err_count % 50 == 1:
                                logger.warning(
                                    "DAVE 복호화 예외 (user=%s, count=%d, ready=%s, epoch=%s, privacy=%s): %s",
                                    user_id,
                                    err_count,
                                    getattr(dave_session, "ready", None),
                                    getattr(dave_session, "epoch", None),
                                    getattr(dave_session, "voice_privacy_code", None),
                                    exc,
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
