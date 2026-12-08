"""Ultra-lightweight asyncio HTTP health-check server for Render Free Web Service.

Render's Free plan only supports Web Services (not Background Workers) and requires
binding to `0.0.0.0:$PORT` with a 200 OK health endpoint.
Uses Python's built-in asyncio streams (zero extra dependencies, minimal RAM).
"""

from __future__ import annotations

import asyncio
import json
import time
from typing import Callable, Dict, Optional

from utils.logger import get_logger

logger = get_logger("araya.utils.health_server")


class HealthCheckServer:
    """Minimal asyncio HTTP/1.1 server responding to GET / and GET /health."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 10000,
        status_provider: Optional[Callable[[], Dict[str, object]]] = None,
    ) -> None:
        self.host = host
        self.port = port
        self._status_provider = status_provider
        self._started_at = time.monotonic()
        self._server: Optional[asyncio.AbstractServer] = None

    @property
    def bound_port(self) -> int:
        if self._server and self._server.sockets:
            return int(self._server.sockets[0].getsockname()[1])
        return self.port

    async def start(self) -> None:
        self._server = await asyncio.start_server(
            self._handle_client,
            host=self.host,
            port=self.port,
        )
        logger.info(
            "Render Free Web Service 헬스체크 서버 시작: http://%s:%d/health",
            self.host,
            self.bound_port,
        )

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
            logger.info("헬스체크 서버 종료 완료")

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            raw_line = await asyncio.wait_for(reader.readline(), timeout=5.0)
            if not raw_line:
                return

            # Drain headers safely
            while True:
                header_line = await asyncio.wait_for(reader.readline(), timeout=5.0)
                if not header_line or header_line in (b"\r\n", b"\n"):
                    break

            parts = raw_line.decode("utf-8", errors="replace").strip().split()
            method = parts[0].upper() if len(parts) >= 1 else "GET"
            path = parts[1].split("?")[0] if len(parts) >= 2 else "/"

            if method not in ("GET", "HEAD"):
                await self._send_response(
                    writer,
                    status="405 Method Not Allowed",
                    content_type="text/plain; charset=utf-8",
                    body=b"Method Not Allowed",
                    head_only=False,
                )
                return

            if path == "/health":
                await self._send_response(
                    writer,
                    status="200 OK",
                    content_type="text/plain; charset=utf-8",
                    body=b"OK",
                    head_only=(method == "HEAD"),
                )
                return

            if path == "/":
                payload: Dict[str, object] = {
                    "status": "ok",
                    "service": "araya-discord-voice-bot",
                    "uptime_seconds": round(time.monotonic() - self._started_at, 1),
                }
                if self._status_provider is not None:
                    try:
                        payload.update(self._status_provider())
                    except Exception:
                        pass
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                await self._send_response(
                    writer,
                    status="200 OK",
                    content_type="application/json; charset=utf-8",
                    body=body,
                    head_only=(method == "HEAD"),
                )
                return

            await self._send_response(
                writer,
                status="404 Not Found",
                content_type="text/plain; charset=utf-8",
                body=b"Not Found",
                head_only=(method == "HEAD"),
            )
        except (asyncio.TimeoutError, ConnectionError, OSError):
            pass
        except Exception as exc:
            logger.debug("헬스체크 요청 처리 예외: %s", exc)
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    async def _send_response(
        self,
        writer: asyncio.StreamWriter,
        status: str,
        content_type: str,
        body: bytes,
        head_only: bool = False,
    ) -> None:
        headers = (
            f"HTTP/1.1 {status}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"Connection: close\r\n"
            f"\r\n"
        ).encode("ascii")
        writer.write(headers)
        if not head_only:
            writer.write(body)
        await writer.drain()
