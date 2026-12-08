"""Entrypoint for Araya (아라야) Discord AI Voice Bot (Render Free Tier Web Service compatible)."""

from __future__ import annotations

import asyncio
import signal
import sys
from typing import Optional

from bot.discord_client import ArayaBot
from config import Settings
from utils.health_server import HealthCheckServer
from utils.logger import setup_logging


async def run_bot() -> None:
    settings = Settings.from_env()
    logger = setup_logging(
        level=settings.log_level,
        secrets=[settings.discord_token, settings.gemini_api_key],
    )

    try:
        settings.validate()
    except ValueError as exc:
        logger.critical("설정 검증 실패: %s", exc)
        sys.exit(1)

    settings.ensure_directories()
    logger.info("아라야(Araya) 봇 시작 준비 완료 (Render Free Tier 모드: health_server=%s)", settings.enable_health_server)

    bot = ArayaBot(settings=settings)
    health_server: Optional[HealthCheckServer] = None

    if settings.enable_health_server:
        health_server = HealthCheckServer(
            host=settings.health_host,
            port=settings.health_port,
            status_provider=bot.get_health_status,
        )
        # Bind $PORT immediately so Render Web Service port detection succeeds quickly
        await health_server.start()

    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()

    def _request_shutdown(sig_name: str) -> None:
        logger.info("종료 시그널 수신 (%s) -> 안전 종료 진행", sig_name)
        if not stop_event.is_set():
            stop_event.set()
            loop.create_task(bot.close())

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, _request_shutdown, sig.name)
        except NotImplementedError:
            pass

    try:
        async with bot:
            await bot.start(settings.discord_token)
    except KeyboardInterrupt:
        logger.info("키보드 인터럽트 감지 -> 봇 종료")
    except Exception as exc:
        logger.critical("봇 실행 중 치명적 오류 발생: %s", exc, exc_info=True)
        sys.exit(1)
    finally:
        if health_server is not None:
            await health_server.stop()


if __name__ == "__main__":
    asyncio.run(run_bot())
