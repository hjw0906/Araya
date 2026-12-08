"""Discord slash commands for Araya (strictly /입장 and /퇴장 only)."""

from __future__ import annotations

import discord
from discord import app_commands

from bot.voice_manager import VoiceSessionManager
from utils.logger import get_logger

logger = get_logger("araya.bot.commands")


def register_slash_commands(
    tree: app_commands.CommandTree,
    voice_manager: VoiceSessionManager,
) -> None:
    """Register strictly the /입장 and /퇴장 slash commands."""

    @tree.command(name="입장", description="아라야를 현재 음성 채널로 초대합니다.")
    async def join_command(interaction: discord.Interaction) -> None:
        if interaction.guild is None:
            await interaction.response.send_message(
                "이 명령어는 서버(길드) 안에서만 사용할 수 있어.",
                ephemeral=True,
            )
            return

        member = interaction.user
        voice_state = getattr(member, "voice", None)
        if voice_state is None or voice_state.channel is None:
            await interaction.response.send_message(
                "먼저 음성 채널에 들어간 다음에 `/입장`을 입력해 줘!",
                ephemeral=True,
            )
            return

        if not isinstance(voice_state.channel, discord.VoiceChannel):
            await interaction.response.send_message(
                "일반 음성 채널에서만 아라야와 대화할 수 있어.",
                ephemeral=True,
            )
            return

        await interaction.response.defer(thinking=True)
        ok, message = await voice_manager.join_channel(voice_state.channel)
        if ok:
            logger.info(
                "/입장 성공 (guild=%s, user=%s, channel=%s)",
                interaction.guild.id,
                interaction.user.id,
                voice_state.channel.name,
            )
        else:
            logger.warning(
                "/입장 실패 (guild=%s, user=%s): %s",
                interaction.guild.id,
                interaction.user.id,
                message,
            )
        await interaction.followup.send(message)

    @tree.command(name="퇴장", description="아라야를 현재 음성 채널에서 내보냅니다.")
    async def leave_command(interaction: discord.Interaction) -> None:
        if interaction.guild is None:
            await interaction.response.send_message(
                "이 명령어는 서버(길드) 안에서만 사용할 수 있어.",
                ephemeral=True,
            )
            return

        await interaction.response.defer(thinking=True)
        ok, message = await voice_manager.leave_channel(interaction.guild.id)
        if ok:
            logger.info(
                "/퇴장 성공 (guild=%s, user=%s)",
                interaction.guild.id,
                interaction.user.id,
            )
        await interaction.followup.send(message)
