"""Resolve the client configuration without connecting to a service or opening a device.

Continuous sessions negotiate a media extension. Legacy realtime transport
can also carry turn-based inference.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from .config import Settings


VOICE_INPUTS = ("auto", "off", "shared", "whisper", "gateway", "clip", "stream", "native")
VoiceRoute = Literal["off", "shared", "whisper", "gateway", "clip", "native", "stream", "unavailable"]


@dataclass(frozen=True)
class ConnectionPlan:
    architecture: Literal["A", "B"]
    transport: Literal["direct", "gateway"]
    profile: str
    mode: Literal["step", "realtime"]
    voice: VoiceRoute
    problem: str = ""
    legacy_pcm: bool = False

    @property
    def continuous(self) -> bool:
        return self.profile == "continuous"

    @property
    def accepts_live_pcm(self) -> bool:
        return self.voice == "native" or self.legacy_pcm

    def public(self) -> dict[str, str]:
        # Derived values only. Never include an endpoint, key, or server-side model.
        return {
            "architecture": self.architecture,
            "transport": self.transport,
            "mode": self.mode,
            "voice": self.voice,
            "problem": self.problem,
        }


def resolve_connection(settings: Settings, *, gateway: bool | None = None) -> ConnectionPlan:
    use_gateway = bool(settings.gateway_url) if gateway is None else gateway
    profile = settings.gateway_profile if use_gateway else "auto"
    if profile == "native-realtime":
        return ConnectionPlan("B", "gateway", profile, "realtime", "native")
    if profile == "continuous":
        voice = "off" if settings.voice_input == "auto" else settings.voice_input
        problem = ""
        if voice not in {"off", "native", "gateway", "stream"}:
            problem = "Continuous sessions require a keyboard, native audio or streaming ASR."
        elif voice == "stream" and not settings.stt_base_url:
            problem = "Enter the independent streaming ASR URL."
        return ConnectionPlan("B", "gateway", profile, "realtime", "unavailable" if problem else voice, problem)

    live_transport = use_gateway and profile != "step" and (
        settings.realtime or profile in {"realtime", "local-realtime"}
    )
    voice = settings.voice_input
    problem = ""
    if voice == "auto":
        if not use_gateway and settings.provider == "codex":
            voice = "off"
        elif settings.stt_base_url:
            voice = "whisper"
        elif use_gateway and settings.stt_api_key:
            problem = "An independent transcription key needs an explicit transcription URL in gateway mode."
        elif use_gateway:
            voice = "gateway"
        elif settings.provider not in {"openai", "deepseek"}:
            voice = "off"
        else:
            voice = "shared"
    if voice == "shared" and (use_gateway or settings.provider not in {"openai", "deepseek"}
                              or not settings.effective_base_url):
        problem = "Shared transcription requires a direct OpenAI-compatible endpoint."
    elif voice in {"whisper", "stream"} and not settings.stt_base_url:
        problem = "Enter the independent transcription URL."
    elif voice == "native":
        problem = "Native microphone input requires the continuous profile."
    elif voice == "gateway" and not use_gateway:
        problem = "Gateway transcription requires a gateway."
    elif voice == "clip" and profile != "step":
        problem = "Recorded audio requires the step gateway profile."
    elif voice not in VOICE_INPUTS:
        problem = "Unknown voice input. Choose an input before enabling the microphone."

    return ConnectionPlan(
        "A", "gateway" if use_gateway else "direct", profile,
        "realtime" if live_transport else "step",
        "unavailable" if problem else voice, problem,
        settings.voice_input == "auto" and profile in {"realtime", "local-realtime"} and voice == "gateway",
    )
