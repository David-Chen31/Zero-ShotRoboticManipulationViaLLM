"""Runtime configuration for the manipulation demo."""

from __future__ import annotations

import os
from dataclasses import dataclass


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


@dataclass(frozen=True)
class LLMConfig:
    provider: str = os.getenv("LLM_PROVIDER", "mock")
    model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")  # 升级为带有视觉功能的默认模型
    api_key: str | None = os.getenv("OPENAI_API_KEY")
    temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.0"))


@dataclass(frozen=True)
class SimConfig:
    gui: bool = _get_bool("PYBULLET_GUI", False)
    time_step: float = 1.0 / 240.0
    control_steps: int = 180
    settle_steps: int = 120
    workspace_low: tuple[float, float, float] = (0.25, -0.45, 0.02)
    workspace_high: tuple[float, float, float] = (0.80, 0.45, 0.55)


@dataclass(frozen=True)
class AppConfig:
    llm: LLMConfig = LLMConfig()
    sim: SimConfig = SimConfig()


def load_config() -> AppConfig:
    """Load environment-backed configuration."""
    try:
        from dotenv import load_dotenv

        load_dotenv()
    except ImportError:
        pass
    return AppConfig(llm=LLMConfig(), sim=SimConfig())
