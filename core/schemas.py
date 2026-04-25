"""Data contracts shared by planning, simulation, and evaluation."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any


VALID_ACTIONS = {
    "move_to",
    "open_gripper",
    "close_gripper",
    "pick",
    "place",
    "done",
}


@dataclass(frozen=True)
class SceneObject:
    name: str
    category: str
    position: tuple[float, float, float]
    orientation: tuple[float, float, float, float]
    size: tuple[float, float, float] | None = None
    color: str | None = None
    graspable: bool = True


@dataclass(frozen=True)
class WorldState:
    robot_ee_position: tuple[float, float, float]
    gripper_opening: float
    objects: list[SceneObject]
    image_base64: str | None = None

    def to_prompt_json(self) -> str:
        data = asdict(self)
        data.pop("image_base64", None)  # 避免图像编码污染纯文本 Prompt
        return json.dumps(data, indent=2)


@dataclass(frozen=True)
class PlanStep:
    action: str
    args: dict[str, Any]
    reason: str = ""


@dataclass(frozen=True)
class TaskPlan:
    task: str
    steps: list[PlanStep]
    raw_response: str


def parse_plan_json(task: str, text: str) -> TaskPlan:
    """Parse a planner response into validated primitive steps."""
    payload = _extract_json(text)
    data = json.loads(payload)
    steps_data = data.get("steps", data if isinstance(data, list) else None)
    if not isinstance(steps_data, list):
        raise ValueError("Planner output must contain a list named 'steps'.")

    steps: list[PlanStep] = []
    for idx, item in enumerate(steps_data):
        if not isinstance(item, dict):
            raise ValueError(f"Step {idx} must be a JSON object.")
        action = str(item.get("action", "")).strip()
        if action not in VALID_ACTIONS:
            raise ValueError(f"Unsupported action '{action}' in step {idx}.")
        args = item.get("args", {})
        if not isinstance(args, dict):
            raise ValueError(f"Step {idx} args must be a JSON object.")
        steps.append(PlanStep(action=action, args=args, reason=str(item.get("reason", ""))))

    return TaskPlan(task=task, steps=steps, raw_response=text)


def _extract_json(text: str) -> str:
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        return fenced.group(1).strip()

    start_candidates = [pos for pos in (text.find("{"), text.find("[")) if pos >= 0]
    if not start_candidates:
        raise ValueError("Planner response did not include JSON.")
    start = min(start_candidates)
    end = max(text.rfind("}"), text.rfind("]"))
    if end < start:
        raise ValueError("Planner response included malformed JSON.")
    return text[start : end + 1].strip()
