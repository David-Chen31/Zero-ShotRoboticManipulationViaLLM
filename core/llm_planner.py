"""LLM-backed and deterministic planners for tabletop manipulation tasks."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod

from core.config import LLMConfig
from core.schemas import TaskPlan, WorldState, parse_plan_json
from core.skills import describe_skills


SYSTEM_PROMPT = (
    "You are a robot task planner for a Franka Panda arm in PyBullet.\n"
    "Return only valid JSON with this shape:\n"
    "{\n"
    '  "steps": [\n'
    '    {"action": "pick", "args": {"object": "cube"}, "reason": "..."},\n'
    '    {"action": "place", "args": {"target": "tray"}, "reason": "..."},\n'
    '    {"action": "done", "args": {}, "reason": "..."}\n'
    "  ]\n"
    "}\n"
    f"Available skills:\n{describe_skills()}\n"
    "Use only object names that appear in the scene. Prefer high-level pick/place "
    "unless a task explicitly requires gripper-level control.\n"
)


class BasePlanner(ABC):
    @abstractmethod
    def plan(self, task: str, world: WorldState, feedback: str | None = None) -> TaskPlan:
        """Produce a sequence of executable primitive actions."""


class MockPlanner(BasePlanner):
    """Deterministic planner that keeps the demo runnable without an API key."""

    def plan(self, task: str, world: WorldState, feedback: str | None = None) -> TaskPlan:
        names = {obj.name for obj in world.objects}
        movable = next((obj.name for obj in world.objects if obj.graspable), "red_cube")
        target = "tray" if "tray" in names else next(
            (obj.name for obj in world.objects if not obj.graspable),
            "left_target",
        )

        lower_task = task.lower()
        if "red" in lower_task and "red_cube" in names:
            movable = "red_cube"
        elif "blue" in lower_task and "blue_cube" in names:
            movable = "blue_cube"
        elif "green" in lower_task and "green_cube" in names:
            movable = "green_cube"
        elif "cube" in names:
            movable = "cube"

        if ("left" in lower_task or "yellow" in lower_task) and "left_target" in names:
            target = "left_target"
        elif ("right" in lower_task or "purple" in lower_task) and "right_target" in names:
            target = "right_target"
        elif "target" in lower_task and "left_target" in names:
            target = "left_target"
        elif ("tray" in lower_task or "box" in lower_task or "container" in lower_task) and "tray" in names:
            target = "tray"

        raw = json.dumps(
            {
                "steps": [
                    {"action": "pick", "args": {"object": movable}, "reason": "grasp the requested object"},
                    {"action": "place", "args": {"target": target}, "reason": "move it to the requested target"},
                    {"action": "done", "args": {}, "reason": "task is complete"},
                ]
            },
            indent=2,
        )
        return parse_plan_json(task, raw)


class OpenAIPlanner(BasePlanner):
    """Planner using the OpenAI Python SDK and Responses API."""

    def __init__(self, config: LLMConfig):
        if not config.api_key:
            raise ValueError("OPENAI_API_KEY is required when LLM_PROVIDER=openai.")
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError("Install the OpenAI SDK with `pip install openai`.") from exc

        self._client = OpenAI(api_key=config.api_key)
        self._model = config.model
        self._temperature = config.temperature

    def plan(self, task: str, world: WorldState, feedback: str | None = None) -> TaskPlan:
        user_prompt = (
            f"Task: {task}\n\n"
            "Current scene JSON:\n"
            f"{world.to_prompt_json()}\n\n"
        )
        
        if feedback:
            user_prompt += f"PREVIOUS EXECUTION FAILED.\nFeedback/Trace:\n{feedback}\nPlease reflect on the error, adjust your plan, and try again.\n\n"
            
        user_prompt += "Return a minimal executable JSON plan."

        messages: list[dict[str, Any]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        
        if world.image_base64:
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{world.image_base64}"}},
                ],
            })
        else:
            messages.append({"role": "user", "content": user_prompt})

        response = self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=self._temperature,
        )
        text = response.choices[0].message.content
        if text is None:
            raise ValueError("OpenAI response did not contain text output.")
        return parse_plan_json(task, text)


def build_planner(config: LLMConfig) -> BasePlanner:
    provider = config.provider.strip().lower()
    if provider == "mock":
        return MockPlanner()
    if provider == "openai":
        return OpenAIPlanner(config)
    raise ValueError(f"Unsupported LLM_PROVIDER '{config.provider}'. Use 'mock' or 'openai'.")
