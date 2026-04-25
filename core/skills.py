"""Skill registry for high-level manipulation primitives."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SkillSpec:
    name: str
    description: str
    required_args: tuple[str, ...]


SKILL_REGISTRY: dict[str, SkillSpec] = {
    "move_to": SkillSpec(
        name="move_to",
        description="Move the end effector to a Cartesian position or object pose.",
        required_args=("position|object",),
    ),
    "open_gripper": SkillSpec(
        name="open_gripper",
        description="Open the Panda gripper.",
        required_args=(),
    ),
    "close_gripper": SkillSpec(
        name="close_gripper",
        description="Close the Panda gripper.",
        required_args=(),
    ),
    "pick": SkillSpec(
        name="pick",
        description="Approach, grasp, attach, and lift a named graspable object.",
        required_args=("object",),
    ),
    "place": SkillSpec(
        name="place",
        description="Move the held object above a named target and release it.",
        required_args=("target",),
    ),
    "done": SkillSpec(
        name="done",
        description="Terminate the plan.",
        required_args=(),
    ),
}


def describe_skills() -> str:
    lines = []
    for skill in SKILL_REGISTRY.values():
        args = ", ".join(skill.required_args) if skill.required_args else "none"
        lines.append(f"- {skill.name}({args}): {skill.description}")
    return "\n".join(lines)
