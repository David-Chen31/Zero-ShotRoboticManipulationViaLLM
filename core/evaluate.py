"""Small evaluation helper for repeated zero-shot trials."""

from __future__ import annotations

import json
from dataclasses import asdict

from core.config import AppConfig
from core.environment import PyBulletManipulationEnv
from core.llm_planner import build_planner


def run_episode(task: str, config: AppConfig) -> dict:
    env = PyBulletManipulationEnv(config.sim)
    planner = build_planner(config.llm)
    try:
        world = env.reset()
        feedback = None
        all_traces = []
        plan = None
        
        for attempt in range(1, 4):  # 闭环机制：最多尝试 3 次
            plan = planner.plan(task, world, feedback)
            result = env.execute_plan(plan)
            all_traces.extend(result.trace)
            
            if result.success:
                break
            
            feedback_info = {"attempt": attempt, "trace": result.trace, "error": "Goal not achieved. Please modify the plan based on the trace above."}
            feedback = json.dumps(feedback_info)
            world = env.get_world_state()  # 获取新状态进入下一轮规划
            
        return {
            "task": task,
            "plan": [asdict(step) for step in plan.steps] if plan else [],
            "trace": all_traces,
            "success": result.success,
            "final_world": asdict(result.final_world),
        }
    finally:
        env.close()


def run_interactive_session(config: AppConfig) -> None:
    """Keep one simulation alive and execute many user instructions."""
    env = PyBulletManipulationEnv(config.sim)
    planner = build_planner(config.llm)
    try:
        env.reset()
        print("Interactive manipulation session started.")
        print("Type a task, or use: state | reset | exit")
        while True:
            try:
                task = input("\nTask> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nExiting.")
                break

            if not task:
                continue
            command = task.lower()
            if command in {"exit", "quit", "q"}:
                print("Exiting.")
                break
            if command in {"reset", "restart"}:
                env.reset()
                print("Scene reset.")
                continue
            if command in {"state", "world"}:
                print(json.dumps(asdict(env.get_world_state()), indent=2))
                continue

            report = _run_task_in_existing_env(task, env, planner)
            print(json.dumps(_compact_report(report), indent=2))
    finally:
        env.close()


def _run_task_in_existing_env(task: str, env: PyBulletManipulationEnv, planner) -> dict:
    world = env.get_world_state()
    feedback = None
    all_traces = []
    plan = None
    
    for attempt in range(1, 4):
        plan = planner.plan(task, world, feedback)
        result = env.execute_plan(plan)
        all_traces.extend(result.trace)
        if result.success:
            break
        feedback_info = {"attempt": attempt, "trace": result.trace, "error": "Goal not achieved."}
        feedback = json.dumps(feedback_info)
        world = env.get_world_state()

    return {
        "task": task,
        "plan": [asdict(step) for step in plan.steps] if plan else [],
        "trace": all_traces,
        "success": result.success,
        "final_world": asdict(result.final_world),
    }


def _compact_report(report: dict) -> dict:
    return {
        "task": report["task"],
        "plan": report["plan"],
        "trace": report["trace"],
        "success": report["success"],
    }
