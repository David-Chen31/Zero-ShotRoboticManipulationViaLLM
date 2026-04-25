"""PyBullet tabletop manipulation environment with a Franka Panda arm."""

from __future__ import annotations

import math
import time
import base64
import io
from dataclasses import dataclass
from typing import Any

import numpy as np

from core.config import SimConfig
from core.schemas import SceneObject, TaskPlan, WorldState


ARM_JOINTS = tuple(range(7))
FINGER_JOINTS = (9, 10)
EE_LINK = 11

BLOCK_SIZE = (0.05, 0.05, 0.05)


@dataclass(frozen=True)
class ObjectSpec:
    name: str
    category: str
    color: str | None
    size: tuple[float, float, float] | None
    graspable: bool
    success_radius: float = 0.09


@dataclass
class ExecutionResult:
    success: bool
    final_world: WorldState
    trace: list[dict[str, Any]]


class PyBulletManipulationEnv:
    """A compact manipulation environment suitable for LLM planning demos."""

    def __init__(self, config: SimConfig):
        try:
            import pybullet as p
            import pybullet_data
        except ImportError as exc:
            raise ImportError("Install PyBullet with `pip install pybullet`.") from exc

        self.p = p
        self.pybullet_data = pybullet_data
        self.config = config
        self.client_id: int | None = None
        self.robot_id: int | None = None
        self.object_ids: dict[str, int] = {}
        self.object_specs: dict[str, ObjectSpec] = {}
        self.grasp_constraint: int | None = None
        self.held_object: str | None = None
        self.last_goal: tuple[str, str] | None = None

    def connect(self) -> None:
        if self.client_id is not None:
            return
        mode = self.p.GUI if self.config.gui else self.p.DIRECT
        self.client_id = self.p.connect(mode)
        self.p.setAdditionalSearchPath(self.pybullet_data.getDataPath())

    def close(self) -> None:
        if self.client_id is not None:
            self.p.disconnect(self.client_id)
            self.client_id = None

    def reset(self) -> WorldState:
        self.connect()
        self.p.resetSimulation()
        self.p.setGravity(0, 0, -9.8)
        self.p.setTimeStep(self.config.time_step)
        self.grasp_constraint = None
        self.held_object = None
        self.last_goal = None

        self.p.loadURDF("plane.urdf")
        self.p.loadURDF("table/table.urdf", [0.50, 0.0, -0.65], useFixedBase=True)
        self.robot_id = self.p.loadURDF("franka_panda/panda.urdf", [0, 0, 0], useFixedBase=True)

        self._reset_robot()
        self._spawn_scene()
        self._step(self.config.settle_steps)
        return self.get_world_state()

    def render_image_base64(self) -> str | None:
        if self.client_id is None:
            return None
        try:
            from PIL import Image
        except ImportError:
            return None  # 如果没有安装 Pillow 库，退化为纯文本环境

        width, height = 640, 480
        view_matrix = self.p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[0.5, 0.0, 0.0], distance=1.0, yaw=0, pitch=-45, roll=0, upAxisIndex=2
        )
        proj_matrix = self.p.computeProjectionMatrixFOV(
            fov=60, aspect=float(width) / height, nearVal=0.1, farVal=100.0
        )
        _, _, rgba, _, _ = self.p.getCameraImage(
            width, height, viewMatrix=view_matrix, projectionMatrix=proj_matrix, renderer=self.p.ER_TINY_RENDERER
        )
        
        img_arr = np.array(rgba, dtype=np.uint8).reshape((height, width, 4))
        img = Image.fromarray(img_arr[..., :3], 'RGB')
        buffered = io.BytesIO()
        img.save(buffered, format="JPEG")
        return base64.b64encode(buffered.getvalue()).decode("utf-8")

    def get_world_state(self) -> WorldState:
        robot_id = self._require_robot()
        ee_pos = self.p.getLinkState(robot_id, EE_LINK)[0]
        opening = sum(self.p.getJointState(robot_id, idx)[0] for idx in FINGER_JOINTS)
        objects = []
        for name, body_id in self.object_ids.items():
            pos, orn = self.p.getBasePositionAndOrientation(body_id)
            spec = self.object_specs[name]
            objects.append(
                SceneObject(
                    name=name,
                    category=spec.category,
                    position=tuple(round(float(v), 4) for v in pos),
                    orientation=tuple(round(float(v), 4) for v in orn),
                    size=spec.size,
                    color=spec.color,
                    graspable=spec.graspable,
                )
            )
        return WorldState(
            robot_ee_position=tuple(round(float(v), 4) for v in ee_pos),
            gripper_opening=round(float(opening), 4),
            objects=objects,
            image_base64=self.render_image_base64(),
        )

    def execute_plan(self, plan: TaskPlan) -> ExecutionResult:
        trace: list[dict[str, Any]] = []
        for step in plan.steps:
            try:
                if step.action == "pick":
                    self.pick(str(step.args["object"]))
                elif step.action == "place":
                    self.place(str(step.args["target"]))
                elif step.action == "move_to":
                    self.move_to(self._resolve_position(step.args))
                elif step.action == "open_gripper":
                    self.open_gripper()
                elif step.action == "close_gripper":
                    self.close_gripper()
                elif step.action == "done":
                    trace.append({"action": step.action, "success": True, "reason": step.reason})
                    break
                trace.append({"action": step.action, "args": step.args, "success": True, "reason": step.reason})
            except Exception as exc:
                trace.append({"action": step.action, "args": step.args, "success": False, "error": str(exc)})
                break

        final_world = self.get_world_state()
        return ExecutionResult(success=self.check_success(), final_world=final_world, trace=trace)

    def pick(self, object_name: str) -> None:
        if object_name not in self.object_ids:
            raise KeyError(f"Unknown object '{object_name}'.")
        if not self.object_specs[object_name].graspable:
            raise ValueError(f"Object '{object_name}' is not graspable.")
        obj_pos, _ = self.p.getBasePositionAndOrientation(self.object_ids[object_name])
        grasp_pos = np.array(obj_pos, dtype=float)
        above = grasp_pos + np.array([0.0, 0.0, 0.22])
        contact = grasp_pos + np.array([0.0, 0.0, 0.055])

        self.open_gripper()
        self.move_to(tuple(above))
        self.move_to(tuple(contact))
        self.close_gripper()
        self._attach_object(object_name)
        self.move_to(tuple(above))

    def place(self, target_name: str) -> None:
        if target_name not in self.object_ids:
            raise KeyError(f"Unknown target '{target_name}'.")
        if self.object_specs[target_name].graspable:
            raise ValueError(f"Target '{target_name}' is graspable; place requires a target area.")
        placed_object = self.held_object
        target_pos, _ = self.p.getBasePositionAndOrientation(self.object_ids[target_name])
        place_pos = np.array(target_pos, dtype=float)
        above = place_pos + np.array([0.0, 0.0, 0.24])
        release = place_pos + np.array([0.0, 0.0, 0.09])

        self.move_to(tuple(above))
        self.move_to(tuple(release))
        self._detach_object()
        self.open_gripper()
        self.move_to(tuple(above))
        self._step(self.config.settle_steps)
        if placed_object is not None:
            self.last_goal = (placed_object, target_name)

    def move_to(self, position: tuple[float, float, float]) -> None:
        robot_id = self._require_robot()
        target = np.clip(np.array(position, dtype=float), self.config.workspace_low, self.config.workspace_high)
        orn = self.p.getQuaternionFromEuler([math.pi, 0, 0])

        joints = self.p.calculateInverseKinematics(
            robot_id,
            EE_LINK,
            target.tolist(),
            orn,
            maxNumIterations=120,
            residualThreshold=1e-4,
        )
        for _ in range(self.config.control_steps):
            self.p.setJointMotorControlArray(
                robot_id,
                ARM_JOINTS,
                self.p.POSITION_CONTROL,
                targetPositions=[joints[i] for i in ARM_JOINTS],
                forces=[87.0] * len(ARM_JOINTS),
            )
            self.p.stepSimulation()
            if self.config.gui:
                time.sleep(self.config.time_step)

    def open_gripper(self) -> None:
        self._set_gripper(0.04)

    def close_gripper(self) -> None:
        self._set_gripper(0.0)

    def check_success(self) -> bool:
        object_name, target_name = self.last_goal or self._default_goal()
        if object_name not in self.object_ids or target_name not in self.object_ids:
            return False
        object_pos, _ = self.p.getBasePositionAndOrientation(self.object_ids[object_name])
        target_pos, _ = self.p.getBasePositionAndOrientation(self.object_ids[target_name])
        xy_dist = np.linalg.norm(np.array(object_pos[:2]) - np.array(target_pos[:2]))
        radius = self.object_specs[target_name].success_radius
        return bool(xy_dist < radius and object_pos[2] > 0.0)

    def _reset_robot(self) -> None:
        robot_id = self._require_robot()
        home = [-0.2, -0.55, 0.2, -2.25, 0.0, 1.85, 0.75]
        for idx, value in zip(ARM_JOINTS, home):
            self.p.resetJointState(robot_id, idx, value)
        for idx in FINGER_JOINTS:
            self.p.resetJointState(robot_id, idx, 0.04)

    def _spawn_scene(self) -> None:
        self.object_ids.clear()
        self.object_specs.clear()

        self._spawn_block("red_cube", [0.48, -0.24, 0.025], "red", [0.9, 0.08, 0.06, 1.0])
        self._spawn_block("blue_cube", [0.60, -0.24, 0.025], "blue", [0.06, 0.20, 0.9, 1.0])
        self._spawn_block("green_cube", [0.72, -0.24, 0.025], "green", [0.08, 0.65, 0.18, 1.0])

        tray_id = self.p.loadURDF("tray/traybox.urdf", [0.60, 0.25, 0.0], useFixedBase=True)
        self.object_ids["tray"] = tray_id
        self.object_specs["tray"] = ObjectSpec(
            name="tray",
            category="container",
            color="gray",
            size=(0.18, 0.18, 0.04),
            graspable=False,
            success_radius=0.10,
        )
        self._spawn_target_area("left_target", [0.42, 0.12, 0.011], "yellow", [0.95, 0.78, 0.12, 0.8])
        self._spawn_target_area("right_target", [0.76, 0.12, 0.011], "purple", [0.55, 0.25, 0.80, 0.8])

    def _set_gripper(self, opening: float) -> None:
        robot_id = self._require_robot()
        for _ in range(80):
            self.p.setJointMotorControlArray(
                robot_id,
                FINGER_JOINTS,
                self.p.POSITION_CONTROL,
                targetPositions=[opening, opening],
                forces=[30.0, 30.0],
            )
            self.p.stepSimulation()
            if self.config.gui:
                time.sleep(self.config.time_step)

    def _spawn_block(self, name: str, position: list[float], color_name: str, rgba: list[float]) -> None:
        body_id = self.p.loadURDF("cube_small.urdf", position, globalScaling=1.0)
        self.p.changeVisualShape(body_id, -1, rgbaColor=rgba)
        self.object_ids[name] = body_id
        self.object_specs[name] = ObjectSpec(
            name=name,
            category="block",
            color=color_name,
            size=BLOCK_SIZE,
            graspable=True,
        )

    def _spawn_target_area(self, name: str, position: list[float], color_name: str, rgba: list[float]) -> None:
        half_extents = [0.06, 0.06, 0.01]
        visual_id = self.p.createVisualShape(
            self.p.GEOM_BOX,
            halfExtents=half_extents,
            rgbaColor=rgba,
        )
        collision_id = self.p.createCollisionShape(self.p.GEOM_BOX, halfExtents=half_extents)
        body_id = self.p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=collision_id,
            baseVisualShapeIndex=visual_id,
            basePosition=position,
        )
        self.object_ids[name] = body_id
        self.object_specs[name] = ObjectSpec(
            name=name,
            category="target_area",
            color=color_name,
            size=(0.12, 0.12, 0.02),
            graspable=False,
            success_radius=0.08,
        )

    def _attach_object(self, object_name: str) -> None:
        self._detach_object()
        robot_id = self._require_robot()
        obj_id = self.object_ids[object_name]
        self.grasp_constraint = self.p.createConstraint(
            parentBodyUniqueId=robot_id,
            parentLinkIndex=EE_LINK,
            childBodyUniqueId=obj_id,
            childLinkIndex=-1,
            jointType=self.p.JOINT_FIXED,
            jointAxis=[0, 0, 0],
            parentFramePosition=[0, 0, 0.02],
            childFramePosition=[0, 0, 0],
        )
        self.held_object = object_name

    def _detach_object(self) -> None:
        if self.grasp_constraint is not None:
            self.p.removeConstraint(self.grasp_constraint)
            self.grasp_constraint = None
            self.held_object = None

    def _resolve_position(self, args: dict[str, Any]) -> tuple[float, float, float]:
        if "position" in args:
            raw = args["position"]
            if not isinstance(raw, list | tuple) or len(raw) != 3:
                raise ValueError("move_to position must be a length-3 list.")
            return tuple(float(v) for v in raw)
        if "object" in args:
            pos, _ = self.p.getBasePositionAndOrientation(self.object_ids[str(args["object"])])
            return tuple(float(v) for v in pos)
        raise ValueError("move_to requires either 'position' or 'object'.")

    def _step(self, count: int) -> None:
        for _ in range(count):
            self.p.stepSimulation()
            if self.config.gui:
                time.sleep(self.config.time_step)

    def _require_robot(self) -> int:
        if self.robot_id is None:
            raise RuntimeError("Environment has not been reset.")
        return self.robot_id

    def _default_goal(self) -> tuple[str, str]:
        movable = next((name for name, spec in self.object_specs.items() if spec.graspable), "red_cube")
        target = "tray" if "tray" in self.object_specs else next(
            (name for name, spec in self.object_specs.items() if not spec.graspable),
            "left_target",
        )
        return movable, target
