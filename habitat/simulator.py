"""Minimal Habitat-Sim demo and reusable simulator wrapper for PAPARAZZO.

Features:
1. Loads the ``apartment_1.glb`` test scene.
2. Spawns a red spherical target object.
3. Configures one agent with RGB-D sensors.
4. Moves the target along a simple stop-and-go trajectory.
5. Prints observation shapes and target ground-truth pose at each step.

Run with:

```bash
cd /media/u3090/data1/paparazzo
conda activate /home/u3090/miniconda3/envs/habitat-sim
python habitat/simulator.py
```
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import magnum as mn
import numpy as np
from scipy.spatial.transform import Rotation

import habitat_sim
from habitat_sim.physics import MotionType

try:
    from .target_controller import MotionMode, TargetController
except ImportError:
    from target_controller import MotionMode, TargetController

SCENE_DIR = Path(
    "/home/u3090/miniconda3/habitat-lab-src/data/scene_datasets/habitat-test-scenes"
)
SCENE_PATH = SCENE_DIR / "apartment_1.glb"
DEFAULT_AGENT_BASE_POS = np.array([1.0, 0.15, 1.5], dtype=np.float32)
DEFAULT_TARGET_POS = np.array([0.2, 0.35, -0.6], dtype=np.float32)


@dataclass
class DemoConfig:
    width: int = 320
    height: int = 240
    sensor_height: float = 1.25
    hfov_deg: float = 78.0
    physics_dt: float = 1.0 / 60.0
    control_dt: float = 0.1
    num_steps: int = 40


@dataclass
class SimulatorStepResult:
    """Structured simulator output for one control step."""

    rgb: np.ndarray
    depth: np.ndarray
    target_t: np.ndarray
    target_v: np.ndarray
    mode: str


def _make_camera_spec(
    uuid: str,
    sensor_type: habitat_sim.SensorType,
    cfg: DemoConfig,
) -> habitat_sim.CameraSensorSpec:
    spec = habitat_sim.CameraSensorSpec()
    spec.uuid = uuid
    spec.sensor_type = sensor_type
    spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    spec.resolution = [cfg.height, cfg.width]
    spec.position = [0.0, cfg.sensor_height, 0.0]
    spec.hfov = mn.Deg(cfg.hfov_deg)
    if sensor_type == habitat_sim.SensorType.DEPTH:
        spec.channels = 1
    return spec


def make_simulator(cfg: DemoConfig) -> habitat_sim.Simulator:
    """Create a Habitat-Sim simulator with one RGB-D agent."""

    backend_cfg = habitat_sim.SimulatorConfiguration()
    scene_path = getattr(cfg, "scene_path", SCENE_PATH)
    backend_cfg.scene_id = str(scene_path)
    backend_cfg.enable_physics = True
    backend_cfg.gpu_device_id = 0

    agent_cfg = habitat_sim.agent.AgentConfiguration()
    agent_cfg.sensor_specifications = [
        _make_camera_spec("rgb", habitat_sim.SensorType.COLOR, cfg),
        _make_camera_spec("depth", habitat_sim.SensorType.DEPTH, cfg),
    ]
    agent_cfg.action_space = {
        "noop": habitat_sim.agent.ActionSpec(
            "move_forward", habitat_sim.agent.ActuationSpec(amount=0.0)
        )
    }

    sim_cfg = habitat_sim.Configuration(backend_cfg, [agent_cfg])
    return habitat_sim.Simulator(sim_cfg)


def initialize_agent(sim: habitat_sim.Simulator) -> habitat_sim.Agent:
    """Place the agent at a stable point looking toward the moving target area."""

    agent = sim.initialize_agent(0)
    agent_state = habitat_sim.AgentState()
    agent_state.position = DEFAULT_AGENT_BASE_POS.copy()

    sensor_height = float(
        sim.agents[0].agent_config.sensor_specifications[0].position[1]
    )
    eye = mn.Vector3(
        float(DEFAULT_AGENT_BASE_POS[0]),
        float(DEFAULT_AGENT_BASE_POS[1] + sensor_height),
        float(DEFAULT_AGENT_BASE_POS[2]),
    )
    target = mn.Vector3(*DEFAULT_TARGET_POS.tolist())
    look_at = mn.Matrix4.look_at(eye, target, mn.Vector3(0.0, 1.0, 0.0))
    rotation = mn.Quaternion.from_matrix(look_at.rotation()).normalized()
    agent_state.rotation = np.array(
        [rotation.vector.x, rotation.vector.y, rotation.vector.z, rotation.scalar],
        dtype=np.float32,
    )
    agent.set_state(agent_state)
    return agent


def _register_red_sphere_template(
    sim: habitat_sim.Simulator,
    radius: float = 0.12,
) -> str:
    """Register a small red sphere template and return its handle."""

    template_mgr = sim.get_object_template_manager()
    base_handle = template_mgr.get_template_handles("uvSphereSolid")[0]
    template = template_mgr.get_template_by_handle(base_handle)
    template.scale = np.array([radius, radius, radius], dtype=np.float32)

    if hasattr(template, "requires_lighting"):
        template.requires_lighting = True
    if hasattr(template, "is_collidable"):
        template.is_collidable = True

    if hasattr(template, "material_configs") and template.material_configs:
        for material in template.material_configs:
            if hasattr(material, "base_color"):
                material.base_color = mn.Color4(1.0, 0.1, 0.1, 1.0)
    elif hasattr(template, "color"):
        template.color = mn.Color4(1.0, 0.1, 0.1, 1.0)

    red_handle = "paparazzo/red_sphere"
    if hasattr(template, "handle"):
        template.handle = red_handle
    template_mgr.register_template(template, red_handle)
    return red_handle


def spawn_target(sim: habitat_sim.Simulator) -> habitat_sim.physics.ManagedRigidObject:
    """Spawn the red sphere target as a kinematic rigid object."""

    target_handle = _register_red_sphere_template(sim)
    rigid_obj_mgr = sim.get_rigid_object_manager()
    target = rigid_obj_mgr.add_object_by_template_handle(target_handle)
    target.motion_type = MotionType.KINEMATIC
    target.translation = mn.Vector3(*DEFAULT_TARGET_POS.tolist())
    return target


def simulate_for_interval(
    sim: habitat_sim.Simulator, dt: float, physics_dt: float
) -> None:
    """Advance Habitat physics until ``dt`` seconds elapse."""

    start_time = sim.get_world_time()
    while sim.get_world_time() < start_time + dt:
        sim.step_physics(physics_dt)


def get_target_pose(
    target: habitat_sim.physics.ManagedRigidObject,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return target translation and quaternion as numpy arrays."""

    translation = np.array(target.translation, dtype=np.float32)
    rotation = target.rotation
    quat_xyzw = np.array(
        [rotation.vector.x, rotation.vector.y, rotation.vector.z, rotation.scalar],
        dtype=np.float32,
    )
    return translation, quat_xyzw


def _matrix_to_quaternion_xyzw(R: np.ndarray) -> np.ndarray:
    """Convert a rotation matrix to a quaternion in [x, y, z, w] order."""

    R = np.asarray(R, dtype=float)
    trace = float(np.trace(R))
    if trace > 0.0:
        s = 2.0 * np.sqrt(trace + 1.0)
        w = 0.25 * s
        x = (R[2, 1] - R[1, 2]) / s
        y = (R[0, 2] - R[2, 0]) / s
        z = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    quat = np.array([x, y, z, w], dtype=np.float32)
    quat /= max(np.linalg.norm(quat), 1e-12)
    return quat


def _quaternion_xyzw_to_matrix(quat_xyzw: np.ndarray) -> np.ndarray:
    """Convert a quaternion in [x, y, z, w] order to a rotation matrix."""

    x, y, z, w = np.asarray(quat_xyzw, dtype=float).reshape(4)
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3, dtype=float)
    x, y, z, w = x / np.sqrt(n), y / np.sqrt(n), z / np.sqrt(n), w / np.sqrt(n)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def _rotation_to_quaternion_xyzw(rotation) -> np.ndarray:
    """Normalize different Habitat quaternion containers to [x, y, z, w]."""

    if isinstance(rotation, np.ndarray):
        quat = rotation.astype(float).reshape(-1)
        if quat.size != 4:
            raise ValueError(f"Expected quaternion with 4 elements, got {quat}")
        return quat
    if isinstance(rotation, (list, tuple)):
        quat = np.asarray(rotation, dtype=float).reshape(-1)
        if quat.size != 4:
            raise ValueError(f"Expected quaternion with 4 elements, got {quat}")
        return quat
    if hasattr(rotation, "vector") and hasattr(rotation, "scalar"):
        return np.array(
            [
                float(rotation.vector.x),
                float(rotation.vector.y),
                float(rotation.vector.z),
                float(rotation.scalar),
            ],
            dtype=float,
        )
    for attrs in (("x", "y", "z", "w"), ("i", "j", "k", "real")):
        if all(hasattr(rotation, attr) for attr in attrs):
            values = [float(getattr(rotation, attr)) for attr in attrs]
            return np.array(values, dtype=float)
    quat = np.asarray(rotation, dtype=float).reshape(-1)
    if quat.size != 4:
        raise ValueError(f"Unsupported quaternion container: {type(rotation)!r}")
    return quat


def _rotation_angle_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    """Return the angular difference between two rotation matrices in degrees."""

    delta = Rotation.from_matrix(np.asarray(R_a, dtype=float) @ np.asarray(R_b, dtype=float).T)
    return float(np.degrees(np.linalg.norm(delta.as_rotvec())))


def get_sensor_pose(agent: habitat_sim.Agent, sensor_uuid: str = "rgb") -> np.ndarray:
    """Return the specified sensor pose as a 4x4 world transform."""

    state = agent.get_state()
    sensor_state = state.sensor_states.get(sensor_uuid)
    if sensor_state is None:
        raise KeyError(f"Sensor '{sensor_uuid}' not found in agent state")

    T = np.eye(4, dtype=float)
    T[:3, 3] = np.asarray(sensor_state.position, dtype=float).reshape(3)
    quat_xyzw = np.array(
        [
            sensor_state.rotation.x,
            sensor_state.rotation.y,
            sensor_state.rotation.z,
            sensor_state.rotation.w,
        ],
        dtype=float,
    )
    T[:3, :3] = _quaternion_xyzw_to_matrix(quat_xyzw)
    return T


def apply_pose_to_target(
    target: habitat_sim.physics.ManagedRigidObject,
    T_target: np.ndarray,
) -> None:
    """Apply a full SE(3) pose matrix to the Habitat rigid object."""

    T_target = np.asarray(T_target, dtype=float)
    target.translation = mn.Vector3(*T_target[:3, 3].tolist())
    quat_xyzw = _matrix_to_quaternion_xyzw(T_target[:3, :3])
    target.rotation = mn.Quaternion(
        mn.Vector3(*quat_xyzw[:3].tolist()), float(quat_xyzw[3])
    )


def summarize_observations(
    observations: Dict[str, np.ndarray],
) -> Dict[str, Tuple[Tuple[int, ...], np.dtype]]:
    """Return compact shape/dtype summaries for logging."""

    return {
        sensor_name: (obs.shape, obs.dtype)
        for sensor_name, obs in observations.items()
    }


class HabitatSimulator:
    """Reusable Habitat-Sim wrapper used by the integrated Paparazzo pipeline."""

    def __init__(
        self,
        scene_path: str = str(SCENE_PATH),
        headless: bool = True,
        sensor_width: int = 320,
        sensor_height: int = 240,
        sensor_height_m: float = 1.25,
        hfov_deg: float = 78.0,
        target_mode: str | MotionMode = MotionMode.STOP_AND_GO,
        target_controller_kwargs: Optional[Dict] = None,
        physics_dt: float = 1.0 / 60.0,
    ):
        self.scene_path = Path(scene_path)
        self.headless = bool(headless)
        self.physics_dt = float(physics_dt)
        self._closed = False

        demo_cfg = DemoConfig(
            width=int(sensor_width),
            height=int(sensor_height),
            sensor_height=float(sensor_height_m),
            hfov_deg=float(hfov_deg),
            physics_dt=float(physics_dt),
        )
        demo_cfg.scene_path = str(self.scene_path)
        if not self.scene_path.exists():
            raise FileNotFoundError(f"Scene file not found: {self.scene_path}")

        self.sim = make_simulator(demo_cfg)

        self.agent = initialize_agent(self.sim)
        self.target = spawn_target(self.sim)

        initial_translation, _ = get_target_pose(self.target)
        initial_pose = np.eye(4, dtype=float)
        initial_pose[:3, 3] = initial_translation

        ctrl_kwargs = dict(target_controller_kwargs or {})
        ctrl_kwargs.setdefault("initial_pose", initial_pose)
        ctrl_kwargs.setdefault(
            "scene_bounds",
            np.array([[-0.5, 0.25, -1.5], [1.5, 0.45, 0.2]], dtype=float),
        )
        self.target_controller = TargetController(mode=target_mode, **ctrl_kwargs)
        self._last_step_result: Optional[SimulatorStepResult] = None

    def set_camera_pose(self, pose_4x4: np.ndarray):
        """
        直接设置相机（agent）的位姿。

        Args:
            pose_4x4: (4,4) 世界坐标系下的相机位姿 (world ← camera)
        """

        pose_4x4 = np.asarray(pose_4x4, dtype=float)
        if pose_4x4.shape != (4, 4):
            raise ValueError(f"pose_4x4 must be 4x4, got {pose_4x4.shape}")

        sensor_height = float(self.agent.agent_config.sensor_specifications[0].position[1])
        R_wc = pose_4x4[:3, :3]
        t_wc = pose_4x4[:3, 3]
        agent_position = t_wc - R_wc @ np.array([0.0, sensor_height, 0.0], dtype=float)

        quat_xyzw = _matrix_to_quaternion_xyzw(R_wc)
        print(
            "[DEBUG set_camera] "
            f"input pos={np.round(t_wc, 4).tolist()}, "
            f"setting agent pos={np.round(agent_position, 4).tolist()}, "
            f"quat_xyzw={np.round(quat_xyzw, 4).tolist()}"
        )
        agent_state = habitat_sim.AgentState()
        agent_state.position = agent_position.astype(np.float32)
        agent_state.rotation = np.array(
            [quat_xyzw[0], quat_xyzw[1], quat_xyzw[2], quat_xyzw[3]],
            dtype=np.float32,
        )

        try:
            self.agent.set_state(agent_state)
        except Exception:
            self.sim.agents[0].set_state(agent_state)

    def get_camera_pose(self) -> np.ndarray:
        """获取当前 RGB 相机位姿，返回 (4,4) world ← camera 矩阵。"""
        state = self.sim.agents[0].get_state()
        sensor_state = state.sensor_states.get("rgb")
        if sensor_state is None:
            raise KeyError("Sensor 'rgb' not found in agent state")

        pose = np.eye(4, dtype=float)
        pose[:3, 3] = np.asarray(sensor_state.position, dtype=float).reshape(3)
        quat_xyzw = _rotation_to_quaternion_xyzw(sensor_state.rotation)
        pose[:3, :3] = _quaternion_xyzw_to_matrix(quat_xyzw)
        return pose

    def _collect_observations(self) -> Dict[str, np.ndarray]:
        observations = self.sim.get_sensor_observations()
        rgb = observations.get("rgb")
        depth = observations.get("depth")
        if rgb is None or depth is None:
            raise RuntimeError("Simulator observations must contain 'rgb' and 'depth'")
        return {"rgb": rgb, "depth": depth}

    def step(self, dt: float) -> Dict[str, np.ndarray]:
        """Advance the simulator and return RGB-D plus target GT state."""

        T_target, velocity = self.target_controller.step(dt)
        apply_pose_to_target(self.target, T_target)
        simulate_for_interval(self.sim, float(dt), self.physics_dt)
        observations = self._collect_observations()

        result = SimulatorStepResult(
            rgb=observations["rgb"],
            depth=observations["depth"],
            target_t=T_target.copy(),
            target_v=np.asarray(velocity, dtype=float).copy(),
            mode=self.target_controller.current_mode_label,
        )
        self._last_step_result = result
        rgb_sensor_t = get_sensor_pose(self.agent, "rgb")
        return {
            "rgb": result.rgb,
            "depth": result.depth,
            "target_t": result.target_t,
            "target_v": result.target_v,
            "mode": result.mode,
            "rgb_sensor_t": rgb_sensor_t,
        }

    def close(self) -> None:
        """Release Habitat-Sim resources."""

        if not self._closed:
            self.sim.close()
            self._closed = True


def run_demo(cfg: DemoConfig) -> None:
    """Run the minimal PAPARAZZO Habitat-Sim demo."""

    if not SCENE_PATH.exists():
        raise FileNotFoundError(f"Scene file not found: {SCENE_PATH}")

    sim_wrapper = HabitatSimulator(
        scene_path=str(SCENE_PATH),
        headless=True,
        sensor_width=cfg.width,
        sensor_height=cfg.height,
        sensor_height_m=cfg.sensor_height,
        hfov_deg=cfg.hfov_deg,
        target_mode=MotionMode.STOP_AND_GO,
        target_controller_kwargs={
            "move_speed": 0.35,
            "move_duration": 1.5,
            "stop_duration": 1.0,
        },
        physics_dt=cfg.physics_dt,
    )
    try:
        print(f"Loaded scene: {SCENE_PATH}")
        print("Starting simulator loop...")

        for step_idx in range(cfg.num_steps):
            step_result = sim_wrapper.step(cfg.control_dt)
            target_translation = step_result["target_t"][:3, 3]
            target_quat = _matrix_to_quaternion_xyzw(step_result["target_t"][:3, :3])

            obs_summary = summarize_observations(
                {"rgb": step_result["rgb"], "depth": step_result["depth"]}
            )
            print(
                f"step={step_idx:03d} "
                f"obs={obs_summary} "
                f"target_t={np.round(target_translation, 3).tolist()} "
                f"target_q={np.round(target_quat, 4).tolist()} "
                f"target_v={np.round(step_result['target_v'], 4).tolist()} "
                f"mode={step_result['mode']}"
            )
    finally:
        sim_wrapper.close()


def main() -> None:
    run_demo(DemoConfig())


if __name__ == "__main__":
    main()
