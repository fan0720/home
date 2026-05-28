"""Target motion controller for PAPARAZZO Habitat demos.

This module generates ground-truth SE(3) poses and twists for a moving target.
It is simulator-agnostic and uses only numpy/math operations, so the same
controller can drive Habitat-Sim objects or generate offline trajectories for
IMM-UKF testing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Dict, Optional, Tuple

import numpy as np


MODE_SG = "SG"
MODE_BB = "BB"
MODE_CBB = "CBB"
MODE_FB = "FB"
VALID_MODES = {MODE_SG, MODE_BB, MODE_CBB, MODE_FB}


class MotionMode(str, Enum):
    """目标运动模式枚举。"""

    STOP_AND_GO = MODE_SG
    BOUNCING_BALL = MODE_BB
    CURVED_BOUNCE = MODE_CBB
    FORWARD_BACKWARD = MODE_FB


def _skew(v: np.ndarray) -> np.ndarray:
    x, y, z = np.asarray(v, dtype=float).reshape(3)
    return np.array(
        [[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]],
        dtype=float,
    )


def _project_to_so3(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(np.asarray(R, dtype=float))
    R_proj = U @ Vt
    if np.linalg.det(R_proj) < 0.0:
        U[:, -1] *= -1.0
        R_proj = U @ Vt
    return R_proj


def _se3_exp(xi: np.ndarray) -> np.ndarray:
    """Exponential map from se(3) to a 4x4 SE(3) matrix."""

    xi = np.asarray(xi, dtype=float).reshape(6)
    omega = xi[:3]
    v = xi[3:]
    theta = float(np.linalg.norm(omega))

    Omega = _skew(omega)
    Omega2 = Omega @ Omega
    I3 = np.eye(3, dtype=float)

    if theta < 1e-9:
        R = I3 + Omega + 0.5 * Omega2
        V = I3 + 0.5 * Omega + (1.0 / 6.0) * Omega2
    else:
        A = math.sin(theta) / theta
        B = (1.0 - math.cos(theta)) / (theta * theta)
        C = (theta - math.sin(theta)) / (theta * theta * theta)
        R = I3 + A * Omega + B * Omega2
        V = I3 + B * Omega + C * Omega2

    T = np.eye(4, dtype=float)
    T[:3, :3] = _project_to_so3(R)
    T[:3, 3] = V @ v
    return T


def _make_pose(R: np.ndarray, t: np.ndarray) -> np.ndarray:
    T = np.eye(4, dtype=float)
    T[:3, :3] = _project_to_so3(R)
    T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


def _default_scene_bounds() -> np.ndarray:
    return np.array([[-1.5, 0.0, -1.5], [1.5, 1.5, 1.5]], dtype=float)


@dataclass
class _FBState:
    center: np.ndarray
    axis_index: int
    omega: float


class TargetController:
    """
    Controls a moving rigid-body target's trajectory in Habitat-Sim.

    Motion modes:
      SG  = Stop-and-Go
      BB  = Bouncing Ball
      CBB = Curved Bouncing Ball
      FB  = Forward-Backward
    """

    def __init__(
        self,
        mode: str | MotionMode = "SG",
        scene_bounds: Optional[np.ndarray] = None,
        initial_pose: Optional[np.ndarray] = None,
        move_speed: float = 0.5,
        angular_speed: float = 0.3,
        move_duration: float = 2.0,
        stop_duration: float = 1.5,
        restitution: float = 0.95,
        oscillation_amplitude: float = 1.0,
        oscillation_axis: str = "x",
    ):
        mode_str = mode.value if isinstance(mode, MotionMode) else str(mode)
        self.mode = mode_str.upper()
        if self.mode not in VALID_MODES:
            raise ValueError(f"Unsupported mode '{mode}'. Expected one of {VALID_MODES}")

        self.scene_bounds = (
            _default_scene_bounds()
            if scene_bounds is None
            else np.asarray(scene_bounds, dtype=float)
        )
        if self.scene_bounds.shape != (2, 3):
            raise ValueError("scene_bounds must have shape (2, 3)")

        self.initial_pose = (
            np.eye(4, dtype=float)
            if initial_pose is None
            else np.asarray(initial_pose, dtype=float)
        )
        if self.initial_pose.shape != (4, 4):
            raise ValueError("initial_pose must be 4x4")
        self.initial_pose[:3, :3] = _project_to_so3(self.initial_pose[:3, :3])

        self.move_speed = float(move_speed)
        self.angular_speed = float(angular_speed)
        self.move_duration = float(move_duration)
        self.stop_duration = float(stop_duration)
        self.restitution = float(restitution)
        self.oscillation_amplitude = float(oscillation_amplitude)
        self.oscillation_axis = oscillation_axis.lower()
        if self.oscillation_axis not in {"x", "y", "z"}:
            raise ValueError("oscillation_axis must be one of {'x', 'y', 'z'}")

        self._fb_state: Optional[_FBState] = None
        self._pose = np.eye(4, dtype=float)
        self._velocity = np.zeros(6, dtype=float)
        self._elapsed = 0.0
        self._phase_elapsed = 0.0
        self._phase_name = self.mode
        self.reset()

    def reset(self) -> None:
        """Reset to initial pose and state."""

        self._pose = self.initial_pose.copy()
        self._pose[:3, :3] = _project_to_so3(self._pose[:3, :3])
        self._elapsed = 0.0
        self._phase_elapsed = 0.0
        self._phase_name = self.mode
        self._fb_state = None

        if self.mode == MODE_SG:
            self._phase_name = "moving"
            self._velocity = np.array(
                [0.0, 0.0, 0.0, self.move_speed, 0.0, 0.0],
                dtype=float,
            )
        elif self.mode == MODE_BB:
            linear = self.move_speed * np.array([1.0, 0.0, 0.6], dtype=float)
            linear /= np.linalg.norm(linear)
            self._velocity = np.concatenate(
                [np.zeros(3, dtype=float), linear * self.move_speed]
            )
            self._pose[:3, :3] = np.eye(3, dtype=float)
        elif self.mode == MODE_CBB:
            linear = self.move_speed * np.array([1.0, 0.0, 0.6], dtype=float)
            linear /= np.linalg.norm(linear)
            self._velocity = np.array(
                [0.0, self.angular_speed, 0.0, *list(linear * self.move_speed)],
                dtype=float,
            )
        elif self.mode == MODE_FB:
            axis_index = {"x": 0, "y": 1, "z": 2}[self.oscillation_axis]
            period = max(2.0 * self.move_duration, 1e-6)
            omega = 2.0 * math.pi / period
            self._fb_state = _FBState(
                center=self._pose[:3, 3].copy(),
                axis_index=axis_index,
                omega=omega,
            )
            self._update_fb_state()

    @property
    def current_pose(self) -> np.ndarray:
        """Return current 4x4 SE(3) pose."""

        return self._pose.copy()

    @property
    def current_velocity(self) -> np.ndarray:
        """Return current 6D twist."""

        return self._velocity.copy()

    @property
    def current_mode_label(self) -> str:
        """Return the currently active sub-mode label."""

        return self._phase_name

    def step(self, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """
        Advance simulation by dt seconds and return the updated SE(3) pose/twist.
        """

        dt = float(dt)
        if dt <= 0.0:
            raise ValueError("dt must be positive")

        self._elapsed += dt

        if self.mode == MODE_SG:
            self._step_stop_and_go(dt)
        elif self.mode == MODE_BB:
            self._step_bouncing(dt, curved=False)
        elif self.mode == MODE_CBB:
            self._step_bouncing(dt, curved=True)
        elif self.mode == MODE_FB:
            self._step_forward_backward(dt)

        self._pose[:3, :3] = _project_to_so3(self._pose[:3, :3])
        return self.current_pose, self.current_velocity

    def _integrate_const_vel(self, dt: float) -> Tuple[np.ndarray, np.ndarray]:
        """T_{k+1} = T_k @ SE3.exp(v * dt), where v is the current 6D twist."""

        T_new = self._pose @ _se3_exp(self._velocity * float(dt))
        T_new[:3, :3] = _project_to_so3(T_new[:3, :3])
        return T_new, self.current_velocity

    def _check_collision(self, pos: np.ndarray) -> Optional[np.ndarray]:
        """
        Check if position exceeds the AABB scene bounds.

        Returns the outward surface normal for reflection, or None if there is no
        collision.
        """

        pos = np.asarray(pos, dtype=float).reshape(3)
        mins = self.scene_bounds[0]
        maxs = self.scene_bounds[1]
        normal = np.zeros(3, dtype=float)

        for axis in range(3):
            if pos[axis] < mins[axis]:
                normal[axis] += 1.0
            elif pos[axis] > maxs[axis]:
                normal[axis] -= 1.0

        norm = np.linalg.norm(normal)
        if norm < 1e-12:
            return None
        return normal / norm

    def _reflect_velocity(self, normal: np.ndarray) -> None:
        """Reflect the linear velocity about the given collision normal."""

        normal = np.asarray(normal, dtype=float).reshape(3)
        normal /= max(np.linalg.norm(normal), 1e-12)

        R = self._pose[:3, :3]
        linear_body = self._velocity[3:]
        linear_world = R @ linear_body
        reflected_world = linear_world - 2.0 * np.dot(linear_world, normal) * normal
        reflected_world *= self.restitution
        self._velocity[3:] = R.T @ reflected_world

    def _step_stop_and_go(self, dt: float) -> None:
        self._phase_elapsed += dt
        if self._phase_name == "moving":
            self._velocity[:3] = 0.0
            self._velocity[3:] = np.array([self.move_speed, 0.0, 0.0], dtype=float)
            T_new, _ = self._integrate_const_vel(dt)
            self._pose = T_new
            if self._phase_elapsed >= self.move_duration:
                self._phase_name = "stopping"
                self._phase_elapsed = 0.0
        else:
            self._velocity[:] = 0.0
            if self._phase_elapsed >= self.stop_duration:
                self._phase_name = "moving"
                self._phase_elapsed = 0.0

    def _step_bouncing(self, dt: float, curved: bool) -> None:
        if not curved:
            self._velocity[:3] = 0.0
            self._pose[:3, :3] = np.eye(3, dtype=float)

        T_candidate, _ = self._integrate_const_vel(dt)
        normal = self._check_collision(T_candidate[:3, 3])
        if normal is not None:
            self._reflect_velocity(normal)
            T_candidate, _ = self._integrate_const_vel(dt)
            T_candidate[:3, 3] = np.clip(
                T_candidate[:3, 3], self.scene_bounds[0], self.scene_bounds[1]
            )
            self._phase_name = "bouncing"
        else:
            self._phase_name = "curving" if curved else "moving"

        if not curved:
            T_candidate[:3, :3] = np.eye(3, dtype=float)
        self._pose = T_candidate

    def _update_fb_state(self) -> None:
        assert self._fb_state is not None
        phase = self._fb_state.omega * self._elapsed
        axis = self._fb_state.axis_index
        pos = self._fb_state.center.copy()
        vel = np.zeros(3, dtype=float)
        pos[axis] += self.oscillation_amplitude * math.sin(phase)
        vel[axis] = (
            self.oscillation_amplitude * self._fb_state.omega * math.cos(phase)
        )

        self._pose[:3, 3] = pos
        self._pose[:3, :3] = np.eye(3, dtype=float)
        self._velocity[:] = 0.0
        self._velocity[3:] = vel
        self._phase_name = "forward" if vel[axis] >= 0.0 else "backward"

    def _step_forward_backward(self, dt: float) -> None:
        _ = dt
        self._update_fb_state()


def generate_gt_trajectory(
    mode: str = "SG",
    num_steps: int = 200,
    dt: float = 0.05,
    scene_bounds: np.ndarray = None,
    **kwargs,
) -> Dict[str, np.ndarray]:
    """
    Generate a complete ground-truth trajectory for testing.
    """

    controller = TargetController(
        mode=mode,
        scene_bounds=scene_bounds,
        **kwargs,
    )

    poses = np.zeros((num_steps, 4, 4), dtype=float)
    velocities = np.zeros((num_steps, 6), dtype=float)
    mode_labels = np.empty((num_steps,), dtype=object)

    for step_idx in range(num_steps):
        pose, velocity = controller.step(dt)
        poses[step_idx] = pose
        velocities[step_idx] = velocity
        mode_labels[step_idx] = controller.current_mode_label

    return {
        "poses": poses,
        "velocities": velocities,
        "mode_labels": mode_labels,
    }


def get_trajectory(
    mode: str = "SG",
    num_steps: int = 200,
    dt: float = 0.05,
    scene_bounds: np.ndarray = None,
    **kwargs,
) -> Dict[str, np.ndarray]:
    """Alias for generate_gt_trajectory()."""

    return generate_gt_trajectory(
        mode=mode,
        num_steps=num_steps,
        dt=dt,
        scene_bounds=scene_bounds,
        **kwargs,
    )


def _print_summary(mode: str, trajectory: Dict[str, np.ndarray]) -> None:
    poses = trajectory["poses"]
    velocities = trajectory["velocities"]
    xyz = poses[:, :3, 3]
    speeds = np.linalg.norm(velocities[:, 3:], axis=1)
    print(
        f"{mode}: steps={len(poses)} "
        f"x-range=({xyz[:,0].min():.3f}, {xyz[:,0].max():.3f}) "
        f"y-range=({xyz[:,1].min():.3f}, {xyz[:,1].max():.3f}) "
        f"z-range=({xyz[:,2].min():.3f}, {xyz[:,2].max():.3f}) "
        f"speed-mean={speeds.mean():.3f}"
    )


def _plot_trajectories() -> None:
    modes = [MODE_SG, MODE_BB, MODE_CBB, MODE_FB]
    trajectories = {
        mode: generate_gt_trajectory(
            mode=mode,
            num_steps=200,
            dt=0.05,
            initial_pose=_make_pose(np.eye(3), np.array([0.0, 0.35, 0.0])),
            scene_bounds=np.array([[-1.2, 0.2, -1.2], [1.2, 0.5, 1.2]], dtype=float),
            oscillation_amplitude=0.8,
        )
        for mode in modes
    }

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        for mode, trajectory in trajectories.items():
            _print_summary(mode, trajectory)
        return

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for ax, mode in zip(axes.flat, modes):
        xyz = trajectories[mode]["poses"][:, :3, 3]
        ax.plot(xyz[:, 0], xyz[:, 2], linewidth=2.0)
        ax.set_title(mode)
        ax.set_xlabel("x [m]")
        ax.set_ylabel("z [m]")
        ax.axis("equal")
        ax.grid(True, alpha=0.3)

    fig.tight_layout()
    output_path = "target_controller_trajectories.png"
    fig.savefig(output_path, dpi=160)
    print(f"Saved trajectory plot to {output_path}")
    for mode, trajectory in trajectories.items():
        _print_summary(mode, trajectory)


if __name__ == "__main__":
    _plot_trajectories()
