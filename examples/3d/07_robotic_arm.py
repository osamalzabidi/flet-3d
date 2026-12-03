#!/usr/bin/python3
# -*- coding: utf-8 -*-

import asyncio
import math
import time

import flet as ft
import numpy as np

from flet_3d import (
    Camera6DOF,
    Mesh3D,
    VectorizedEngine3D,
    Viewport3D,
)


def mat_translate(x: float, y: float, z: float) -> np.ndarray:
    m = np.eye(4, dtype=np.float32)
    m[:3, 3] = [x, y, z]
    return m


def mat_rot_x(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array(
        [[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]],
        dtype=np.float32,
    )


def mat_rot_y(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array(
        [[c, 0, s, 0], [0, 1, 0, 0], [-s, 0, c, 0], [0, 0, 0, 1]],
        dtype=np.float32,
    )


def mat_rot_z(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array(
        [[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
        dtype=np.float32,
    )


def apply_transform(verts: np.ndarray, mat: np.ndarray) -> np.ndarray:
    ones = np.ones((len(verts), 1), dtype=np.float32)
    return (np.hstack([verts, ones]) @ mat.T)[:, :3]


def make_box_part(
    w: float, h: float, d: float, offset_y: float, color_hex: str
) -> Mesh3D:
    """Creates a box mesh with its pivot at the bottom joint (offset_y shifts center)."""
    mesh = Mesh3D.box(width=w, height=h, depth=d, color=color_hex)
    mesh.vertices[:, 1] += offset_y
    return mesh


class RoboticArm3D:
    """Hierarchical 5-DOF articulated robotic arm + floor worktable + interactive target beacon."""

    L1 = 2.1  # Upper arm length (shoulder to elbow)
    L2 = 1.9  # Forearm length (elbow to wrist)
    BASE_H = 0.65

    def __init__(self):
        # Joint angles (radians) & claw grip (0.0 = closed, 1.0 = open)
        self.base_yaw = 0.0
        self.shoulder_pitch = 0.45
        self.elbow_pitch = -0.85
        self.wrist_pitch = -0.35
        self.wrist_roll = 0.0
        self.claw_open = 0.75

        # Smooth target angles for animated pose / IK transitions
        self.target_joints = [
            self.base_yaw,
            self.shoulder_pitch,
            self.elbow_pitch,
            self.wrist_pitch,
            self.wrist_roll,
            self.claw_open,
        ]

        # Build local meshes for each hierarchical link
        floor_mesh = make_box_part(9.0, 0.16, 9.0, offset_y=-0.08, color_hex="#1e293b")
        pedestal_mesh = make_box_part(
            1.5, self.BASE_H, 1.5, offset_y=self.BASE_H * 0.5, color_hex="#475569"
        )
        turret_mesh = make_box_part(
            1.05, 0.55, 1.05, offset_y=0.275, color_hex="#38bdf8"
        )
        upper_arm_mesh = make_box_part(
            0.52, self.L1, 0.52, offset_y=self.L1 * 0.5, color_hex="#f97316"
        )
        elbow_joint_mesh = Mesh3D.octahedron(radius=0.42, color="#facc15")
        forearm_mesh = make_box_part(
            0.42, self.L2, 0.42, offset_y=self.L2 * 0.5, color_hex="#38bdf8"
        )
        wrist_hub_mesh = make_box_part(
            0.58, 0.24, 0.34, offset_y=0.12, color_hex="#94a3b8"
        )
        finger_l_mesh = make_box_part(
            0.11, 0.62, 0.22, offset_y=0.31, color_hex="#f43f5e"
        )
        finger_r_mesh = make_box_part(
            0.11, 0.62, 0.22, offset_y=0.31, color_hex="#f43f5e"
        )
        target_cube_mesh = Mesh3D.octahedron(radius=0.32, color="#4ade80")

        self.parts = [
            ("floor", floor_mesh),
            ("pedestal", pedestal_mesh),
            ("turret", turret_mesh),
            ("upper_arm", upper_arm_mesh),
            ("elbow_joint", elbow_joint_mesh),
            ("forearm", forearm_mesh),
            ("wrist_hub", wrist_hub_mesh),
            ("finger_l", finger_l_mesh),
            ("finger_r", finger_r_mesh),
            ("target", target_cube_mesh),
        ]

        # Combine into single contiguous NumPy buffers for 1-pass rendering
        all_v, all_f, all_c = [], [], []
        self.slices: dict[str, tuple[int, int]] = {}
        self.face_ranges: dict[str, tuple[int, int]] = {}

        v_off = 0
        f_off = 0
        for name, mesh in self.parts:
            all_v.append(mesh.vertices)
            all_f.append(mesh.faces + v_off)
            all_c.append(mesh.colors)

            self.slices[name] = (v_off, v_off + len(mesh.vertices))
            self.face_ranges[name] = (f_off, f_off + len(mesh.faces))
            v_off += len(mesh.vertices)
            f_off += len(mesh.faces)

        self.base_vertices = np.vstack(all_v)
        self.vertices = self.base_vertices.copy()
        self.faces = np.vstack(all_f)
        self.colors = np.vstack(all_c)

        self.target_pos = np.array([2.2, 0.35, -1.8], dtype=np.float32)
        self.end_effector_pos = np.zeros(3, dtype=np.float32)
        self.update_kinematics(dt=0.0, snap=True)

    def solve_ik_to_point(self, world_pt: np.ndarray):
        """Analytical 2-link planar IK + base yaw rotation to reach a 3D target point."""
        tx, ty, tz = (
            float(world_pt[0]),
            max(0.25, float(world_pt[1]) + 0.55),
            float(world_pt[2]),
        )
        self.target_pos = np.array(
            [tx, max(0.32, float(world_pt[1]) + 0.32), tz], dtype=np.float32
        )

        # 1. Rotate base turret toward (tx, tz)
        yaw = math.atan2(tx, tz)

        # 2. Planar distance from shoulder pivot (y = BASE_H + 0.45)
        shoulder_y = self.BASE_H + 0.45
        r_horiz = math.hypot(tx, tz)
        dy = ty - shoulder_y
        dist = math.hypot(r_horiz, dy)

        # Clamp target within reachable workspace [0.6, L1 + L2 - 0.05]
        max_reach = self.L1 + self.L2 - 0.08
        dist = max(0.65, min(max_reach, dist))

        # Law of cosines for elbow & shoulder angles
        cos_elbow = (dist**2 - self.L1**2 - self.L2**2) / (2.0 * self.L1 * self.L2)
        cos_elbow = max(-1.0, min(1.0, cos_elbow))
        elbow_angle = -math.acos(cos_elbow)

        alpha = math.atan2(r_horiz, dy)
        beta = math.acos(
            max(
                -1.0,
                min(1.0, (self.L1**2 + dist**2 - self.L2**2) / (2.0 * self.L1 * dist)),
            )
        )
        shoulder_angle = alpha - beta

        # Keep wrist pointing downward toward target
        wrist_angle = -(shoulder_angle + elbow_angle) + math.pi * 0.85

        self.target_joints = [
            yaw,
            shoulder_angle,
            elbow_angle,
            wrist_angle,
            self.wrist_roll,
            0.85,
        ]

    def update_kinematics(self, dt: float, snap: bool = False):
        """Interpolates joints and propagates 4x4 parent-to-child transforms down the arm."""
        if snap:
            (
                self.base_yaw,
                self.shoulder_pitch,
                self.elbow_pitch,
                self.wrist_pitch,
                self.wrist_roll,
                self.claw_open,
            ) = self.target_joints
        else:
            k = min(1.0, dt * 7.5)
            self.base_yaw += (self.target_joints[0] - self.base_yaw) * k
            self.shoulder_pitch += (self.target_joints[1] - self.shoulder_pitch) * k
            self.elbow_pitch += (self.target_joints[2] - self.elbow_pitch) * k
            self.wrist_pitch += (self.target_joints[3] - self.wrist_pitch) * k
            self.wrist_roll += (self.target_joints[4] - self.wrist_roll) * k
            self.claw_open += (self.target_joints[5] - self.claw_open) * k

        # Hierarchical 4x4 Transformation Chain
        t_world = np.eye(4, dtype=np.float32)
        t_turret = (
            t_world @ mat_translate(0.0, self.BASE_H, 0.0) @ mat_rot_y(self.base_yaw)
        )
        t_shoulder = (
            t_turret @ mat_translate(0.0, 0.45, 0.0) @ mat_rot_x(self.shoulder_pitch)
        )
        t_elbow = (
            t_shoulder @ mat_translate(0.0, self.L1, 0.0) @ mat_rot_x(self.elbow_pitch)
        )
        t_wrist = (
            t_elbow
            @ mat_translate(0.0, self.L2, 0.0)
            @ mat_rot_x(self.wrist_pitch)
            @ mat_rot_y(self.wrist_roll)
        )

        grip_offset = 0.08 + self.claw_open * 0.16
        t_finger_l = t_wrist @ mat_translate(-grip_offset, 0.22, 0.0)
        t_finger_r = t_wrist @ mat_translate(grip_offset, 0.22, 0.0)
        t_target = mat_translate(
            float(self.target_pos[0]),
            float(self.target_pos[1]),
            float(self.target_pos[2]),
        )

        self.end_effector_pos = (
            t_wrist @ np.array([0.0, 0.55, 0.0, 1.0], dtype=np.float32)
        )[:3]

        transforms = {
            "floor": t_world,
            "pedestal": t_world,
            "turret": t_turret,
            "upper_arm": t_shoulder,
            "elbow_joint": t_elbow,
            "forearm": t_elbow,
            "wrist_hub": t_wrist,
            "finger_l": t_finger_l,
            "finger_r": t_finger_r,
            "target": t_target,
        }

        for name, mat in transforms.items():
            s, e = self.slices[name]
            self.vertices[s:e] = apply_transform(self.base_vertices[s:e], mat)


async def main(page: ft.Page):
    page.title = "Flet-3D — Articulated 3D Robotic Arm (FK + Click IK)"
    page.bgcolor = "#020617"
    page.padding = 0
    page.theme_mode = ft.ThemeMode.DARK

    arm = RoboticArm3D()
    camera = Camera6DOF(pos=(5.2, 4.4, -7.2), yaw=-0.62, pitch=-0.38)
    engine = VectorizedEngine3D(quantize_step=4, specular_power=24.0)

    status_text = ft.Text(
        "Click anywhere on the dark floor to command IK reach • Drag to orbit",
        size=12,
        color="#38bdf8",
        weight=ft.FontWeight.W_600,
    )
    telemetry_text = ft.Text(size=11, color=ft.Colors.WHITE_70, font_family="monospace")

    def on_pick_scene(hit: dict | None):
        if hit is None:
            return
        f_idx = hit["face_index"]
        f_start, f_end = arm.face_ranges["floor"]
        if f_start <= f_idx < f_end:
            pt = hit["world_point"]
            arm.solve_ik_to_point(pt)
            sync_sliders_to_targets()
            status_text.value = f"IK Target Set @ X: {pt[0]:+.2f}m, Z: {pt[2]:+.2f}m"

    viewport = Viewport3D(
        arm.vertices,
        arm.faces,
        arm.colors,
        camera=camera,
        engine=engine,
        on_pick=on_pick_scene,
        enable_inertia=True,
        auto_render=False,
    )

    # Joint sliders (FK manual control)
    s_base = ft.Slider(min=-180, max=180, value=0, label="{value}°")
    s_shoulder = ft.Slider(min=-90, max=110, value=26, label="{value}°")
    s_elbow = ft.Slider(min=-145, max=145, value=-49, label="{value}°")
    s_wrist = ft.Slider(min=-120, max=120, value=-20, label="{value}°")
    s_claw = ft.Slider(min=0, max=100, value=75, label="{value}%")

    def _clamp_deg(rad: float, sl: ft.Slider) -> float:
        # Wrap angle into [-180, 180] and clamp to slider [min, max]
        deg = (math.degrees(rad) + 180.0) % 360.0 - 180.0
        return round(max(float(sl.min), min(float(sl.max), deg)))

    def sync_sliders_to_targets():
        s_base.value = _clamp_deg(arm.target_joints[0], s_base)
        s_shoulder.value = _clamp_deg(arm.target_joints[1], s_shoulder)
        s_elbow.value = _clamp_deg(arm.target_joints[2], s_elbow)
        s_wrist.value = _clamp_deg(arm.target_joints[3], s_wrist)
        s_claw.value = round(max(0.0, min(100.0, arm.target_joints[5] * 100.0)))

    def on_joint_slider(_):
        arm.target_joints = [
            math.radians(float(s_base.value)),
            math.radians(float(s_shoulder.value)),
            math.radians(float(s_elbow.value)),
            math.radians(float(s_wrist.value)),
            arm.wrist_roll,
            float(s_claw.value) / 100.0,
        ]
        status_text.value = "Manual Forward Kinematics (FK) Active"

    for sl in (s_base, s_shoulder, s_elbow, s_wrist, s_claw):
        sl.on_change = on_joint_slider

    def set_pose(joints_deg: list[float]):
        arm.target_joints = [
            math.radians(joints_deg[0]),
            math.radians(joints_deg[1]),
            math.radians(joints_deg[2]),
            math.radians(joints_deg[3]),
            0.0,
            joints_deg[4],
        ]
        sync_sliders_to_targets()

    sidebar = ft.Container(
        width=285,
        bgcolor="#CC0f172a",
        padding=16,
        border=ft.Border.only(right=ft.BorderSide(1, "#334155")),
        content=ft.Column(
            spacing=8,
            scroll=ft.ScrollMode.AUTO,
            controls=[
                ft.Text(
                    "3D Robotic Arm",
                    size=18,
                    weight=ft.FontWeight.BOLD,
                    color=ft.Colors.WHITE,
                ),
                ft.Text("Hierarchical 4x4 Kinematics + IK", size=12, color="#94a3b8"),
                ft.Divider(color="#334155"),
                ft.Row(
                    spacing=6,
                    wrap=True,
                    controls=[
                        ft.FilledButton(
                            "Home", on_click=lambda _: set_pose([0, 25, -50, -20, 0.8])
                        ),
                        ft.OutlinedButton(
                            "Reach",
                            on_click=lambda _: set_pose([40, 68, -42, -55, 1.0]),
                        ),
                        ft.OutlinedButton(
                            "Grab",
                            on_click=lambda _: set_pose([-35, 55, -75, -45, 0.0]),
                        ),
                    ],
                ),
                ft.Divider(color="#334155"),
                ft.Text("Base Turret Yaw", size=12, color="#cbd5e1"),
                s_base,
                ft.Text("Shoulder Pitch", size=12, color="#cbd5e1"),
                s_shoulder,
                ft.Text("Elbow Pitch", size=12, color="#cbd5e1"),
                s_elbow,
                ft.Text("Wrist Pitch", size=12, color="#cbd5e1"),
                s_wrist,
                ft.Text("Claw Grip", size=12, color="#cbd5e1"),
                s_claw,
                ft.Divider(color="#334155"),
                ft.Switch(
                    label="Wireframe Overlay",
                    value=False,
                    on_change=lambda e: setattr(
                        engine, "show_wireframe", e.control.value
                    ),
                ),
                status_text,
                telemetry_text,
            ],
        ),
    )

    page.add(ft.Row(spacing=0, expand=True, controls=[sidebar, viewport]))

    last_t = time.perf_counter()
    while True:
        now = time.perf_counter()
        dt = min(0.05, now - last_t)
        last_t = now

        arm.update_kinematics(dt)
        st = viewport.render_frame(dt=dt)

        ee = arm.end_effector_pos
        telemetry_text.value = (
            f"Claw Tip: ({ee[0]:+.2f}, {ee[1]:+.2f}, {ee[2]:+.2f})\n"
            f"Tris: {st.visible_tris}/{st.total_tris} | Calls: {st.draw_calls}"
        )
        page.update()
        await asyncio.sleep(1 / 60)


if __name__ == "__main__":
    ft.run(main)
