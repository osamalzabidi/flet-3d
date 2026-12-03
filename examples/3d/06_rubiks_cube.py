#!/usr/bin/python3
# -*- coding: utf-8 -*-

import asyncio
import math
import random
import time

import flet as ft
import numpy as np

from flet_3d import Camera6DOF, VectorizedEngine3D, Viewport3D, hex_to_rgb

# Standard Rubik's Cube color scheme + dark plastic interior
STICKER_COLORS = {
    "+Y": hex_to_rgb("#f8fafc"),  # Up: White
    "-Y": hex_to_rgb("#facc15"),  # Down: Yellow
    "-X": hex_to_rgb("#f97316"),  # Left: Orange
    "+X": hex_to_rgb("#ef4444"),  # Right: Red
    "-Z": hex_to_rgb("#22c55e"),  # Front (facing camera at -Z): Green
    "+Z": hex_to_rgb("#3b82f6"),  # Back: Blue
    "IN": hex_to_rgb("#1e293b"),  # Inner plastic core
}


def rotation_matrix(axis: int, angle: float) -> np.ndarray:
    """Returns a 3x3 rotation matrix around X (0), Y (1), or Z (2)."""
    c, s = math.cos(angle), math.sin(angle)
    if axis == 0:
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float32)
    if axis == 1:
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float32)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float32)


class RubiksCube3D:
    """3x3x3 Rubik's Cube mesh with animated slice rotations and raycast face detection."""

    def __init__(self, spacing: float = 1.06, half_size: float = 0.49):
        self.spacing = spacing
        self.half_size = half_size

        verts: list[tuple[float, float, float]] = []
        faces: list[tuple[int, int, int]] = []
        colors: list[tuple[float, float, float]] = []

        self.cubies: list[dict] = []
        self.face_to_cubie: list[tuple[int, str]] = []  # (cubie_index, local_face_dir)

        # Build 27 cubies at grid coordinates (-1, 0, +1)^3
        for gx in (-1, 0, 1):
            for gy in (-1, 0, 1):
                for gz in (-1, 0, 1):
                    v_start = len(verts)
                    cx, cy, cz = gx * spacing, gy * spacing, gz * spacing
                    s = half_size

                    # 8 corners of this cubie
                    verts.extend(
                        [
                            (cx - s, cy - s, cz - s),  # 0: -X -Y -Z
                            (cx + s, cy - s, cz - s),  # 1: +X -Y -Z
                            (cx + s, cy + s, cz - s),  # 2: +X +Y -Z
                            (cx - s, cy + s, cz - s),  # 3: -X +Y -Z
                            (cx - s, cy - s, cz + s),  # 4: -X -Y +Z
                            (cx + s, cy - s, cz + s),  # 5: +X -Y +Z
                            (cx + s, cy + s, cz + s),  # 6: +X +Y +Z
                            (cx - s, cy + s, cz + s),  # 7: -X +Y +Z
                        ]
                    )

                    # 6 faces (CCW outward winding) + outer sticker color check
                    quad_defs = [
                        ("-Z", gz == -1, [(0, 2, 1), (0, 3, 2)]),
                        ("+Z", gz == 1, [(5, 7, 4), (5, 6, 7)]),
                        ("-X", gx == -1, [(4, 3, 0), (4, 7, 3)]),
                        ("+X", gx == 1, [(1, 6, 5), (1, 2, 6)]),
                        ("+Y", gy == 1, [(3, 6, 2), (3, 7, 6)]),
                        ("-Y", gy == -1, [(4, 1, 5), (4, 0, 1)]),
                    ]

                    cubie_idx = len(self.cubies)
                    for label, is_outer, tris in quad_defs:
                        col = (
                            STICKER_COLORS[label] if is_outer else STICKER_COLORS["IN"]
                        )
                        for a, b, c in tris:
                            faces.append((v_start + a, v_start + b, v_start + c))
                            colors.append(col)
                            self.face_to_cubie.append((cubie_idx, label))

                    self.cubies.append(
                        {
                            "grid": np.array([gx, gy, gz], dtype=np.int32),
                            "v_start": v_start,
                            "v_end": len(verts),
                        }
                    )

        self.vertices = np.array(verts, dtype=np.float32)
        self.faces = np.array(faces, dtype=np.int32)
        self.colors = np.array(colors, dtype=np.float32)
        self.initial_vertices = self.vertices.copy()

        # Animation queue & active slice state
        self.move_queue: list[tuple[int, int, int]] = []  # (axis, layer, dir_sign)
        self.active_move: dict | None = None

    def reset(self):
        self.move_queue.clear()
        self.active_move = None
        self.vertices[:] = self.initial_vertices
        idx = 0
        for gx in (-1, 0, 1):
            for gy in (-1, 0, 1):
                for gz in (-1, 0, 1):
                    self.cubies[idx]["grid"] = np.array([gx, gy, gz], dtype=np.int32)
                    idx += 1

    def enqueue_move(self, axis: int, layer: int, direction: int = 1):
        """Queues a 90-degree slice rotation: axis in {0:X, 1:Y, 2:Z}, layer in {-1, 0, 1}."""
        self.move_queue.append((axis, layer, direction))

    def scramble(self, steps: int = 16):
        last_axis = -1
        for _ in range(steps):
            axis = random.choice([a for a in (0, 1, 2) if a != last_axis])
            last_axis = axis
            layer = random.choice((-1, 0, 1))
            direction = random.choice((-1, 1))
            self.enqueue_move(axis, layer, direction)

    def update(self, dt: float, duration: float = 0.22):
        """Advances active slice rotation smoothly with ease-out cubic interpolation."""
        if self.active_move is None and self.move_queue:
            axis, layer, direction = self.move_queue.pop(0)
            selected_cubies = [c for c in self.cubies if int(c["grid"][axis]) == layer]
            # Snapshot exact starting vertices for selected slice
            snapshots = [
                self.vertices[c["v_start"] : c["v_end"]].copy() for c in selected_cubies
            ]
            self.active_move = {
                "axis": axis,
                "layer": layer,
                "dir": direction,
                "elapsed": 0.0,
                "duration": duration,
                "cubies": selected_cubies,
                "snapshots": snapshots,
            }

        if self.active_move is None:
            return

        m = self.active_move
        m["elapsed"] += dt
        raw_t = min(1.0, m["elapsed"] / m["duration"])
        # Smooth ease-out cubic curve
        eased_t = 1.0 - (1.0 - raw_t) ** 3
        angle = eased_t * (math.pi * 0.5) * m["dir"]
        rot = rotation_matrix(m["axis"], angle)

        for cubie, snap in zip(m["cubies"], m["snapshots"]):
            self.vertices[cubie["v_start"] : cubie["v_end"]] = snap @ rot.T

        if raw_t >= 1.0:
            # Snap grid coordinates to exact integers (-1, 0, +1) after 90-deg turn
            snap_rot = rotation_matrix(m["axis"], (math.pi * 0.5) * m["dir"])
            for cubie in m["cubies"]:
                new_grid = np.rint(snap_rot @ cubie["grid"].astype(np.float32)).astype(
                    np.int32
                )
                cubie["grid"] = new_grid
            self.active_move = None


async def main(page: ft.Page):
    page.title = "Flet-3D — Interactive 3D Rubik's Cube"
    page.bgcolor = "#020617"
    page.padding = 0
    page.theme_mode = ft.ThemeMode.DARK

    cube = RubiksCube3D()
    camera = Camera6DOF(pos=(4.6, 3.8, -6.2), yaw=-0.62, pitch=-0.46)
    engine = VectorizedEngine3D(quantize_step=2, specular_power=28.0)

    reverse_turn = False
    status_text = ft.Text(
        "Click any sticker to rotate that slice • Drag to orbit • Keys: U D L R F B (Shift = Reverse)",
        size=12,
        color="#38bdf8",
        weight=ft.FontWeight.W_600,
    )
    stats_text = ft.Text(size=11, color=ft.Colors.WHITE_70, font_family="monospace")

    def on_pick_sticker(hit: dict | None):
        if hit is None:
            return
        face_idx = hit["face_index"]
        cubie_idx, _ = cube.face_to_cubie[face_idx]
        cubie = cube.cubies[cubie_idx]

        # Determine dominant world normal of clicked triangle to identify which face was clicked
        tri = cube.vertices[cube.faces[face_idx]]
        normal = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        axis = int(np.argmax(np.abs(normal)))
        layer = int(cubie["grid"][axis])
        sign = 1 if normal[axis] > 0 else -1
        direction = (-1 if reverse_turn else 1) * sign

        axis_names = ["X (Left/Right)", "Y (Up/Down)", "Z (Front/Back)"]
        status_text.value = f"Picked Cubie {tuple(cubie['grid'].tolist())} • Rotating {axis_names[axis]} Layer {layer:+d}"
        cube.enqueue_move(axis=axis, layer=layer, direction=direction)

    viewport = Viewport3D(
        cube.vertices,
        cube.faces,
        cube.colors,
        camera=camera,
        engine=engine,
        on_pick=on_pick_sticker,
        enable_inertia=True,
        auto_render=False,
    )

    # Standard Rubik's notation keyboard shortcuts (U, D, L, R, F, B)
    MOVE_MAP = {
        "U": (1, 1, 1),  # Up (+Y)
        "D": (1, -1, -1),  # Down (-Y)
        "R": (0, 1, 1),  # Right (+X)
        "L": (0, -1, -1),  # Left (-X)
        "F": (2, -1, -1),  # Front (-Z)
        "B": (2, 1, 1),  # Back (+Z)
    }

    def on_key_down(e: ft.KeyboardEvent):
        k = e.key.upper()
        if k in MOVE_MAP:
            axis, layer, base_dir = MOVE_MAP[k]
            d = -base_dir if (e.shift or reverse_turn) else base_dir
            cube.enqueue_move(axis, layer, d)
        elif k == "1":
            engine.show_wireframe = not engine.show_wireframe

    page.on_keyboard_event = on_key_down

    def toggle_reverse(e):
        nonlocal reverse_turn
        reverse_turn = bool(e.control.value)

    toolbar = ft.Container(
        left=16,
        top=14,
        bgcolor="#CC0f172a",
        padding=12,
        border_radius=12,
        border=ft.Border.all(1, "#334155"),
        content=ft.Column(
            spacing=8,
            tight=True,
            controls=[
                ft.Row(
                    spacing=8,
                    wrap=True,
                    controls=[
                        ft.Text(
                            "3D Rubik's Cube",
                            size=16,
                            weight=ft.FontWeight.BOLD,
                            color=ft.Colors.WHITE,
                        ),
                        ft.FilledButton(
                            "Scramble",
                            icon=ft.Icons.SHUFFLE,
                            on_click=lambda _: cube.scramble(18),
                        ),
                        ft.OutlinedButton(
                            "Reset",
                            icon=ft.Icons.REFRESH,
                            on_click=lambda _: cube.reset(),
                        ),
                        ft.Switch(
                            label="Counter-Clockwise (CCW)",
                            value=False,
                            on_change=toggle_reverse,
                        ),
                    ],
                ),
                ft.Row(
                    spacing=6,
                    controls=[
                        ft.OutlinedButton(
                            f"{face}'" if reverse_turn else face,
                            width=46,
                            on_click=lambda _, ax=ax, ly=ly, bd=bd: cube.enqueue_move(
                                ax, ly, -bd if reverse_turn else bd
                            ),
                        )
                        for face, (ax, ly, bd) in MOVE_MAP.items()
                    ],
                ),
                status_text,
                stats_text,
            ],
        ),
    )

    page.add(ft.Stack(expand=True, controls=[viewport, toolbar]))

    last_t = time.perf_counter()
    while True:
        now = time.perf_counter()
        dt = min(0.05, now - last_t)
        last_t = now

        cube.update(dt)
        st = viewport.render_frame(dt=dt)
        stats_text.value = (
            f"Cubies: 27 | Visible Tris: {st.visible_tris}/{st.total_tris} | "
            f"Batched Draw Calls: {st.draw_calls} | Queue: {len(cube.move_queue)}"
        )
        page.update()
        await asyncio.sleep(1 / 60)


if __name__ == "__main__":
    ft.run(main)
