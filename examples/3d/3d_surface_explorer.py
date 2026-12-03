#!/usr/bin/python3
# -*- coding: utf-8 -*-

import asyncio
import math
import time

import flet as ft
import numpy as np

from flet_3d import (
    Camera6DOF,
    SceneBuilder3D,
    VectorizedEngine3D,
    Viewport3D,
    hex_to_rgb,
)


class DynamicSurfaceMesh:
    """Generates and animates a 3D mathematical terrain with live elevation heatmap coloring."""

    def __init__(self, grid_n: int = 38, span: float = 9.0):
        self.grid_n = grid_n
        self.span = span
        self.mode = "Ripple"
        self.amplitude = 1.35

        lin = np.linspace(-span * 0.5, span * 0.5, grid_n, dtype=np.float32)
        self.gx, self.gz = np.meshgrid(lin, lin)
        self.dist_r = np.sqrt(self.gx**2 + self.gz**2)

        # Precompute triangle index buffer: (grid_n - 1)^2 * 2 triangles
        idx = np.arange(grid_n * grid_n, dtype=np.int32).reshape(grid_n, grid_n)
        v00 = idx[:-1, :-1].ravel()
        v10 = idx[:-1, 1:].ravel()
        v01 = idx[1:, :-1].ravel()
        v11 = idx[1:, 1:].ravel()

        tri1 = np.column_stack([v00, v01, v10])
        tri2 = np.column_stack([v10, v01, v11])
        self.faces = np.vstack([tri1, tri2])

        self.vertices = np.column_stack(
            [
                self.gx.ravel(),
                np.zeros(grid_n * grid_n, dtype=np.float32),
                self.gz.ravel(),
            ]
        )
        self.colors = np.zeros((len(self.faces), 3), dtype=np.float32)

        # Heatmap stops: Deep Navy -> Cyan -> Emerald -> Solar Gold
        self.stops = np.array(
            [
                hex_to_rgb("#1d4ed8"),
                hex_to_rgb("#38bdf8"),
                hex_to_rgb("#4ade80"),
                hex_to_rgb("#facc15"),
            ],
            dtype=np.float32,
        )

        # Append a 3D beacon octahedron at the end of the vertex/face buffers for raycast pinning
        sb = SceneBuilder3D()
        sb.add_octahedron(0.0, 0.0, 0.0, r=0.28, color=hex_to_rgb("#f43f5e"))
        bv, bf, bc = sb.build()

        self.surface_vert_count = len(self.vertices)
        self.surface_face_count = len(self.faces)
        self.beacon_base_verts = bv

        self.vertices = np.vstack(
            [self.vertices, bv + np.array([0.0, -50.0, 0.0], dtype=np.float32)]
        )
        self.faces = np.vstack([self.faces, bf + self.surface_vert_count])
        self.colors = np.vstack([self.colors, bc])

        self.pinned_grid_idx: int | None = None
        self.update_wave(0.0)

    def update_wave(self, t: float):
        x, z, r = self.gx, self.gz, self.dist_r
        amp = self.amplitude

        if self.mode == "Ripple":
            y = np.sin(r * 1.6 - t * 3.2) * np.exp(-r * 0.14) * amp * 1.4
        elif self.mode == "Interference":
            d1 = np.sqrt((x + 2.2) ** 2 + (z + 1.5) ** 2)
            d2 = np.sqrt((x - 2.2) ** 2 + (z - 1.5) ** 2)
            y = (np.sin(d1 * 2.1 - t * 3.5) + np.cos(d2 * 2.1 - t * 3.0)) * 0.55 * amp
        else:  # Gaussian Peaks
            y = (
                np.exp(
                    -((x - math.cos(t) * 2.0) ** 2 + (z - math.sin(t) * 2.0) ** 2)
                    * 0.35
                )
                * 2.1
                - np.exp(
                    -((x + math.cos(t) * 2.0) ** 2 + (z + math.sin(t) * 2.0) ** 2)
                    * 0.35
                )
                * 1.4
            ) * amp

        # Mutate surface Y coordinates in-place (zero array reallocation)
        self.vertices[: self.surface_vert_count, 1] = y.ravel()

        # Vectorized 4-stop elevation heatmap coloring per triangle
        surf_faces = self.faces[: self.surface_face_count]
        avg_y = self.vertices[surf_faces][:, :, 1].mean(axis=1)
        norm_h = np.clip((avg_y + amp * 1.2) / max(0.2, amp * 2.4), 0.0, 0.999)

        scaled = norm_h * (len(self.stops) - 1)
        idx0 = scaled.astype(np.int32)
        frac = (scaled - idx0)[:, None]
        self.colors[: self.surface_face_count] = (
            self.stops[idx0] * (1.0 - frac) + self.stops[idx0 + 1] * frac
        )

        # Keep pinned 3D beacon locked onto the selected surface vertex as the wave moves
        if self.pinned_grid_idx is not None:
            anchor = self.vertices[self.pinned_grid_idx].copy()
            anchor[1] += 0.35 + math.sin(t * 6.0) * 0.08
            self.vertices[self.surface_vert_count :] = self.beacon_base_verts + anchor


async def main(page: ft.Page):
    page.title = "Flet-3D — Dynamic 3D Surface & Raycast Telemetry"
    page.bgcolor = "#020617"
    page.padding = 0
    page.theme_mode = ft.ThemeMode.DARK

    surface = DynamicSurfaceMesh(grid_n=36, span=9.2)
    camera = Camera6DOF(pos=(0.0, 5.2, -9.8), yaw=0.0, pitch=-0.46)
    engine = VectorizedEngine3D(quantize_step=6, specular_power=24.0)

    keys: set[str] = set()
    paused = False
    sim_time = 0.0

    telemetry_text = ft.Text(
        "Click any point on the 3D surface to pin a telemetry probe",
        size=12,
        color="#38bdf8",
        weight=ft.FontWeight.W_600,
    )
    stats_text = ft.Text(size=11, color=ft.Colors.WHITE_70, font_family="monospace")

    def on_pick_surface(hit: dict | None):
        if hit is None:
            return
        face_idx = hit["face_index"]
        if face_idx < surface.surface_face_count:
            # Snap beacon to the first vertex of the clicked triangle
            vert_idx = int(surface.faces[face_idx, 0])
            surface.pinned_grid_idx = vert_idx
            pt = surface.vertices[vert_idx]
            telemetry_text.value = f"Pinned Probe @ X: {pt[0]:+.2f}m | Z: {pt[2]:+.2f}m | Elevation Y: {pt[1]:+.2f}m"

    viewport = Viewport3D(
        surface.vertices,
        surface.faces,
        surface.colors,
        camera=camera,
        engine=engine,
        on_pick=on_pick_surface,
        auto_render=False,
    )

    def set_wave_mode(e):
        surface.mode = list(e.control.selected)[0]

    def on_amp_change(e):
        surface.amplitude = float(e.control.value)

    def toggle_pause(e):
        nonlocal paused
        paused = not paused
        pause_btn.icon = ft.Icons.PLAY_ARROW if paused else ft.Icons.PAUSE
        pause_btn.content = "Resume" if paused else "Pause"

    pause_btn = ft.FilledButton("Pause", icon=ft.Icons.PAUSE, on_click=toggle_pause)

    def on_key_down(e: ft.KeyboardEvent):
        k = e.key.upper() if len(e.key) == 1 else e.key
        keys.add(k)
        if k == "1":
            engine.show_wireframe = not engine.show_wireframe
        elif k == "2":
            engine.show_solid = not engine.show_solid
        elif k == "3":
            engine.show_normals = not engine.show_normals

    page.on_keyboard_event = on_key_down
    page.on_key_up = lambda e: keys.discard(e.key.upper() if len(e.key) == 1 else e.key)

    controls_panel = ft.Container(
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
                    spacing=10,
                    controls=[
                        ft.Text(
                            "3D Wave Telemetry",
                            size=15,
                            weight=ft.FontWeight.BOLD,
                            color=ft.Colors.WHITE,
                        ),
                        ft.SegmentedButton(
                            selected=["Ripple"],
                            on_change=set_wave_mode,
                            segments=[
                                ft.Segment(value="Ripple", label=ft.Text("Ripple")),
                                ft.Segment(
                                    value="Interference", label=ft.Text("Interference")
                                ),
                                ft.Segment(value="Peaks", label=ft.Text("Peaks")),
                            ],
                        ),
                        pause_btn,
                    ],
                ),
                ft.Row(
                    spacing=12,
                    controls=[
                        ft.Text("Amplitude", size=12, color=ft.Colors.WHITE_70),
                        ft.Slider(
                            min=0.2,
                            max=2.4,
                            value=1.35,
                            width=150,
                            on_change=on_amp_change,
                        ),
                        ft.Switch(
                            label="Wireframe",
                            value=False,
                            on_change=lambda e: setattr(
                                engine, "show_wireframe", e.control.value
                            ),
                        ),
                        ft.Switch(
                            label="Normals",
                            value=False,
                            on_change=lambda e: setattr(
                                engine, "show_normals", e.control.value
                            ),
                        ),
                    ],
                ),
                telemetry_text,
                stats_text,
            ],
        ),
    )

    page.add(ft.Stack(expand=True, controls=[viewport, controls_panel]))

    last_t = time.perf_counter()
    while True:
        now = time.perf_counter()
        dt = min(0.05, now - last_t)
        last_t = now

        if not paused:
            sim_time += dt

        camera.update_movement(keys, dt)
        surface.update_wave(sim_time)

        st = viewport.render_frame(dt=dt)
        if surface.pinned_grid_idx is not None:
            pt = surface.vertices[surface.pinned_grid_idx]
            telemetry_text.value = f"Pinned Probe @ X: {pt[0]:+.2f}m | Z: {pt[2]:+.2f}m | Elevation Y: {pt[1]:+.2f}m"

        stats_text.value = (
            f"Tris: {st.visible_tris:,}/{st.total_tris:,} | Draw Calls: {st.draw_calls} | "
            f"Drag: Orbit (Inertia) | WASD+QE: Fly | [1] Wire [2] Solid [3] Normals"
        )
        page.update()
        await asyncio.sleep(1 / 60)


if __name__ == "__main__":
    ft.run(main)
