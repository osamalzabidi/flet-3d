#!/usr/bin/python3
# -*- coding: utf-8 -*-

import asyncio
import math
import time

import flet as ft
import numpy as np
from flet_3d import Viewport2D


async def main(page: ft.Page):
    page.title = "Flet2D - 2,000 Vectorized Particles Benchmark"
    page.bgcolor = "#020617"
    page.padding = 0

    num_particles = 2000
    rng = np.random.default_rng(42)

    # Particle state arrays (N, 2)
    pos = np.zeros((num_particles, 2), dtype=np.float32)
    pos[:, 1] = -220.0
    angles = rng.uniform(0, 2 * math.pi, num_particles).astype(np.float32)
    speeds = rng.uniform(180.0, 560.0, num_particles).astype(np.float32)
    spread = rng.uniform(math.pi * 0.35, math.pi * 0.65, num_particles).astype(
        np.float32
    )
    vel = np.column_stack([np.cos(spread) * speeds, np.sin(spread) * speeds]).astype(
        np.float32
    )
    spin = rng.uniform(-6.0, 6.0, num_particles).astype(np.float32)
    radii = rng.uniform(5.0, 11.0, num_particles).astype(np.float32)

    # Quantized palette colors so batching groups them into ~6 draw calls!
    palette = np.array([23, 23, 23, 23, 23, 0], dtype=np.float32)
    colors = palette[rng.integers(0, len(palette), num_particles)]
    z_layers = np.arange(num_particles, dtype=np.int32)

    # Pre-build triangle index buffer: (N, 3)
    faces = np.arange(num_particles * 3, dtype=np.int32).reshape(num_particles, 3)
    vertices = np.zeros((num_particles * 3, 2), dtype=np.float32)

    viewport = Viewport2D(vertices, faces, colors, z_layers)
    viewport.engine.show_grid = False
    hud = ft.Text(color=ft.Colors.WHITE_70, size=12, font_family="monospace")

    page.add(
        ft.Stack(
            expand=True,
            controls=[
                viewport,
                ft.Container(
                    left=16,
                    top=12,
                    bgcolor="#990f172a",
                    padding=8,
                    border_radius=8,
                    content=hud,
                ),
            ],
        )
    )

    last_time = time.perf_counter()
    while True:
        now = time.perf_counter()
        dt = min(0.05, now - last_time)
        last_time = now

        # Vectorized physics integration across all 2,000 particles simultaneously
        vel[:, 1] -= 620.0 * dt
        pos += vel * dt
        angles += spin * dt

        # Respawn particles that fall below y = -320
        dead = pos[:, 1] < -320.0
        if np.any(dead):
            count = int(np.sum(dead))
            pos[dead] = [0.0, -240.0]
            new_angles = rng.uniform(math.pi * 0.34, math.pi * 0.66, count).astype(
                np.float32
            )
            new_speeds = rng.uniform(220.0, 580.0, count).astype(np.float32)
            vel[dead, 0] = np.cos(new_angles) * new_speeds
            vel[dead, 1] = np.sin(new_angles) * new_speeds

        # Vectorized equilateral triangle vertex generation
        a0 = angles
        a1 = angles + (2.0 * math.pi / 3.0)
        a2 = angles + (4.0 * math.pi / 3.0)

        vertices[0::3, 0] = pos[:, 0] + np.cos(a0) * radii
        vertices[0::3, 1] = pos[:, 1] + np.sin(a0) * radii
        vertices[1::3, 0] = pos[:, 0] + np.cos(a1) * radii
        vertices[1::3, 1] = pos[:, 1] + np.sin(a1) * radii
        vertices[2::3, 0] = pos[:, 0] + np.cos(a2) * radii
        vertices[2::3, 1] = pos[:, 1] + np.sin(a2) * radii

        viewport.engine.width = page.width or 960
        viewport.engine.height = page.height or 680
        st = viewport.render_frame()

        hud.value = (
            f"Particles: {num_particles:,} | Visible Tris: {st.visible_tris:,} | "
            f"Batched Draw Calls: {st.draw_calls}"
        )
        page.update()
        await asyncio.sleep(1 / 60)


if __name__ == "__main__":
    ft.run(main)
