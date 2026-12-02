#!/usr/bin/python3
# -*- coding: utf-8 -*-

import asyncio
import math

import flet as ft
import flet.canvas as cv
import numpy as np
from flet_3d import Camera6DOF, VectorizedEngine


def generate_terrain(grid_size=60, scale=0.35):
    """Generates a triangulated 3D heightmap mesh with elevation colors."""
    xs = np.linspace(
        -grid_size * scale * 0.5, grid_size * scale * 0.5, grid_size, dtype=np.float32
    )
    zs = np.linspace(
        -grid_size * scale * 0.5, grid_size * scale * 0.5, grid_size, dtype=np.float32
    )
    gx, gz = np.meshgrid(xs, zs)

    # Multi-octave procedural waves
    gy = (
        np.sin(gx * 0.45) * np.cos(gz * 0.45) * 1.8
        + np.sin(gx * 1.1 + gz * 0.8) * 0.6
        + np.cos(np.sqrt(gx**2 + gz**2) * 0.7) * 0.9
    ).astype(np.float32)

    vertices = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    # Build grid quad indices -> 2 triangles per cell
    idx = np.arange(grid_size * grid_size, dtype=np.int32).reshape(grid_size, grid_size)
    v00 = idx[:-1, :-1].ravel()
    v10 = idx[:-1, 1:].ravel()
    v01 = idx[1:, :-1].ravel()
    v11 = idx[1:, 1:].ravel()

    tri1 = np.column_stack([v00, v01, v10])
    tri2 = np.column_stack([v10, v01, v11])
    faces = np.vstack([tri1, tri2])

    # Color each triangle by its average Y elevation
    avg_y = vertices[faces][:, :, 1].mean(axis=1)
    colors = np.zeros((len(faces), 3), dtype=np.float32)
    colors[avg_y < -0.6] = [30, 64, 175]  # Deep water
    colors[(avg_y >= -0.6) & (avg_y < -0.2)] = [234, 179, 8]  # Sand
    colors[(avg_y >= -0.2) & (avg_y < 1.1)] = [34, 197, 94]  # Grass
    colors[avg_y >= 1.1] = [248, 250, 252]  # Snow peaks

    return vertices, faces, colors


async def main(page: ft.Page):
    page.title = "Flet3D - Procedural Terrain"
    page.bgcolor = "#020617"
    page.padding = 0

    vertices, faces, colors = generate_terrain(grid_size=70, scale=0.32)
    camera = Camera6DOF(pos=(0.0, 5.5, -12.0), pitch=-0.35)
    engine = VectorizedEngine(quantize_step=4)
    keys = set()
    canvas = cv.Canvas(expand=True)

    page.on_keyboard_event = lambda e: keys.add(e.key.upper())
    page.on_key_up = lambda e: keys.discard(e.key.upper())

    def on_pan(e: ft.DragUpdateEvent):
        camera.yaw += e.local_delta.x * 0.004
        camera.pitch = max(-1.5, min(1.5, camera.pitch - e.local_delta.y * 0.004))

    page.add(ft.GestureDetector(content=canvas, on_pan_update=on_pan, expand=True))

    while True:
        engine.width, engine.height = page.width or 900, page.height or 650
        camera.update_movement(keys, 1 / 60)
        canvas.shapes, _ = engine.render(vertices, faces, colors, camera)
        page.update()
        await asyncio.sleep(1 / 60)


if __name__ == "__main__":
    ft.run(main)
