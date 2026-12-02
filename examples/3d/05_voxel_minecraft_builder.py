#!/usr/bin/python3
# -*- coding: utf-8 -*-

import asyncio

import flet as ft
import flet.canvas as cv
import numpy as np
from flet_3d import Camera6DOF, VectorizedEngine


class VoxelWorld:
    def __init__(self):
        self.blocks: dict[tuple[int, int, int], tuple[int, int, int]] = {}
        # Build a 5x5 starter platform
        for x in range(-2, 3):
            for z in range(-2, 3):
                self.blocks[(x, 0, z)] = (51, 65, 85)
        self.blocks[(0, 1, 0)] = (56, 189, 248)

    def rebuild_mesh(self):
        verts, faces, colors, block_keys = [], [], [], []
        box_f = [
            (0, 2, 1),
            (0, 3, 2),
            (1, 6, 5),
            (1, 2, 6),
            (5, 7, 4),
            (5, 6, 7),
            (4, 3, 0),
            (4, 7, 3),
            (3, 6, 2),
            (3, 7, 6),
            (4, 1, 5),
            (4, 0, 1),
        ]
        for idx, ((bx, by, bz), col) in enumerate(self.blocks.items()):
            base = idx * 8
            verts.extend(
                [
                    (bx - 0.5, by - 0.5, bz - 0.5),
                    (bx + 0.5, by - 0.5, bz - 0.5),
                    (bx + 0.5, by + 0.5, bz - 0.5),
                    (bx - 0.5, by + 0.5, bz - 0.5),
                    (bx - 0.5, by - 0.5, bz + 0.5),
                    (bx + 0.5, by - 0.5, bz + 0.5),
                    (bx + 0.5, by + 0.5, bz + 0.5),
                    (bx - 0.5, by + 0.5, bz + 0.5),
                ]
            )
            faces.extend([(a + base, b + base, c + base) for a, b, c in box_f])
            colors.extend([col] * 12)
            block_keys.extend([(bx, by, bz)] * 12)

        return (
            np.array(verts, dtype=np.float32),
            np.array(faces, dtype=np.int32),
            np.array(colors, dtype=np.float32),
            block_keys,
        )


async def main(page: ft.Page):
    page.title = "Flet3D - Interactive Voxel Builder"
    page.bgcolor = "#020617"
    page.padding = 0

    world = VoxelWorld()
    vertices, faces, colors, block_keys = world.rebuild_mesh()

    camera = Camera6DOF(pos=(0.0, 4.0, -7.0), pitch=-0.45)
    engine = VectorizedEngine()
    keys = set()
    active_color = (244, 114, 182)
    canvas = cv.Canvas(expand=True)

    page.on_keyboard_event = lambda e: keys.add(e.key.upper())
    page.on_key_up = lambda e: keys.discard(e.key.upper())

    def on_pan(e: ft.DragUpdateEvent):
        camera.yaw += e.local_delta.x * 0.004
        camera.pitch = max(-1.5, min(1.5, camera.pitch - e.local_delta.y * 0.004))

    def on_tap_up(e: ft.TapEvent):
        nonlocal vertices, faces, colors, block_keys
        hit = engine.pick(
            e.local_position.x, e.local_position.y, vertices, faces, camera
        )
        if hit is None:
            return

        bx, by, bz = block_keys[hit["face_index"]]
        wp = hit["world_point"]

        # Determine which cube face was clicked from hit offset relative to block center
        local_hit = wp - np.array([bx, by, bz], dtype=np.float32)
        axis = int(np.argmax(np.abs(local_hit)))
        step = 1 if local_hit[axis] > 0 else -1

        new_pos = [bx, by, bz]
        new_pos[axis] += step
        world.blocks[tuple(new_pos)] = active_color
        vertices, faces, colors, block_keys = world.rebuild_mesh()

    page.add(
        ft.Stack(
            expand=True,
            controls=[
                ft.GestureDetector(
                    content=canvas,
                    on_pan_update=on_pan,
                    on_tap_up=on_tap_up,
                    expand=True,
                ),
                ft.Container(
                    left=16,
                    top=12,
                    bgcolor="#990f172a",
                    padding=8,
                    border_radius=8,
                    content=ft.Text(
                        "Click any block face to place a new cube | WASD + Drag to fly",
                        color=ft.Colors.WHITE_70,
                    ),
                ),
            ],
        )
    )

    while True:
        engine.width, engine.height = page.width or 900, page.height or 650
        camera.update_movement(keys, 1 / 60)
        canvas.shapes, _ = engine.render(vertices, faces, colors, camera)
        page.update()
        await asyncio.sleep(1 / 60)


if __name__ == "__main__":
    ft.run(main)
