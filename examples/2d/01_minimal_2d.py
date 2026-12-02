#!/usr/bin/python3
# -*- coding: utf-8 -*-

import asyncio
import time

import flet as ft
from flet_3d import Viewport2D

from builder import build_demo_scene_2d


async def main(page: ft.Page):
    page.title = "Flet2D - Vectorized 2D Engine"
    page.bgcolor = "#020617"
    page.padding = 0

    vertices, faces, colors, z_layers, object_ids = build_demo_scene_2d()
    selected_obj_id: int | None = None
    keys: set[str] = set()

    hud = ft.Text(color=ft.Colors.WHITE_70, size=12, font_family="monospace")

    def on_pick(hit: dict | None):
        nonlocal selected_obj_id
        selected_obj_id = int(object_ids[hit["face_index"]]) if hit else None

    viewport = Viewport2D(vertices, faces, colors, z_layers, on_pick=on_pick)

    def on_key_down(e: ft.KeyboardEvent):
        k = e.key.upper() if len(e.key) == 1 else e.key
        keys.add(k)
        if k == "1":
            viewport.engine.show_wireframe = not viewport.engine.show_wireframe
        elif k == "2":
            viewport.engine.show_solid = not viewport.engine.show_solid
        elif k == "3":
            viewport.engine.show_grid = not viewport.engine.show_grid

    page.on_keyboard_event = on_key_down
    page.on_key_up = lambda e: keys.discard(e.key.upper() if len(e.key) == 1 else e.key)

    page.add(
        ft.Stack(
            expand=True,
            controls=[
                viewport,
                ft.Container(
                    left=16,
                    top=12,
                    bgcolor="#990f172a",
                    padding=10,
                    border_radius=8,
                    border=ft.Border.all(1, "#334155"),
                    content=hud,
                ),
            ],
        )
    )

    last_time = time.perf_counter()
    while True:
        now = time.perf_counter()
        dt = min(0.1, now - last_time)
        last_time = now

        viewport.engine.width = page.width or 960
        viewport.engine.height = page.height or 680
        viewport.camera.update_movement(keys, dt)

        render_colors = colors
        if selected_obj_id is not None:
            render_colors = colors.copy()
            render_colors[object_ids == selected_obj_id] = [250, 204, 21]

        st = viewport.render_frame(render_colors)
        hud.value = (
            f"Pos: ({viewport.camera.pos[0]:.0f}, {viewport.camera.pos[1]:.0f}) | "
            f"Zoom: {viewport.camera.zoom:.2f}x | Tris: {st.visible_tris}/{st.total_tris} | "
            f"Draw Calls: {st.draw_calls} | Selected: {selected_obj_id}\n"
            f"Drag: Pan | Scroll: Zoom | WASD: Move | Q/E: Rotate | Click: Pick | [1] Wire [2] Solid [3] Grid"
        )
        page.update()
        await asyncio.sleep(1 / 60)


if __name__ == "__main__":
    ft.run(main)
