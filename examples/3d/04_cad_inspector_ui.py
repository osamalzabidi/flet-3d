#!/usr/bin/python3
# -*- coding: utf-8 -*-

import asyncio

import flet as ft
import flet.canvas as cv
import numpy as np
from flet_3d import (
    Camera6DOF,
    VectorizedEngine,
    build_demo_scene,
    load_obj_with_progress,
)


async def main(page: ft.Page):
    page.title = "Flet3D - CAD & Mesh Inspector"
    page.bgcolor = "#020617"
    page.padding = 0

    vertices, faces, colors, object_ids = build_demo_scene()
    camera = Camera6DOF()
    engine = VectorizedEngine()
    keys = set()
    max_tris_budget = 25_000

    canvas = cv.Canvas(expand=True)
    stats_text = ft.Text(size=12, font_family="monospace", color=ft.Colors.WHITE_70)

    def on_fov_change(e):
        engine.fov = float(e.control.value)

    def on_quantize_change(e):
        engine.quantize_step = int(e.control.value)

    def on_budget_change(e):
        nonlocal max_tris_budget
        max_tris_budget = int(e.control.value)

    async def load_model(_):
        nonlocal vertices, faces, colors, object_ids
        files = await ft.FilePicker().pick_files(allowed_extensions=["obj"])
        if files and files[0].path:
            progress = {"value": 0.0, "status": ""}
            vertices, faces, colors, object_ids, _ = await asyncio.to_thread(
                load_obj_with_progress,
                files[0].path,
                progress,
                max_tris=max_tris_budget,
            )
            camera.pos = np.array([0.0, 1.5, -6.5], dtype=np.float32)

    sidebar = ft.Container(
        width=270,
        bgcolor="#0f172a",
        padding=16,
        border=ft.Border.only(right=ft.BorderSide(1, "#334155")),
        content=ft.Column(
            spacing=14,
            controls=[
                ft.Text(
                    "Flet3D Inspector",
                    size=18,
                    weight=ft.FontWeight.BOLD,
                    color=ft.Colors.WHITE,
                ),
                ft.FilledButton(
                    "Import .OBJ / .MTL",
                    icon=ft.Icons.UPLOAD_FILE,
                    on_click=load_model,
                    width=238,
                ),
                ft.Divider(color="#334155"),
                ft.Text(
                    "Render Modes", weight=ft.FontWeight.W_600, color=ft.Colors.WHITE_70
                ),
                ft.Switch(
                    label="Solid Shading",
                    value=True,
                    on_change=lambda e: setattr(engine, "show_solid", e.control.value),
                ),
                ft.Switch(
                    label="Wireframe Overlay",
                    value=False,
                    on_change=lambda e: setattr(
                        engine, "show_wireframe", e.control.value
                    ),
                ),
                ft.Switch(
                    label="Face Normals",
                    value=False,
                    on_change=lambda e: setattr(
                        engine, "show_normals", e.control.value
                    ),
                ),
                ft.Divider(color="#334155"),
                ft.Text("Camera FOV", size=12, color=ft.Colors.WHITE_70),
                ft.Slider(
                    min=300,
                    max=1100,
                    value=620,
                    divisions=16,
                    label="{value}",
                    on_change=on_fov_change,
                ),
                ft.Text("Batch Quantization Step", size=12, color=ft.Colors.WHITE_70),
                ft.Slider(
                    min=1,
                    max=16,
                    value=4,
                    divisions=15,
                    label="{value}",
                    on_change=on_quantize_change,
                ),
                ft.Text("Max Triangle Budget", size=12, color=ft.Colors.WHITE_70),
                ft.Slider(
                    min=5000,
                    max=60000,
                    value=25000,
                    divisions=11,
                    label="{value}",
                    on_change=on_budget_change,
                ),
                ft.Divider(color="#334155"),
                stats_text,
            ],
        ),
    )

    page.on_keyboard_event = lambda e: keys.add(e.key.upper())
    page.on_key_up = lambda e: keys.discard(e.key.upper())

    def on_pan(e: ft.DragUpdateEvent):
        camera.yaw += e.local_delta.x * 0.004
        camera.pitch = max(-1.5, min(1.5, camera.pitch - e.local_delta.y * 0.004))

    page.add(
        ft.Row(
            spacing=0,
            expand=True,
            controls=[
                sidebar,
                ft.GestureDetector(content=canvas, on_pan_update=on_pan, expand=True),
            ],
        )
    )

    while True:
        engine.width = max(100, (page.width or 1100) - 270)
        engine.height = page.height or 680
        camera.update_movement(keys, 1 / 60)
        canvas.shapes, st = engine.render(vertices, faces, colors, camera)
        stats_text.value = (
            f"Total Tris: {st.total_tris:,}\n"
            f"Visible Tris: {st.visible_tris:,}\n"
            f"Batched Calls: {st.draw_calls}"
        )
        page.update()
        await asyncio.sleep(1 / 60)


if __name__ == "__main__":
    ft.run(main)
