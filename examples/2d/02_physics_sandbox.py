#!/usr/bin/python3
# -*- coding: utf-8 -*-

import asyncio
import time

import flet as ft
import numpy as np
from flet_3d import SceneBuilder2D, Viewport2D
from flet_3d.physics import PhysicsWorld2D
from flet_3d.svg_loader import load_svg


def create_physics_arena():
    builder = SceneBuilder2D()
    # Static floor & side bumpers (obj_id = 0)
    builder.add_rect(0.0, -315.0, 940.0, 30.0, (51, 65, 85), z_layer=0, obj_id=0)
    builder.add_rect(-475.0, 0.0, 20.0, 660.0, (30, 41, 59), z_layer=0, obj_id=0)
    builder.add_rect(475.0, 0.0, 20.0, 660.0, (30, 41, 59), z_layer=0, obj_id=0)

    # Dynamic falling polygons (obj_id = 1..5)
    builder.add_polygon(
        -140.0, 210.0, 42.0, sides=6, color=(56, 189, 248), z_layer=1, obj_id=1
    )
    builder.add_polygon(
        -40.0, 270.0, 36.0, sides=32, color=(244, 114, 182), z_layer=2, obj_id=2
    )
    builder.add_rect(60.0, 190.0, 75.0, 75.0, (74, 222, 128), z_layer=3, obj_id=3)
    builder.add_polygon(
        160.0, 250.0, 46.0, sides=5, color=(250, 204, 21), z_layer=4, obj_id=4
    )
    builder.add_polygon(
        0.0, 120.0, 38.0, sides=3, color=(168, 85, 247), z_layer=5, obj_id=5
    )
    return builder.build()


async def main(page: ft.Page):
    page.title = "Flet2D - Rigid-Body Physics & SVG Drop Sandbox"
    page.bgcolor = "#020617"
    page.padding = 0

    vertices, faces, colors, z_layers, object_ids = create_physics_arena()
    bounds = (-465.0, 465.0, -300.0, 340.0)
    physics = PhysicsWorld2D.from_buffers(
        vertices, faces, object_ids, static_ids={0}, bounds=bounds
    )

    hud = ft.Text(color=ft.Colors.WHITE_70, size=12, font_family="monospace")

    def on_pick(hit: dict | None):
        if hit is None:
            return
        oid = int(object_ids[hit["face_index"]])
        if oid != 0:
            physics.apply_impulse(
                oid,
                impulse=(float(np.random.uniform(-280, 280)), 720.0),
                spin=float(np.random.uniform(-6.0, 6.0)),
            )

    viewport = Viewport2D(vertices, faces, colors, z_layers, on_pick=on_pick)
    viewport.engine.show_grid = True

    def reset_arena(_=None):
        nonlocal vertices, faces, colors, z_layers, object_ids, physics
        vertices, faces, colors, z_layers, object_ids = create_physics_arena()
        viewport.vertices, viewport.faces = vertices, faces
        viewport.colors, viewport.z_layers = colors, z_layers
        physics = PhysicsWorld2D.from_buffers(
            vertices, faces, object_ids, static_ids={0}, bounds=bounds
        )

    async def import_svg_to_physics(_):
        nonlocal vertices, faces, colors, z_layers, object_ids, physics
        files = await ft.FilePicker().pick_files(allowed_extensions=["svg"])
        if not files or not files[0].path:
            return

        # Build floor + imported SVG shapes
        floor_builder = SceneBuilder2D()
        floor_builder.add_rect(
            0.0, -315.0, 940.0, 30.0, (51, 65, 85), z_layer=0, obj_id=0
        )
        fv, ff, fc, fz, fids = floor_builder.build()

        sv, sf, sc, sz, sids = load_svg(files[0].path, target_size=320.0)
        sv[:, 1] += 110.0  # Spawn SVG shapes above the floor

        vertices = np.vstack([fv, sv])
        faces = np.vstack([ff, sf + len(fv)])
        colors = np.vstack([fc, sc])
        z_layers = np.concatenate([fz, sz + 1])
        object_ids = np.concatenate([fids, sids])

        viewport.vertices, viewport.faces = vertices, faces
        viewport.colors, viewport.z_layers = colors, z_layers
        physics = PhysicsWorld2D.from_buffers(
            vertices, faces, object_ids, static_ids={0}, bounds=bounds
        )

    def on_key_down(e: ft.KeyboardEvent):
        if e.key == " ":
            physics.enabled = not physics.enabled
        elif e.key.upper() == "R":
            reset_arena()

    page.on_keyboard_event = on_key_down

    page.add(
        ft.Stack(
            expand=True,
            controls=[
                viewport,
                ft.Column(
                    left=16,
                    top=12,
                    spacing=8,
                    controls=[
                        ft.Row(
                            spacing=8,
                            controls=[
                                ft.FilledButton(
                                    "Drop .SVG Shapes",
                                    icon=ft.Icons.UPLOAD_FILE,
                                    on_click=import_svg_to_physics,
                                ),
                                ft.OutlinedButton(
                                    "Reset (R)",
                                    icon=ft.Icons.REFRESH,
                                    on_click=reset_arena,
                                ),
                            ],
                        ),
                        ft.Container(
                            bgcolor="#990f172a",
                            padding=8,
                            border_radius=8,
                            border=ft.Border.all(1, "#334155"),
                            content=hud,
                        ),
                    ],
                ),
            ],
        )
    )

    last_time = time.perf_counter()
    while True:
        now = time.perf_counter()
        dt = min(0.05, now - last_time)
        last_time = now

        viewport.engine.width = page.width or 960
        viewport.engine.height = page.height or 680

        physics.step(dt, vertices)
        st = viewport.render_frame()
        hud.value = (
            f"Bodies: {len(physics.bodies)} | Tris: {st.visible_tris} | Draw Calls: {st.draw_calls} | "
            f"Physics: {'RUNNING' if physics.enabled else 'PAUSED'}\n"
            f"Click any shape to kick it upward | [Space] Pause/Resume | [R] Reset"
        )
        page.update()
        await asyncio.sleep(1 / 60)


if __name__ == "__main__":
    ft.run(main)
