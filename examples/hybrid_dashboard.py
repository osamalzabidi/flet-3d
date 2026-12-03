#!/usr/bin/python3
# -*- coding: utf-8 -*-

import asyncio
import time

import flet as ft
import numpy as np

from flet_3d import (
    Mesh3D,
    PhysicsWorld2D,
    SceneBuilder2D,
    Shape2DWidget,
    Shape3DWidget,
    Viewport2D,
    hex_to_rgb,
)


def create_physics_playground():
    """Creates a 2D physics chamber with static walls/floor and bouncing geometric bodies."""
    builder = SceneBuilder2D()
    # Static arena boundaries (obj_id = 0)
    wall_col = hex_to_rgb("#334155")
    builder.add_rect(0.0, -210.0, 560.0, 22.0, wall_col, z_layer=0, obj_id=0)  # Floor
    builder.add_rect(
        -270.0, 0.0, 20.0, 440.0, wall_col, z_layer=0, obj_id=0
    )  # Left wall
    builder.add_rect(
        270.0, 0.0, 20.0, 440.0, wall_col, z_layer=0, obj_id=0
    )  # Right wall

    # Dynamic bouncing shapes (obj_id = 1..5)
    items = [
        (-120.0, 120.0, 34.0, 6, "#38bdf8", 1),
        (-35.0, 165.0, 30.0, 28, "#f472b6", 2),
        (55.0, 110.0, 36.0, 5, "#facc15", 3),
        (135.0, 150.0, 32.0, 4, "#4ade80", 4),
        (0.0, 45.0, 28.0, 3, "#a855f7", 5),
    ]
    for cx, cy, rad, sides, hex_c, oid in items:
        builder.add_polygon(
            cx, cy, rad, sides=sides, color=hex_to_rgb(hex_c), z_layer=oid, obj_id=oid
        )

    return builder.build()


async def main(page: ft.Page):
    page.title = "Flet-3D — 2D + 3D Hybrid Dashboard"
    page.bgcolor = "#020617"
    page.padding = 16
    page.theme_mode = ft.ThemeMode.DARK

    # -----------------------------------------------------------------
    # 1. Left Column: Declarative 3D & 2D Widgets (Self-Animating)
    # -----------------------------------------------------------------
    mesh_presets = {
        "Torus": (Mesh3D.torus(color="#38bdf8"), "#38bdf8"),
        "Icosphere": (Mesh3D.icosphere(subdivisions=2, color="#f472b6"), "#f472b6"),
        "Octahedron": (Mesh3D.octahedron(radius=1.35, color="#facc15"), "#facc15"),
        "Cylinder": (Mesh3D.cylinder(color="#a855f7"), "#a855f7"),
    }

    hero_3d = Shape3DWidget(
        mesh=mesh_presets["Torus"][0],
        width=240,
        height=210,
        glow_color="#38bdf8",
        bgcolor="#0b1120",
        border_radius=14,
        on_click=lambda _: pulse_all_2d_bodies(),
    )

    def on_preset_change(e):
        choice = list(e.control.selected)[0]
        mesh, glow = mesh_presets[choice]
        hero_3d.glow_color = glow
        hero_3d.set_mesh(mesh)

    # Row of 3 interactive Shape2DWidget status badges
    badge_clicks = {"star": 0, "hexagon": 0, "diamond": 0}
    badge_status = ft.Text(
        "Tap any 2D badge or 3D preview to trigger physics", size=12, color="#94a3b8"
    )

    def on_badge_tap(kind: str, impulse_x: float):
        badge_clicks[kind] += 1
        badge_status.value = (
            f"Badge '{kind}' tapped ({badge_clicks[kind]}x) -> Launched 2D bodies!"
        )
        for body in physics.bodies:
            if not body.is_static:
                physics.apply_impulse(
                    body.obj_id,
                    impulse=(impulse_x + float(np.random.uniform(-90, 90)), 520.0),
                    spin=float(np.random.uniform(-5.0, 5.0)),
                )

    badges_row = ft.Row(
        alignment=ft.MainAxisAlignment.SPACE_AROUND,
        controls=[
            ft.Column(
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=2,
                controls=[
                    Shape2DWidget(
                        shape="star",
                        size=76,
                        color="#facc15",
                        on_click=lambda _: on_badge_tap("star", -160.0),
                    ),
                    ft.Text("Left Blast", size=11, color="#cbd5e1"),
                ],
            ),
            ft.Column(
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=2,
                controls=[
                    Shape2DWidget(
                        shape="hexagon",
                        size=76,
                        color="#38bdf8",
                        spin_speed=-1.1,
                        on_click=lambda _: on_badge_tap("hexagon", 0.0),
                    ),
                    ft.Text("Upward Pulse", size=11, color="#cbd5e1"),
                ],
            ),
            ft.Column(
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=2,
                controls=[
                    Shape2DWidget(
                        shape="diamond",
                        size=76,
                        color="#f472b6",
                        spin_speed=1.4,
                        on_click=lambda _: on_badge_tap("diamond", 160.0),
                    ),
                    ft.Text("Right Blast", size=11, color="#cbd5e1"),
                ],
            ),
        ],
    )

    left_panel = ft.Container(
        width=310,
        bgcolor="#0f172a",
        border_radius=16,
        border=ft.Border.all(1, "#1e293b"),
        padding=16,
        content=ft.Column(
            spacing=14,
            controls=[
                ft.Row(
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    controls=[
                        ft.Text(
                            "3D Asset Preview",
                            size=16,
                            weight=ft.FontWeight.BOLD,
                            color=ft.Colors.WHITE,
                        ),
                        ft.Container(
                            padding=ft.Padding.symmetric(horizontal=8, vertical=3),
                            bgcolor="#1e293b",
                            border_radius=8,
                            content=ft.Text("Shape3DWidget", size=10, color="#38bdf8"),
                        ),
                    ],
                ),
                ft.Container(alignment=ft.Alignment.CENTER, content=hero_3d),
                ft.SegmentedButton(
                    selected=["Torus"],
                    on_change=on_preset_change,
                    segments=[
                        ft.Segment(value="Torus", label=ft.Text("Torus")),
                        ft.Segment(value="Icosphere", label=ft.Text("Sphere")),
                        ft.Segment(value="Octahedron", label=ft.Text("Octa")),
                        ft.Segment(value="Cylinder", label=ft.Text("Cyl")),
                    ],
                ),
                ft.Divider(color="#1e293b"),
                ft.Row(
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    controls=[
                        ft.Text(
                            "2D Interactive Badges",
                            size=15,
                            weight=ft.FontWeight.BOLD,
                            color=ft.Colors.WHITE,
                        ),
                        ft.Container(
                            padding=ft.Padding.symmetric(horizontal=8, vertical=3),
                            bgcolor="#1e293b",
                            border_radius=8,
                            content=ft.Text("Shape2DWidget", size=10, color="#facc15"),
                        ),
                    ],
                ),
                badges_row,
                badge_status,
            ],
        ),
    )

    # -----------------------------------------------------------------
    # 2. Right Panel: Live 2D Rigid-Body Physics Arena (Viewport2D)
    # -----------------------------------------------------------------
    vertices, faces, colors, z_layers, object_ids = create_physics_playground()
    bounds = (-260.0, 260.0, -199.0, 240.0)
    physics = PhysicsWorld2D.from_buffers(
        vertices, faces, object_ids, static_ids={0}, bounds=bounds
    )
    selected_body_id: int | None = None

    telemetry_label = ft.Text(size=12, color="#94a3b8", font_family="monospace")

    def on_pick_physics_body(hit: dict | None):
        nonlocal selected_body_id
        if hit is None:
            selected_body_id = None
            return
        oid = int(object_ids[hit["face_index"]])
        if oid != 0:
            selected_body_id = oid
            physics.apply_impulse(
                oid,
                impulse=(float(np.random.uniform(-220, 220)), 620.0),
                spin=float(np.random.uniform(-6.0, 6.0)),
            )

    viewport_2d = Viewport2D(
        vertices,
        faces,
        colors,
        z_layers,
        on_pick=on_pick_physics_body,
        auto_render=False,  # Driven by the synchronized physics loop below
        bgcolor="#0b1120",
        border_radius=12,
    )

    def pulse_all_2d_bodies(_=None):
        for body in physics.bodies:
            if not body.is_static:
                physics.apply_impulse(
                    body.obj_id,
                    impulse=(
                        float(np.random.uniform(-240, 240)),
                        float(np.random.uniform(420, 680)),
                    ),
                    spin=float(np.random.uniform(-6.0, 6.0)),
                )

    def reset_physics(_=None):
        nonlocal vertices, faces, colors, z_layers, object_ids, physics, selected_body_id
        vertices, faces, colors, z_layers, object_ids = create_physics_playground()
        viewport_2d.set_scene(vertices, faces, colors, z_layers)
        physics = PhysicsWorld2D.from_buffers(
            vertices, faces, object_ids, static_ids={0}, bounds=bounds
        )
        selected_body_id = None

    def on_gravity_change(e):
        physics.gravity[1] = -float(e.control.value)

    right_panel = ft.Container(
        expand=True,
        bgcolor="#0f172a",
        border_radius=16,
        border=ft.Border.all(1, "#1e293b"),
        padding=16,
        content=ft.Column(
            spacing=12,
            expand=True,
            controls=[
                ft.Row(
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    wrap=True,
                    controls=[
                        ft.Row(
                            spacing=8,
                            controls=[
                                ft.Text(
                                    "2D Rigid-Body Physics Arena",
                                    size=17,
                                    weight=ft.FontWeight.BOLD,
                                    color=ft.Colors.WHITE,
                                ),
                                ft.Container(
                                    padding=ft.Padding.symmetric(
                                        horizontal=8, vertical=3
                                    ),
                                    bgcolor="#1e293b",
                                    border_radius=8,
                                    content=ft.Text(
                                        "Viewport2D + PhysicsWorld2D",
                                        size=10,
                                        color="#4ade80",
                                    ),
                                ),
                            ],
                        ),
                        ft.Row(
                            spacing=8,
                            controls=[
                                ft.FilledButton(
                                    "Shake Arena",
                                    icon=ft.Icons.BOLT,
                                    on_click=pulse_all_2d_bodies,
                                ),
                                ft.OutlinedButton(
                                    "Reset",
                                    icon=ft.Icons.REFRESH,
                                    on_click=reset_physics,
                                ),
                            ],
                        ),
                    ],
                ),
                ft.Row(
                    spacing=14,
                    controls=[
                        ft.Text("Gravity", size=12, color="#cbd5e1"),
                        ft.Slider(
                            min=100,
                            max=1600,
                            value=850,
                            width=160,
                            on_change=on_gravity_change,
                        ),
                        ft.Switch(
                            label="Wireframe",
                            value=False,
                            on_change=lambda e: setattr(
                                viewport_2d.engine, "show_wireframe", e.control.value
                            ),
                        ),
                        ft.Switch(
                            label="Grid",
                            value=True,
                            on_change=lambda e: setattr(
                                viewport_2d.engine, "show_grid", e.control.value
                            ),
                        ),
                    ],
                ),
                ft.Container(expand=True, content=viewport_2d),
                telemetry_label,
            ],
        ),
    )

    page.add(ft.Row(expand=True, spacing=16, controls=[left_panel, right_panel]))

    # -----------------------------------------------------------------
    # 3. Synchronized 2D Physics Loop (3D & 2D widgets self-animate!)
    # -----------------------------------------------------------------
    last_t = time.perf_counter()
    while True:
        now = time.perf_counter()
        dt = min(0.05, now - last_t)
        last_t = now

        physics.step(dt, vertices, substeps=3)

        highlight_colors = colors
        if selected_body_id is not None:
            highlight_colors = colors.copy()
            highlight_colors[object_ids == selected_body_id] = [255, 255, 255]

        st = viewport_2d.render_frame(override_colors=highlight_colors)
        viewport_2d.canvas.update()

        telemetry_label.value = (
            f"Active Bodies: {len(physics.bodies)} | Visible Tris: {st.visible_tris} | "
            f"Batched Draw Calls: {st.draw_calls} | Click any shape to kick it upward"
        )
        await asyncio.sleep(1 / 60)


if __name__ == "__main__":
    ft.run(main)
