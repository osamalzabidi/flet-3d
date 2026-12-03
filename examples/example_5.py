import asyncio
import math

import flet as ft

from flet_3d import Camera6DOF, SceneBuilder3D, VectorizedEngine3D, Viewport3D


async def main(page: ft.Page):
    page.bgcolor = "#0f172a"
    page.padding = 20

    # 1. Build a composite 3D scene (A glowing central gem with floating cubes)
    builder = SceneBuilder3D()
    builder.add_octahedron(0, 0, 0, 1.2, (56, 189, 248))  # Blue Gem
    builder.add_cube(-1.5, 1.0, 0, 0.6, (244, 114, 182))  # Pink Cube
    builder.add_cube(1.5, -0.8, 0.5, 0.6, (168, 85, 247))  # Purple Cube

    verts, faces, colors = builder.build()
    base_verts = verts.copy()

    # 2. Setup the Camera
    cam = Camera6DOF(pos=(0, 0, -6), pitch=0.1)

    # 3. Create the Viewport (Now a native Flet widget!)
    viewport = Viewport3D(
        verts,
        faces,
        colors,
        camera=cam,
        engine=VectorizedEngine3D(),
        border_radius=20,
        bgcolor="#1e293b",
        width=350,
        height=350,
    )

    # 4. Custom Animation Loop (User's own logic applied to the widget)
    async def animate_scene():
        t = 0
        while True:
            t += 0.02

            # Rotate the central gem around Y axis
            ca, sa = math.cos(t), math.sin(t)
            verts[:6, 0] = base_verts[:6, 0] * ca - base_verts[:6, 2] * sa
            verts[:6, 2] = base_verts[:6, 0] * sa + base_verts[:6, 2] * ca

            # Bob the floating cubes up and down
            verts[6:14, 1] = base_verts[6:14, 1] + math.sin(t * 3) * 0.2
            verts[14:22, 1] = base_verts[14:22, 1] + math.cos(t * 3) * 0.2

            await asyncio.sleep(1 / 60)

    page.run_task(animate_scene)

    # 5. Compose a beautiful UI using standard Flet widgets
    page.add(
        ft.Column(
            alignment=ft.MainAxisAlignment.CENTER,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            controls=[
                ft.Text("Premium 3D Widget", size=24, weight="bold", color="white"),
                ft.Container(
                    content=viewport,
                    border_radius=20,
                    shadow=ft.BoxShadow(
                        blur_radius=30, color="#38bdf8", spread_radius=-10
                    ),
                    margin=20,
                ),
                ft.Button(
                    content="Interact with Scene",
                    icon=ft.Icons.TOUCH_APP,
                    style=ft.ButtonStyle(bgcolor="#38bdf8", color="white"),
                ),
            ],
        )
    )


if __name__ == "__main__":
    ft.run(main)
