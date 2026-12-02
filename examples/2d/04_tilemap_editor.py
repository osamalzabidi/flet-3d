#!/usr/bin/python3
# -*- coding: utf-8 -*-

import asyncio

import flet as ft
from flet_3d import SceneBuilder2D, Viewport2D

TILE_SIZE = 48.0
PALETTE = {
    "Grass": (34, 197, 94),
    "Water": (56, 189, 248),
    "Stone": (148, 163, 184),
    "Lava": (249, 115, 22),
    "Gold": (250, 204, 21),
}


async def main(page: ft.Page):
    page.title = "Flet2D - Interactive 2D Tilemap Editor"
    page.bgcolor = "#020617"
    page.padding = 0

    tiles: dict[tuple[int, int], tuple[int, int, int]] = {
        (0, 0): PALETTE["Grass"],
        (1, 0): PALETTE["Grass"],
        (-1, 0): PALETTE["Grass"],
        (0, 1): PALETTE["Gold"],
    }
    active_brush = "Grass"
    erase_mode = False

    def rebuild():
        builder = SceneBuilder2D()
        for (gx, gy), col in tiles.items():
            builder.add_rect(
                gx * TILE_SIZE + TILE_SIZE * 0.5,
                gy * TILE_SIZE + TILE_SIZE * 0.5,
                TILE_SIZE - 2.0,
                TILE_SIZE - 2.0,
                col,
                z_layer=1,
            )
        return builder.build()

    vertices, faces, colors, z_layers, _ = rebuild()
    viewport = Viewport2D(vertices, faces, colors, z_layers)

    def on_click_tile(e: ft.TapEvent):
        world = viewport.camera.screen_to_world(
            e.local_position.x,
            e.local_position.y,
            viewport.engine.width,
            viewport.engine.height,
        )
        gx = int(world[0] // TILE_SIZE)
        gy = int(world[1] // TILE_SIZE)

        if erase_mode:
            tiles.pop((gx, gy), None)
        else:
            tiles[(gx, gy)] = PALETTE[active_brush]

        v, f, c, z, _ = rebuild()
        viewport.vertices, viewport.faces = v, f
        viewport.colors, viewport.z_layers = c, z

    # Override tap handler to paint grid cells directly
    viewport.on_tap_up = on_click_tile

    def set_brush(name: str):
        nonlocal active_brush, erase_mode
        active_brush = name
        erase_mode = False

    def enable_eraser(_):
        nonlocal erase_mode
        erase_mode = True

    brush_buttons = [
        ft.FilledButton(name, on_click=lambda _, n=name: set_brush(n))
        for name in PALETTE
    ]
    brush_buttons.append(
        ft.OutlinedButton("Eraser", icon=ft.Icons.AUTO_FIX_HIGH, on_click=enable_eraser)
    )

    page.add(
        ft.Stack(
            expand=True,
            controls=[
                viewport,
                ft.Container(
                    left=16,
                    top=12,
                    bgcolor="#CC0f172a",
                    padding=10,
                    border_radius=8,
                    border=ft.Border.all(1, "#334155"),
                    content=ft.Row(spacing=8, controls=brush_buttons),
                ),
            ],
        )
    )

    while True:
        viewport.engine.width = page.width or 960
        viewport.engine.height = page.height or 680
        viewport.render_frame()
        page.update()
        await asyncio.sleep(1 / 60)


if __name__ == "__main__":
    ft.run(main)
