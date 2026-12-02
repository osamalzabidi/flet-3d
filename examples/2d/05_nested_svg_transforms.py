#!/usr/bin/python3
# -*- coding: utf-8 -*-

import asyncio
import os
import tempfile

import flet as ft
from flet_3d import Viewport2D
from flet_3d.svg_loader import load_svg

SAMPLE_NESTED_SVG = """<?xml version="1.0" encoding="UTF-8"?>
<svg width="400" height="400" viewBox="-200 -200 400 400" xmlns="http://w3.org">
  <!-- Outer background badge -->
  <circle cx="0" cy="0" r="170" fill="#1e293b" />

  <!-- Group 1: Inherited cyan fill + rotation -->
  <g fill="#38bdf8" transform="rotate(15)">
    <rect x="-110" y="-18" width="220" height="36" />
    <g transform="rotate(90)">
      <rect x="-110" y="-18" width="220" height="36" />
    </g>
  </g>

  <!-- Group 2: Nested translate + scale + Bézier heart/shield path -->
  <g transform="translate(0, -10) scale(1.25)">
    <path fill="#f472b6" d="M 0 -55 C 35 -95, 95 -45, 0 55 C -95 -45, -35 -95, 0 -55 Z" />
  </g>

  <!-- Center pivot jewel -->
  <polygon points="0,-24 20,0 0,24 -20,0" fill="#facc15" />
</svg>
"""


async def main(page: ft.Page):
    page.title = "Flet2D - Nested SVG <g transform> Test"
    page.bgcolor = "#020617"
    page.padding = 0

    tmp_path = os.path.join(tempfile.gettempdir(), "flet2d_nested_test.svg")
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(SAMPLE_NESTED_SVG)

    vertices, faces, colors, z_layers, object_ids = load_svg(
        tmp_path, target_size=420.0
    )
    selected_id: int | None = None

    def on_pick(hit: dict | None):
        nonlocal selected_id
        selected_id = int(object_ids[hit["face_index"]]) if hit else None

    viewport = Viewport2D(vertices, faces, colors, z_layers, on_pick=on_pick)
    page.add(viewport)

    while True:
        viewport.engine.width = page.width or 960
        viewport.engine.height = page.height or 680

        render_colors = colors
        if selected_id is not None:
            render_colors = colors.copy()
            render_colors[object_ids == selected_id] = [74, 222, 128]

        viewport.render_frame(render_colors)
        page.update()
        await asyncio.sleep(1 / 60)


if __name__ == "__main__":
    ft.run(main)
