#!/usr/bin/python3
# -*- coding: utf-8 -*-

import asyncio

import flet as ft
import flet.canvas as cv
from flet_3d import Camera6DOF, VectorizedEngine, build_demo_scene


async def main(page: ft.Page):
    page.title = "Flet3D - Minimal Quickstart"
    page.bgcolor = "#020617"
    page.padding = 0

    vertices, faces, colors, _ = build_demo_scene()
    camera = Camera6DOF(pos=(0.0, 2.5, -7.5), pitch=-0.22)
    engine = VectorizedEngine()
    canvas = cv.Canvas(expand=True)

    def on_pan(e: ft.DragUpdateEvent):
        camera.yaw += e.local_delta.x * 0.005
        camera.pitch = max(-1.5, min(1.5, camera.pitch - e.local_delta.y * 0.005))

    page.add(ft.GestureDetector(content=canvas, on_pan_update=on_pan, expand=True))

    while True:
        engine.width = page.width or 800
        engine.height = page.height or 600
        canvas.shapes, _ = engine.render(vertices, faces, colors, camera)
        page.update()
        await asyncio.sleep(1 / 60)


if __name__ == "__main__":
    ft.run(main)
