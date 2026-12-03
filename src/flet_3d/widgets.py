#!/usr/bin/python3
# -*- coding: utf-8 -*-

import asyncio
import math
import time
from typing import Callable

import flet as ft
import flet.canvas as cv
import numpy as np

from .camera import Camera2D, Camera6DOF
from .engine import VectorizedEngine2D, VectorizedEngine3D
from .loaders import SceneBuilder2D, load_obj_with_progress
from .primitives import Mesh3D, hex_to_rgb
from .svg_loader import load_svg


class Shape3DWidget(ft.Container):
    """
    Self-contained interactive 3D widget with auto-spin, inertia swipe,
    studio radial glow backdrop, hover highlight, and click spring pulse.
    """

    def __init__(
        self,
        mesh: Mesh3D,
        width: float | None = 220,
        height: float | None = 220,
        auto_spin: tuple[float, float] = (0.35, 0.95),
        interactive_drag: bool = True,
        hover_highlight: str | None = "#facc15",
        glow_color: str | None = "#38bdf8",
        wireframe: bool = False,
        camera_distance: float = 4.4,
        fov: float = 420.0,
        on_click: Callable[[ft.ControlEvent], None] | None = None,
        bgcolor: str | None = None,
        border_radius: float = 16,
        **kwargs,
    ):
        self.mesh = mesh
        self.base_verts = mesh.vertices.copy()
        self.base_colors = mesh.colors.copy()
        self.auto_spin = auto_spin
        self.interactive_drag = interactive_drag
        self.hover_highlight = hex_to_rgb(hover_highlight) if hover_highlight else None
        self.glow_color = glow_color
        self.user_on_click = on_click

        self._rot_x = 0.42
        self._rot_y = 0.5
        self._vel_x = 0.0
        self._vel_y = 0.0
        self._dragging = False
        self._scale_pulse = 1.0
        self._hovered = False
        self._running = False
        self._size = [int(width or 220), int(height or 220)]

        self.camera = Camera6DOF(pos=(0.0, 0.0, -camera_distance), yaw=0.0, pitch=0.0)
        self.engine = VectorizedEngine3D(
            width=self._size[0],
            height=self._size[1],
            quantize_step=4,
        )
        self.engine.fov = fov
        self.engine.show_wireframe = wireframe
        self.engine.show_solid = not wireframe

        self.canvas = cv.Canvas(
            expand=True, resize_interval=0, on_resize=self._on_resize
        )

        gesture = ft.GestureDetector(
            content=self.canvas,
            drag_interval=16,
            on_pan_start=self._on_drag_start if interactive_drag else None,
            on_pan_update=self._on_drag if interactive_drag else None,
            on_pan_end=self._on_drag_end if interactive_drag else None,
            on_tap=self._on_tap,
            on_hover=self._on_hover,
            expand=True,
        )

        super().__init__(
            content=gesture,
            width=width,
            height=height,
            bgcolor=bgcolor,
            border_radius=border_radius,
            clip_behavior=ft.ClipBehavior.ANTI_ALIAS,
            **kwargs,
        )

    def _on_resize(self, e: cv.CanvasResizeEvent):
        if e.width > 0 and e.height > 0:
            self._size = (e.width, e.height)
            self.engine.width = e.width
            self.engine.height = e.height

    def set_mesh(self, mesh: Mesh3D):
        self.mesh = mesh
        self.base_verts = mesh.vertices.copy()
        self.base_colors = mesh.colors.copy()
        self._scale_pulse = 0.72  # Smooth grow-in animation on mesh switch

    def did_mount(self):
        self._running = True
        self.page.run_task(self._animate_loop)

    def will_unmount(self):
        self._running = False

    def _on_drag_start(self, e: ft.DragStartEvent):
        self._dragging = True
        self._vel_x = 0.0
        self._vel_y = 0.0

    def _on_drag(self, e: ft.DragUpdateEvent):
        self._rot_y += e.local_delta.x * 0.012
        self._rot_x += e.local_delta.y * 0.012

    def _on_drag_end(self, e: ft.DragEndEvent):
        self._dragging = False
        if e.velocity:
            self._vel_y = e.velocity.x * 0.004
            self._vel_x = e.velocity.y * 0.004

    def _on_hover(self, e: ft.HoverEvent):
        self._hovered = e.data == "true" or e.data is True

    def _on_tap(self, e: ft.TapEvent):
        self._scale_pulse = 1.2
        if self.user_on_click:
            self.user_on_click(e)

    def _backdrop_shapes(self) -> list[cv.Shape]:
        if not self.glow_color:
            return []
        w, h = self._size
        cx, cy = w * 0.5, h * 0.5
        r = min(w, h) * 0.48
        glow_paint = ft.Paint(
            gradient=ft.PaintRadialGradient(
                center=(cx, cy),
                radius=r,
                colors=[
                    ft.Colors.with_opacity(0.22, self.glow_color),
                    ft.Colors.TRANSPARENT,
                ],
            )
        )
        return [cv.Circle(x=cx, y=cy, radius=r, paint=glow_paint)]

    async def _animate_loop(self):
        last = time.perf_counter()
        while self._running:
            now = time.perf_counter()
            dt = min(0.05, now - last)
            last = now

            if not self._dragging:
                fade = math.exp(-dt * 2.5)
                self._vel_x *= fade
                self._vel_y *= fade
                self._rot_x += (self.auto_spin[0] + self._vel_x) * dt
                self._rot_y += (self.auto_spin[1] + self._vel_y) * dt

            target_scale = 1.08 if self._hovered else 1.0
            self._scale_pulse += (target_scale - self._scale_pulse) * 0.18

            cx, sx = math.cos(self._rot_x), math.sin(self._rot_x)
            cy, sy = math.cos(self._rot_y), math.sin(self._rot_y)
            rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
            ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
            active_verts = (self.base_verts @ (ry @ rx).T) * self._scale_pulse

            active_colors = (
                np.tile(
                    np.array(self.hover_highlight, dtype=np.float32),
                    (len(self.mesh.faces), 1),
                )
                if (self._hovered and self.hover_highlight is not None)
                else self.base_colors
            )

            mesh_shapes, _ = self.engine.render(
                active_verts, self.mesh.faces, active_colors, self.camera
            )
            self.canvas.shapes = self._backdrop_shapes() + mesh_shapes
            self.canvas.update()
            await asyncio.sleep(1 / 60)


class Shape2DWidget(ft.Container):
    """Self-contained animated 2D geometric widget (star, hexagon, circle, diamond)."""

    def __init__(
        self,
        shape: str = "star",
        size: float = 120,
        color: str = "#38bdf8",
        spin_speed: float = 0.8,
        float_amplitude: float = 5.0,
        on_click: Callable[[ft.ControlEvent], None] | None = None,
        **kwargs,
    ):
        self.spin_speed = spin_speed
        self.float_amplitude = float_amplitude
        self.user_on_click = on_click
        self._pulse = 1.0
        self._t = 0.0
        self._running = False

        rgb = hex_to_rgb(color)
        builder = SceneBuilder2D()
        r = size * 0.36

        if shape == "star":
            builder.verts.append((0.0, 0.0))
            for i in range(10):
                rad = r if i % 2 == 0 else r * 0.44
                theta = math.pi / 2 + i * math.pi / 5
                builder.verts.append((math.cos(theta) * rad, math.sin(theta) * rad))
            for i in range(10):
                builder.faces.append((0, 1 + i, 1 + ((i + 1) % 10)))
                builder.colors.append(rgb)
                builder.z_layers.append(1)
                builder.object_ids.append(1)
        elif shape == "diamond":
            builder.add_polygon(0.0, 0.0, r, sides=4, color=rgb, z_layer=1, obj_id=1)
        elif shape == "circle":
            builder.add_polygon(0.0, 0.0, r, sides=32, color=rgb, z_layer=1, obj_id=1)
        else:
            builder.add_polygon(0.0, 0.0, r, sides=6, color=rgb, z_layer=1, obj_id=1)

        self.verts, self.faces, self.colors, self.z_layers, _ = builder.build()
        self.camera = Camera2D(pos=(0.0, 0.0), zoom=1.0)
        self.engine = VectorizedEngine2D(width=size, height=size)
        self.engine.show_grid = False
        self.canvas = cv.Canvas(
            expand=True, resize_interval=0, on_resize=self._on_resize
        )

        super().__init__(
            width=size,
            height=size,
            content=ft.GestureDetector(
                content=self.canvas, on_tap=self._on_tap, expand=True
            ),
            **kwargs,
        )

    def _on_resize(self, e: cv.CanvasResizeEvent):
        if e.width > 0 and e.height > 0:
            self.engine.width = e.width
            self.engine.height = e.height

    def did_mount(self):
        self._running = True
        self.page.run_task(self._animate_loop)

    def will_unmount(self):
        self._running = False

    def _on_tap(self, e: ft.TapEvent):
        self._pulse = 1.25
        if self.user_on_click:
            self.user_on_click(e)

    async def _animate_loop(self):
        dt = 1 / 60
        while self._running:
            self._t += dt
            self._pulse += (1.0 - self._pulse) * 0.16
            self.camera.rotation += self.spin_speed * dt
            self.camera.zoom = self._pulse
            self.camera.pos[1] = math.sin(self._t * 3.0) * self.float_amplitude

            self.canvas.shapes, _ = self.engine.render(
                self.verts, self.faces, self.colors, self.z_layers, self.camera
            )
            self.canvas.update()
            await asyncio.sleep(dt)


class ObjModelWidget(Shape3DWidget):
    """Declarative widget that asynchronously loads and displays a Wavefront .OBJ/.MTL model."""

    def __init__(
        self, filepath: str, default_color="#38bdf8", max_tris=20_000, **kwargs
    ):
        self.filepath = filepath
        self.default_color = hex_to_rgb(default_color)
        self.max_tris = max_tris
        super().__init__(mesh=Mesh3D.box(0.8, 0.8, 0.8, color=default_color), **kwargs)

    def did_mount(self):
        self._running = True
        self.page.run_task(self._load_and_animate)

    async def _load_and_animate(self):
        progress = {}
        verts, faces, colors, _, _ = await asyncio.to_thread(
            load_obj_with_progress,
            self.filepath,
            progress,
            default_color=self.default_color,
            target_size=2.4,
            offset=(0.0, 0.0, 0.0),
            max_tris=self.max_tris,
        )
        self.set_mesh(Mesh3D(verts, faces, colors))
        await self._animate_loop()


class SvgWidget(ft.Container):
    """Declarative widget that loads and renders a vector .SVG file inside any Flet layout."""

    def __init__(
        self, filepath: str, width: float = 220, height: float = 220, **kwargs
    ):
        verts, faces, colors, z_layers, _ = load_svg(
            filepath, target_size=min(width, height) * 0.85
        )
        self.verts = verts
        self.faces = faces
        self.colors = colors
        self.z_layers = z_layers
        self.camera = Camera2D()
        self.engine = VectorizedEngine2D(width=width, height=height)
        self.engine.show_grid = False
        self.canvas = cv.Canvas(
            expand=True, resize_interval=0, on_resize=self._on_resize
        )

        super().__init__(width=width, height=height, content=self.canvas, **kwargs)

    def _on_resize(self, e: cv.CanvasResizeEvent):
        if e.width > 0 and e.height > 0:
            self.engine.width = e.width
            self.engine.height = e.height
            self._redraw()

    def did_mount(self):
        self._redraw()

    def _redraw(self):
        self.canvas.shapes, _ = self.engine.render(
            self.verts, self.faces, self.colors, self.z_layers, self.camera
        )
        if self.page:
            self.canvas.update()
