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
from .engine import RenderStats2D, RenderStats3D, VectorizedEngine2D, VectorizedEngine3D


class Viewport3D(ft.Container):
    """
    Self-contained Flet 3D Viewport control with Container styling,
    event-driven resize, touch/mouse inertia, raycast picking, and optional auto-render loop.
    """

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        colors: np.ndarray,
        camera: Camera6DOF | None = None,
        engine: VectorizedEngine3D | None = None,
        on_pick: Callable[[dict | None], None] | None = None,
        enable_inertia: bool = True,
        auto_render: bool = True,
        **kwargs,
    ):
        kwargs.setdefault("expand", True)
        super().__init__(**kwargs)

        self.vertices = vertices
        self.faces = faces
        self.colors = colors
        self.camera = camera or Camera6DOF()
        self.engine = engine or VectorizedEngine3D()
        self.on_pick_callback = on_pick
        self.enable_inertia = enable_inertia
        self.auto_render = auto_render

        self._dragging = False
        self._is_running = False
        self.last_stats = RenderStats3D()

        self.canvas = cv.Canvas(
            expand=True, resize_interval=0, on_resize=self._handle_resize
        )
        self._gesture = ft.GestureDetector(
            content=self.canvas,
            expand=True,
            drag_interval=16,
            on_pan_start=self._handle_pan_start,
            on_pan_update=self._handle_pan,
            on_pan_end=self._handle_pan_end,
            on_tap_up=self._handle_tap,
        )
        self.content = self._gesture

    def did_mount(self):
        if self.auto_render:
            self._is_running = True
            self.page.run_task(self._render_loop)

    def will_unmount(self):
        self._is_running = False

    async def _render_loop(self):
        last = time.perf_counter()
        while self._is_running:
            now = time.perf_counter()
            dt = min(0.05, now - last)
            last = now

            self.render_frame(dt=dt)
            self.canvas.update()
            await asyncio.sleep(1 / 60)

    def _handle_resize(self, e: cv.CanvasResizeEvent):
        if e.width > 0 and e.height > 0:
            self.engine.width = e.width
            self.engine.height = e.height

    def set_mesh(self, vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray):
        self.vertices = vertices
        self.faces = faces
        self.colors = colors

    def _handle_pan_start(self, e: ft.DragStartEvent):
        self._dragging = True
        self.camera.yaw_vel = 0.0
        self.camera.pitch_vel = 0.0

    def _handle_pan(self, e: ft.DragUpdateEvent):
        self.camera.yaw += e.local_delta.x * self.camera.sensitivity
        self.camera.pitch = max(
            -math.pi / 2 + 0.05,
            min(
                math.pi / 2 - 0.05,
                self.camera.pitch - e.local_delta.y * self.camera.sensitivity,
            ),
        )

    def _handle_pan_end(self, e: ft.DragEndEvent):
        self._dragging = False
        if self.enable_inertia and e.velocity:
            self.camera.yaw_vel = e.velocity.x * self.camera.sensitivity * 0.35
            self.camera.pitch_vel = -e.velocity.y * self.camera.sensitivity * 0.35

    def _handle_tap(self, e: ft.TapEvent):
        if self.on_pick_callback is None:
            return
        hit = self.engine.pick(
            e.local_position.x,
            e.local_position.y,
            self.vertices,
            self.faces,
            self.camera,
        )
        self.on_pick_callback(hit)

    def render_frame(
        self, override_colors: np.ndarray | None = None, dt: float = 1 / 60
    ) -> RenderStats3D:
        if not self._dragging and self.enable_inertia:
            self.camera.update_inertia(dt)
        active_colors = override_colors if override_colors is not None else self.colors
        self.canvas.shapes, self.last_stats = self.engine.render(
            self.vertices,
            self.faces,
            active_colors,
            self.camera,
        )
        return self.last_stats


class Viewport2D(ft.Container):
    """
    Self-contained Flet 2D Viewport control with Container styling,
    event-driven resize, drag pan, zoom-to-cursor, barycentric picking, and optional auto-render loop.
    """

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        colors: np.ndarray,
        z_layers: np.ndarray,
        camera: Camera2D | None = None,
        engine: VectorizedEngine2D | None = None,
        on_pick: Callable[[dict | None], None] | None = None,
        auto_render: bool = True,
        **kwargs,
    ):
        kwargs.setdefault("expand", True)
        super().__init__(**kwargs)

        self.vertices = vertices
        self.faces = faces
        self.colors = colors
        self.z_layers = z_layers
        self.camera = camera or Camera2D()
        self.engine = engine or VectorizedEngine2D()
        self.on_pick_callback = on_pick
        self.auto_render = auto_render

        self._is_running = False
        self.last_stats = RenderStats2D()

        self.canvas = cv.Canvas(
            expand=True, resize_interval=0, on_resize=self._handle_resize
        )
        self._gesture = ft.GestureDetector(
            content=self.canvas,
            expand=True,
            drag_interval=16,
            on_pan_update=self._handle_pan,
            on_scroll=self._handle_scroll,
            on_tap_up=self._handle_tap,
        )
        self.content = self._gesture

    def did_mount(self):
        if self.auto_render:
            self._is_running = True
            self.page.run_task(self._render_loop)

    def will_unmount(self):
        self._is_running = False

    async def _render_loop(self):
        while self._is_running:
            self.render_frame()
            self.canvas.update()
            await asyncio.sleep(1 / 60)

    def _handle_resize(self, e: cv.CanvasResizeEvent):
        if e.width > 0 and e.height > 0:
            self.engine.width = e.width
            self.engine.height = e.height

    def set_scene(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        colors: np.ndarray,
        z_layers: np.ndarray,
    ):
        self.vertices = vertices
        self.faces = faces
        self.colors = colors
        self.z_layers = z_layers

    def _handle_pan(self, e: ft.DragUpdateEvent):
        c, s = np.cos(-self.camera.rotation), np.sin(-self.camera.rotation)
        dx = e.local_delta.x / self.camera.zoom
        dy = -e.local_delta.y / self.camera.zoom
        self.camera.pos[0] -= dx * c + dy * s
        self.camera.pos[1] -= -dx * s + dy * c

    def _handle_scroll(self, e: ft.ScrollEvent):
        factor = 1.12 if e.scroll_delta.y < 0 else (1.0 / 1.12)
        self.camera.zoom_at(
            factor,
            e.local_position.x,
            e.local_position.y,
            self.engine.width,
            self.engine.height,
        )

    def _handle_tap(self, e: ft.TapEvent):
        if self.on_pick_callback is None:
            return
        hit = self.engine.pick(
            e.local_position.x,
            e.local_position.y,
            self.vertices,
            self.faces,
            self.z_layers,
            self.camera,
        )
        self.on_pick_callback(hit)

    def render_frame(self, override_colors: np.ndarray | None = None) -> RenderStats2D:
        active_colors = override_colors if override_colors is not None else self.colors
        self.canvas.shapes, self.last_stats = self.engine.render(
            self.vertices,
            self.faces,
            active_colors,
            self.z_layers,
            self.camera,
        )
        return self.last_stats
