#!/usr/bin/python3
# -*- coding: utf-8 -*-

import math
from typing import Callable

import flet as ft
import flet.canvas as cv
import numpy as np

from .camera import Camera2D, Camera6DOF
from .engine import RenderStats2D, RenderStats3D, VectorizedEngine2D, VectorizedEngine3D


class Viewport3D(ft.GestureDetector):
    """Drop-in Flet 1.0 3D Viewport control with built-in mouse look and raycast picking."""

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        colors: np.ndarray,
        camera: Camera6DOF | None = None,
        engine: VectorizedEngine3D | None = None,
        on_pick: Callable[[dict | None], None] | None = None,
        **kwargs,
    ):
        self.vertices = vertices
        self.faces = faces
        self.colors = colors
        self.camera = camera or Camera6DOF()
        self.engine = engine or VectorizedEngine3D()
        self.on_pick_callback = on_pick

        self.canvas = cv.Canvas(expand=True)
        self.last_stats = RenderStats3D()

        super().__init__(
            content=self.canvas,
            on_pan_update=self._handle_pan,
            on_tap_up=self._handle_tap,
            # expand=True,
            **kwargs,
        )

    def set_mesh(self, vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray):
        self.vertices = vertices
        self.faces = faces
        self.colors = colors

    def _handle_pan(self, e: ft.DragUpdateEvent):
        self.camera.yaw += e.local_delta.x * self.camera.sensitivity
        self.camera.pitch = max(
            -math.pi / 2 + 0.05,
            min(
                math.pi / 2 - 0.05,
                self.camera.pitch - e.local_delta.y * self.camera.sensitivity,
            ),
        )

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

    def render_frame(self, override_colors: np.ndarray | None = None) -> RenderStats3D:
        active_colors = override_colors if override_colors is not None else self.colors
        self.canvas.shapes, self.last_stats = self.engine.render(
            self.vertices,
            self.faces,
            active_colors,
            self.camera,
        )
        return self.last_stats


class Viewport2D(ft.GestureDetector):
    """Drop-in Flet 1.0 2D Viewport control with drag pan, scroll zoom, and click picking."""

    def __init__(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        colors: np.ndarray,
        z_layers: np.ndarray,
        camera: Camera2D | None = None,
        engine: VectorizedEngine2D | None = None,
        on_pick: Callable[[dict | None], None] | None = None,
        **kwargs,
    ):
        self.vertices = vertices
        self.faces = faces
        self.colors = colors
        self.z_layers = z_layers
        self.camera = camera or Camera2D()
        self.engine = engine or VectorizedEngine2D()
        self.on_pick_callback = on_pick

        self.canvas = cv.Canvas(expand=True)
        self.last_stats = RenderStats2D()

        super().__init__(
            content=self.canvas,
            on_pan_update=self._handle_pan,
            on_scroll=self._handle_scroll,
            on_tap_up=self._handle_tap,
            # expand=True,
            **kwargs,
        )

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
