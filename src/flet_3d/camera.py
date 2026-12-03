#!/usr/bin/python3
# -*- coding: utf-8 -*-

import math

import numpy as np


class Camera6DOF:
    def __init__(self, pos=(0.0, 2.0, -7.0), yaw=0.0, pitch=-0.2):
        self.pos = np.array(pos, dtype=np.float32)
        self.yaw = float(yaw)
        self.pitch = float(pitch)
        self.yaw_vel = 0.0
        self.pitch_vel = 0.0
        self.speed = 6.5
        self.sensitivity = 0.004

    def get_basis(self):
        cy, sy = math.cos(self.yaw), math.sin(self.yaw)
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)

        forward = np.array([sy * cp, sp, cy * cp], dtype=np.float32)
        forward /= np.linalg.norm(forward)

        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(world_up, forward)
        right /= np.linalg.norm(right)

        up = np.cross(forward, right)
        return right, up, forward

    def get_view_matrix(self) -> np.ndarray:
        right, up, forward = self.get_basis()

        rot = np.eye(4, dtype=np.float32)
        rot[0, :3] = right
        rot[1, :3] = up
        rot[2, :3] = forward

        trans = np.eye(4, dtype=np.float32)
        trans[:3, 3] = -self.pos

        return rot @ trans

    def update_inertia(self, dt: float, damping: float = 5.5):
        """Smoothly decays angular velocity after a touch/mouse swipe release."""
        if abs(self.yaw_vel) > 1e-4 or abs(self.pitch_vel) > 1e-4:
            self.yaw += self.yaw_vel * dt
            self.pitch = max(
                -math.pi / 2 + 0.05,
                min(math.pi / 2 - 0.05, self.pitch + self.pitch_vel * dt),
            )
            fade = math.exp(-damping * dt)
            self.yaw_vel *= fade
            self.pitch_vel *= fade

    def update_movement(self, keys: set[str], dt: float):
        right, _, forward = self.get_basis()
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

        velocity = np.zeros(3, dtype=np.float32)
        if "W" in keys:
            velocity += forward
        if "S" in keys:
            velocity -= forward
        if "D" in keys:
            velocity += right
        if "A" in keys:
            velocity -= right
        if "E" in keys or "Space" in keys:
            velocity += up
        if "Q" in keys:
            velocity -= up

        norm = np.linalg.norm(velocity)
        if norm > 0:
            speed = self.speed * (2.2 if "Shift" in keys else 1.0)
            self.pos += (velocity / norm) * speed * dt


class Camera2D:
    """2D Camera supporting smooth pan, zoom-to-cursor, rotation, and WASD movement."""

    def __init__(self, pos=(0.0, 0.0), zoom=1.0, rotation=0.0):
        self.pos = np.array(pos, dtype=np.float32)
        self.zoom = float(zoom)
        self.rotation = float(rotation)
        self.speed = 450.0
        self.rot_speed = 1.8

    def get_view_matrix(self, viewport_w: float, viewport_h: float) -> np.ndarray:
        c, s = math.cos(-self.rotation), math.sin(-self.rotation)

        t_world = np.array(
            [[1.0, 0.0, -self.pos[0]], [0.0, 1.0, -self.pos[1]], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        rs = np.array(
            [
                [c * self.zoom, -s * self.zoom, 0.0],
                [-s * self.zoom, -c * self.zoom, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        t_screen = np.array(
            [
                [1.0, 0.0, viewport_w * 0.5],
                [0.0, 1.0, viewport_h * 0.5],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        return t_screen @ rs @ t_world

    def screen_to_world(
        self, sx: float, sy: float, viewport_w: float, viewport_h: float
    ) -> np.ndarray:
        inv_view = np.linalg.inv(self.get_view_matrix(viewport_w, viewport_h))
        return (inv_view @ np.array([sx, sy, 1.0], dtype=np.float32))[:2]

    def zoom_at(
        self,
        factor: float,
        cursor_x: float,
        cursor_y: float,
        viewport_w: float,
        viewport_h: float,
    ):
        before = self.screen_to_world(cursor_x, cursor_y, viewport_w, viewport_h)
        self.zoom = max(0.05, min(50.0, self.zoom * factor))
        after = self.screen_to_world(cursor_x, cursor_y, viewport_w, viewport_h)
        self.pos += before - after

    def update_movement(self, keys: set[str], dt: float):
        c, s = math.cos(self.rotation), math.sin(self.rotation)
        right = np.array([c, s], dtype=np.float32)
        up = np.array([-s, c], dtype=np.float32)

        vel = np.zeros(2, dtype=np.float32)
        if "W" in keys or "ArrowUp" in keys:
            vel += up
        if "S" in keys or "ArrowDown" in keys:
            vel -= up
        if "D" in keys or "ArrowRight" in keys:
            vel += right
        if "A" in keys or "ArrowLeft" in keys:
            vel -= right

        norm = np.linalg.norm(vel)
        if norm > 0:
            speed = (self.speed / self.zoom) * (2.2 if "Shift" in keys else 1.0)
            self.pos += (vel / norm) * speed * dt

        if "Q" in keys:
            self.rotation += self.rot_speed * dt
        if "E" in keys:
            self.rotation -= self.rot_speed * dt
