#!/usr/bin/python3
# -*- coding: utf-8 -*-

import asyncio
import math

import flet as ft
import flet.canvas as cv
import numpy as np
from flet_3d import Camera6DOF, VectorizedEngine


def create_icosphere(radius=1.0, subdivisions=2):
    """Generates a geodesic sphere mesh in NumPy."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [
        (-1, t, 0),
        (1, t, 0),
        (-1, -t, 0),
        (1, -t, 0),
        (0, -1, t),
        (0, 1, t),
        (0, -1, -t),
        (0, 1, -t),
        (t, 0, -1),
        (t, 0, 1),
        (-t, 0, -1),
        (-t, 0, 1),
    ]
    faces = [
        (0, 11, 5),
        (0, 5, 1),
        (0, 1, 7),
        (0, 7, 10),
        (0, 10, 11),
        (1, 5, 9),
        (5, 11, 4),
        (11, 10, 2),
        (10, 7, 6),
        (7, 1, 8),
        (3, 9, 4),
        (3, 4, 2),
        (3, 2, 6),
        (3, 6, 8),
        (3, 8, 9),
        (4, 9, 5),
        (2, 4, 11),
        (6, 2, 10),
        (8, 6, 7),
        (9, 8, 1),
    ]
    verts = [tuple(np.array(v) / np.linalg.norm(v)) for v in verts]

    for _ in range(subdivisions):
        mid_cache = {}
        new_faces = []

        def midpoint(i1, i2):
            key = tuple(sorted((i1, i2)))
            if key not in mid_cache:
                mid = (np.array(verts[i1]) + np.array(verts[i2])) * 0.5
                verts.append(tuple(mid / np.linalg.norm(mid)))
                mid_cache[key] = len(verts) - 1
            return mid_cache[key]

        for a, b, c in faces:
            ab, bc, ca = midpoint(a, b), midpoint(b, c), midpoint(c, a)
            new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
        faces = new_faces

    return np.array(verts, dtype=np.float32) * radius, np.array(faces, dtype=np.int32)


async def main(page: ft.Page):
    page.title = "Flet3D - Animated Orbital System"
    page.bgcolor = "#020617"
    page.padding = 0

    # Define 4 celestial bodies: (radius, orbit_dist, orbit_speed, color)
    bodies = [
        (1.6, 0.0, 0.0, (250, 204, 21)),  # Sun
        (0.45, 3.8, 1.4, (56, 189, 248)),  # Planet 1
        (0.75, 6.5, 0.8, (244, 114, 182)),  # Planet 2
        (0.55, 9.2, 0.5, (74, 222, 128)),  # Planet 3
    ]

    base_meshes = []
    all_faces, all_colors = [], []
    v_offset = 0

    for radius, _, _, col in bodies:
        bv, bf = create_icosphere(radius=radius, subdivisions=2)
        base_meshes.append(bv)
        all_faces.append(bf + v_offset)
        all_colors.append(np.tile(np.array(col, dtype=np.float32), (len(bf), 1)))
        v_offset += len(bv)

    faces = np.vstack(all_faces)
    colors = np.vstack(all_colors)

    camera = Camera6DOF(pos=(0.0, 6.0, -14.0), pitch=-0.4)
    engine = VectorizedEngine()
    canvas = cv.Canvas(expand=True)
    page.add(canvas)

    angle_t = 0.0
    while True:
        angle_t += 1 / 60
        engine.width, engine.height = page.width or 900, page.height or 650

        # Dynamically position each body along its circular orbit
        frame_verts = []
        for idx, (_, dist, speed, _) in enumerate(bodies):
            theta = angle_t * speed
            offset = np.array(
                [math.cos(theta) * dist, 0.0, math.sin(theta) * dist], dtype=np.float32
            )
            frame_verts.append(base_meshes[idx] + offset)

        vertices = np.vstack(frame_verts)
        canvas.shapes, _ = engine.render(vertices, faces, colors, camera)
        page.update()
        await asyncio.sleep(1 / 60)


if __name__ == "__main__":
    ft.run(main)
