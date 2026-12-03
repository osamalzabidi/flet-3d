#!/usr/bin/python3
# -*- coding: utf-8 -*-

import math

import numpy as np


def hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    """Converts '#38bdf8' or '#38f' into (R, G, B) floats in 0-255 range."""
    h = hex_color.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) < 6:
        return (56.0, 189.0, 248.0)
    return (float(int(h[0:2], 16)), float(int(h[2:4], 16)), float(int(h[4:6], 16)))


class Mesh3D:
    """High-level 3D mesh container with built-in geometric primitive factories."""

    def __init__(self, vertices: np.ndarray, faces: np.ndarray, colors: np.ndarray):
        self.vertices = vertices.astype(np.float32)
        self.faces = faces.astype(np.int32)
        self.colors = colors.astype(np.float32)

    @classmethod
    def box(cls, width=1.6, height=1.6, depth=1.6, color="#38bdf8") -> "Mesh3D":
        hx, hy, hz = width * 0.5, height * 0.5, depth * 0.5
        verts = np.array(
            [
                (-hx, -hy, -hz),
                (hx, -hy, -hz),
                (hx, hy, -hz),
                (-hx, hy, -hz),
                (-hx, -hy, hz),
                (hx, -hy, hz),
                (hx, hy, hz),
                (-hx, hy, hz),
            ],
            dtype=np.float32,
        )
        faces = np.array(
            [
                (0, 2, 1),
                (0, 3, 2),
                (1, 6, 5),
                (1, 2, 6),
                (5, 7, 4),
                (5, 6, 7),
                (4, 3, 0),
                (4, 7, 3),
                (3, 6, 2),
                (3, 7, 6),
                (4, 1, 5),
                (4, 0, 1),
            ],
            dtype=np.int32,
        )
        colors = np.tile(np.array(hex_to_rgb(color), dtype=np.float32), (len(faces), 1))
        return cls(verts, faces, colors)

    @classmethod
    def pyramid(cls, base=1.8, height=1.8, color="#f97316") -> "Mesh3D":
        hb, hh = base * 0.5, height * 0.5
        verts = np.array(
            [
                (-hb, -hh, -hb),
                (hb, -hh, -hb),
                (hb, -hh, hb),
                (-hb, -hh, hb),
                (0.0, hh, 0.0),
            ],
            dtype=np.float32,
        )
        faces = np.array(
            [(0, 4, 1), (1, 4, 2), (2, 4, 3), (3, 4, 0), (0, 1, 2), (0, 2, 3)],
            dtype=np.int32,
        )
        colors = np.tile(np.array(hex_to_rgb(color), dtype=np.float32), (len(faces), 1))
        return cls(verts, faces, colors)

    @classmethod
    def octahedron(cls, radius=1.3, color="#facc15") -> "Mesh3D":
        r = radius
        verts = np.array(
            [(0, r, 0), (0, -r, 0), (r, 0, 0), (-r, 0, 0), (0, 0, r), (0, 0, -r)],
            dtype=np.float32,
        )
        faces = np.array(
            [
                (0, 4, 2),
                (0, 2, 5),
                (0, 5, 3),
                (0, 3, 4),
                (1, 2, 4),
                (1, 5, 2),
                (1, 3, 5),
                (1, 4, 3),
            ],
            dtype=np.int32,
        )
        colors = np.tile(np.array(hex_to_rgb(color), dtype=np.float32), (len(faces), 1))
        return cls(verts, faces, colors)

    @classmethod
    def icosphere(cls, radius=1.2, subdivisions=2, color="#f472b6") -> "Mesh3D":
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
            cache = {}
            new_faces = []

            def mid(i1, i2):
                key = tuple(sorted((i1, i2)))
                if key not in cache:
                    m = (np.array(verts[i1]) + np.array(verts[i2])) * 0.5
                    verts.append(tuple(m / np.linalg.norm(m)))
                    cache[key] = len(verts) - 1
                return cache[key]

            for a, b, c in faces:
                ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
                new_faces.extend([(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)])
            faces = new_faces

        v_arr = np.array(verts, dtype=np.float32) * radius
        f_arr = np.array(faces, dtype=np.int32)
        c_arr = np.tile(np.array(hex_to_rgb(color), dtype=np.float32), (len(f_arr), 1))
        return cls(v_arr, f_arr, c_arr)

    @classmethod
    def torus(
        cls, major_radius=1.05, minor_radius=0.38, segs=24, sides=14, color="#4ade80"
    ) -> "Mesh3D":
        verts, faces = [], []
        for i in range(segs):
            theta = (2.0 * math.pi * i) / segs
            ct, st = math.cos(theta), math.sin(theta)
            for j in range(sides):
                phi = (2.0 * math.pi * j) / sides
                cp, sp = math.cos(phi), math.sin(phi)
                r = major_radius + minor_radius * cp
                verts.append((r * ct, minor_radius * sp, r * st))

        for i in range(segs):
            ni = (i + 1) % segs
            for j in range(sides):
                nj = (j + 1) % sides
                v00 = i * sides + j
                v10 = ni * sides + j
                v11 = ni * sides + nj
                v01 = i * sides + nj
                faces.extend([(v00, v11, v10), (v00, v01, v11)])

        v_arr = np.array(verts, dtype=np.float32)
        f_arr = np.array(faces, dtype=np.int32)
        c_arr = np.tile(np.array(hex_to_rgb(color), dtype=np.float32), (len(f_arr), 1))
        return cls(v_arr, f_arr, c_arr)

    @classmethod
    def cylinder(cls, radius=0.9, height=1.8, segs=24, color="#a855f7") -> "Mesh3D":
        hh = height * 0.5
        verts = [(0.0, hh, 0.0), (0.0, -hh, 0.0)]
        for i in range(segs):
            theta = (2.0 * math.pi * i) / segs
            x, z = math.cos(theta) * radius, math.sin(theta) * radius
            verts.append((x, hh, z))
            verts.append((x, -hh, z))

        faces = []
        for i in range(segs):
            ni = (i + 1) % segs
            t0, b0 = 2 + i * 2, 3 + i * 2
            t1, b1 = 2 + ni * 2, 3 + ni * 2
            faces.append((0, t1, t0))
            faces.append((1, b0, b1))
            faces.extend([(t0, t1, b1), (t0, b1, b0)])

        v_arr = np.array(verts, dtype=np.float32)
        f_arr = np.array(faces, dtype=np.int32)
        c_arr = np.tile(np.array(hex_to_rgb(color), dtype=np.float32), (len(f_arr), 1))
        return cls(v_arr, f_arr, c_arr)
