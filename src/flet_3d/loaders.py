#!/usr/bin/python3
# -*- coding: utf-8 -*-

import math
import os

import numpy as np


def parse_mtl(mtl_path: str) -> dict[str, tuple[float, float, float]]:
    """Parses a Wavefront .mtl file and returns {material_name: (R, G, B)} in 0-255 range."""
    materials: dict[str, tuple[float, float, float]] = {}
    current_mtl = None

    if not os.path.isfile(mtl_path):
        return materials

    with open(mtl_path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue

            parts = line.split()
            prefix = parts[0]

            if prefix == "newmtl" and len(parts) >= 2:
                current_mtl = " ".join(parts[1:])
                materials[current_mtl] = (200.0, 200.0, 200.0)

            elif prefix == "Kd" and current_mtl and len(parts) >= 4:
                r = float(parts[1]) * 255.0
                g = float(parts[2]) * 255.0
                b = float(parts[3]) * 255.0
                materials[current_mtl] = (r, g, b)

    return materials


def load_obj_with_progress(
    filepath: str,
    progress_state: dict,
    default_color=(56, 189, 248),
    target_size=4.5,
    offset=(0.0, 1.0, 0.0),
    flip_winding=False,
    max_tris=25_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Loads a Wavefront .obj file with byte-level progress tracking and automatic
    triangle budget decimation so multi-million-triangle files render smoothly.
    Returns (vertices, faces, colors, object_ids, original_tri_count).
    """
    raw_verts = []
    tri_faces = []
    tri_colors = []

    materials = {}
    active_color = tuple(float(c) for c in default_color)
    obj_dir = os.path.dirname(os.path.abspath(filepath))

    total_bytes = max(1, os.path.getsize(filepath))
    bytes_read = 0
    line_count = 0

    progress_state["value"] = 0.0
    progress_state["status"] = "Reading geometry data..."

    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            bytes_read += len(line)
            line_count += 1

            # Update shared progress dict every 4,000 lines (~0% to 82%)
            if line_count % 4000 == 0:
                pct = min(0.82, (bytes_read / total_bytes) * 0.82)
                mb_read = bytes_read / (1024 * 1024)
                mb_total = total_bytes / (1024 * 1024)
                progress_state["value"] = pct
                progress_state["status"] = (
                    f"Parsing geometry ({mb_read:.1f} / {mb_total:.1f} MB)..."
                )

            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue

            parts = stripped.split()
            prefix = parts[0]

            if prefix == "mtllib" and len(parts) >= 2:
                mtl_filename = " ".join(parts[1:])
                materials.update(parse_mtl(os.path.join(obj_dir, mtl_filename)))

            elif prefix == "usemtl" and len(parts) >= 2:
                mtl_name = " ".join(parts[1:])
                active_color = materials.get(
                    mtl_name, tuple(float(c) for c in default_color)
                )

            elif prefix == "v" and len(parts) >= 4:
                raw_verts.append((float(parts[1]), float(parts[2]), float(parts[3])))

            elif prefix == "f" and len(parts) >= 4:
                face_indices = []
                for token in parts[1:]:
                    v_idx = int(token.split("/")[0])
                    face_indices.append(
                        v_idx - 1 if v_idx > 0 else len(raw_verts) + v_idx
                    )

                v0 = face_indices[0]
                for i in range(1, len(face_indices) - 1):
                    if flip_winding:
                        tri_faces.append((v0, face_indices[i + 1], face_indices[i]))
                    else:
                        tri_faces.append((v0, face_indices[i], face_indices[i + 1]))
                    tri_colors.append(active_color)

    if not raw_verts or not tri_faces:
        raise ValueError(f"No valid geometry found in '{filepath}'")

    original_tri_count = len(tri_faces)

    progress_state["value"] = 0.86
    progress_state["status"] = (
        f"Allocating NumPy buffers ({original_tri_count:,} tris)..."
    )

    vertices = np.array(raw_verts, dtype=np.float32)
    faces = np.array(tri_faces, dtype=np.int32)
    colors = np.array(tri_colors, dtype=np.float32)

    # Automatic triangle budget decimation for massive files (e.g., 250MB+ scans)
    if max_tris and original_tri_count > max_tris:
        step = math.ceil(original_tri_count / max_tris)
        progress_state["value"] = 0.91
        progress_state["status"] = (
            f"Decimating {original_tri_count:,} -> ~{original_tri_count // step:,} tris..."
        )
        faces = faces[::step]
        colors = colors[::step]

    progress_state["value"] = 0.96
    progress_state["status"] = "Normalizing bounding box..."

    if target_size is not None:
        bbox_min = vertices.min(axis=0)
        bbox_max = vertices.max(axis=0)
        center = (bbox_min + bbox_max) * 0.5
        max_extent = float((bbox_max - bbox_min).max())

        if max_extent > 1e-6:
            vertices = ((vertices - center) / max_extent) * target_size

    if offset != (0.0, 0.0, 0.0):
        vertices += np.array(offset, dtype=np.float32)

    object_ids = np.ones(len(faces), dtype=np.int32)
    progress_state["value"] = 1.0
    progress_state["status"] = "Complete!"
    return vertices, faces, colors, object_ids, original_tri_count


class SceneBuilder3D:
    """
    Helper to declaratively compose 3D primitives into a single mesh buffer.
    Ideal for building custom 3D UI widgets (cards, buttons, logos).
    """

    def __init__(self):
        self.verts: list[tuple[float, float, float]] = []
        self.faces: list[tuple[int, int, int]] = []
        self.colors: list[tuple[float, float, float]] = []

    def add_cube(self, cx, cy, cz, size, color):
        s = size * 0.5
        idx = len(self.verts)
        self.verts.extend(
            [
                (cx - s, cy - s, cz - s),
                (cx + s, cy - s, cz - s),
                (cx + s, cy + s, cz - s),
                (cx - s, cy + s, cz - s),
                (cx - s, cy - s, cz + s),
                (cx + s, cy - s, cz + s),
                (cx + s, cy + s, cz + s),
                (cx - s, cy + s, cz + s),
            ]
        )
        # 6 faces (12 triangles)
        indices = [
            (0, 1, 2),
            (0, 2, 3),
            (4, 5, 6),
            (4, 6, 7),  # Front, Back
            (0, 4, 5),
            (0, 5, 1),
            (3, 2, 6),
            (3, 6, 7),  # Top, Bottom
            (0, 3, 7),
            (0, 7, 4),
            (1, 5, 6),
            (1, 6, 2),  # Left, Right
        ]
        for tri in indices:
            self.faces.append(tuple(i + idx for i in tri))
            self.colors.append(color)

    def add_octahedron(self, cx, cy, cz, r, color):
        idx = len(self.verts)
        self.verts.extend(
            [
                (cx, cy + r, cz),
                (cx, cy - r, cz),
                (cx + r, cy, cz),
                (cx - r, cy, cz),
                (cx, cy, cz + r),
                (cx, cy, cz - r),
            ]
        )
        indices = [
            (0, 4, 2),
            (0, 2, 5),
            (0, 5, 3),
            (0, 3, 4),
            (1, 2, 4),
            (1, 5, 2),
            (1, 3, 5),
            (1, 4, 3),
        ]
        for tri in indices:
            self.faces.append(tuple(i + idx for i in tri))
            self.colors.append(color)

    def build(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.array(self.verts, dtype=np.float32),
            np.array(self.faces, dtype=np.int32),
            np.array(self.colors, dtype=np.float32),
        )


class SceneBuilder2D:
    """Helper to compose quads, regular polygons, and circles into vectorized 2D buffers."""

    def __init__(self):
        self.verts: list[tuple[float, float]] = []
        self.faces: list[tuple[int, int, int]] = []
        self.colors: list[tuple[float, float, float]] = []
        self.z_layers: list[int] = []
        self.object_ids: list[int] = []

    def add_rect(
        self, cx: float, cy: float, w: float, h: float, color, z_layer=0, obj_id=0
    ):
        idx = len(self.verts)
        hw, hh = w * 0.5, h * 0.5
        self.verts.extend(
            [
                (cx - hw, cy - hh),
                (cx + hw, cy - hh),
                (cx + hw, cy + hh),
                (cx - hw, cy + hh),
            ]
        )
        self.faces.extend([(idx, idx + 1, idx + 2), (idx, idx + 2, idx + 3)])
        self.colors.extend([color] * 2)
        self.z_layers.extend([z_layer] * 2)
        self.object_ids.extend([obj_id] * 2)

    def add_polygon(
        self,
        cx: float,
        cy: float,
        radius: float,
        sides: int,
        color,
        z_layer=0,
        obj_id=0,
        rotation=0.0,
    ):
        idx = len(self.verts)
        self.verts.append((cx, cy))
        for i in range(sides):
            theta = rotation + (2.0 * math.pi * i) / sides
            self.verts.append(
                (cx + math.cos(theta) * radius, cy + math.sin(theta) * radius)
            )

        for i in range(sides):
            v1 = idx + 1 + i
            v2 = idx + 1 + ((i + 1) % sides)
            self.faces.append((idx, v1, v2))
            self.colors.append(color)
            self.z_layers.append(z_layer)
            self.object_ids.append(obj_id)

    def build(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return (
            np.array(self.verts, dtype=np.float32),
            np.array(self.faces, dtype=np.int32),
            np.array(self.colors, dtype=np.float32),
            np.array(self.z_layers, dtype=np.int32),
            np.array(self.object_ids, dtype=np.int32),
        )
