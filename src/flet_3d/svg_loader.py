#!/usr/bin/python3
# -*- coding: utf-8 -*-

import math
import re
import xml.etree.ElementTree as ET

import numpy as np

NAMED_COLORS = {
    "black": (15, 23, 42),
    "white": (248, 250, 252),
    "red": (239, 68, 68),
    "green": (34, 197, 94),
    "blue": (59, 130, 246),
    "yellow": (250, 204, 21),
    "cyan": (56, 189, 248),
    "magenta": (244, 114, 182),
    "orange": (249, 115, 22),
    "purple": (168, 85, 247),
    "gray": (148, 163, 184),
    "grey": (148, 163, 184),
}


def _parse_color(elem: ET.Element, default=(56, 189, 248)) -> tuple[float] | None:
    """Extracts RGB (0-255) from 'fill' attribute or inline 'style'. Returns None if fill='none'."""
    fill = elem.attrib.get("fill")
    style = elem.attrib.get("style", "")
    if "fill:" in style:
        for decl in style.split(";"):
            if decl.strip().startswith("fill:"):
                fill = decl.split(":", 1)[1].strip()

    if not fill:
        return tuple(float(c) for c in default)

    fill = fill.strip().lower()
    if fill == "none":
        return None
    if fill in NAMED_COLORS:
        return tuple(float(c) for c in NAMED_COLORS[fill])
    if fill.startswith("#"):
        hex_str = fill[1:]
        if len(hex_str) == 3:
            hex_str = "".join(ch * 2 for ch in hex_str)
        if len(hex_str) >= 6:
            return (
                float(int(hex_str[0:2], 16)),
                float(int(hex_str[2:4], 16)),
                float(int(hex_str[4:6], 16)),
            )
    return tuple(float(c) for c in default)


def _sample_quadratic(p0, p1, p2, steps=10):
    pts = []
    for i in range(1, steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = mt * mt * p0[0] + 2 * mt * t * p1[0] + t * t * p2[0]
        y = mt * mt * p0[1] + 2 * mt * t * p1[1] + t * t * p2[1]
        pts.append((x, y))
    return pts


def _sample_cubic(p0, p1, p2, p3, steps=14):
    pts = []
    for i in range(1, steps + 1):
        t = i / steps
        mt = 1.0 - t
        x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
        y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def _parse_path_data(d: str, curve_steps=12) -> list[list[tuple[float, float]]]:
    """Tokenizes an SVG path 'd' attribute into a list of closed 2D contours."""
    tokens = re.findall(
        r"[MmLlHhVvCcSsQqTtZz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", d
    )
    contours: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []

    idx = 0
    cmd = ""
    cx, cy = 0.0, 0.0
    sx, sy = 0.0, 0.0
    last_ctrl = None

    def next_float() -> float:
        nonlocal idx
        val = float(tokens[idx])
        idx += 1
        return val

    while idx < len(tokens):
        if tokens[idx].isalpha():
            cmd = tokens[idx]
            idx += 1

        is_rel = cmd.islower()
        op = cmd.upper()

        if op == "M":
            if len(current) >= 3:
                contours.append(current)
            x, y = next_float(), next_float()
            cx = cx + x if is_rel else x
            cy = cy + y if is_rel else y
            sx, sy = cx, cy
            current = [(cx, cy)]
            last_ctrl = None
            cmd = "l" if is_rel else "L"

        elif op == "L":
            x, y = next_float(), next_float()
            cx = cx + x if is_rel else x
            cy = cy + y if is_rel else y
            current.append((cx, cy))
            last_ctrl = None

        elif op == "H":
            x = next_float()
            cx = cx + x if is_rel else x
            current.append((cx, cy))
            last_ctrl = None

        elif op == "V":
            y = next_float()
            cy = cy + y if is_rel else y
            current.append((cx, cy))
            last_ctrl = None

        elif op == "Q":
            x1, y1, x, y = next_float(), next_float(), next_float(), next_float()
            p1 = (cx + x1, cy + y1) if is_rel else (x1, y1)
            p2 = (cx + x, cy + y) if is_rel else (x, y)
            current.extend(_sample_quadratic((cx, cy), p1, p2, steps=curve_steps))
            cx, cy = p2
            last_ctrl = p1

        elif op == "T":
            x, y = next_float(), next_float()
            p1 = (
                (2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1])
                if last_ctrl
                else (cx, cy)
            )
            p2 = (cx + x, cy + y) if is_rel else (x, y)
            current.extend(_sample_quadratic((cx, cy), p1, p2, steps=curve_steps))
            cx, cy = p2
            last_ctrl = p1

        elif op == "C":
            x1, y1, x2, y2, x, y = (next_float() for _ in range(6))
            p1 = (cx + x1, cy + y1) if is_rel else (x1, y1)
            p2 = (cx + x2, cy + y2) if is_rel else (x2, y2)
            p3 = (cx + x, cy + y) if is_rel else (x, y)
            current.extend(_sample_cubic((cx, cy), p1, p2, p3, steps=curve_steps))
            cx, cy = p3
            last_ctrl = p2

        elif op == "S":
            x2, y2, x, y = (next_float() for _ in range(4))
            p1 = (
                (2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1])
                if last_ctrl
                else (cx, cy)
            )
            p2 = (cx + x2, cy + y2) if is_rel else (x2, y2)
            p3 = (cx + x, cy + y) if is_rel else (x, y)
            current.extend(_sample_cubic((cx, cy), p1, p2, p3, steps=curve_steps))
            cx, cy = p3
            last_ctrl = p2

        elif op == "Z":
            cx, cy = sx, sy
            if len(current) >= 3:
                contours.append(current)
            current = []
            last_ctrl = None
        else:
            idx += 1

    if len(current) >= 3:
        contours.append(current)
    return contours


def _ear_clip_triangulate(
    poly: list[tuple[float, float]],
) -> list[tuple[int, int, int]]:
    """Triangulates a simple 2D polygon (convex or concave) via ear clipping."""
    cleaned = [poly[0]]
    for pt in poly[1:]:
        if math.hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1]) > 1e-5:
            cleaned.append(pt)
    if (
        len(cleaned) > 2
        and math.hypot(cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1])
        < 1e-5
    ):
        cleaned.pop()

    n = len(cleaned)
    if n < 3:
        return []

    area = sum(
        cleaned[i][0] * cleaned[(i + 1) % n][1]
        - cleaned[(i + 1) % n][0] * cleaned[i][1]
        for i in range(n)
    )
    indices = list(range(n))
    if area < 0:
        indices.reverse()

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    def point_in_tri(p, a, b, c):
        c1 = cross(a, b, p) >= -1e-6
        c2 = cross(b, c, p) >= -1e-6
        c3 = cross(c, a, p) >= -1e-6
        return c1 and c2 and c3

    tris = []
    guard = 0
    while len(indices) > 3 and guard < n * n:
        guard += 1
        ear_found = False
        m = len(indices)
        for i in range(m):
            i_prev = indices[(i - 1) % m]
            i_curr = indices[i]
            i_next = indices[(i + 1) % m]

            a, b, c = cleaned[i_prev], cleaned[i_curr], cleaned[i_next]
            if cross(a, b, c) <= 1e-7:
                continue

            if any(
                point_in_tri(cleaned[other], a, b, c)
                for other in indices
                if other not in (i_prev, i_curr, i_next)
            ):
                continue

            tris.append((i_prev, i_curr, i_next))
            indices.pop(i)
            ear_found = True
            break

        if not ear_found:
            break

    if len(indices) == 3:
        tris.append((indices[0], indices[1], indices[2]))

    return tris


def _parse_transform(transform_str: str) -> np.ndarray:
    """Parses an SVG transform attribute into a 3x3 homogeneous affine matrix."""
    mat = np.eye(3, dtype=np.float32)
    if not transform_str:
        return mat

    # Match functions like translate(10, 20), rotate(-45 50 50), matrix(a b c d e f)
    ops = re.findall(
        r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)", transform_str
    )

    for func, args_str in ops:
        nums = [
            float(v)
            for v in re.findall(r"[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?", args_str)
        ]
        m = np.eye(3, dtype=np.float32)

        if func == "translate" and len(nums) >= 1:
            tx = nums[0]
            ty = nums[1] if len(nums) >= 2 else 0.0
            m[0, 2], m[1, 2] = tx, ty

        elif func == "scale" and len(nums) >= 1:
            sx = nums[0]
            sy = nums[1] if len(nums) >= 2 else sx
            m[0, 0], m[1, 1] = sx, sy

        elif func == "rotate" and len(nums) >= 1:
            rad = math.radians(nums[0])
            c, s = math.cos(rad), math.sin(rad)
            rot = np.array(
                [
                    [c, -s, 0.0],
                    [s, c, 0.0],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )

            if len(nums) >= 3:
                cx, cy = nums[1], nums[2]
                t1 = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], dtype=np.float32)
                t2 = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float32)
                m = t1 @ rot @ t2
            else:
                m = rot

        elif func == "skewX" and len(nums) >= 1:
            m[0, 1] = math.tan(math.radians(nums[0]))

        elif func == "skewY" and len(nums) >= 1:
            m[1, 0] = math.tan(math.radians(nums[0]))

        elif func == "matrix" and len(nums) >= 6:
            a, b, c, d, e, f = nums[:6]
            m = np.array(
                [
                    [a, c, e],
                    [b, d, f],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )

        mat = mat @ m

    return mat


def _apply_matrix(
    poly: list[tuple[float, float]], mat: np.ndarray
) -> list[tuple[float, float]]:
    """Applies a 3x3 affine matrix to a 2D contour and flips SVG Y-down to Y-up."""
    pts = np.array(poly, dtype=np.float32)
    ones = np.ones((len(pts), 1), dtype=np.float32)
    transformed = (np.hstack([pts, ones]) @ mat.T)[:, :2]
    # Flip SVG Y-down to flet2d Y-up
    return [(float(x), float(-y)) for x, y in transformed]


def load_svg(
    filepath: str,
    target_size=400.0,
    curve_steps=12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Imports an SVG file with full nested <g transform="..."> and inherited fill support.
    Returns (vertices, faces, colors, z_layers, object_ids).
    """
    tree = ET.parse(filepath)
    root = tree.getroot()

    all_verts: list[tuple[float, float]] = []
    all_faces: list[tuple[int, int, int]] = []
    all_colors: list[tuple[float, float, float]] = []
    all_layers: list[int] = []
    all_ids: list[int] = []

    z_counter = 0
    obj_counter = 1

    def walk_node(
        elem: ET.Element,
        parent_mat: np.ndarray,
        inherited_color: tuple[float, float, float] | None,
    ):
        nonlocal z_counter, obj_counter

        tag = elem.tag.split("}")[-1].lower()
        if tag in ("defs", "clippath", "mask", "style", "title", "desc"):
            return

        # Combine parent transform with this node's local transform
        local_mat = _parse_transform(elem.attrib.get("transform", ""))
        world_mat = parent_mat @ local_mat

        # Resolve fill color (explicit attribute overrides inherited <g> fill)
        has_fill_attr = "fill" in elem.attrib or "fill:" in elem.attrib.get("style", "")
        if has_fill_attr:
            active_color = _parse_color(elem, default=inherited_color or (56, 189, 248))
        else:
            active_color = (
                inherited_color if inherited_color is not None else (56.0, 189.0, 248.0)
            )

        # Recurse into <g> / <svg> container groups
        if tag in ("svg", "g", "a", "switch"):
            for child in elem:
                walk_node(child, world_mat, active_color)
            return

        if active_color is None:
            return

        contours: list[list[tuple[float, float]]] = []

        if tag == "path" and "d" in elem.attrib:
            contours = _parse_path_data(elem.attrib["d"], curve_steps=curve_steps)

        elif tag == "rect":
            x = float(elem.attrib.get("x", 0))
            y = float(elem.attrib.get("y", 0))
            w = float(elem.attrib.get("width", 0))
            h = float(elem.attrib.get("height", 0))
            if w > 0 and h > 0:
                contours = [[(x, y), (x + w, y), (x + w, y + h), (x, y + h)]]

        elif tag in ("circle", "ellipse"):
            cx = float(elem.attrib.get("cx", 0))
            cy = float(elem.attrib.get("cy", 0))
            rx = float(elem.attrib.get("r", elem.attrib.get("rx", 0)))
            ry = float(elem.attrib.get("r", elem.attrib.get("ry", 0)))
            if rx > 0 and ry > 0:
                steps = max(16, curve_steps * 2)
                contours = [
                    [
                        (
                            cx + math.cos(2 * math.pi * i / steps) * rx,
                            cy + math.sin(2 * math.pi * i / steps) * ry,
                        )
                        for i in range(steps)
                    ]
                ]

        elif tag == "polygon" and "points" in elem.attrib:
            nums = [
                float(v)
                for v in re.findall(r"[-+]?(?:\d*\.\d+|\d+)", elem.attrib["points"])
            ]
            if len(nums) >= 6:
                contours = [
                    [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
                ]

        for poly in contours:
            transformed = _apply_matrix(poly, world_mat)
            tris = _ear_clip_triangulate(transformed)
            if not tris:
                continue

            cleaned = [transformed[0]]
            for pt in transformed[1:]:
                if math.hypot(pt[0] - cleaned[-1][0], pt[1] - cleaned[-1][1]) > 1e-5:
                    cleaned.append(pt)
            if (
                len(cleaned) > 2
                and math.hypot(
                    cleaned[0][0] - cleaned[-1][0], cleaned[0][1] - cleaned[-1][1]
                )
                < 1e-5
            ):
                cleaned.pop()

            base_idx = len(all_verts)
            all_verts.extend(cleaned)
            all_faces.extend(
                [(a + base_idx, b + base_idx, c + base_idx) for a, b, c in tris]
            )
            all_colors.extend([active_color] * len(tris))
            all_layers.extend([z_counter] * len(tris))
            all_ids.extend([obj_counter] * len(tris))

            z_counter += 1
            obj_counter += 1

    walk_node(root, np.eye(3, dtype=np.float32), None)

    if not all_verts or not all_faces:
        raise ValueError(f"No valid filled shapes found in '{filepath}'")

    vertices = np.array(all_verts, dtype=np.float32)
    faces = np.array(all_faces, dtype=np.int32)
    colors = np.array(all_colors, dtype=np.float32)
    z_layers = np.array(all_layers, dtype=np.int32)
    object_ids = np.array(all_ids, dtype=np.int32)

    if target_size is not None:
        bbox_min = vertices.min(axis=0)
        bbox_max = vertices.max(axis=0)
        center = (bbox_min + bbox_max) * 0.5
        max_extent = float((bbox_max - bbox_min).max())
        if max_extent > 1e-6:
            vertices = ((vertices - center) / max_extent) * target_size

    return vertices, faces, colors, z_layers, object_ids
