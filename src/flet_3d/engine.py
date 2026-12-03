#!/usr/bin/python3
# -*- coding: utf-8 -*-

from dataclasses import dataclass

import flet as ft
import flet.canvas as cv
import numpy as np

from .camera import Camera2D, Camera6DOF


@dataclass
class RenderStats3D:
    total_tris: int = 0
    after_backface: int = 0
    after_near_clip: int = 0
    visible_tris: int = 0
    draw_calls: int = 0


class VectorizedEngine3D:
    def __init__(
        self,
        width: float | int = 960,
        height: float | int = 680,
        quantize_step=4,
        specular_power=16.0,
    ):
        self.width = width
        self.height = height
        self.fov = 620.0
        self.near_plane = 0.2
        self.quantize_step = quantize_step
        self.specular_power = specular_power

        light = np.array([0.4, 0.8, -0.5], dtype=np.float32)
        self.light_dir = light / np.linalg.norm(light)

        self.show_solid = True
        self.show_wireframe = False
        self.show_normals = False
        self.normal_length = 0.25

        # Reusable Paint caches to avoid per-frame Python allocations
        self._fill_paint_cache: dict[int, ft.Paint] = {}
        self._wire_paint = ft.Paint(color="#38bdf8", stroke_width=1.2)
        self._wire_overlay_paint = ft.Paint(color="#7038bdf8", stroke_width=1.0)
        self._normal_paint = ft.Paint(color="#facc15", stroke_width=1.2)

    def _get_fill_paint(self, rgb_int: int) -> ft.Paint:
        paint = self._fill_paint_cache.get(rgb_int)
        if paint is None:
            paint = ft.Paint(
                color=f"#{rgb_int:06x}",
                style=ft.PaintingStyle.FILL,
                stroke_width=0.5,
            )
            self._fill_paint_cache[rgb_int] = paint
        return paint

    def _clip_near_plane(
        self, v0: np.ndarray, v1: np.ndarray, v2: np.ndarray, attrs: np.ndarray
    ):
        z_near = self.near_plane
        in0 = v0[:, 2] >= z_near
        in1 = v1[:, 2] >= z_near
        in2 = v2[:, 2] >= z_near

        inside_count = (
            in0.astype(np.int32) + in1.astype(np.int32) + in2.astype(np.int32)
        )

        m3 = inside_count == 3
        out_v0 = [v0[m3]]
        out_v1 = [v1[m3]]
        out_v2 = [v2[m3]]
        out_attr = [attrs[m3]]

        def intersect_plane(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            t = ((z_near - a[:, 2]) / (b[:, 2] - a[:, 2]))[:, None]
            return a + t * (b - a)

        m1 = inside_count == 1
        if np.any(m1):
            a0, a1, a2 = v0[m1], v1[m1], v2[m1]
            at1 = attrs[m1]
            i0, i1 = in0[m1], in1[m1]

            A = np.where(i0[:, None], a0, np.where(i1[:, None], a1, a2))
            B = np.where(i0[:, None], a1, np.where(i1[:, None], a2, a0))
            C = np.where(i0[:, None], a2, np.where(i1[:, None], a0, a1))

            out_v0.append(A)
            out_v1.append(intersect_plane(A, B))
            out_v2.append(intersect_plane(A, C))
            out_attr.append(at1)

        m2 = inside_count == 2
        if np.any(m2):
            a0, a1, a2 = v0[m2], v1[m2], v2[m2]
            at2 = attrs[m2]
            o0, o1 = ~in0[m2], ~in1[m2]

            A = np.where(o0[:, None], a1, np.where(o1[:, None], a2, a0))
            B = np.where(o0[:, None], a2, np.where(o1[:, None], a0, a1))
            C = np.where(o0[:, None], a0, np.where(o1[:, None], a1, a2))

            AC = intersect_plane(A, C)
            BC = intersect_plane(B, C)

            out_v0.extend([A, A])
            out_v1.extend([B, BC])
            out_v2.extend([BC, AC])
            out_attr.extend([at2, at2])

        return (
            np.concatenate(out_v0, axis=0),
            np.concatenate(out_v1, axis=0),
            np.concatenate(out_v2, axis=0),
            np.concatenate(out_attr, axis=0),
        )

    def render(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        colors: np.ndarray,
        camera: Camera6DOF,
    ) -> tuple[list, RenderStats3D]:
        stats = RenderStats3D(total_tris=len(faces))
        if len(faces) == 0:
            return [], stats

        view_mat = camera.get_view_matrix()

        # 1. Transform vertices to View Space
        ones = np.ones((vertices.shape[0], 1), dtype=np.float32)
        view_verts = (np.hstack([vertices, ones]) @ view_mat.T)[:, :3]

        tris = view_verts[faces]
        v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]

        # 2. Trivial near-plane reject
        any_in_front = (
            (v0[:, 2] >= self.near_plane)
            | (v1[:, 2] >= self.near_plane)
            | (v2[:, 2] >= self.near_plane)
        )
        if not np.any(any_in_front):
            return [], stats

        v0, v1, v2 = v0[any_in_front], v1[any_in_front], v2[any_in_front]
        tri_colors = colors[any_in_front]

        # 3. Back-face culling
        normals = np.cross(v1 - v0, v2 - v0)
        lengths = np.linalg.norm(normals, axis=1, keepdims=True)
        valid = lengths[:, 0] > 1e-6
        normals = np.where(valid[:, None], normals / np.maximum(lengths, 1e-6), 0)

        facing = (np.einsum("ij,ij->i", normals, v0) < 0) & valid
        if not np.any(facing):
            return [], stats

        v0, v1, v2 = v0[facing], v1[facing], v2[facing]
        normals = normals[facing]
        tri_colors = tri_colors[facing]
        stats.after_backface = len(v0)

        # 4. Blinn-Phong Diffuse + Specular Shading & Quantization
        view_light = view_mat[:3, :3] @ self.light_dir
        diffuse = np.clip(normals @ view_light, 0.0, 1.0)

        # Halfway vector between light and viewer (0, 0, -1 in View Space)
        halfway = view_light + np.array([0.0, 0.0, -1.0], dtype=np.float32)
        halfway /= np.maximum(np.linalg.norm(halfway), 1e-6)
        specular = (np.clip(normals @ halfway, 0.0, 1.0) ** self.specular_power) * 0.35

        shades = np.clip(0.22 + 0.78 * diffuse, 0.2, 1.0)[:, None]
        raw_rgb = np.clip(
            tri_colors * shades + (specular[:, None] * 255.0), 0, 255
        ).astype(np.uint8)
        shaded_rgb = (
            ((raw_rgb // self.quantize_step) * self.quantize_step)
            if self.quantize_step > 1
            else raw_rgb
        )

        # 5. Sutherland-Hodgman Near-Plane Clipping
        v0, v1, v2, packed_attrs = self._clip_near_plane(
            v0, v1, v2, np.hstack([shaded_rgb.astype(np.float32), normals])
        )
        if len(v0) == 0:
            return [], stats

        shaded_rgb = packed_attrs[:, :3].astype(np.uint8)
        normals = packed_attrs[:, 3:6]
        stats.after_near_clip = len(v0)

        # 6. Perspective Projection
        cx, cy = self.width * 0.5, self.height * 0.5
        inv_z0 = self.fov / v0[:, 2]
        inv_z1 = self.fov / v1[:, 2]
        inv_z2 = self.fov / v2[:, 2]

        sx0, sy0 = v0[:, 0] * inv_z0 + cx, -v0[:, 1] * inv_z0 + cy
        sx1, sy1 = v1[:, 0] * inv_z1 + cx, -v1[:, 1] * inv_z1 + cy
        sx2, sy2 = v2[:, 0] * inv_z2 + cx, -v2[:, 1] * inv_z2 + cy

        # 7. 2D Screen-Bounds Frustum Culling
        min_x = np.minimum(np.minimum(sx0, sx1), sx2)
        max_x = np.maximum(np.maximum(sx0, sx1), sx2)
        min_y = np.minimum(np.minimum(sy0, sy1), sy2)
        max_y = np.maximum(np.maximum(sy0, sy1), sy2)

        on_screen = (
            (max_x >= 0.0)
            & (min_x <= self.width)
            & (max_y >= 0.0)
            & (min_y <= self.height)
            & ((max_x - min_x) > 0.25)
            & ((max_y - min_y) > 0.25)
        )
        if not np.any(on_screen):
            return [], stats

        v0, v1, v2 = v0[on_screen], v1[on_screen], v2[on_screen]
        sx0, sy0 = sx0[on_screen], sy0[on_screen]
        sx1, sy1 = sx1[on_screen], sy1[on_screen]
        sx2, sy2 = sx2[on_screen], sy2[on_screen]
        shaded_rgb = shaded_rgb[on_screen]
        normals = normals[on_screen]
        stats.visible_tris = len(sx0)

        # 8. Painter's Depth Sort & 0.1px Coordinate Rounding (Shrinks Flet IPC Payloads)
        avg_z = (v0[:, 2] + v1[:, 2] + v2[:, 2]) / 3.0
        order = np.argsort(-avg_z)

        rx0 = np.round(sx0[order], 1)
        ry0 = np.round(sy0[order], 1)
        rx1 = np.round(sx1[order], 1)
        ry1 = np.round(sy1[order], 1)
        rx2 = np.round(sx2[order], 1)
        ry2 = np.round(sy2[order], 1)
        shaded_rgb = shaded_rgb[order]

        shapes = []

        # 9. Run-Length Batched Solid Pass with Cached Paints
        if self.show_solid:
            x0, y0 = rx0.tolist(), ry0.tolist()
            x1, y1 = rx1.tolist(), ry1.tolist()
            x2, y2 = rx2.tolist(), ry2.tolist()

            rgb_int = (
                (shaded_rgb[:, 0].astype(np.int32) << 16)
                | (shaded_rgb[:, 1].astype(np.int32) << 8)
                | shaded_rgb[:, 2].astype(np.int32)
            ).tolist()

            MoveTo, LineTo, Close = cv.Path.MoveTo, cv.Path.LineTo, cv.Path.Close
            current_color = None
            current_elements = []

            for i, col in enumerate(rgb_int):
                if col != current_color:
                    if current_elements:
                        shapes.append(
                            cv.Path(
                                elements=current_elements,
                                paint=self._get_fill_paint(current_color),
                            )
                        )
                    current_color = col
                    current_elements = []

                current_elements.extend(
                    (
                        MoveTo(x0[i], y0[i]),
                        LineTo(x1[i], y1[i]),
                        LineTo(x2[i], y2[i]),
                        Close(),
                    )
                )

            if current_elements:
                shapes.append(
                    cv.Path(
                        elements=current_elements,
                        paint=self._get_fill_paint(current_color),
                    )
                )

        # 10. Fast Single-Draw-Call Wireframe via cv.Points(PointMode.LINES)
        if self.show_wireframe:
            # Stack triangle corners: (M, 3, 2) -> edge pairs (M, 3, 2, 2) -> flat (6*M, 2)
            corners = np.stack(
                [
                    np.column_stack([rx0, ry0]),
                    np.column_stack([rx1, ry1]),
                    np.column_stack([rx2, ry2]),
                ],
                axis=1,
            )
            edge_pairs = np.stack([corners, np.roll(corners, -1, axis=1)], axis=2)
            line_pts = [tuple(p) for p in edge_pairs.reshape(-1, 2).tolist()]

            shapes.append(
                cv.Points(
                    points=line_pts,
                    point_mode=cv.PointMode.LINES,
                    paint=(
                        self._wire_overlay_paint
                        if self.show_solid
                        else self._wire_paint
                    ),
                )
            )

        # 11. Fast Face Normals via cv.Points(PointMode.LINES)
        if self.show_normals:
            centroids = (v0[order] + v1[order] + v2[order]) / 3.0
            tips = centroids + normals[order] * self.normal_length
            tips[:, 2] = np.maximum(tips[:, 2], self.near_plane * 0.5)

            inv_zc = self.fov / centroids[:, 2]
            inv_zt = self.fov / tips[:, 2]

            p0 = np.column_stack(
                [
                    np.round(centroids[:, 0] * inv_zc + cx, 1),
                    np.round(-centroids[:, 1] * inv_zc + cy, 1),
                ]
            )
            p1 = np.column_stack(
                [
                    np.round(tips[:, 0] * inv_zt + cx, 1),
                    np.round(-tips[:, 1] * inv_zt + cy, 1),
                ]
            )
            norm_pts = [
                tuple(p) for p in np.stack([p0, p1], axis=1).reshape(-1, 2).tolist()
            ]

            shapes.append(
                cv.Points(
                    points=norm_pts,
                    point_mode=cv.PointMode.LINES,
                    paint=self._normal_paint,
                )
            )

        stats.draw_calls = len(shapes)
        return shapes, stats

    def pick(
        self,
        click_x: float,
        click_y: float,
        vertices: np.ndarray,
        faces: np.ndarray,
        camera: Camera6DOF,
    ) -> dict | None:
        """Möller–Trumbore ray-triangle intersection from 2D screen coordinates."""
        if len(faces) == 0:
            return None

        view_mat = camera.get_view_matrix()

        ones = np.ones((vertices.shape[0], 1), dtype=np.float32)
        view_verts = (np.hstack([vertices, ones]) @ view_mat.T)[:, :3]

        tris = view_verts[faces]
        v0, v1, v2 = tris[:, 0], tris[:, 1], tris[:, 2]

        rx = (click_x - self.width * 0.5) / self.fov
        ry = -(click_y - self.height * 0.5) / self.fov
        ray_dir = np.array([rx, ry, 1.0], dtype=np.float32)
        ray_dir /= np.linalg.norm(ray_dir)

        e1 = v1 - v0
        e2 = v2 - v0

        pvec = np.cross(ray_dir, e2)
        det = np.einsum("ij,ij->i", e1, pvec)

        valid = det > 1e-6
        if not np.any(valid):
            return None

        inv_det = np.where(valid, 1.0 / np.maximum(det, 1e-6), 0.0)

        tvec = -v0
        u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
        valid &= (u >= 0.0) & (u <= 1.0)

        qvec = np.cross(tvec, e1)
        v = (qvec @ ray_dir) * inv_det
        valid &= (v >= 0.0) & ((u + v) <= 1.0)

        t = np.einsum("ij,ij->i", e2, qvec) * inv_det
        valid &= t >= self.near_plane

        if not np.any(valid):
            return None

        valid_indices = np.where(valid)[0]
        closest_local = np.argmin(t[valid_indices])
        hit_face_idx = int(valid_indices[closest_local])
        hit_t = float(t[hit_face_idx])

        view_hit = np.append(ray_dir * hit_t, 1.0).astype(np.float32)
        world_hit = (np.linalg.inv(view_mat) @ view_hit)[:3]

        return {
            "face_index": hit_face_idx,
            "distance": hit_t,
            "world_point": world_hit,
        }


@dataclass
class RenderStats2D:
    total_tris: int = 0
    visible_tris: int = 0
    draw_calls: int = 0


class VectorizedEngine2D:
    """
    Vectorized 2D triangle batch renderer with 2D frustum culling,
    Z-layer sorting, cached Paint objects, fast PointMode.LINES wireframes/grids,
    and barycentric point picking.
    """

    def __init__(self, width: float | int = 960, height: float | int = 680):
        self.width = width
        self.height = height
        self.show_solid = True
        self.show_wireframe = False
        self.show_grid = True

        # Reusable Paint caches to eliminate per-frame Python allocations
        self._fill_paint_cache: dict[int, ft.Paint] = {}
        self._grid_paint = ft.Paint(color="#1e293b", stroke_width=1.0)
        self._wire_paint = ft.Paint(color="#38bdf8", stroke_width=1.2)
        self._wire_overlay_paint = ft.Paint(color="#8038bdf8", stroke_width=1.0)

    def _get_fill_paint(self, rgb_int: int) -> ft.Paint:
        paint = self._fill_paint_cache.get(rgb_int)
        if paint is None:
            paint = ft.Paint(
                color=f"#{rgb_int:06x}",
                style=ft.PaintingStyle.FILL,
                stroke_width=0.5,
            )
            self._fill_paint_cache[rgb_int] = paint
        return paint

    def _build_grid_shape(self, camera: Camera2D, spacing=100.0) -> cv.Points | None:
        """Builds the adaptive infinite world grid in a single vectorized PointMode.LINES draw call."""
        if not self.show_grid or camera.zoom < 0.15:
            return None

        tl = camera.screen_to_world(0, 0, self.width, self.height)
        br = camera.screen_to_world(self.width, self.height, self.width, self.height)
        tr = camera.screen_to_world(self.width, 0, self.width, self.height)
        bl = camera.screen_to_world(0, self.height, self.width, self.height)

        xs = (tl[0], br[0], tr[0], bl[0])
        ys = (tl[1], br[1], tr[1], bl[1])
        min_x, max_x = min(xs), max(xs)
        min_y, max_y = min(ys), max(ys)

        if (max_x - min_x) / spacing > 80:
            spacing *= 5.0

        start_x = (int(min_x // spacing) - 1) * spacing
        end_x = (int(max_x // spacing) + 2) * spacing
        start_y = (int(min_y // spacing) - 1) * spacing
        end_y = (int(max_y // spacing) + 2) * spacing

        gx = np.arange(start_x, end_x + spacing * 0.5, spacing, dtype=np.float32)
        gy = np.arange(start_y, end_y + spacing * 0.5, spacing, dtype=np.float32)

        if len(gx) == 0 and len(gy) == 0:
            return None

        # Build vertical and horizontal world-space line endpoint pairs: (K, 2, 3)
        segments = []
        if len(gx) > 0:
            v_p0 = np.column_stack([gx, np.full_like(gx, start_y), np.ones_like(gx)])
            v_p1 = np.column_stack([gx, np.full_like(gx, end_y), np.ones_like(gx)])
            segments.append(np.stack([v_p0, v_p1], axis=1))

        if len(gy) > 0:
            h_p0 = np.column_stack([np.full_like(gy, start_x), gy, np.ones_like(gy)])
            h_p1 = np.column_stack([np.full_like(gy, end_x), gy, np.ones_like(gy)])
            segments.append(np.stack([h_p0, h_p1], axis=1))

        world_pts = np.concatenate(segments, axis=0).reshape(-1, 3)
        view_mat = camera.get_view_matrix(self.width, self.height)
        screen_pts = np.round((world_pts @ view_mat.T)[:, :2], 1)

        return cv.Points(
            points=[tuple(p) for p in screen_pts.tolist()],
            point_mode=cv.PointMode.LINES,
            paint=self._grid_paint,
        )

    def render(
        self,
        vertices: np.ndarray,
        faces: np.ndarray,
        colors: np.ndarray,
        z_layers: np.ndarray,
        camera: Camera2D,
    ) -> tuple[list, RenderStats2D]:
        stats = RenderStats2D(total_tris=len(faces))
        shapes = []

        grid_shape = self._build_grid_shape(camera)
        if grid_shape is not None:
            shapes.append(grid_shape)

        if len(faces) == 0:
            stats.draw_calls = len(shapes)
            return shapes, stats

        # 1. Transform 2D vertices to Screen Space via 3x3 affine matrix
        view_mat = camera.get_view_matrix(self.width, self.height)
        ones = np.ones((vertices.shape[0], 1), dtype=np.float32)
        screen_verts = (np.hstack([vertices, ones]) @ view_mat.T)[:, :2]

        tris = screen_verts[faces]
        sx0, sy0 = tris[:, 0, 0], tris[:, 0, 1]
        sx1, sy1 = tris[:, 1, 0], tris[:, 1, 1]
        sx2, sy2 = tris[:, 2, 0], tris[:, 2, 1]

        # 2. 2D Screen-Bounds Frustum Culling (AABB vs Viewport)
        min_x = np.minimum(np.minimum(sx0, sx1), sx2)
        max_x = np.maximum(np.maximum(sx0, sx1), sx2)
        min_y = np.minimum(np.minimum(sy0, sy1), sy2)
        max_y = np.maximum(np.maximum(sy0, sy1), sy2)

        on_screen = (
            (max_x >= 0.0)
            & (min_x <= self.width)
            & (max_y >= 0.0)
            & (min_y <= self.height)
            & ((max_x - min_x) > 0.25)
            & ((max_y - min_y) > 0.25)
        )
        if not np.any(on_screen):
            stats.draw_calls = len(shapes)
            return shapes, stats

        sx0, sy0 = sx0[on_screen], sy0[on_screen]
        sx1, sy1 = sx1[on_screen], sy1[on_screen]
        sx2, sy2 = sx2[on_screen], sy2[on_screen]
        tri_colors = colors[on_screen].astype(np.uint8)
        tri_layers = z_layers[on_screen]
        stats.visible_tris = len(sx0)

        # 3. Z-Layer Painter's Sort & 0.1px Coordinate Rounding (Shrinks Flet IPC Payloads)
        order = np.argsort(tri_layers, kind="stable")
        rx0 = np.round(sx0[order], 1)
        ry0 = np.round(sy0[order], 1)
        rx1 = np.round(sx1[order], 1)
        ry1 = np.round(sy1[order], 1)
        rx2 = np.round(sx2[order], 1)
        ry2 = np.round(sy2[order], 1)
        tri_colors = tri_colors[order]

        # 4. Run-Length Draw-Call Batching with Cached Paints
        if self.show_solid:
            x0, y0 = rx0.tolist(), ry0.tolist()
            x1, y1 = rx1.tolist(), ry1.tolist()
            x2, y2 = rx2.tolist(), ry2.tolist()

            rgb_int = (
                (tri_colors[:, 0].astype(np.int32) << 16)
                | (tri_colors[:, 1].astype(np.int32) << 8)
                | tri_colors[:, 2].astype(np.int32)
            ).tolist()

            MoveTo, LineTo, Close = cv.Path.MoveTo, cv.Path.LineTo, cv.Path.Close
            current_color = None
            current_elements = []

            for i, col in enumerate(rgb_int):
                if col != current_color:
                    if current_elements:
                        shapes.append(
                            cv.Path(
                                elements=current_elements,
                                paint=self._get_fill_paint(current_color),
                            )
                        )
                    current_color = col
                    current_elements = []

                current_elements.extend(
                    (
                        MoveTo(x0[i], y0[i]),
                        LineTo(x1[i], y1[i]),
                        LineTo(x2[i], y2[i]),
                        Close(),
                    )
                )

            if current_elements:
                shapes.append(
                    cv.Path(
                        elements=current_elements,
                        paint=self._get_fill_paint(current_color),
                    )
                )

        # 5. Fast Single-Draw-Call Wireframe via cv.Points(PointMode.LINES)
        if self.show_wireframe:
            corners = np.stack(
                [
                    np.column_stack([rx0, ry0]),
                    np.column_stack([rx1, ry1]),
                    np.column_stack([rx2, ry2]),
                ],
                axis=1,
            )
            edge_pairs = np.stack([corners, np.roll(corners, -1, axis=1)], axis=2)
            line_pts = [tuple(p) for p in edge_pairs.reshape(-1, 2).tolist()]

            shapes.append(
                cv.Points(
                    points=line_pts,
                    point_mode=cv.PointMode.LINES,
                    paint=(
                        self._wire_overlay_paint
                        if self.show_solid
                        else self._wire_paint
                    ),
                )
            )

        stats.draw_calls = len(shapes)
        return shapes, stats

    def pick(
        self,
        click_x: float,
        click_y: float,
        vertices: np.ndarray,
        faces: np.ndarray,
        z_layers: np.ndarray,
        camera: Camera2D,
    ) -> dict | None:
        if len(faces) == 0:
            return None

        world_pt = camera.screen_to_world(click_x, click_y, self.width, self.height)
        tris = vertices[faces]
        a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]

        v0 = c - a
        v1 = b - a
        v2 = world_pt - a

        dot00 = np.einsum("ij,ij->i", v0, v0)
        dot01 = np.einsum("ij,ij->i", v0, v1)
        dot02 = np.einsum("ij,ij->i", v0, v2)
        dot11 = np.einsum("ij,ij->i", v1, v1)
        dot12 = np.einsum("ij,ij->i", v1, v2)

        denom = dot00 * dot11 - dot01 * dot01
        valid = np.abs(denom) > 1e-6
        inv_denom = np.where(
            valid, 1.0 / np.maximum(np.abs(denom), 1e-6) * np.sign(denom), 0.0
        )

        u = (dot11 * dot02 - dot01 * dot12) * inv_denom
        v = (dot00 * dot12 - dot01 * dot02) * inv_denom

        hits = valid & (u >= 0.0) & (v >= 0.0) & ((u + v) <= 1.0)
        if not np.any(hits):
            return None

        hit_indices = np.where(hits)[0]
        top_idx = hit_indices[np.argmax(z_layers[hit_indices])]
        return {
            "face_index": int(top_idx),
            "world_point": world_pt,
        }
