#!/usr/bin/python3
# -*- coding: utf-8 -*-

import math

import flet as ft
import flet.canvas as cv
import numpy as np
import pytest

from flet_3d import (
    Camera2D,
    Camera6DOF,
    Mesh3D,
    PhysicsWorld2D,
    SceneBuilder2D,
    SceneGraph3D,
    SceneNode3D,
    VectorizedEngine2D,
    VectorizedEngine3D,
)
from flet_3d.engine import _build_batched_paths


class TestSceneGraph3D:
    def test_empty_scene_update(self):
        scene = SceneGraph3D()
        scene.update()

        assert scene.vertices.shape == (0, 3)
        assert scene.faces.shape == (0, 3)
        assert scene.colors.shape == (0, 3)
        assert scene.face_owners == []

    def test_hierarchical_transform_propagation(self):
        scene = SceneGraph3D()
        parent = scene.add(
            SceneNode3D(
                name="Parent",
                position=(10.0, 0.0, 0.0),
                rotation=(0.0, math.pi / 2, 0.0),  # +90 deg yaw: local +Z -> world +X
                scale=(2.0, 2.0, 2.0),
            )
        )
        # Single vertex at (0, 0, 1) in child's local space
        point_mesh = Mesh3D(
            vertices=np.array(
                [[0.0, 0.0, 1.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]], dtype=np.float32
            ),
            faces=np.array([[0, 1, 2]], dtype=np.int32),
            colors=np.array([[255.0, 0.0, 0.0]], dtype=np.float32),
        )
        child = parent.add_child(
            SceneNode3D(
                name="Child",
                mesh=point_mesh,
                position=(0.0, 3.0, 0.0),
            )
        )
        assert child.parent is parent

        scene.update()

        assert scene.vertices.shape == (3, 3)
        assert scene.faces.shape == (1, 3)
        assert scene.face_owners == [child]

        # Local (0,0,1) + child offset (0,3,0) = (0,3,1)
        # Scaled by 2 -> (0,6,2), rotated +90 deg around Y -> (2,6,0), translated by +10 X -> (12,6,0)
        np.testing.assert_allclose(
            scene.vertices[0],
            np.array([12.0, 6.0, 0.0], dtype=np.float32),
            atol=1e-5,
        )

    def test_visibility_culling_subtrees(self):
        scene = SceneGraph3D()
        group = scene.add(SceneNode3D(name="HiddenGroup", visible=False))
        group.add_child(SceneNode3D(name="NestedBox", mesh=Mesh3D.box(1.0, 1.0, 1.0)))
        visible_node = scene.add(
            SceneNode3D(name="VisibleBox", mesh=Mesh3D.box(1.0, 1.0, 1.0))
        )

        scene.update()

        assert len(scene.faces) == 12
        assert all(owner is visible_node for owner in scene.face_owners)

    def test_raycast_pick_and_resolve_hit(self):
        scene = SceneGraph3D()
        near_box = scene.add(
            SceneNode3D(
                name="NearBox",
                mesh=Mesh3D.box(width=2.0, height=2.0, depth=2.0, color="#38bdf8"),
                position=(0.0, 0.0, 0.0),
            )
        )
        scene.add(
            SceneNode3D(
                name="FarBox",
                mesh=Mesh3D.box(width=2.0, height=2.0, depth=2.0, color="#f43f5e"),
                position=(0.0, 0.0, 6.0),
            )
        )
        scene.update()

        engine = VectorizedEngine3D(width=800, height=600)
        camera = Camera6DOF(pos=(0.0, 0.0, -5.0), yaw=0.0, pitch=0.0)

        # Ray through screen center should hit NearBox (front face at z = -1.0, distance = 4.0)
        hit = engine.pick(400.0, 300.0, scene.vertices, scene.faces, camera)
        assert hit is not None
        assert math.isclose(hit["distance"], 4.0, rel_tol=1e-4)

        resolved = scene.resolve_hit(hit)
        assert resolved is near_box

        # Ray pointing far away should miss and resolve to None
        miss = engine.pick(10.0, 10.0, scene.vertices, scene.faces, camera)
        assert miss is None
        assert scene.resolve_hit(miss) is None


class TestDepthFogAndBatching:
    def test_atmospheric_depth_fog_blends_distant_geometry(self):
        fog_rgb = (10.0, 20.0, 30.0)
        engine = VectorizedEngine3D(
            width=640,
            height=480,
            quantize_step=1,
            fog_color=fog_rgb,
            fog_start=5.0,
            fog_end=15.0,
        )
        camera = Camera6DOF(pos=(0.0, 0.0, 0.0), yaw=0.0, pitch=0.0)

        # Quad facing -Z placed beyond fog_end (z = 20.0)
        verts = np.array(
            [
                [-1.0, -1.0, 20.0],
                [-1.0, 1.0, 20.0],
                [1.0, 1.0, 20.0],
            ],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2]], dtype=np.int32)
        colors = np.array([[255.0, 255.0, 255.0]], dtype=np.float32)

        shapes, stats = engine.render(verts, faces, colors, camera)
        assert stats.visible_tris == 1
        assert len(shapes) == 1
        assert isinstance(shapes[0], cv.Path)
        assert shapes[0].paint.color == "#0a141e"

    def test_run_length_path_batching(self):
        rx0 = np.array([0.0, 10.0, 20.0, 30.0, 40.0], dtype=np.float32)
        ry0 = np.zeros(5, dtype=np.float32)
        rx1 = rx0 + 5.0
        ry1 = np.ones(5, dtype=np.float32) * 5.0
        rx2 = rx0
        ry2 = np.ones(5, dtype=np.float32) * 5.0

        # Runs: [Red, Red], [Green], [Blue, Blue] -> 3 cv.Path draw calls for 5 triangles
        rgb_int = np.array(
            [0xFF0000, 0xFF0000, 0x00FF00, 0x0000FF, 0x0000FF], dtype=np.int32
        )
        paint_cache: dict[int, ft.Paint] = {}

        def get_paint(c: int) -> ft.Paint:
            if c not in paint_cache:
                paint_cache[c] = ft.Paint(color=f"#{c:06x}")
            return paint_cache[c]

        paths = _build_batched_paths(rx0, ry0, rx1, ry1, rx2, ry2, rgb_int, get_paint)

        assert len(paths) == 3
        # Each triangle adds 4 elements (MoveTo, LineTo, LineTo, Close)
        assert len(paths[0].elements) == 8
        assert paths[0].paint.color == "#ff0000"
        assert len(paths[1].elements) == 4
        assert paths[1].paint.color == "#00ff00"
        assert len(paths[2].elements) == 8
        assert paths[2].paint.color == "#0000ff"

    def test_2d_lexsort_layer_and_color_batching(self):
        builder = SceneBuilder2D()
        # Two separate triangles on same Z-layer with identical color should merge into 1 path
        builder.add_rect(-50.0, 0.0, 20.0, 20.0, (56, 189, 248), z_layer=1, obj_id=1)
        builder.add_rect(50.0, 0.0, 20.0, 20.0, (56, 189, 248), z_layer=1, obj_id=2)
        verts, faces, colors, z_layers, _ = builder.build()

        engine = VectorizedEngine2D(width=800, height=600)
        engine.show_grid = False
        camera = Camera2D(pos=(0.0, 0.0), zoom=1.0)

        shapes, stats = engine.render(verts, faces, colors, z_layers, camera)
        assert stats.visible_tris == 4
        assert stats.draw_calls == 1


class TestSpatialHashPhysics2D:
    def test_body_to_body_elastic_collision_response(self):
        builder = SceneBuilder2D()
        builder.add_polygon(
            -25.0, 0.0, radius=20.0, sides=12, color=(255, 0, 0), obj_id=1
        )
        builder.add_polygon(
            25.0, 0.0, radius=20.0, sides=12, color=(0, 255, 0), obj_id=2
        )
        verts, faces, _, _, obj_ids = builder.build()

        world = PhysicsWorld2D.from_buffers(
            verts,
            faces,
            obj_ids,
            static_ids=set(),
            bounds=(-500.0, 500.0, -500.0, 500.0),
        )
        world.gravity = np.array([0.0, 0.0], dtype=np.float32)

        # Launch body 1 right (+X) and body 2 left (-X) toward each other
        world.apply_impulse(1, (150.0, 0.0))
        world.apply_impulse(2, (-150.0, 0.0))

        for _ in range(15):
            world.step(1 / 60, verts)

        b1, b2 = world.bodies[0], world.bodies[1]
        # After colliding, body 1 should bounce left (-X) and body 2 right (+X)
        assert b1.vel[0] < 0.0
        assert b2.vel[0] > 0.0
        # Bodies should not remain overlapping
        assert (b2.pos[0] - b1.pos[0]) >= (b1.radius + b2.radius) * 0.9

    def test_floor_bounce_and_vertex_sync(self):
        builder = SceneBuilder2D()
        builder.add_rect(0.0, -50.0, 40.0, 40.0, (56, 189, 248), obj_id=1)
        verts, faces, _, _, obj_ids = builder.build()

        floor_y = -100.0
        world = PhysicsWorld2D.from_buffers(
            verts,
            faces,
            obj_ids,
            static_ids=set(),
            bounds=(-300.0, 300.0, floor_y, 300.0),
        )

        for _ in range(45):
            world.step(1 / 60, verts)

        # Vertices buffer should stay synchronized and never penetrate below floor_y
        assert float(verts[:, 1].min()) >= floor_y - 1e-3
