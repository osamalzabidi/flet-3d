import numpy as np
from flet_3d.camera import Camera2D, Camera6DOF
from flet_3d.engine import VectorizedEngine2D, VectorizedEngine3D
from flet_3d.loaders import SceneBuilder2D, load_obj_with_progress
from flet_3d.physics import PhysicsWorld2D
from flet_3d.svg_loader import load_svg


# =====================================================================
# 1. 3D & 2D CAMERA MATRIX TESTS
# =====================================================================
def test_camera_6dof_view_matrix_and_movement():
    cam = Camera6DOF(pos=(0.0, 0.0, -5.0), yaw=0.0, pitch=0.0)
    view = cam.get_view_matrix()

    # Origin (0, 0, 0) should be 5 units in front of camera (+Z in view space)
    origin_h = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    view_pt = view @ origin_h
    assert np.allclose(view_pt[:3], [0.0, 0.0, 5.0], atol=1e-5)

    # Moving forward ('W') for 1 second should advance Z by cam.speed
    cam.update_movement({"W"}, dt=1.0)
    assert np.isclose(cam.pos[2], -5.0 + cam.speed, atol=1e-4)


def test_camera_2d_screen_world_roundtrip_and_zoom():
    cam = Camera2D(pos=(50.0, -30.0), zoom=2.0, rotation=0.35)
    w, h = 800.0, 600.0

    # Screen center must unproject directly to camera.pos
    center_world = cam.screen_to_world(w * 0.5, h * 0.5, w, h)
    assert np.allclose(center_world, [50.0, -30.0], atol=1e-4)

    # Zoom-to-cursor must keep the world point under the cursor stationary
    cursor_x, cursor_y = 250.0, 180.0
    before = cam.screen_to_world(cursor_x, cursor_y, w, h)
    cam.zoom_at(1.5, cursor_x, cursor_y, w, h)
    after = cam.screen_to_world(cursor_x, cursor_y, w, h)
    assert np.allclose(before, after, atol=1e-4)


# =====================================================================
# 2. 3D ENGINE: CLIPPING, CULLING, BATCHING & RAYCASTING
# =====================================================================
def test_3d_near_plane_clipping_cases():
    engine = VectorizedEngine3D(width=800, height=600)
    engine.near_plane = 1.0

    # Triangle 1: 1 vertex inside (z=2), 2 outside (z=0) -> splits into 1 triangle
    # Triangle 2: 2 vertices inside (z=2), 1 outside (z=0) -> splits into 2 triangles
    v0 = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]], dtype=np.float32)
    v1 = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 2.0]], dtype=np.float32)
    v2 = np.array([[0.0, 1.0, 0.0], [0.5, 1.0, 0.0]], dtype=np.float32)
    attrs = np.array([[100.0, 150.0, 200.0], [50.0, 60.0, 70.0]], dtype=np.float32)

    out_v0, out_v1, out_v2, out_attrs = engine._clip_near_plane(v0, v1, v2, attrs)

    # Total output triangles should be 1 + 2 = 3
    assert len(out_v0) == 3
    # Every clipped vertex must have z >= near_plane
    assert np.all(out_v0[:, 2] >= engine.near_plane - 1e-5)
    assert np.all(out_v1[:, 2] >= engine.near_plane - 1e-5)
    assert np.all(out_v2[:, 2] >= engine.near_plane - 1e-5)


def test_3d_render_batching_and_ray_picking():
    engine = VectorizedEngine3D(width=800, height=600, quantize_step=4)
    cam = Camera6DOF(pos=(0.0, 0.0, -5.0), yaw=0.0, pitch=0.0)

    # Two coplanar front-facing triangles forming a quad centered at (0, 0, 0)
    vertices = np.array(
        [
            [-1.0, -1.0, 0.0],
            [1.0, -1.0, 0.0],
            [1.0, 1.0, 0.0],
            [-1.0, 1.0, 0.0],
        ],
        dtype=np.float32,
    )
    faces = np.array([[0, 2, 1], [0, 3, 2]], dtype=np.int32)
    colors = np.array([[56.0, 189.0, 248.0], [56.0, 189.0, 248.0]], dtype=np.float32)

    shapes, stats = engine.render(vertices, faces, colors, cam)
    assert stats.total_tris == 2
    assert stats.visible_tris == 2
    # Identical normal + color must batch both triangles into 1 single cv.Path draw call
    assert stats.draw_calls == 1
    assert len(shapes) == 1

    # Raycast at exact screen center (400, 300) should hit the quad at distance 5.0
    hit = engine.pick(400.0, 300.0, vertices, faces, cam)
    assert hit is not None
    assert hit["face_index"] in (0, 1)
    assert np.isclose(hit["distance"], 5.0, atol=1e-4)
    assert np.allclose(hit["world_point"], [0.0, 0.0, 0.0], atol=1e-4)

    # Raycast far outside the quad should miss
    miss = engine.pick(10.0, 10.0, vertices, faces, cam)
    assert miss is None


# =====================================================================
# 3. OBJ + MTL LOADER & TRIANGLE DECIMATION TESTS
# =====================================================================
def test_obj_and_mtl_loader(tmp_path):
    mtl_file = tmp_path / "test_mat.mtl"
    mtl_file.write_text(
        "newmtl RedMat\nKd 1.0 0.0 0.0\n" "newmtl GreenMat\nKd 0.0 1.0 0.0\n",
        encoding="utf-8",
    )

    obj_file = tmp_path / "test_mesh.obj"
    obj_file.write_text(
        "mtllib test_mat.mtl\n"
        "v 0 0 0\nv 2 0 0\nv 2 2 0\nv 0 2 0\n"
        "usemtl RedMat\n"
        "f 1 2 3 4\n",  # Quad -> fan-triangulates into 2 triangles
        encoding="utf-8",
    )

    progress = {}
    verts, faces, colors, obj_ids, orig_tris = load_obj_with_progress(
        str(obj_file), progress, target_size=2.0, offset=(0.0, 0.0, 0.0)
    )

    assert orig_tris == 2
    assert len(faces) == 2
    assert len(obj_ids) == 2
    assert progress["value"] == 1.0
    # RedMat Kd (1.0, 0.0, 0.0) -> (255, 0, 0)
    assert np.allclose(colors[0], [255.0, 0.0, 0.0])


# =====================================================================
# 4. 2D ENGINE, SVG PARSER & RIGID-BODY PHYSICS TESTS
# =====================================================================
def test_2d_scene_builder_render_and_pick():
    builder = SceneBuilder2D()
    builder.add_rect(0.0, 0.0, 100.0, 100.0, color=(56, 189, 248), z_layer=1, obj_id=10)
    builder.add_rect(
        10.0, 10.0, 60.0, 60.0, color=(244, 114, 182), z_layer=5, obj_id=20
    )
    verts, faces, colors, layers, ids = builder.build()

    engine = VectorizedEngine2D(width=800, height=600)
    engine.show_grid = False
    cam = Camera2D(pos=(0.0, 0.0), zoom=1.0)

    shapes, stats = engine.render(verts, faces, colors, layers, cam)
    assert stats.visible_tris == 4
    assert stats.draw_calls == 2  # 2 distinct colors

    # Clicking center (400, 300) overlaps both rects; higher z_layer (obj_id=20) must win
    hit = engine.pick(400.0, 300.0, verts, faces, layers, cam)
    assert hit is not None
    assert int(ids[hit["face_index"]]) == 20


def test_svg_loader_nested_transforms_and_ear_clipping(tmp_path):
    svg_content = """<svg xmlns="http://w3.org" width="200" height="200">
      <g fill="#ff0000" transform="translate(50, 50)">
        <rect x="0" y="0" width="40" height="40" />
      </g>
      <path fill="#00ff00" d="M 0 0 L 30 0 L 15 15 L 30 30 L 0 30 Z" />
    </svg>"""
    svg_path = tmp_path / "sample.svg"
    svg_path.write_text(svg_content, encoding="utf-8")

    verts, faces, colors, layers, ids = load_svg(str(svg_path), target_size=100.0)
    assert len(faces) >= 5  # 2 tris for rect + 3 tris for concave chevron path
    assert np.allclose(colors[0], [255.0, 0.0, 0.0])
    assert np.allclose(colors[-1], [0.0, 255.0, 0.0])


def test_2d_physics_gravity_and_floor_bounce():
    builder = SceneBuilder2D()
    builder.add_rect(
        0.0, -210.0, 400.0, 20.0, (51, 65, 85), z_layer=0, obj_id=0
    )  # Static floor
    builder.add_rect(
        0.0, -170.0, 40.0, 40.0, (56, 189, 248), z_layer=1, obj_id=1
    )  # Dynamic box
    verts, faces, _, _, ids = builder.build()

    world = PhysicsWorld2D.from_buffers(
        verts, faces, ids, static_ids={0}, bounds=(-300.0, 300.0, -200.0, 300.0)
    )
    box = next(b for b in world.bodies if b.obj_id == 1)
    initial_y = float(box.pos[1])

    # Step simulation for 0.5 seconds: box falls, hits floor at y=-200, and bounces upward
    for _ in range(30):
        world.step(1 / 60, verts)

    # Box should never tunnel below floor_y (-200)
    assert float(verts[box.vert_indices, 1].min()) >= -200.5
    assert float(box.pos[1]) != initial_y
