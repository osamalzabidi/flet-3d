# Developer Guide — `flet_3d` (3D, 2D & UI Widget Engine for Flet)

`flet_3d` is a pure-Python, NumPy-vectorized 3D and 2D software rendering, UI widget, and physics engine built on top of `flet.canvas.Canvas`. It computes matrix transformations, clipping, culling, Blinn-Phong lighting, and rigid-body physics in NumPy arrays and submits batched draw calls to Flet's Flutter rendering layer.

---

## Table of Contents
1. [Declarative UI Widgets (`Shape3DWidget`, `Shape2DWidget`, `ObjModelWidget`, `SvgWidget`)](#1-declarative-ui-widgets-shape3dwidget-shape2dwidget-objmodelwidget-svgwidget)
2. [Primitive Builders (`Mesh3D`, `SceneBuilder3D`, `SceneBuilder2D`)](#2-primitive-builders-mesh3d-scenebuilder3d-scenebuilder2d)
3. [Core Concepts & Data Model](#3-core-concepts--data-model)
4. [3D Engine API (`VectorizedEngine3D` & `Viewport3D`)](#4-3d-engine-api-vectorizedengine3d--viewport3d)
5. [Loading 3D Models (`.obj` & `.mtl`)](#5-loading-3d-models-obj--mtl)
6. [2D Engine API (`VectorizedEngine2D` & `Viewport2D`)](#6-2d-engine-api-vectorizedengine2d--viewport2d)
7. [Importing Vector Artwork (`.svg`)](#7-importing-vector-artwork-svg)
8. [2D Rigid-Body Physics (`PhysicsWorld2D`)](#8-2d-rigid-body-physics-physicsworld2d)
9. [Performance & Optimization Guide](#9-performance--optimization-guide)

---

## 1. Declarative UI Widgets (`Shape3DWidget`, `Shape2DWidget`, `ObjModelWidget`, `SvgWidget`)

For standard Flet apps, product cards, animated icons, and interactive badges, use the self-contained widgets in `flet_3d`. Each widget inherits from `ft.Container`, tracks its own canvas resize events, and manages its own 60 FPS `asyncio` lifecycle (`did_mount` / `will_unmount`) with zero manual render loops.

### `Shape3DWidget`
Renders any `Mesh3D` with automatic idle rotation, touch/mouse swipe inertia, a radial studio glow backdrop, hover color highlights, and a spring-pulse animation on click:

```python
import flet as ft
from flet_3d import Mesh3D, Shape3DWidget

def main(page: ft.Page):
    page.bgcolor = "#020617"
    page.padding = 24

    widget = Shape3DWidget(
        mesh=Mesh3D.torus(color="#38bdf8"),
        width=220,
        height=220,
        auto_spin=(0.35, 0.95),      # (pitch_speed, yaw_speed) in rad/s
        interactive_drag=True,       # Drag to spin with inertia coasting
        hover_highlight="#facc15",   # Set None to disable hover tint
        glow_color="#38bdf8",        # Radial backdrop glow (None to disable)
        wireframe=False,
        bgcolor="#0f172a",
        border_radius=16,
        on_click=lambda _: print("3D widget clicked!"),
    )
    page.add(widget)

ft.run(main)
```
* **Hot-Swapping Meshes:** Call `widget.set_mesh(Mesh3D.icosphere(color="#f472b6"))` at any time to swap geometry with a smooth grow-in animation.

### `Shape2DWidget`
Renders animated 2D geometric badges (`"star"`, `"hexagon"`, `"circle"`, `"diamond"`) with continuous spin, vertical floating motion, and click spring bounce:

```python
from flet_3d import Shape2DWidget

badge = Shape2DWidget(
    shape="star",
    size=140,
    color="#facc15",
    spin_speed=0.8,
    float_amplitude=5.0,
    on_click=lambda _: print("Badge tapped!"),
)
```

### `ObjModelWidget` & `SvgWidget`
Embed external `.obj`/`.mtl` 3D assets or `.svg` vector illustrations directly inside any Flet layout:

```python
from flet_3d import ObjModelWidget, SvgWidget

# Loads Wavefront .obj/.mtl asynchronously in a background thread
model_card = ObjModelWidget(
    filepath="assets/sneaker.obj",
    default_color="#38bdf8",
    max_tris=20_000,
    width=260,
    height=260,
    bgcolor="#0f172a",
)

# Parses and renders vector .svg artwork
logo_view = SvgWidget(filepath="assets/logo.svg", width=180, height=180)
```

---

## 2. Primitive Builders (`Mesh3D`, `SceneBuilder3D`, `SceneBuilder2D`)

### High-Level 3D Primitives (`Mesh3D`)
`Mesh3D` provides factory methods that accept standard CSS hex strings (`"#38bdf8"` or `"#38f"`):

```python
from flet_3d import Mesh3D

box = Mesh3D.box(width=1.6, height=1.6, depth=1.6, color="#38bdf8")
pyramid = Mesh3D.pyramid(base=1.8, height=1.8, color="#f97316")
octa = Mesh3D.octahedron(radius=1.3, color="#facc15")
sphere = Mesh3D.icosphere(radius=1.2, subdivisions=2, color="#f472b6")
torus = Mesh3D.torus(major_radius=1.05, minor_radius=0.38, segs=24, sides=14, color="#4ade80")
cylinder = Mesh3D.cylinder(radius=0.9, height=1.8, segs=24, color="#a855f7")
```

### Multi-Primitive Builders (`SceneBuilder3D` & `SceneBuilder2D`)
Combine multiple primitives into a single batched NumPy buffer set:

```python
from flet_3d import SceneBuilder2D, SceneBuilder3D, hex_to_rgb

# Compose multiple 3D shapes
sb3 = SceneBuilder3D()
sb3.add_cube(cx=-1.5, cy=0.0, cz=0.0, size=1.2, color=hex_to_rgb("#38bdf8"))
sb3.add_octahedron(cx=1.5, cy=0.0, cz=0.0, r=0.9, color=hex_to_rgb("#f472b6"))
verts3, faces3, colors3 = sb3.build()

# Compose multiple 2D shapes with Z-layers and object IDs
sb2 = SceneBuilder2D()
sb2.add_rect(cx=0.0, cy=-200.0, w=600.0, h=24.0, color=(51, 65, 85), z_layer=0, obj_id=0)
sb2.add_polygon(cx=-80.0, cy=40.0, radius=45.0, sides=6, color=(56, 189, 248), z_layer=1, obj_id=1)
sb2.add_polygon(cx=80.0, cy=40.0, radius=40.0, sides=32, color=(244, 114, 182), z_layer=2, obj_id=2)
verts2, faces2, colors2, z_layers2, object_ids2 = sb2.build()
```

---

## 3. Core Concepts & Data Model

Under the hood, `flet_3d` uses **Structure-of-Arrays (SoA)** NumPy buffers rather than per-triangle Python objects:

| Buffer | Shape | `dtype` | Description |
| :--- | :--- | :--- | :--- |
| **`vertices`** | `(N, 3)` (3D) or `(N, 2)` (2D) | `np.float32` | World-space coordinates of all points in the scene. |
| **`faces`** | `(M, 3)` | `np.int32` | Triangle vertex index triplets `(i, j, k)` referencing `vertices`. |
| **`colors`** | `(M, 3)` | `np.float32` | Base RGB color (`0.0` to `255.0`) per triangle. |
| **`z_layers`** *(2D only)* | `(M,)` | `np.int32` | Draw-order priority in 2D (`0` = background, higher values draw on top). |
| **`object_ids`** *(Optional)* | `(M,)` | `np.int32` | Integer tag per triangle used to group triangles into selectable objects or physics bodies. |

### Coordinate Systems
* **3D Space:** Left-handed, **Y-up**, **+Z forward**, **+X right**. Front-facing triangles use **counter-clockwise (CCW)** vertex winding.
* **2D Space:** Cartesian **Y-up**, **+X right** (automatically converted to screen Y-down during projection).

---

## 4. 3D Engine API (`VectorizedEngine3D` & `Viewport3D`)

### Setting Up a 3D Viewport
`Viewport3D` inherits from `ft.Container`, auto-tracks canvas resizes via `on_resize`, supports swipe inertia (`enable_inertia=True`), and runs an internal 60 FPS render loop when `auto_render=True`:

```python
import flet as ft
from flet_3d import Camera6DOF, Mesh3D, VectorizedEngine3D, Viewport3D

def main(page: ft.Page):
    page.bgcolor = "#020617"
    page.padding = 0

    mesh = Mesh3D.icosphere(radius=1.5, subdivisions=2, color="#38bdf8")
    camera = Camera6DOF(pos=(0.0, 1.5, -5.0), yaw=0.0, pitch=-0.2)
    engine = VectorizedEngine3D(quantize_step=4, specular_power=16.0)

    def handle_pick(hit: dict | None):
        if hit:
            print(f"Hit face #{hit['face_index']} at distance {hit['distance']:.2f}m")
            print(f"World coordinates: {hit['world_point']}")

    viewport = Viewport3D(
        mesh.vertices,
        mesh.faces,
        mesh.colors,
        camera=camera,
        engine=engine,
        on_pick=handle_pick,
        enable_inertia=True,
        auto_render=True,  # Set False if driving your own custom while-loop
    )
    page.add(viewport)

ft.run(main)
```

### Controlling the 6-DOF Camera (`Camera6DOF`)
Track active keyboard keys in a `set[str]` and pass them to `camera.update_movement(keys, dt)` each frame:

```python
pressed_keys = set()
page.on_keyboard_event = lambda e: pressed_keys.add(e.key.upper() if len(e.key) == 1 else e.key)
page.on_key_up = lambda e: pressed_keys.discard(e.key.upper() if len(e.key) == 1 else e.key)

# Inside your 60 FPS loop:
camera.update_movement(pressed_keys, dt)
```
* **Supported Keys:** `W/A/S/D` (move/strafe), `Q/E` or `Space` (down/up), `Shift` (2.2× sprint speed).
* **Camera Properties:** `camera.pos`, `camera.yaw`, `camera.pitch`, `camera.yaw_vel`, `camera.pitch_vel`, `camera.speed`, `camera.sensitivity`.

### Engine Render Settings & Debug Overlays
You can toggle visual overlays and inspect frame telemetry (`RenderStats3D`) at runtime:

```python
engine.fov = 620.0              # Focal length / field of view
engine.near_plane = 0.2         # Sutherland-Hodgman near clipping plane
engine.quantize_step = 4        # RGB color quantization step (higher = fewer draw calls)
engine.specular_power = 16.0    # Blinn-Phong specular highlight sharpness

engine.show_solid = True        # Blinn-Phong shaded filled triangles
engine.show_wireframe = True    # Fast PointMode.LINES triangle edges (1 draw call)
engine.show_normals = True      # Fast PointMode.LINES surface normal vectors (1 draw call)
engine.normal_length = 0.25     # Length of debug normal arrows
```

`viewport.render_frame()` returns a `RenderStats3D` object containing:
* `stats.total_tris` — Input triangles in mesh
* `stats.after_backface` — Triangles remaining after back-face culling
* `stats.after_near_clip` — Triangles after near-plane splitting
* `stats.visible_tris` — Final on-screen triangles rendered
* `stats.draw_calls` — Total batched shapes sent to Flet

---

## 5. Loading 3D Models (`.obj` & `.mtl`)

Use `load_obj_with_progress()` inside `asyncio.to_thread()` to parse Wavefront `.obj` files and their companion `.mtl` diffuse materials (`Kd`) without freezing the UI:

```python
import asyncio
from flet_3d import load_obj_with_progress

progress = {"value": 0.0, "status": "Starting..."}

vertices, faces, colors, object_ids, original_tris = await asyncio.to_thread(
    load_obj_with_progress,
    filepath="assets/model.obj",
    progress_state=progress,
    default_color=(56, 189, 248),
    target_size=4.5,          # Normalizes largest bounding-box dimension to 4.5 units
    offset=(0.0, 1.0, 0.0),   # Shifts centered mesh in world space
    flip_winding=False,       # Set True if an exported mesh appears inside-out
    max_tris=25_000,          # Automatically decimates huge scans to keep CPU 60 FPS
)

viewport.set_mesh(vertices, faces, colors)
```

---

## 6. 2D Engine API (`VectorizedEngine2D` & `Viewport2D`)

`Viewport2D` inherits from `ft.Container` and provides built-in mouse drag panning, scroll-wheel zoom-to-cursor, auto-resize tracking, and barycentric click picking:

```python
from flet_3d import SceneBuilder2D, Viewport2D

builder = SceneBuilder2D()
builder.add_rect(cx=0.0, cy=-200.0, w=600.0, h=24.0, color=(51, 65, 85), z_layer=0, obj_id=0)
builder.add_polygon(cx=-80.0, cy=40.0, radius=45.0, sides=6, color=(56, 189, 248), z_layer=1, obj_id=1)

vertices, faces, colors, z_layers, object_ids = builder.build()
viewport = Viewport2D(vertices, faces, colors, z_layers, auto_render=True)
```

* `viewport.camera.pos` — `[x, y]` world center
* `viewport.camera.zoom` — Zoom multiplier (`1.0` = 1 pixel per world unit)
* `viewport.camera.rotation` — View rotation in radians
* `viewport.camera.screen_to_world(sx, sy, width, height)` — Converts screen pixels to world coordinates
* `viewport.engine.show_grid = True` — Toggles the vectorized `PointMode.LINES` infinite world grid

---

## 7. Importing Vector Artwork (`.svg`)

`load_svg()` parses `.svg` files—including `<path>`, `<rect>`, `<circle>`, `<ellipse>`, `<polygon>`, nested `<g transform="translate(...) rotate(...) scale(...) matrix(...)">` hierarchies, and inherited `fill` colors—and triangulates them via ear-clipping:

```python
from flet_3d import load_svg

vertices, faces, colors, z_layers, object_ids = load_svg(
    filepath="assets/logo.svg",
    target_size=400.0,  # Scales artwork to 400 world units wide/tall
    curve_steps=12,     # Subdivision smoothness for quadratic/cubic Bézier curves
)
```

---

## 8. 2D Rigid-Body Physics (`PhysicsWorld2D`)

`PhysicsWorld2D` converts any `object_id` group in your 2D mesh buffers into a `RigidBody2D` with gravity, angular spin, wall/floor bounces, and elastic body-to-body collisions. When driving a physics loop manually, set `auto_render=False` on `Viewport2D`:

```python
import asyncio
import flet as ft
from flet_3d import PhysicsWorld2D, SceneBuilder2D, Viewport2D

async def main(page: ft.Page):
    builder = SceneBuilder2D()
    builder.add_rect(0.0, -240.0, 600.0, 24.0, (51, 65, 85), z_layer=0, obj_id=0)
    builder.add_polygon(0.0, 140.0, 42.0, sides=6, color=(56, 189, 248), z_layer=1, obj_id=1)

    vertices, faces, colors, z_layers, object_ids = builder.build()

    # obj_id=0 (floor) is pinned static; all other object_ids simulate dynamically
    physics = PhysicsWorld2D.from_buffers(
        vertices,
        faces,
        object_ids,
        static_ids={0},
        bounds=(-460.0, 460.0, -300.0, 340.0),
    )

    viewport = Viewport2D(vertices, faces, colors, z_layers, auto_render=False)
    page.add(viewport)

    # Apply an upward impulse + spin
    physics.apply_impulse(obj_id=1, impulse=(120.0, 650.0), spin=4.5)

    while True:
        physics.step(dt=1 / 60, vertices=vertices, substeps=3)
        viewport.render_frame()
        viewport.canvas.update()
        await asyncio.sleep(1 / 60)

ft.run(main)
```

---

## 9. Performance & Optimization Guide

1. **Avoid Competing Render Loops (`auto_render=False`):**
   `Viewport3D` and `Viewport2D` default to `auto_render=True` for zero-boilerplate display. Whenever you write your own `while True:` physics or animation loop, pass `auto_render=False` and call `viewport.render_frame()` followed by `viewport.canvas.update()`.
2. **Tune `quantize_step` for 3D Draw-Call Batching:**
   `VectorizedEngine3D` caches `ft.Paint` instances per quantized RGB color and batches consecutive matching triangles into single `cv.Path` objects. Setting `quantize_step=4` or `8` merges nearly identical shades, reducing Flet IPC draw calls to ~50–150 per frame.
3. **Keep Triangle Budgets Realistic for CPU Rendering:**
   Pure-Python `Canvas` rendering performs best under **25,000–35,000 visible triangles**. Use `max_tris` in `load_obj_with_progress()` or `ObjModelWidget` when importing high-poly sculpted meshes.
4. **Mutate Vertex Arrays In-Place for Animations:**
   When animating meshes or particles at 60 FPS, update `vertices[mask] = ...` in-place rather than reallocating new NumPy arrays or rebuilding viewport controls every frame.
5. **Highlight Selected Objects via `override_colors`:**
   To highlight a clicked `selected_id` without modifying your original mesh colors, pass an `override_colors` array to `render_frame()` (supported in both `Viewport3D` and `Viewport2D`):

   ```python
   highlight = colors.copy()
   highlight[object_ids == selected_id] = [250, 204, 21]
   viewport.render_frame(override_colors=highlight)
   ```
