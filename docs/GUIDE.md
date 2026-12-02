# Developer Guide — `flet_3d` (3D & 2D Engine for Flet)

`flet_3d` is a pure-Python, NumPy-vectorized 3D and 2D software rendering engine built on top of `flet.canvas.Canvas`. It calculates geometry transformations, clipping, culling, lighting, and physics in NumPy arrays and submits batched `cv.Path` draw calls to Flet's Flutter rendering layer.

---

## Table of Contents
1. [Core Concepts & Data Model](#1-core-concepts--data-model)
2. [3D Engine API (`VectorizedEngine3D` & `Viewport3D`)](#2-3d-engine-api-vectorizedengine3d--viewport3d)
3. [Loading 3D Models (`.obj` & `.mtl`)](#3-loading-3d-models-obj--mtl)
4. [2D Engine API (`VectorizedEngine2D` & `Viewport2D`)](#4-2d-engine-api-vectorizedengine2d--viewport2d)
5. [Importing Vector Artwork (`.svg`)](#5-importing-vector-artwork-svg)
6. [2D Rigid-Body Physics (`PhysicsWorld2D`)](#6-2d-rigid-body-physics-physicsworld2d)
7. [Performance & Optimization Guide](#7-performance--optimization-guide)

---

## 1. Core Concepts & Data Model

Instead of creating individual Python objects per triangle, `flet_3d` uses **Structure-of-Arrays (SoA)** NumPy buffers. Every scene is represented by flat, contiguous NumPy arrays:

| Buffer | Shape | `dtype` | Description |
| :--- | :--- | :--- | :--- |
| **`vertices`** | `(N, 3)` (3D) or `(N, 2)` (2D) | `np.float32` | World-space coordinates of all points in the scene. |
| **`faces`** | `(M, 3)` | `np.int32` | Triangle vertex index triplets `(i, j, k)` referencing `vertices`. |
| **`colors`** | `(M, 3)` | `np.float32` | Base RGB color (`0.0` to `255.0`) per triangle. |
| **`z_layers`** *(2D only)* | `(M,)` | `np.int32` | Draw-order priority in 2D (`0` = background, higher values draw on top). |
| **`object_ids`** *(Optional)* | `(M,)` | `np.int32` | Integer tag per triangle used to group triangles into selectable objects or physics bodies. |

### Coordinate Systems
* **3D Space:** Left-handed, **Y-up**, **+Z forward**, **+X right**. Front-facing triangles use **counter-clockwise (CCW)** vertex winding.
* **2D Space:** Cartesian **Y-up**, **+X right** (the engine automatically converts to screen Y-down during projection).

---

## 2. 3D Engine API (`VectorizedEngine3D` & `Viewport3D`)

### Setting Up a 3D Viewport
`Viewport3D` wraps `flet.canvas.Canvas` inside a `flet.GestureDetector` to handle mouse/touch camera look and click picking out of the box.

```python
import asyncio
import flet as ft
import numpy as np
from flet_3d import Camera6DOF, VectorizedEngine3D, Viewport3D

async def main(page: ft.Page):
    page.bgcolor = "#020617"
    page.padding = 0

    # Define a simple 3D pyramid (5 vertices, 6 triangles)
    vertices = np.array([
        [-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1],  # Base
        [0, 1.8, 0],                                     # Apex
    ], dtype=np.float32)

    faces = np.array([, [1, 2, 4], [2, 3, 4], [3, 0, 4],      # Sides (CCW), [0, 2, 1],                            # Bottom
    ], dtype=np.int32)

    colors = np.tile(np.array([56, 189, 248], dtype=np.float32), (len(faces), 1))

    camera = Camera6DOF(pos=(0.0, 1.5, -5.0), yaw=0.0, pitch=-0.2)
    engine = VectorizedEngine3D(quantize_step=4)

    def handle_pick(hit: dict | None):
        if hit:
            print(f"Hit face #{hit['face_index']} at distance {hit['distance']:.2f}m")
            print(f"World coordinates: {hit['world_point']}")

    viewport = Viewport3D(vertices, faces, colors, camera=camera, engine=engine, on_pick=handle_pick)
    page.add(viewport)

    while True:
        viewport.engine.width = page.width or 800
        viewport.engine.height = page.height or 600
        stats = viewport.render_frame()
        page.update()
        await asyncio.sleep(1 / 60)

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
* **Camera Properties:** `camera.pos`, `camera.yaw` (radians), `camera.pitch` (radians), `camera.speed`, `camera.sensitivity`.

### Engine Render Settings & Debug Overlays
You can toggle visual overlays and inspect frame telemetry (`RenderStats3D`) at runtime:

```python
engine.fov = 620.0            # Focal length / field of view
engine.near_plane = 0.2       # Sutherland-Hodgman near clipping plane
engine.quantize_step = 4      # RGB color quantization step (higher = fewer draw calls)

engine.show_solid = True      # Flat-shaded filled triangles
engine.show_wireframe = True  # Cyan triangle edges (1 extra draw call)
engine.show_normals = True    # Yellow surface normal vectors (1 extra draw call)
engine.normal_length = 0.25   # Length of debug normal arrows
```

`viewport.render_frame()` returns a `RenderStats3D` object containing:
* `stats.total_tris` — Input triangles in mesh
* `stats.after_backface` — Triangles remaining after back-face culling
* `stats.after_near_clip` — Triangles after near-plane splitting
* `stats.visible_tris` — Final on-screen triangles rendered
* `stats.draw_calls` — Total batched `cv.Path` objects sent to Flet

---

## 3. Loading 3D Models (`.obj` & `.mtl`)

Use `load_obj_with_progress()` inside `asyncio.to_thread()` to parse Wavefront `.obj` files and their companion `.mtl` diffuse materials (`Kd`) without freezing the UI:

```python
import asyncio
from flet_3d.loaders import load_obj_with_progress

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

## 4. 2D Engine API (`VectorizedEngine2D` & `Viewport2D`)

### Composing 2D Primitives (`SceneBuilder2D`)
`SceneBuilder2D` lets you construct rectangles, regular polygons, and circles into vectorized NumPy buffers:

```python
from flet_3d import SceneBuilder2D, Viewport2D

builder = SceneBuilder2D()
builder.add_rect(cx=0.0, cy=-200.0, w=600.0, h=24.0, color=(51, 65, 85), z_layer=0, obj_id=0)
builder.add_polygon(cx=-80.0, cy=40.0, radius=45.0, sides=6, color=(56, 189, 248), z_layer=1, obj_id=1)
builder.add_polygon(cx=80.0, cy=40.0, radius=40.0, sides=32, color=(244, 114, 182), z_layer=2, obj_id=2)

vertices, faces, colors, z_layers, object_ids = builder.build()
viewport = Viewport2D(vertices, faces, colors, z_layers)
```

### 2D Camera & Grid Controls
`Viewport2D` includes built-in mouse drag panning, scroll-wheel zoom-to-cursor, and barycentric click picking:
* `viewport.camera.pos` — `[x, y]` world center
* `viewport.camera.zoom` — Zoom multiplier (`1.0` = 1 pixel per world unit)
* `viewport.camera.rotation` — View rotation in radians
* `viewport.camera.screen_to_world(sx, sy, width, height)` — Converts screen pixels to world coordinates
* `viewport.engine.show_grid = True` — Toggles the adaptive infinite world grid

---

## 5. Importing Vector Artwork (`.svg`)

`load_svg()` parses `.svg` files—including `<path>`, `<rect>`, `<circle>`, `<ellipse>`, `<polygon>`, nested `<g transform="translate(...) rotate(...) scale(...) matrix(...)">` hierarchies, and inherited `fill` colors—and triangulates them via ear-clipping:

```python
from flet_3d.svg_loader import load_svg

vertices, faces, colors, z_layers, object_ids = load_svg(
    filepath="assets/logo.svg",
    target_size=400.0,  # Scales artwork to 400 world units wide/tall
    curve_steps=12,     # Subdivision smoothness for quadratic/cubic Bézier curves
)
```

---

## 6. 2D Rigid-Body Physics (`PhysicsWorld2D`)

`PhysicsWorld2D` converts any `object_id` group in your 2D mesh buffers into a `RigidBody2D` with gravity, angular spin, wall/floor bounces, and elastic body-to-body collisions:

```python
from flet_3d.physics import PhysicsWorld2D

# obj_id=0 (e.g., floor) is pinned static; all other object_ids simulate dynamically
physics = PhysicsWorld2D.from_buffers(
    vertices,
    faces,
    object_ids,
    static_ids={0},
    bounds=(-460.0, 460.0, -300.0, 340.0),  # (min_x, max_x, floor_y, ceiling_y)
)

# Apply an upward impulse + spin when a user clicks/taps body #1
physics.apply_impulse(obj_id=1, impulse=(120.0, 650.0), spin=4.5)

# Inside your 60 FPS loop (mutates `vertices` in-place):
physics.step(dt=1 / 60, vertices=vertices, substeps=3)
viewport.render_frame()
```

---

## 7. Performance & Optimization Guide

1. **Tune `quantize_step` for 3D Draw-Call Batching:**
   `VectorizedEngine3D` groups consecutive depth-sorted triangles that share the exact same shaded RGB color into a single `cv.Path`. Setting `quantize_step=4` or `8` merges nearly identical shades, reducing Flet IPC draw calls from thousands down to ~50–150 per frame.
2. **Keep Triangle Budgets Realistic for CPU Rendering:**
   Pure-Python `Canvas` rendering performs best under **25,000–35,000 visible triangles**. Use `max_tris` in `load_obj_with_progress()` when importing high-poly sculpted meshes.
3. **Mutate Vertex Arrays In-Place for Animations:**
   When animating meshes or particles at 60 FPS, update `vertices[mask] = ...` in-place rather than reallocating new NumPy arrays or rebuilding `Viewport3D` controls every frame.
4. **Highlight Selected Objects via Color Copies:**
   To highlight a clicked `selected_id` without modifying your original mesh colors, pass an `override_colors` array to `render_frame()`:

   ```python
   highlight = colors.copy()
   highlight[object_ids == selected_id] = [250, 204, 21]
   viewport.render_frame(override_colors=highlight)
   ```
