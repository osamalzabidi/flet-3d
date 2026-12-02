# Flet 3D & 2D (`flet-3d`)

A vectorized **3D and 2D software rendering & physics engine** for **Flet 1.0+** powered by **NumPy** and `flet.canvas.Canvas`.

Run real-time interactive 3D scenes, `.obj`/`.mtl` models, vector `.svg` artwork, and 2D rigid-body physics across **Windows, macOS, Linux, Web, Android, and iOS**—with zero external C/OpenGL native dependencies.

---

## 📸 Screenshots & Demos

<p align="center">
  <img src="media/screenshots/2026-12-03_00-55.png" width="49%" alt="3D Product Store" />
  <img src="media/screenshots/2026-12-03_00-56.png" width="49%" alt="2D Physics Sandbox" />
</p>

### 🎬 Video Demos

**Interactive 3D Product Store & UI Flow**
<video src="https://github.com/osamalzabidi/flet-3d/raw/main/media/Peek%202026-12-03%2000-58.mp4" controls="controls" style="max-width: 100%;">
  <a href="media/Peek%202026-12-03%2000-58.mp4">Click here to view the video</a>
</video>

**Real-time Physics & Rendering Engine**
<video src="https://github.com/osamalzabidi/flet-3d/raw/main/media/Peek%202026-12-03%2001-00.mp4" controls="controls" style="max-width: 100%;">
  <a href="media/Peek%202026-12-03%2001-00.mp4">Click here to view the video</a>
</video>

## Features

### 3D Engine (`VectorizedEngine3D` & `Viewport3D`)
* **Vectorized NumPy Matrix Pipeline:** Fast `4x4` homogeneous Model-View-Projection math, back-face culling, and flat directional lighting.
* **True Sutherland-Hodgman Near-Plane Clipping:** Cleanly slices triangles straddling `z = near_plane` without coordinate explosion or pop-out.
* **2D Screen-Bounds Frustum Culling:** Drops off-screen and sub-pixel triangles before depth sorting (`np.argsort`).
* **Run-Length Draw-Call Batching:** Groups consecutive depth-sorted triangles of matching quantized RGB colors into single `cv.Path` objects, cutting Flet IPC serialization overhead by **70–90%**.
* **6-DOF Camera (`Camera6DOF`):** Full `WASD` + `Q/E` + `Shift` flight movement and mouse/touch drag look.
* **Wavefront `.obj` + `.mtl` Loader (`load_obj_with_progress`):** Multi-material diffuse color parsing, polygon fan-triangulation, byte-level progress tracking, and automatic triangle-budget decimation for massive meshes.
* **Möller–Trumbore Ray-Triangle Picking (`engine.pick`):** Instant 3D object selection and world-space hit inspection on click/tap.
* **Live Debug Overlays:** Toggleable wireframe, solid fill, and surface normal vectors.

### 2D Engine (`VectorizedEngine2D`, `Viewport2D`, `PhysicsWorld2D`, `load_svg`)
* **3x3 Affine Camera (`Camera2D`):** Smooth drag panning, scroll-wheel zoom-to-cursor, rotation (`Q/E`), and `WASD` movement.
* **Z-Layer Painter's Sorting & Batching:** Renders thousands of triangles at 60 FPS with an infinite adaptive world grid.
* **Nested `.svg` Vector Importer (`load_svg`):** Parses `<path>`, `<rect>`, `<circle>`, `<ellipse>`, and `<polygon>` tags—including nested `<g transform="translate(...) rotate(...) scale(...) matrix(...)">` hierarchies, Bézier curve flattening, and ear-clipping triangulation.
* **2D Rigid-Body Physics (`PhysicsWorld2D`):** Gravity, angular velocity/torque, wall/floor bounces, elastic body-to-body collisions, and interactive impulse kicks.
* **Barycentric Shape Picking:** Accurate point-in-polygon selection respecting Z-layer stacking.

---

## Installation

### Using `uv` (Recommended)
```bash
git clone https://github.com/osamalzabidi/flet-3d.git
cd flet-3d
uv sync
```

### Using `pip`
```bash
pip install git+https://github.com/osamalzabidi/flet-3d.git
```

---

## Repository Structure

```text
flet-3d/
├── src/
│   ├── __init__.py       # Public exports for 2D & 3D engines
│   ├── camera.py         # Camera6DOF (3D) & Camera2D (2D)
│   ├── engine.py         # VectorizedEngine & RenderStats (2D and 3D)
│   ├── loaders.py        # Wavefront .obj/.mtl loader & SceneBuilder2D
│   ├── physics.py        # PhysicsWorld2D & RigidBody2D rigid-body simulator
│   ├── svg_loader.py     # Nested <g transform> SVG parser & ear-clipping triangulator
│   └── viewport.py       # Drop-in Flet Viewport3D & Viewport2D gesture controls
├── examples/
│   ├── 2d/
│   │   ├── 01_minimal_2d.py
│   │   ├── 02_physics_sandbox.py
│   │   ├── 03_particle_fountain.py
│   │   ├── 04_tilemap_editor.py
│   │   └── 05_nested_svg_transforms.py
│   └── 3d/
│       ├── 01_minimal_viewer.py
│       ├── 02_procedural_terrain.py
│       ├── 03_solar_system_animation.py
│       ├── 04_cad_inspector_ui.py
│       └── 05_voxel_minecraft_builder.py
├── pyproject.toml
├── LICENSE
└── README.md
```

---

## Quickstart Examples

### 1. 3D Viewport Quickstart
```python
import asyncio
import flet as ft
import numpy as np
from flet_3d import Camera6DOF, VectorizedEngine3D, Viewport3D

async def main(page: ft.Page):
    page.title = "Flet 3D Quickstart"
    page.bgcolor = "#020617"
    page.padding = 0

    vertices = np.array([
        [-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
        [-1, -1,  1], [1, -1,  1], [1, 1,  1], [-1, 1,  1],
    ], dtype=np.float32)

    faces = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], 
        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], 
        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]
    ], dtype=np.int32)

    colors = np.tile(np.array([56, 189, 248], dtype=np.float32), (len(faces), 1))

    viewport = Viewport3D(
        vertices, faces, colors,
        camera=Camera6DOF(pos=(0.0, 1.5, -5.0), pitch=-0.25),
        engine=VectorizedEngine3D(),
    )
    page.add(viewport)

    while True:
        viewport.engine.width = page.width or 800
        viewport.engine.height = page.height or 600
        viewport.render_frame()
        page.update()
        await asyncio.sleep(1 / 60)

if __name__ == "__main__":
    ft.run(main)
```

### 2. 2D Vector Scene & Rigid-Body Physics Quickstart
```python
import asyncio
import flet as ft
from flet_3d import SceneBuilder2D, Viewport2D
from flet_3d.physics import PhysicsWorld2D

async def main(page: ft.Page):
    page.title = "Flet 2D Physics Quickstart"
    page.bgcolor = "#020617"
    page.padding = 0

    builder = SceneBuilder2D()
    builder.add_rect(0.0, -240.0, 600.0, 24.0, (51, 65, 85), z_layer=0, obj_id=0)   # Static floor
    builder.add_polygon(-60.0, 140.0, 42.0, sides=6, color=(56, 189, 248), z_layer=1, obj_id=1)
    builder.add_polygon(60.0, 210.0, 38.0, sides=5, color=(244, 114, 182), z_layer=2, obj_id=2)

    vertices, faces, colors, z_layers, object_ids = builder.build()
    physics = PhysicsWorld2D.from_buffers(vertices, faces, object_ids, static_ids={0})

    viewport = Viewport2D(vertices, faces, colors, z_layers)
    page.add(viewport)

    while True:
        viewport.engine.width = page.width or 800
        viewport.engine.height = page.height or 600
        physics.step(1 / 60, vertices)
        viewport.render_frame()
        page.update()
        await asyncio.sleep(1 / 60)

if __name__ == "__main__":
    ft.run(main)
```

---

## Controls & Shortcuts

| Mode | Action | Input |
| :--- | :--- | :--- |
| **3D Camera** | Move / Strafe / Elevate | `W A S D` + `Q / E` (`Shift` to sprint) |
| **3D Camera** | Look / Orbit | Click & Drag (or Touch Drag / `ft.Accelerometer` Tilt on Mobile) |
| **3D / 2D** | Select / Pick Object | Single Click / Tap |
| **2D Camera** | Pan / Zoom-to-Cursor | Drag Empty Space / Mouse Wheel |
| **2D Camera** | Move / Rotate View | `W A S D` / `Q / E` |
| **Debug** | Toggle Wireframe / Solid / Normals | `1` / `2` / `3` |

---

## License

Licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for details.
