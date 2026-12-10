# Changelog

All notable changes to **flet-3d** will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com),
and this project adheres to [Semantic Versioning](https://semver.org).

## [v0.3.0]

### Added
* **Hierarchical 3D Scene Graph (`flet_3d.scene`):**
  * `SceneNode3D`: Hierarchical transform node (`position`, `rotation`, `scale`, `visible`, `add_child()`, `get_local_matrix()`) supporting multi-level parent-to-child kinematics and runtime reparenting.
  * `SceneGraph3D`: Compiles visible node hierarchies into contiguous world-space NumPy buffers (`scene.update()`) for single-pass rendering and resolves raycast triangle hits back to their owning `SceneNode3D` (`scene.resolve_hit()`).
* **Atmospheric Depth Fog (`VectorizedEngine3D`):** Added configurable distance-based fog blending (`fog_color`, `fog_start`, `fog_end`) to smoothly fade distant geometry into the background color.
* **New 3D Scene Graph Examples (`examples/`):**
  * `examples/3d/09_solar_system_scene_graph.py`: Hierarchical planetary orbits and moons driven by `SceneGraph3D` with depth fog and node picking.
  * `examples/3d/10_articulated_mech_and_drone_swarm.py`: 5-level articulated mech walker with procedural leg/arm kinematics, dynamic drone reparenting, live plasma projectile spawning/culling, and node inspection.

### Changed
* **Vectorized Run-Length Path Batching (`VectorizedEngine3D` & `VectorizedEngine2D`):** Replaced Python per-triangle color transition loops with NumPy `np.flatnonzero` run-length encoding in `_build_batched_paths()` to group contiguous same-color triangles into fewer `cv.Path` draw calls.
* **Spatial-Hash Broad-Phase Physics (`PhysicsWorld2D`):** Upgraded `PhysicsWorld2D.step()` with a uniform spatial grid broad-phase pass before narrow-phase circle-circle and vertex-accurate wall/floor collision resolution.

## [v0.2.1]

### Added
* **New Interactive Showcase Examples (`examples/`):**
  * `examples/3d/08_spin_and_win.py`: 3D Spin & Win prize wheel game with extruded metallic bezel geometry, spring-damper pointer flapper physics, 1:1 polar-angle swipe-to-spin gestures, projected rotating `cv.Text` prize labels, and 3D confetti bursts.

## [v0.2.0]

### Added
* **Declarative UI Widget Layer (`flet_3d.widgets`):**
  * `Shape3DWidget`: Self-contained interactive 3D widget with automatic `did_mount` / `will_unmount` 60 FPS lifecycle management, touch/mouse swipe inertia, radial studio glow backdrops, hover highlights, and spring-pulse click animations.
  * `Shape2DWidget`: Self-contained animated 2D geometric widget (`star`, `hexagon`, `circle`, `diamond`) with idle rotation, floating wave motion, and click spring bounce.
  * `ObjModelWidget`: Declarative widget that asynchronously loads and displays Wavefront `.obj`/`.mtl` models in a background thread (`asyncio.to_thread`) without blocking the UI.
  * `SvgWidget`: Declarative widget for embedding static or responsive `.svg` vector graphics directly inside any Flet layout.
* **High-Level Primitive Factories (`flet_3d.primitives`):**
  * Added `Mesh3D` with built-in `.box()`, `.pyramid()`, `.octahedron()`, `.icosphere()`, `.torus()`, and `.cylinder()` builders.
  * Added `hex_to_rgb()` utility for standard `#RRGGBB` and `#RGB` hex color strings.
  * Added `SceneBuilder3D` to `flet_3d.loaders` for composing multi-primitive 3D meshes.
* **Blinn-Phong Specular Lighting:** Added view-space halfway-vector specular highlights (`specular_power`) alongside diffuse directional shading in `VectorizedEngine3D`.
* **Camera Momentum & Inertia (`Camera6DOF`):** Added `yaw_vel`, `pitch_vel`, and `update_inertia(dt)` so swiped 3D scenes and viewports coast smoothly after pointer release.
* **Event-Driven Auto-Resize & Auto-Render (`Viewport3D` & `Viewport2D`):**
  * Upgraded both viewports to inherit from `ft.Container` (supporting `bgcolor`, `border`, `border_radius`, `width`, and `height`).
  * Hooked `cv.Canvas(on_resize=...)` for automatic viewport dimension tracking inside dynamic layouts.
  * Added `auto_render=True` (with `auto_render=False` option for custom external physics/animation loops).
* **Unit Tests & Documentation:** Added `pytest` coverage for `Mesh3D` primitives, `hex_to_rgb`, and declarative widgets, plus updated `README.md` with PyPI badges and widget quickstarts.

### Changed
* **Fast `PointMode.LINES` Wireframes, Normals & Grids:** Replaced multi-element `cv.Path` loops with single-draw-call `cv.Points(point_mode=ft.PointMode.LINES)` across `VectorizedEngine3D` (wireframes & normals) and `VectorizedEngine2D` (wireframes & infinite world grid).
* **0.1px Coordinate Quantization:** Rounded projected screen coordinates with `np.round(..., 1)` prior to building canvas shapes, cutting Python-to-Flutter IPC serialization payloads by ~65%.
* **Cached `ft.Paint` Pools:** Added per-color `ft.Paint` caching (`_fill_paint_cache`) and pre-allocated wireframe/grid paints to eliminate per-frame Python object allocations.
* **2D Highlight Overrides:** Added `override_colors` parameter support to `Viewport2D.render_frame()`.

### Fixed
* Restored `VectorizedEngine3D.pick()` Möller–Trumbore ray-triangle intersection after the `PointMode.LINES` renderer refactor.
* Fixed default `expand=True` behavior on `Viewport3D` and `Viewport2D` so viewports fill parent containers reliably without manual sizing.
* Updated `canvas.update()` calls inside internal widget render loops to avoid unnecessary parent container diffing.

##

### Added
* Initial release of `flet-3d` with `VectorizedEngine3D`, `VectorizedEngine2D`, `Camera6DOF`, `Camera2D`, `Viewport3D`, `Viewport2D`, `PhysicsWorld2D`, `load_obj_with_progress`, and `load_svg`.
