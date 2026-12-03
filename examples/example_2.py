#!/usr/bin/python3
# -*- coding: utf-8 -*-

#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
flet_3d Advanced Demo — showcases:
  • 4 procedural 3D scenes (Solar, Torus Knot, Crystal, Grid)
  • 4 interactive 2D scenes (Wave, Physics, Spinner, SVG)
  • Solid / Wireframe / Normals overlay toggles
  • Auto-orbit camera + manual drag + reset
  • Ray-picking (3D face highlight, 2D physics impulse)
  • SVG file loader with transform support
  • Live FPS + triangle + draw-call counter

Run: flet run test_2.py
"""

import asyncio
import math
import os
import sys
import tempfile
import time
import traceback

import flet as ft
import flet.canvas as cv
import numpy as np
from flet_3d import (
    Camera2D,
    Camera6DOF,
    SceneBuilder2D,
    VectorizedEngine2D,
    VectorizedEngine3D,
)
from flet_3d.physics import PhysicsWorld2D
from flet_3d.svg_loader import load_svg


# =============================================================================
# Geometry builders
# =============================================================================
def rainbow(hue: float) -> tuple[float, float, float]:
    return (
        128 + 127 * math.cos(hue),
        128 + 127 * math.cos(hue + 2.094),
        128 + 127 * math.cos(hue + 4.189),
    )


def build_3d_scene(name: str):
    """Returns (base_verts, faces, colors, slices)."""
    verts, faces, colors = [], [], []
    slices = {}

    def octa(cx, cy, cz, r, col):
        start = len(verts)
        verts.extend(
            [
                (cx, cy + r, cz),
                (cx, cy - r, cz),
                (cx + r, cy, cz),
                (cx - r, cy, cz),
                (cx, cy, cz + r),
                (cx, cy, cz - r),
            ]
        )
        for a, b, c in [
            (0, 4, 2),
            (0, 2, 5),
            (0, 5, 3),
            (0, 3, 4),
            (1, 2, 4),
            (1, 5, 2),
            (1, 3, 5),
            (1, 4, 3),
        ]:
            faces.append((a + start, b + start, c + start))
            colors.append(col)
        return (start, len(verts))

    if name == "Solar":
        slices["sun"] = octa(0, 0, 0, 0.9, (250, 204, 21))
        slices["planets"] = []
        for dist, rad, col, speed in [
            (2.2, 0.30, (56, 189, 248), 1.2),
            (2.9, 0.35, (244, 114, 182), 0.9),
            (3.6, 0.30, (74, 222, 128), 1.5),
            (4.3, 0.40, (168, 85, 247), 0.7),
            (5.0, 0.30, (249, 115, 22), 1.1),
        ]:
            slices["planets"].append((octa(dist, 0, 0, rad, col), dist, speed))

    elif name == "Torus":
        p, q = 2, 3
        R, tube_r = 2.0, 0.16
        seg, ring = 110, 8

        def center(tv):
            rr = R + math.cos(q * tv)
            return np.array(
                [
                    rr * math.cos(p * tv),
                    rr * math.sin(p * tv),
                    math.sin(q * tv) * 1.3,
                ],
                dtype=np.float32,
            )

        pts = [center(2 * math.pi * i / seg) for i in range(seg)]
        tans = []
        for i in range(seg):
            tg = pts[(i + 1) % seg] - pts[(i - 1) % seg]
            n = np.linalg.norm(tg)
            tans.append(tg / n if n > 1e-6 else np.array([0, 0, 1], dtype=np.float32))

        for i in range(seg):
            tan = tans[i]
            ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            if abs(np.dot(tan, ref)) > 0.9:
                ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
            n1 = np.cross(tan, ref)
            n1 /= np.linalg.norm(n1)
            n2 = np.cross(tan, n1)
            for j in range(ring):
                u = 2 * math.pi * j / ring
                off = math.cos(u) * tube_r * n1 + math.sin(u) * tube_r * n2
                verts.append(tuple(pts[i] + off))

        for i in range(seg):
            hue = (i / seg) * 2 * math.pi
            col = rainbow(hue)
            for j in range(ring):
                a = i * ring + j
                b = i * ring + (j + 1) % ring
                c = ((i + 1) % seg) * ring + j
                d = ((i + 1) % seg) * ring + (j + 1) % ring
                faces.append((a, b, d))
                faces.append((a, d, c))
                colors.append(col)
                colors.append(col)
        slices["knot"] = (0, len(verts))

    elif name == "Crystal":
        rng = np.random.default_rng(42)
        slices["crystals"] = []
        for i in range(16):
            ang = (i / 16) * 2 * math.pi
            radius = 1.4 + 0.9 * rng.random()
            x = radius * math.cos(ang)
            y = float(rng.uniform(-1.2, 1.2))
            z = radius * math.sin(ang)
            size = 0.22 + 0.22 * rng.random()
            col = rainbow((i / 16) * 2 * math.pi)
            s = octa(x, y, z, size, col)
            slices["crystals"].append((s, (x, y, z), i))

    elif name == "Grid":
        slices["grid"] = []
        for iy in range(-2, 3):
            for ix in range(-2, 3):
                for iz in range(-2, 3):
                    x, y, z = ix * 1.15, iy * 1.15, iz * 1.15
                    col = (
                        128 + 127 * (ix / 2),
                        128 + 127 * (iy / 2),
                        128 + 127 * (iz / 2),
                    )
                    s = octa(x, y, z, 0.18, col)
                    slices["grid"].append((s, (ix, iy, iz)))

    base_v = np.array(verts, dtype=np.float32)
    return (
        base_v,
        np.array(faces, dtype=np.int32),
        np.array(colors, dtype=np.float32),
        slices,
    )


def animate_3d(name: str, slices: dict, base: np.ndarray, cur: np.ndarray, t: float):
    if name == "Solar":
        s0, e0 = slices["sun"]
        ca, sa = math.cos(t * 0.9), math.sin(t * 0.9)
        bx = base[s0:e0, 0]
        by = base[s0:e0, 1]
        bz = base[s0:e0, 2]
        cur[s0:e0, 0] = bx * ca - bz * sa
        cur[s0:e0, 1] = by
        cur[s0:e0, 2] = bx * sa + bz * ca
        for (s, e), dist, speed in slices["planets"]:
            angle = t * speed
            ca, sa = math.cos(angle), math.sin(angle)
            px = base[s:e, 0]
            pz = base[s:e, 2]
            cur[s:e, 0] = px * ca - pz * sa
            cur[s:e, 1] = base[s:e, 1] + math.sin(t * 2.2 + dist) * 0.18
            cur[s:e, 2] = px * sa + pz * ca

    elif name == "Torus":
        s, e = slices["knot"]
        ay = t * 0.6
        ax = t * 0.4
        cy, sy = math.cos(ay), math.sin(ay)
        cx, sx = math.cos(ax), math.sin(ax)
        x = base[s:e, 0]
        y = base[s:e, 1]
        z = base[s:e, 2]
        x1 = x * cy - z * sy
        z1 = x * sy + z * cy
        y2 = y * cx - z1 * sx
        z2 = y * sx + z1 * cx
        cur[s:e, 0] = x1
        cur[s:e, 1] = y2
        cur[s:e, 2] = z2

    elif name == "Crystal":
        for (s, e), (cx, cy, cz), idx in slices["crystals"]:
            phase = t * 1.6 + idx * 0.4
            dy = math.sin(phase) * 0.25
            ang = t * (0.8 + 0.1 * idx)
            ca, sa = math.cos(ang), math.sin(ang)
            px = base[s:e, 0] - cx
            pz = base[s:e, 2] - cz
            cur[s:e, 0] = px * ca - pz * sa + cx
            cur[s:e, 1] = base[s:e, 1] + dy
            cur[s:e, 2] = px * sa + pz * ca + cz

    elif name == "Grid":
        for (s, e), (ix, iy, iz) in slices["grid"]:
            dist = math.sqrt(ix * ix + iy * iy + iz * iz)
            phase = t * 2.5 - dist * 0.9
            scale = 0.65 + 0.55 * math.sin(phase)
            cx, cy, cz = ix * 1.15, iy * 1.15, iz * 1.15
            cur[s:e, 0] = (base[s:e, 0] - cx) * scale + cx
            cur[s:e, 1] = (base[s:e, 1] - cy) * scale + cy
            cur[s:e, 2] = (base[s:e, 2] - cz) * scale + cz


def build_2d_scene(name: str):
    b = SceneBuilder2D()
    pal = [
        (56, 189, 248),
        (244, 114, 182),
        (74, 222, 128),
        (250, 204, 21),
        (168, 85, 247),
        (249, 115, 22),
    ]

    if name == "Wave":
        b.add_rect(0.0, -150.0, 380.0, 20.0, (51, 65, 85), z_layer=0, obj_id=0)
        for i in range(8):
            x = (i - 3.5) * 42.0
            b.add_polygon(
                x,
                0.0,
                17.0,
                sides=6,
                color=pal[i % len(pal)],
                z_layer=i + 1,
                obj_id=i + 1,
            )

    elif name == "Physics":
        b.add_rect(0.0, -150.0, 380.0, 20.0, (51, 65, 85), z_layer=0, obj_id=0)
        for i in range(6):
            x = (i - 2.5) * 55.0
            y = 20 + (i % 3) * 45
            b.add_polygon(
                x, y, 20, sides=5, color=pal[i % len(pal)], z_layer=i + 1, obj_id=i + 1
            )

    elif name == "Spinner":
        for i in range(6):
            a = 2 * math.pi * i / 6
            b.add_polygon(
                60 * math.cos(a),
                60 * math.sin(a),
                20,
                sides=6,
                color=pal[0],
                z_layer=1,
                obj_id=i + 1,
            )
        for i in range(8):
            a = 2 * math.pi * i / 8
            b.add_polygon(
                110 * math.cos(a),
                110 * math.sin(a),
                18,
                sides=4,
                color=pal[1],
                z_layer=2,
                obj_id=i + 10,
            )
        for i in range(10):
            a = 2 * math.pi * i / 10
            b.add_polygon(
                160 * math.cos(a),
                160 * math.sin(a),
                15,
                sides=3,
                color=pal[2],
                z_layer=3,
                obj_id=i + 20,
            )

    return b.build()


def animate_2d(name: str, cur, base, faces, ids, phys, t, dt):
    if name == "Physics":
        if phys is not None and phys.enabled:
            phys.step(dt, cur)
        return
    if name == "Wave":
        for oid in range(1, 9):
            mask = ids == oid
            vi = np.unique(faces[mask])
            wave = math.sin(t * 3.5 + oid * 0.7) * 55.0
            cur[vi, 0] = base[vi, 0]
            cur[vi, 1] = base[vi, 1] + wave
    elif name == "Spinner":
        scale = 1.0 + 0.08 * math.sin(t * 2.0)
        rot = t * 0.5
        c, s = math.cos(rot) * scale, math.sin(rot) * scale
        rm = np.array([[c, -s], [s, c]], dtype=np.float32)
        cur[:] = base @ rm.T
    elif name == "SVG":
        rot = t * 0.35
        scale = 1.0 + 0.06 * math.sin(t * 1.8)
        c, s = math.cos(rot) * scale, math.sin(rot) * scale
        rm = np.array([[c, -s], [s, c]], dtype=np.float32)
        cur[:] = base @ rm.T


def create_demo_svg() -> str:
    svg = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="-100 -100 200 200">
  <g fill="#38bdf8">
    <circle cx="0" cy="-65" r="16"/>
    <circle cx="56" cy="-33" r="16"/>
    <circle cx="56" cy="33" r="16"/>
    <circle cx="0" cy="65" r="16"/>
    <circle cx="-56" cy="33" r="16"/>
    <circle cx="-56" cy="-33" r="16"/>
  </g>
  <g fill="#f472b6">
    <polygon points="0,-32 28,-16 28,16 0,32 -28,16 -28,-16"/>
  </g>
  <g fill="#facc15">
    <rect x="-12" y="-12" width="24" height="24"/>
  </g>
</svg>"""
    path = os.path.join(tempfile.gettempdir(), "flet3d_demo.svg")
    with open(path, "w") as f:
        f.write(svg)
    return path


# =============================================================================
# Main app
# =============================================================================
async def main(page: ft.Page):
    print("[boot] starting", file=sys.stderr)
    page.title = "flet_3d Advanced"
    page.bgcolor = "#0a0e1a"
    page.padding = 0
    page.spacing = 0
    page.theme_mode = ft.ThemeMode.DARK

    # -- State ------------------------------------------------------------
    st = {
        "mode": "3D",
        "scene_3d": "Solar",
        "scene_2d": "Wave",
        "playing": True,
        "speed": 1.0,
        "t": 0.0,
        "auto_orbit": False,
        "picked_face": None,
        "picked_until": 0.0,
    }

    # -- Persistent scene containers --------------------------------------
    scene_3d = {
        "base": None,
        "verts": None,
        "faces": None,
        "colors": None,
        "slices": None,
    }
    scene_2d = {
        "base": None,
        "verts": None,
        "faces": None,
        "colors": None,
        "layers": None,
        "ids": None,
        "phys": None,
    }

    # -- Engines & cameras ------------------------------------------------
    engine3 = VectorizedEngine3D(quantize_step=2)
    engine3.show_solid = True
    engine3.show_wireframe = False
    engine3.show_normals = False
    cam3 = Camera6DOF(pos=(0.0, 2.0, -9.0), pitch=-0.25)

    engine2 = VectorizedEngine2D()
    cam2 = Camera2D()

    # -- Canvas & gesture -------------------------------------------------
    canvas = cv.Canvas(expand=True)

    def on_pan(e: ft.DragUpdateEvent):
        if st["mode"] == "3D":
            cam3.yaw += e.local_delta.x * 0.007
            cam3.pitch = max(-1.4, min(1.4, cam3.pitch - e.local_delta.y * 0.007))
        else:
            cam2.pos[0] -= e.local_delta.x / cam2.zoom
            cam2.pos[1] += e.local_delta.y / cam2.zoom

    def on_tap(e: ft.TapEvent):
        if st["mode"] == "3D":
            if scene_3d["verts"] is None:
                return
            hit = engine3.pick(
                e.local_position.x,
                e.local_position.y,
                scene_3d["verts"],
                scene_3d["faces"],
                cam3,
            )
            if hit:
                st["picked_face"] = hit["face_index"]
                st["picked_until"] = time.perf_counter() + 0.7
        else:
            if st["scene_2d"] == "Physics" and scene_2d["phys"] is not None:
                hit = engine2.pick(
                    e.local_position.x,
                    e.local_position.y,
                    scene_2d["verts"],
                    scene_2d["faces"],
                    scene_2d["layers"],
                    cam2,
                )
                if hit:
                    oid = int(scene_2d["ids"][hit["face_index"]])
                    if oid != 0:
                        scene_2d["phys"].apply_impulse(
                            oid,
                            impulse=(float(np.random.uniform(-200, 200)), 580.0),
                            spin=6.0,
                        )

    gesture = ft.GestureDetector(
        content=canvas,
        expand=True,
        on_pan_update=on_pan,
        on_tap_up=on_tap,
    )

    # -- Rebuild scene ----------------------------------------------------
    def rebuild_scene():
        st["picked_face"] = None
        if st["mode"] == "3D":
            b, f, c, sl = build_3d_scene(st["scene_3d"])
            scene_3d["base"] = b.copy()
            scene_3d["verts"] = b.copy()
            scene_3d["faces"] = f
            scene_3d["colors"] = c
            scene_3d["slices"] = sl
            # reset camera to a good default
            cam3.pos = np.array([0.0, 2.0, -9.0], dtype=np.float32)
            cam3.yaw = 0.0
            cam3.pitch = -0.25
        else:
            name = st["scene_2d"]
            if name == "SVG":
                path = create_demo_svg()
                v, f, c, l, i = load_svg(path, target_size=240.0)
            else:
                v, f, c, l, i = build_2d_scene(name)
            scene_2d["base"] = v.copy()
            scene_2d["verts"] = v.copy()
            scene_2d["faces"] = f
            scene_2d["colors"] = c
            scene_2d["layers"] = l
            scene_2d["ids"] = i
            if name == "Physics":
                scene_2d["phys"] = PhysicsWorld2D.from_buffers(
                    v,
                    f,
                    i,
                    static_ids={0},
                    bounds=(-180.0, 180.0, -140.0, 250.0),
                )
                scene_2d["phys"].enabled = True
            else:
                scene_2d["phys"] = None
            cam2.pos = np.array([0.0, 0.0], dtype=np.float32)
            cam2.zoom = 1.0

    # -- UI callbacks -----------------------------------------------------
    def on_mode_change(e):
        st["mode"] = list(e.control.selected)[0]
        if st["mode"] == "3D":
            scene_dd.options = [
                ft.DropdownOption(s) for s in ["Solar", "Torus", "Crystal", "Grid"]
            ]
            scene_dd.value = st["scene_3d"]
            render_row.visible = True
            auto_orbit_btn.visible = True
            reset_cam_btn.visible = True
        else:
            scene_dd.options = [
                ft.DropdownOption(s) for s in ["Wave", "Physics", "Spinner", "SVG"]
            ]
            scene_dd.value = st["scene_2d"]
            render_row.visible = False
            auto_orbit_btn.visible = False
            reset_cam_btn.visible = False
        rebuild_scene()
        page.update()

    def on_scene_change(e):
        if st["mode"] == "3D":
            st["scene_3d"] = e.control.value
        else:
            st["scene_2d"] = e.control.value
        rebuild_scene()
        page.update()

    def on_play(_):
        st["playing"] = not st["playing"]
        play_btn.icon = ft.Icons.PAUSE if st["playing"] else ft.Icons.PLAY_ARROW
        play_btn.content = "Stop" if st["playing"] else "Play"
        page.update()

    def on_speed(e):
        st["speed"] = float(e.control.value)

    def on_toggle_solid(_):
        engine3.show_solid = not engine3.show_solid
        solid_btn.selected = engine3.show_solid
        page.update()

    def on_toggle_wire(_):
        engine3.show_wireframe = not engine3.show_wireframe
        wire_btn.selected = engine3.show_wireframe
        page.update()

    def on_toggle_normals(_):
        engine3.show_normals = not engine3.show_normals
        normal_btn.selected = engine3.show_normals
        page.update()

    def on_toggle_orbit(_):
        st["auto_orbit"] = not st["auto_orbit"]
        auto_orbit_btn.selected = st["auto_orbit"]
        page.update()

    def on_reset_cam(_):
        cam3.pos = np.array([0.0, 2.0, -9.0], dtype=np.float32)
        cam3.yaw = 0.0
        cam3.pitch = -0.25
        page.update()

    # -- Widgets ----------------------------------------------------------
    scene_dd = ft.Dropdown(
        value="Solar",
        options=[
            ft.dropdown.DropdownOption(s) for s in ["Solar", "Torus", "Crystal", "Grid"]
        ],
        on_select=on_scene_change,
        width=135,
        text_size=12,
        content_padding=ft.Padding.symmetric(horizontal=10, vertical=4),
        border_color="#334155",
    )

    play_btn = ft.FilledButton("Stop", icon=ft.Icons.PAUSE, on_click=on_play)

    solid_btn = ft.IconButton(
        icon=ft.Icons.BRUSH,
        selected=True,
        tooltip="Solid fill",
        on_click=on_toggle_solid,
        style=ft.ButtonStyle(
            bgcolor={ft.ControlState.SELECTED: "#0284c7", "": "#1e293b"},
            color=ft.Colors.WHITE,
        ),
    )
    wire_btn = ft.IconButton(
        icon=ft.Icons.GRID_4X4,
        tooltip="Wireframe",
        on_click=on_toggle_wire,
        style=ft.ButtonStyle(
            bgcolor={ft.ControlState.SELECTED: "#0284c7", "": "#1e293b"},
            color=ft.Colors.WHITE,
        ),
    )
    normal_btn = ft.IconButton(
        icon=ft.Icons.POLYLINE,
        tooltip="Normal vectors",
        on_click=on_toggle_normals,
        style=ft.ButtonStyle(
            bgcolor={ft.ControlState.SELECTED: "#0284c7", "": "#1e293b"},
            color=ft.Colors.WHITE,
        ),
    )
    auto_orbit_btn = ft.IconButton(
        icon=ft.Icons.ROTATE_RIGHT,
        tooltip="Auto-orbit camera",
        on_click=on_toggle_orbit,
        style=ft.ButtonStyle(
            bgcolor={ft.ControlState.SELECTED: "#0284c7", "": "#1e293b"},
            color=ft.Colors.WHITE,
        ),
    )
    reset_cam_btn = ft.IconButton(
        icon=ft.Icons.CENTER_FOCUS_STRONG,
        tooltip="Reset camera",
        on_click=on_reset_cam,
        style=ft.ButtonStyle(bgcolor="#1e293b", color=ft.Colors.WHITE_70),
    )

    stats_text = ft.Text("", size=10, color="#7dd3fc", font_family="monospace")
    hint_text = ft.Text("drag to orbit · tap to pick", size=10, color="#64748b")

    render_row = ft.Row(
        controls=[solid_btn, wire_btn, normal_btn, auto_orbit_btn, reset_cam_btn],
        spacing=4,
    )

    # -- Layout -----------------------------------------------------------
    header = ft.Container(
        bgcolor="#0f172a",
        padding=ft.Padding.symmetric(horizontal=12, vertical=8),
        border=ft.Border.only(bottom=ft.BorderSide(1, "#1e293b")),
        content=ft.Column(
            spacing=6,
            controls=[
                ft.Row(
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    controls=[
                        ft.Text(
                            "flet_3d Studio",
                            size=15,
                            weight=ft.FontWeight.BOLD,
                            color=ft.Colors.WHITE,
                        ),
                        ft.SegmentedButton(
                            selected=["3D"],
                            on_change=on_mode_change,
                            segments=[
                                ft.Segment(
                                    value="3D",
                                    label=ft.Text("3D"),
                                    icon=ft.Icon(ft.Icons.VIEW_IN_AR),
                                ),
                                ft.Segment(
                                    value="2D",
                                    label=ft.Text("2D"),
                                    icon=ft.Icon(ft.Icons.CATEGORY_OUTLINED),
                                ),
                            ],
                        ),
                    ],
                ),
                ft.Row(
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    controls=[scene_dd, stats_text],
                ),
            ],
        ),
    )

    bottom_bar = ft.Container(
        bgcolor="#0f172a",
        padding=ft.Padding.symmetric(horizontal=12, vertical=6),
        border=ft.Border.only(top=ft.BorderSide(1, "#1e293b")),
        content=ft.Column(
            spacing=4,
            controls=[
                ft.Row(
                    spacing=6,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    controls=[
                        play_btn,
                        render_row,
                        ft.Container(expand=True),
                        hint_text,
                    ],
                ),
                ft.Row(
                    spacing=6,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    controls=[
                        ft.Icon(ft.Icons.SPEED, size=16, color=ft.Colors.WHITE_70),
                        ft.Slider(
                            min=0.2,
                            max=3.0,
                            value=1.0,
                            divisions=14,
                            label="{value}x",
                            expand=True,
                            on_change=on_speed,
                        ),
                    ],
                ),
            ],
        ),
    )

    page.add(
        ft.Column(
            expand=True,
            spacing=0,
            controls=[
                header,
                ft.Container(expand=True, content=gesture),
                bottom_bar,
            ],
        ),
    )
    page.update()
    print("[boot] mounted", file=sys.stderr)

    # Initial scene
    rebuild_scene()
    page.update()

    await asyncio.sleep(0.2)

    # -- Render loop ------------------------------------------------------
    last_t = time.perf_counter()
    fps_frames = 0
    fps_accum = 0.0
    fps_value = 0.0
    frame = 0
    while True:
        frame += 1
        now = time.perf_counter()
        raw_dt = now - last_t
        dt = min(0.05, raw_dt)
        last_t = now

        fps_frames += 1
        fps_accum += raw_dt
        if fps_accum >= 0.5:
            fps_value = fps_frames / fps_accum
            fps_frames = 0
            fps_accum = 0.0

        if st["playing"]:
            st["t"] += dt * st["speed"]
        t = st["t"]

        w = page.width if (page.width and page.width > 10) else 400
        h = page.height if (page.height and page.height > 10) else 750
        vp_w = int(w)
        vp_h = max(100, int(h) - 200)

        try:
            if st["mode"] == "3D":
                engine3.width = vp_w
                engine3.height = vp_h

                v3 = scene_3d["verts"]
                if v3 is not None:
                    animate_3d(
                        st["scene_3d"], scene_3d["slices"], scene_3d["base"], v3, t
                    )

                    if st["auto_orbit"]:
                        cam3.yaw += dt * 0.35

                    active_colors = scene_3d["colors"]
                    if (
                        st["picked_face"] is not None
                        and time.perf_counter() < st["picked_until"]
                    ):
                        active_colors = active_colors.copy()
                        try:
                            active_colors[st["picked_face"]] = (255, 255, 0)
                        except IndexError:
                            st["picked_face"] = None

                    shapes, stats = engine3.render(
                        v3,
                        scene_3d["faces"],
                        active_colors,
                        cam3,
                    )
                    canvas.shapes = shapes

                    if frame % 15 == 0:
                        stats_text.value = (
                            f"FPS {fps_value:3.0f}  "
                            f"{stats.visible_tris}/{stats.total_tris} tris  "
                            f"{stats.draw_calls} paths"
                        )
            else:
                engine2.width = vp_w
                engine2.height = vp_h

                v2 = scene_2d["verts"]
                if v2 is not None:
                    animate_2d(
                        st["scene_2d"],
                        v2,
                        scene_2d["base"],
                        scene_2d["faces"],
                        scene_2d["ids"],
                        scene_2d["phys"],
                        t,
                        dt,
                    )

                    shapes, stats = engine2.render(
                        v2,
                        scene_2d["faces"],
                        scene_2d["colors"],
                        scene_2d["layers"],
                        cam2,
                    )
                    canvas.shapes = shapes

                    if frame % 15 == 0:
                        stats_text.value = (
                            f"FPS {fps_value:3.0f}  "
                            f"{stats.visible_tris}/{stats.total_tris} tris  "
                            f"{stats.draw_calls} paths"
                        )

            page.update()
        except Exception as ex:
            print(f"[error] frame={frame}: {type(ex).__name__}: {ex}", file=sys.stderr)
            print(traceback.format_exc(), file=sys.stderr)
            stats_text.value = f"ERR: {type(ex).__name__}: {ex}"
            page.update()

        await asyncio.sleep(1 / 60)


if __name__ == "__main__":
    ft.run(main)
