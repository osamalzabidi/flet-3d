#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
Fresh Flet 2D/3D demo — clean single-canvas architecture.
Run with:   flet run test_2.py
Console shows [boot]/[loop]/[error] diagnostics.
"""

import asyncio
import math
import sys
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


# ---------------------------------------------------------------------------
# Scene builders
# ---------------------------------------------------------------------------
def make_3d_scene():
    """Central octahedron + 4 orbiting moons."""
    verts, faces, colors, slices = [], [], [], []

    def add_octa(cx, cy, cz, r, col):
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
        idx = [
            (0, 4, 2),
            (0, 2, 5),
            (0, 5, 3),
            (0, 3, 4),
            (1, 2, 4),
            (1, 5, 2),
            (1, 3, 5),
            (1, 4, 3),
        ]
        for tri in idx:
            faces.append(tuple(i + start for i in tri))
            colors.append(col)
        slices.append((start, len(verts)))

    add_octa(0.0, 0.0, 0.0, 1.0, (250, 204, 21))
    for dist, r, col in [
        (2.5, 0.35, (56, 189, 248)),
        (3.2, 0.40, (244, 114, 182)),
        (3.9, 0.35, (74, 222, 128)),
        (4.6, 0.45, (168, 85, 247)),
    ]:
        add_octa(dist, 0.0, 0.0, r, col)

    return (
        np.array(verts, dtype=np.float32).copy(),
        np.array(faces, dtype=np.int32),
        np.array(colors, dtype=np.float32),
        slices,
    )


def make_2d_scene():
    """Row of hexagons + floor."""
    b = SceneBuilder2D()
    b.add_rect(0.0, -150.0, 380.0, 20.0, (51, 65, 85), z_layer=0, obj_id=0)
    pal = [
        (56, 189, 248),
        (244, 114, 182),
        (74, 222, 128),
        (250, 204, 21),
        (168, 85, 247),
        (249, 115, 22),
    ]
    for i in range(8):
        b.add_polygon(
            (i - 3.5) * 42.0,
            0.0,
            17.0,
            sides=6,
            color=pal[i % len(pal)],
            z_layer=i + 1,
            obj_id=i + 1,
        )
    return b.build()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
async def main(page: ft.Page):
    print("[boot] main() entered", file=sys.stderr)

    page.title = "Flet 2D/3D — Fresh"
    page.bgcolor = "#0a0e1a"
    page.padding = 0
    page.spacing = 0
    page.theme_mode = ft.ThemeMode.DARK

    # --- Scene data -------------------------------------------------------
    base_v3, faces3, colors3, slices3 = make_3d_scene()
    verts3 = base_v3.copy()

    verts2, faces2, colors2, layers2, ids2 = make_2d_scene()
    base_v2 = verts2.copy()

    # --- Engines / cameras ------------------------------------------------
    engine3 = VectorizedEngine3D(quantize_step=4)
    cam3 = Camera6DOF(pos=(0.0, 2.5, -8.5), pitch=-0.25)

    engine2 = VectorizedEngine2D()
    cam2 = Camera2D()

    # --- Physics (off by default) -----------------------------------------
    phys2 = PhysicsWorld2D.from_buffers(
        verts2,
        faces2,
        ids2,
        static_ids={0},
        bounds=(-180.0, 180.0, -140.0, 250.0),
    )
    phys2.enabled = False

    # --- State ------------------------------------------------------------
    st = {"mode": "3D", "playing": True, "speed": 1.0, "t": 0.0, "physics": False}

    # --- Widgets ----------------------------------------------------------
    canvas = cv.Canvas(expand=True)
    status = ft.Text("booting…", size=11, color="#7dd3fc", font_family="monospace")

    # --- Handlers ---------------------------------------------------------
    def on_pan(e: ft.DragUpdateEvent):
        if st["mode"] == "3D":
            cam3.yaw += e.local_delta.x * 0.008
            cam3.pitch = max(-1.4, min(1.4, cam3.pitch - e.local_delta.y * 0.008))
        else:
            cam2.pos[0] -= e.local_delta.x / cam2.zoom
            cam2.pos[1] += e.local_delta.y / cam2.zoom

    def on_tap(e: ft.TapEvent):
        if st["mode"] != "2D":
            return
        hit = engine2.pick(
            e.local_position.x,
            e.local_position.y,
            verts2,
            faces2,
            layers2,
            cam2,
        )
        if not hit:
            return
        oid = int(ids2[hit["face_index"]])
        if oid == 0:
            return
        st["physics"] = True
        phys2.enabled = True
        phys2.apply_impulse(
            oid,
            impulse=(float(np.random.uniform(-160, 160)), 600.0),
            spin=6.0,
        )

    def on_mode_change(e):
        new = list(e.control.selected)[0]
        st["mode"] = new
        if new == "2D":
            st["physics"] = False
            phys2.enabled = False
            verts2[:] = base_v2
        page.update()

    def on_play(_):
        st["playing"] = not st["playing"]
        play_btn.icon = ft.Icons.PAUSE if st["playing"] else ft.Icons.PLAY_ARROW
        play_btn.content = "Stop" if st["playing"] else "Play"
        page.update()

    def on_speed(e):
        st["speed"] = float(e.control.value)

    # --- Gesture detector wraps the canvas ---------------------------------
    gesture = ft.GestureDetector(
        content=canvas,
        expand=True,
        on_pan_update=on_pan,
        on_tap_up=on_tap,
    )

    # --- Bars -------------------------------------------------------------
    play_btn = ft.FilledButton("Stop", icon=ft.Icons.PAUSE, on_click=on_play)

    top_bar = ft.Container(
        bgcolor="#0f172a",
        padding=ft.Padding.symmetric(horizontal=10, vertical=8),
        content=ft.Row(
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            controls=[
                ft.Text(
                    "Flet 2D/3D",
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
    )

    bottom_bar = ft.Container(
        bgcolor="#0f172a",
        padding=ft.Padding.symmetric(horizontal=10, vertical=6),
        content=ft.Column(
            spacing=4,
            controls=[
                ft.Row(
                    spacing=8,
                    vertical_alignment=ft.CrossAxisAlignment.CENTER,
                    controls=[
                        play_btn,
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
                status,
            ],
        ),
    )

    # --- Mount ------------------------------------------------------------
    page.add(
        ft.Column(
            expand=True,
            spacing=0,
            controls=[
                top_bar,
                ft.Container(expand=True, content=gesture),
                bottom_bar,
            ],
        ),
    )
    page.update()
    print(f"[boot] UI mounted, page dims: {page.width}x{page.height}", file=sys.stderr)

    # Give the client one frame to report its true viewport size.
    await asyncio.sleep(0.2)

    # --- Render loop ------------------------------------------------------
    last_t = time.perf_counter()
    frame = 0
    while True:
        frame += 1
        now = time.perf_counter()
        dt = min(0.05, now - last_t)
        last_t = now

        if st["playing"]:
            st["t"] += dt * st["speed"]
        t = st["t"]

        # Viewport size — matches the area between top_bar and bottom_bar.
        w = page.width if (page.width and page.width > 10) else 400
        h = page.height if (page.height and page.height > 10) else 750
        vp_w = int(w)
        vp_h = max(100, int(h) - 130)

        try:
            if st["mode"] == "3D":
                engine3.width = vp_w
                engine3.height = vp_h

                # Central body spins on Y axis.
                s0, e0 = slices3[0]
                ca, sa = math.cos(t * 1.2), math.sin(t * 1.2)
                bx = base_v3[s0:e0, 0]
                by = base_v3[s0:e0, 1]
                bz = base_v3[s0:e0, 2]
                verts3[s0:e0, 0] = bx * ca - bz * sa
                verts3[s0:e0, 1] = by + math.sin(t * 2.5) * 0.15
                verts3[s0:e0, 2] = bx * sa + bz * ca

                # Moons orbit.
                for idx, (si, ei) in enumerate(slices3[1:], start=1):
                    spd = (1.6 - idx * 0.22) * (-1 if idx % 2 == 0 else 1)
                    ang = t * spd + idx * 1.4
                    ca, sa = math.cos(ang), math.sin(ang)
                    px = base_v3[si:ei, 0]
                    py = base_v3[si:ei, 1]
                    pz = base_v3[si:ei, 2]
                    verts3[si:ei, 0] = px * ca - pz * sa
                    verts3[si:ei, 1] = py + math.sin(t * 3.0 + idx) * 0.4
                    verts3[si:ei, 2] = px * sa + pz * ca

                shapes, stats = engine3.render(verts3, faces3, colors3, cam3)
                canvas.shapes = shapes

                if frame % 20 == 0:
                    status.value = (
                        f"3D {vp_w}×{vp_h} · "
                        f"{stats.visible_tris}/{stats.total_tris} tris · "
                        f"{len(shapes)} paths"
                    )
                    print(
                        f"[loop] 3D frame={frame} dim={vp_w}x{vp_h} "
                        f"vis={stats.visible_tris}/{stats.total_tris} "
                        f"shapes={len(shapes)}",
                        file=sys.stderr,
                    )

            else:  # 2D
                engine2.width = vp_w
                engine2.height = vp_h

                if st["physics"]:
                    phys2.step(dt, verts2)
                else:
                    for oid in range(1, 9):
                        mask = ids2 == oid
                        vi = np.unique(faces2[mask])
                        wave = math.sin(t * 3.5 + oid * 0.7) * 55.0
                        verts2[vi, 0] = base_v2[vi, 0]
                        verts2[vi, 1] = base_v2[vi, 1] + wave

                shapes, stats = engine2.render(verts2, faces2, colors2, layers2, cam2)
                canvas.shapes = shapes

                if frame % 20 == 0:
                    mode_str = "physics" if st["physics"] else "wave"
                    status.value = (
                        f"2D {mode_str} · {vp_w}×{vp_h} · "
                        f"{stats.visible_tris}/{stats.total_tris} tris · "
                        f"{len(shapes)} paths"
                    )
                    print(
                        f"[loop] 2D {mode_str} frame={frame} "
                        f"dim={vp_w}x{vp_h} "
                        f"vis={stats.visible_tris}/{stats.total_tris} "
                        f"shapes={len(shapes)}",
                        file=sys.stderr,
                    )

        except Exception as ex:
            status.value = f"ERR {type(ex).__name__}: {ex}"
            print(f"[error] frame={frame}: {type(ex).__name__}: {ex}", file=sys.stderr)
            print(traceback.format_exc(), file=sys.stderr)

        page.update()
        await asyncio.sleep(1 / 60)


if __name__ == "__main__":
    ft.run(main)
