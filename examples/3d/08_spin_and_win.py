#!/usr/bin/python3
# -*- coding: utf-8 -*-

import asyncio
import math
import random
import time

import flet as ft
import flet.canvas as cv
import numpy as np

from flet_3d import Camera6DOF, VectorizedEngine3D, Viewport3D, hex_to_rgb

# 8 Prize Slices around the 3D Wheel
PRIZES = [
    {"label": "500 COINS", "short": "500", "color": "#38bdf8", "points": 500},
    {"label": "JACKPOT 2000", "short": "2000", "color": "#facc15", "points": 2000},
    {"label": "100 COINS", "short": "100", "color": "#f472b6", "points": 100},
    {"label": "MYSTERY BOX", "short": "MYSTERY", "color": "#a855f7", "points": 750},
    {"label": "250 COINS", "short": "250", "color": "#4ade80", "points": 250},
    {"label": "FREE SPIN", "short": "SPIN+", "color": "#fb923c", "points": 300},
    {"label": "1000 GEMS", "short": "1000", "color": "#22d3ee", "points": 1000},
    {"label": "50 COINS", "short": "50", "color": "#f87171", "points": 50},
]


def build_3d_wheel_scene(radius: float = 2.55, thickness: float = 0.38):
    """
    Constructs a 3D extruded prize wheel with 8 colored wedges, outer gold bezel ring,
    8 metallic pegs, a center hub, a spring-loaded pointer flapper, and 50 confetti shards.
    """
    verts: list[tuple[float, float, float]] = []
    faces: list[tuple[int, int, int]] = []
    colors: list[tuple[float, float, float]] = []

    num_slices = len(PRIZES)
    sub_steps = 5  # 40 smooth radial segments
    total_segs = num_slices * sub_steps
    hz = thickness * 0.5
    outer_r = radius + 0.16

    # 1. Extruded 3D Prize Wheel + Metallic Gold Outer Bezel
    wheel_v_start = 0
    verts.append((0.0, 0.0, -hz))  # 0: Front center
    verts.append((0.0, 0.0, hz))  # 1: Back center

    for i in range(total_segs):
        theta = (math.pi * 0.5) - (2.0 * math.pi * i) / total_segs
        ct, st = math.cos(theta), math.sin(theta)
        verts.append((ct * radius, st * radius, -hz))  # 2 + i*4: Inner front
        verts.append((ct * radius, st * radius, hz))  # 3 + i*4: Inner back
        verts.append((ct * outer_r, st * outer_r, -hz * 1.1))  # 4 + i*4: Bezel front
        verts.append((ct * outer_r, st * outer_r, hz * 1.1))  # 5 + i*4: Bezel back

    bezel_col = hex_to_rgb("#eab308")
    rim_col = hex_to_rgb("#0f172a")

    for i in range(total_segs):
        ni = (i + 1) % total_segs
        slice_idx = i // sub_steps
        wedge_col = hex_to_rgb(PRIZES[slice_idx]["color"])

        f0, b0, bf0, bb0 = 2 + i * 4, 3 + i * 4, 4 + i * 4, 5 + i * 4
        f1, b1, bf1, bb1 = 2 + ni * 4, 3 + ni * 4, 4 + ni * 4, 5 + ni * 4

        # Colored prize wedge (Front facing -Z camera, Back facing +Z)
        faces.append((0, f1, f0))
        colors.append(wedge_col)
        faces.append((1, b0, b1))
        colors.append(wedge_col)

        # Gold Bezel Ring (Front lip, Back lip, Outer wall)
        faces.extend([(f0, f1, bf1), (f0, bf1, bf0)])
        colors.extend([bezel_col, bezel_col])
        faces.extend([(b0, bb1, b1), (b0, bb0, bb1)])
        colors.extend([bezel_col, bezel_col])
        faces.extend([(bf0, bf1, bb1), (bf0, bb1, bb0)])
        colors.extend([rim_col, rim_col])

    # 8 White/Gold Pegs around the front face of the wheel
    peg_col = hex_to_rgb("#f8fafc")
    peg_r = 0.085
    peg_dist = radius * 0.91
    for s_idx in range(num_slices):
        theta = (math.pi * 0.5) - (2.0 * math.pi * s_idx) / num_slices
        px, py = math.cos(theta) * peg_dist, math.sin(theta) * peg_dist
        pz = -hz - 0.06
        base = len(verts)
        verts.extend(
            [
                (px, py + peg_r, pz),
                (px - peg_r, py - peg_r, pz),
                (px + peg_r, py - peg_r, pz),
                (px, py, pz - 0.16),
            ]
        )
        faces.extend(
            [
                (base, base + 3, base + 1),
                (base + 1, base + 3, base + 2),
                (base + 2, base + 3, base),
            ]
        )
        colors.extend([peg_col] * 3)

    # Center 3D Jewel Hub Cap
    hub_base = len(verts)
    hub_r = 0.44
    hub_z = -hz - 0.10
    verts.append((0.0, 0.0, hub_z - 0.16))
    for i in range(16):
        ang = (2.0 * math.pi * i) / 16
        verts.append((math.cos(ang) * hub_r, math.sin(ang) * hub_r, hub_z))
    hub_col = hex_to_rgb("#facc15")
    for i in range(16):
        ni = (i + 1) % 16
        faces.append((hub_base, hub_base + 1 + ni, hub_base + 1 + i))
        colors.append(hub_col)

    wheel_v_end = len(verts)

    # 2. Top Pointer / Flapper (pivots around (0, outer_r + 0.30, -hz - 0.14))
    ptr_v_start = len(verts)
    px, py, pz = 0.0, outer_r + 0.30, -hz - 0.14
    verts.extend(
        [
            (px - 0.24, py + 0.16, pz),
            (px + 0.24, py + 0.16, pz),
            (px, py - 0.58, pz),
            (px, py, pz - 0.18),
        ]
    )
    ptr_col = hex_to_rgb("#f43f5e")
    faces.extend(
        [
            (ptr_v_start, ptr_v_start + 3, ptr_v_start + 1),
            (ptr_v_start + 1, ptr_v_start + 3, ptr_v_start + 2),
            (ptr_v_start + 2, ptr_v_start + 3, ptr_v_start),
            (ptr_v_start, ptr_v_start + 1, ptr_v_start + 2),
        ]
    )
    colors.extend([ptr_col] * 4)
    ptr_v_end = len(verts)

    # 3. 3D Confetti Shards
    confetti_v_start = len(verts)
    confetti_count = 50
    confetti_palette = [hex_to_rgb(p["color"]) for p in PRIZES]
    for c_idx in range(confetti_count):
        b = len(verts)
        verts.extend([(0.0, -50.0, 0.0), (0.15, -50.0, 0.0), (0.07, -49.84, 0.05)])
        faces.append((b, b + 1, b + 2))
        colors.append(confetti_palette[c_idx % len(confetti_palette)])
    confetti_v_end = len(verts)

    return (
        np.array(verts, dtype=np.float32),
        np.array(faces, dtype=np.int32),
        np.array(colors, dtype=np.float32),
        (wheel_v_start, wheel_v_end),
        (ptr_v_start, ptr_v_end),
        (confetti_v_start, confetti_v_end),
        (px, py, pz),
        hz,
    )


def project_wheel_labels(
    wheel_angle: float,
    camera: Camera6DOF,
    engine: VectorizedEngine3D,
    label_radius: float = 1.62,
    front_z: float = -0.22,
) -> list[cv.Text]:
    """Projects crisp prize labels directly onto the rotating 3D wheel wedges."""
    num_slices = len(PRIZES)
    slice_arc = (2.0 * math.pi) / num_slices
    view_mat = camera.get_view_matrix()
    cx, cy = engine.width * 0.5, engine.height * 0.5

    # Local 3D midpoints of each wedge on the front face
    local_pts = []
    for i in range(num_slices):
        theta = (math.pi * 0.5) - (i + 0.5) * slice_arc - wheel_angle
        local_pts.append(
            [
                math.cos(theta) * label_radius,
                math.sin(theta) * label_radius,
                front_z,
                1.0,
            ]
        )

    view_pts = (np.array(local_pts, dtype=np.float32) @ view_mat.T)[:, :3]
    labels: list[cv.Text] = []
    text_style = ft.TextStyle(
        size=13,
        weight=ft.FontWeight.W_900,
        color="#020617",
        shadow=ft.BoxShadow(blur_radius=2, color="#80ffffff"),
    )

    for i, vp in enumerate(view_pts):
        if vp[2] <= engine.near_plane:
            continue
        inv_z = engine.fov / vp[2]
        sx = round(float(vp[0] * inv_z + cx), 1)
        sy = round(float(-vp[1] * inv_z + cy), 1)
        labels.append(
            cv.Text(
                x=sx,
                y=sy,
                value=PRIZES[i]["short"],
                style=text_style,
                alignment=ft.Alignment.CENTER,
            )
        )
    return labels


async def main(page: ft.Page):
    page.title = "Flet-3D — Spin & Win 3D Prize Wheel"
    page.bgcolor = "#050b14"
    page.padding = 0
    page.theme_mode = ft.ThemeMode.DARK

    (
        base_verts,
        faces,
        colors,
        wheel_slice,
        ptr_slice,
        confetti_slice,
        ptr_pivot,
        hz,
    ) = build_3d_wheel_scene()
    verts = base_verts.copy()

    # Hero 3/4 studio camera angle
    camera = Camera6DOF(pos=(0.85, 0.35, -7.2), yaw=-0.12, pitch=-0.05)
    engine = VectorizedEngine3D(quantize_step=3, specular_power=28.0)

    game = {
        "angle": 0.0,
        "vel": 0.0,
        "spinning": False,
        "dragging": False,
        "last_drag_theta": 0.0,
        "last_drag_time": 0.0,
        "drag_ang_vel": 0.0,
        "score": 0,
        "spins_left": 5,
        "last_peg_idx": 0,
        "flapper_angle": 0.0,
        "flapper_vel": 0.0,
        "winning_idx": None,
    }

    # 3D Confetti state
    num_confetti = (confetti_slice[1] - confetti_slice[0]) // 3
    conf_pos = np.full((num_confetti, 3), [0.0, -50.0, 0.0], dtype=np.float32)
    conf_vel = np.zeros((num_confetti, 3), dtype=np.float32)
    conf_spin = np.zeros(num_confetti, dtype=np.float32)
    conf_active = False

    # UI Elements
    score_text = ft.Text("0", size=24, weight=ft.FontWeight.W_900, color="#facc15")
    spins_text = ft.Text(
        "5 / 5", size=18, weight=ft.FontWeight.W_800, color=ft.Colors.WHITE
    )
    banner_text = ft.Text(
        "Grab & flick the wheel or press SPIN!",
        size=15,
        weight=ft.FontWeight.W_700,
        color="#38bdf8",
    )

    # Prize legend chips
    prize_chips = [
        ft.Container(
            padding=ft.Padding.symmetric(horizontal=10, vertical=5),
            border_radius=12,
            bgcolor="#0b1220",
            border=ft.Border.all(1.5, p["color"]),
            animate=ft.Animation(220, ft.AnimationCurve.EASE_OUT),
            content=ft.Row(
                spacing=5,
                tight=True,
                controls=[
                    ft.Container(
                        width=8, height=8, border_radius=4, bgcolor=p["color"]
                    ),
                    ft.Text(
                        p["short"],
                        size=11,
                        weight=ft.FontWeight.W_800,
                        color=ft.Colors.WHITE,
                    ),
                ],
            ),
        )
        for p in PRIZES
    ]

    def highlight_prize_chip(active_idx: int | None):
        for idx, chip in enumerate(prize_chips):
            is_win = idx == active_idx
            chip.bgcolor = PRIZES[idx]["color"] if is_win else "#0b1220"
            chip.content.controls[1].color = "#020617" if is_win else ft.Colors.WHITE
            chip.scale = 1.14 if is_win else 1.0

    def spawn_confetti():
        nonlocal conf_active
        conf_active = True
        rng = np.random.default_rng()
        conf_pos[:, 0] = rng.uniform(-0.9, 0.9, num_confetti)
        conf_pos[:, 1] = rng.uniform(1.6, 2.8, num_confetti)
        conf_pos[:, 2] = rng.uniform(-1.4, -0.4, num_confetti)
        conf_vel[:, 0] = rng.uniform(-4.0, 4.0, num_confetti)
        conf_vel[:, 1] = rng.uniform(2.8, 6.5, num_confetti)
        conf_vel[:, 2] = rng.uniform(-2.0, 1.5, num_confetti)
        conf_spin[:] = rng.uniform(-11.0, 11.0, num_confetti)

    def trigger_spin(initial_speed: float | None = None):
        if game["spinning"]:
            return
        if game["spins_left"] <= 0:
            game["spins_left"] = 5
            game["score"] = 0
            score_text.value = "0"

        highlight_prize_chip(None)
        game["winning_idx"] = None
        game["spins_left"] -= 1
        spins_text.value = f"{game['spins_left']} / 5"
        game["spinning"] = True
        game["vel"] = (
            initial_speed if initial_speed is not None else random.uniform(14.5, 20.5)
        )
        banner_text.value = "Spinning... Good luck!"
        banner_text.color = "#38bdf8"
        hud_top.border = ft.Border.all(1.5, "#38bdf8")
        spin_btn.disabled = True
        page.update()

    def evaluate_winner():
        num_slices = len(PRIZES)
        slice_arc = (2.0 * math.pi) / num_slices
        norm_angle = (-game["angle"]) % (2.0 * math.pi)
        winning_idx = int(norm_angle // slice_arc) % num_slices
        prize = PRIZES[winning_idx]

        game["winning_idx"] = winning_idx
        game["score"] += prize["points"]
        score_text.value = f"{game['score']:,}"
        banner_text.value = f"🎉 {prize['label']} (+{prize['points']} PTS)!"
        banner_text.color = prize["color"]
        hud_top.border = ft.Border.all(1.5, prize["color"])
        highlight_prize_chip(winning_idx)

        spin_btn.disabled = False
        spin_btn.content = (
            "SPIN AGAIN" if game["spins_left"] > 0 else "PLAY AGAIN (5 SPINS)"
        )
        spawn_confetti()
        page.update()

    spin_btn = ft.FilledButton(
        "SPIN WHEEL",
        icon=ft.Icons.CASINO_ROUNDED,
        height=48,
        style=ft.ButtonStyle(
            bgcolor="#facc15",
            color="#020617",
            shape=ft.RoundedRectangleBorder(radius=24),
            text_style=ft.TextStyle(weight=ft.FontWeight.W_900, size=15),
        ),
        on_click=lambda _: trigger_spin(),
    )

    viewport = Viewport3D(
        verts,
        faces,
        colors,
        camera=camera,
        engine=engine,
        enable_inertia=False,
        auto_render=False,
    )

    # Direct 1:1 Polar-Angle Drag & Flick Handler for the Wheel
    def _pointer_angle(x: float, y: float) -> float:
        cx, cy = engine.width * 0.5, engine.height * 0.5
        return math.atan2(y - cy, x - cx)

    def on_wheel_drag_start(e: ft.DragStartEvent):
        if game["spinning"]:
            return
        game["dragging"] = True
        game["drag_ang_vel"] = 0.0
        game["last_drag_theta"] = _pointer_angle(e.local_position.x, e.local_position.y)
        game["last_drag_time"] = time.perf_counter()

    def on_wheel_drag_update(e: ft.DragUpdateEvent):
        if not game["dragging"] or game["spinning"]:
            return
        now = time.perf_counter()
        dt = max(1e-4, now - game["last_drag_time"])
        theta = _pointer_angle(e.local_position.x, e.local_position.y)

        d_theta = (theta - game["last_drag_theta"] + math.pi) % (
            2.0 * math.pi
        ) - math.pi
        game["angle"] += d_theta
        inst_vel = d_theta / dt
        game["drag_ang_vel"] = game["drag_ang_vel"] * 0.45 + inst_vel * 0.55

        slice_arc = (2.0 * math.pi) / len(PRIZES)
        curr_peg = int(game["angle"] // slice_arc)
        if curr_peg != game["last_peg_idx"]:
            game["last_peg_idx"] = curr_peg
            game["flapper_vel"] = math.copysign(10.0, d_theta)

        game["last_drag_theta"] = theta
        game["last_drag_time"] = now

    def on_wheel_drag_end(e: ft.DragEndEvent):
        if not game["dragging"]:
            return
        game["dragging"] = False
        release_vel = game["drag_ang_vel"]
        if abs(release_vel) > 2.2:
            clamped = max(-24.0, min(24.0, release_vel * 1.35))
            trigger_spin(initial_speed=clamped)

    viewport._gesture.mouse_cursor = ft.MouseCursor.GRAB
    viewport._gesture.on_pan_start = on_wheel_drag_start
    viewport._gesture.on_pan_update = on_wheel_drag_update
    viewport._gesture.on_pan_end = on_wheel_drag_end

    # Top Studio Scoreboard Card
    # Left Studio Sidebar (Scoreboard, Prize Legend, and Spin Controls)
    hud_top = ft.Container(
        width=290,
        bgcolor="#0f172a",
        padding=20,
        border=ft.Border.only(right=ft.BorderSide(1.5, "#1e293b")),
        content=ft.Column(
            spacing=16,
            alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
            controls=[
                ft.Column(
                    spacing=14,
                    controls=[
                        # Brand Header
                        ft.Row(
                            spacing=8,
                            controls=[
                                ft.Icon(
                                    ft.Icons.AUTO_AWESOME, size=20, color="#facc15"
                                ),
                                ft.Text(
                                    "3D PRIZE WHEEL",
                                    size=15,
                                    weight=ft.FontWeight.W_900,
                                    color=ft.Colors.WHITE,
                                ),
                            ],
                        ),
                        # Spins & Score Cards
                        ft.Row(
                            spacing=10,
                            controls=[
                                ft.Container(
                                    expand=True,
                                    bgcolor="#0b1220",
                                    padding=ft.Padding.symmetric(
                                        horizontal=12, vertical=10
                                    ),
                                    border_radius=14,
                                    border=ft.Border.all(1, "#1e293b"),
                                    content=ft.Column(
                                        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                                        spacing=2,
                                        controls=[
                                            ft.Text(
                                                "SPINS",
                                                size=10,
                                                color="#94a3b8",
                                                weight=ft.FontWeight.BOLD,
                                            ),
                                            spins_text,
                                        ],
                                    ),
                                ),
                                ft.Container(
                                    expand=True,
                                    bgcolor="#0b1220",
                                    padding=ft.Padding.symmetric(
                                        horizontal=12, vertical=10
                                    ),
                                    border_radius=14,
                                    border=ft.Border.all(1, "#334155"),
                                    content=ft.Column(
                                        horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                                        spacing=2,
                                        controls=[
                                            ft.Text(
                                                "SCORE",
                                                size=10,
                                                color="#facc15",
                                                weight=ft.FontWeight.BOLD,
                                            ),
                                            score_text,
                                        ],
                                    ),
                                ),
                            ],
                        ),
                        # Result Banner Card
                        ft.Container(
                            width=250,
                            bgcolor="#0b1220",
                            padding=12,
                            border_radius=14,
                            border=ft.Border.all(1, "#334155"),
                            content=banner_text,
                        ),
                        ft.Divider(color="#1e293b"),
                        ft.Text(
                            "PRIZE SEGMENTS",
                            size=11,
                            weight=ft.FontWeight.BOLD,
                            color="#94a3b8",
                        ),
                        ft.Row(
                            wrap=True,
                            spacing=6,
                            run_spacing=8,
                            controls=prize_chips,
                        ),
                    ],
                ),
                # Bottom Action Area inside Sidebar
                ft.Column(
                    spacing=10,
                    horizontal_alignment=ft.CrossAxisAlignment.STRETCH,
                    controls=[
                        spin_btn,
                        ft.Row(
                            alignment=ft.MainAxisAlignment.CENTER,
                            spacing=6,
                            controls=[
                                ft.Icon(
                                    ft.Icons.SWIPE_ROUNDED, size=16, color="#38bdf8"
                                ),
                                ft.Text(
                                    "Or drag & flick the wheel",
                                    size=12,
                                    color="#94a3b8",
                                    weight=ft.FontWeight.W_600,
                                ),
                            ],
                        ),
                    ],
                ),
            ],
        ),
    )

    page.add(ft.Row(expand=True, spacing=0, controls=[hud_top, viewport]))

    # 60 FPS Game Loop
    ws, we = wheel_slice
    ps, pe = ptr_slice
    cs, ce = confetti_slice
    wheel_base = base_verts[ws:we]
    ptr_base = base_verts[ps:pe] - np.array(ptr_pivot, dtype=np.float32)

    last_t = time.perf_counter()
    while True:
        now = time.perf_counter()
        dt = min(0.05, now - last_t)
        last_t = now

        # 1. Wheel rotational friction & peg tick detection
        if game["spinning"]:
            game["angle"] += game["vel"] * dt
            game["vel"] *= math.exp(-dt * 0.72)

            slice_arc = (2.0 * math.pi) / len(PRIZES)
            curr_peg = int(game["angle"] // slice_arc)
            if curr_peg != game["last_peg_idx"]:
                game["last_peg_idx"] = curr_peg
                game["flapper_vel"] = math.copysign(
                    min(18.0, abs(game["vel"]) * 1.4), game["vel"]
                )

            if abs(game["vel"]) < 0.08:
                game["vel"] = 0.0
                game["spinning"] = False
                evaluate_winner()

        # 2. Spring-damper physics on top pointer flapper
        game["flapper_vel"] += (
            -140.0 * game["flapper_angle"] - 14.0 * game["flapper_vel"]
        ) * dt
        game["flapper_angle"] += game["flapper_vel"] * dt
        game["flapper_angle"] = max(-0.65, min(0.65, game["flapper_angle"]))

        # 3. Apply 3D Z-rotation to Wheel vertices
        ca, sa = math.cos(-game["angle"]), math.sin(-game["angle"])
        verts[ws:we, 0] = wheel_base[:, 0] * ca - wheel_base[:, 1] * sa
        verts[ws:we, 1] = wheel_base[:, 0] * sa + wheel_base[:, 1] * ca
        verts[ws:we, 2] = wheel_base[:, 2]

        # 4. Apply 3D Z-rotation to Pointer flapper around its pivot
        cf, sf = math.cos(game["flapper_angle"]), math.sin(game["flapper_angle"])
        verts[ps:pe, 0] = (ptr_base[:, 0] * cf - ptr_base[:, 1] * sf) + ptr_pivot[0]
        verts[ps:pe, 1] = (ptr_base[:, 0] * sf + ptr_base[:, 1] * cf) + ptr_pivot[1]
        verts[ps:pe, 2] = ptr_base[:, 2] + ptr_pivot[2]

        # 5. Update 3D Confetti burst when active
        if conf_active:
            conf_vel[:, 1] -= 9.8 * dt
            conf_pos += conf_vel * dt
            for idx in range(num_confetti):
                v_i = cs + idx * 3
                ang = now * conf_spin[idx] + idx
                dx, dy = math.cos(ang) * 0.11, math.sin(ang) * 0.11
                verts[v_i] = conf_pos[idx] + [-dx, -dy, 0.0]
                verts[v_i + 1] = conf_pos[idx] + [dx, dy, 0.04]
                verts[v_i + 2] = conf_pos[idx] + [-dy, dx, -0.04]

        viewport.render_frame(dt=dt)
        viewport.canvas.shapes.extend(
            project_wheel_labels(game["angle"], camera, engine, front_z=-hz - 0.05)
        )
        viewport.canvas.update()
        await asyncio.sleep(1 / 60)


if __name__ == "__main__":
    ft.run(main)
