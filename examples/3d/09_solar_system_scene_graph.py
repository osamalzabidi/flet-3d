#!/usr/bin/python3
# -*- coding: utf-8 -*-

import asyncio
import math
import time

import flet as ft

from flet_3d import (
    Camera6DOF,
    Mesh3D,
    SceneGraph3D,
    SceneNode3D,
    VectorizedEngine3D,
    Viewport3D,
)


def build_solar_system() -> tuple[SceneGraph3D, dict[str, SceneNode3D], dict[str, str]]:
    """Constructs a hierarchical Sun -> Planets -> Moons/Rings scene graph."""
    graph = SceneGraph3D()
    nodes: dict[str, SceneNode3D] = {}
    info: dict[str, str] = {}

    # 1. Central Star (Sun)
    sun = graph.add(
        SceneNode3D(
            name="Sun",
            mesh=Mesh3D.icosphere(radius=1.45, subdivisions=2, color="#facc15"),
        )
    )
    nodes["sun"] = sun
    info["Sun"] = "G-Type Main-Sequence Star • Radius: 696,340 km • Core Temp: 15M °C"

    # 2. Mercury (Inner rocky planet)
    mercury_orbit = graph.add(SceneNode3D(name="MercuryOrbit"))
    mercury = mercury_orbit.add_child(
        SceneNode3D(
            name="Mercury",
            mesh=Mesh3D.icosphere(radius=0.28, subdivisions=1, color="#94a3b8"),
            position=(2.4, 0.0, 0.0),
        )
    )
    nodes["mercury_orbit"] = mercury_orbit
    nodes["mercury"] = mercury
    info["Mercury"] = "1st Planet • Orbital Period: 88 Earth days • No atmosphere"

    # 3. Earth + Nested Moon Hierarchy
    earth_orbit = graph.add(SceneNode3D(name="EarthOrbit", rotation=(0.0, 1.1, 0.0)))
    earth_system = earth_orbit.add_child(
        SceneNode3D(name="EarthSystem", position=(4.1, 0.0, 0.0))
    )
    earth = earth_system.add_child(
        SceneNode3D(
            name="Earth",
            mesh=Mesh3D.icosphere(radius=0.52, subdivisions=2, color="#38bdf8"),
            rotation=(0.41, 0.0, 0.0),  # 23.5° axial tilt
        )
    )
    moon_orbit = earth_system.add_child(
        SceneNode3D(name="MoonOrbit", rotation=(0.09, 0.0, 0.0))
    )
    moon = moon_orbit.add_child(
        SceneNode3D(
            name="Moon",
            mesh=Mesh3D.icosphere(radius=0.16, subdivisions=1, color="#e2e8f0"),
            position=(0.95, 0.0, 0.0),
        )
    )
    nodes["earth_orbit"] = earth_orbit
    nodes["earth"] = earth
    nodes["moon_orbit"] = moon_orbit
    nodes["moon"] = moon
    info["Earth"] = "3rd Planet • Liquid water oceans • 1 Natural Satellite (Moon)"
    info["Moon"] = "Earth's Natural Satellite • Tidally locked • Distance: 384,400 km"

    # 4. Mars + Phobos
    mars_orbit = graph.add(SceneNode3D(name="MarsOrbit", rotation=(0.0, 3.4, 0.0)))
    mars_system = mars_orbit.add_child(
        SceneNode3D(name="MarsSystem", position=(5.8, 0.0, 0.0))
    )
    mars = mars_system.add_child(
        SceneNode3D(
            name="Mars",
            mesh=Mesh3D.icosphere(radius=0.40, subdivisions=1, color="#f97316"),
        )
    )
    phobos_orbit = mars_system.add_child(SceneNode3D(name="PhobosOrbit"))
    phobos = phobos_orbit.add_child(
        SceneNode3D(
            name="Phobos",
            mesh=Mesh3D.octahedron(radius=0.12, color="#cbd5e1"),
            position=(0.68, 0.05, 0.0),
        )
    )
    nodes["mars_orbit"] = mars_orbit
    nodes["mars"] = mars
    nodes["phobos_orbit"] = phobos_orbit
    nodes["phobos"] = phobos
    info["Mars"] = "4th Planet • Iron-oxide surface • Home to Olympus Mons"
    info["Phobos"] = "Innermost Moon of Mars • Irregular captured asteroid"

    # 5. Saturn + Tilted Torus Ring System + Titan
    saturn_orbit = graph.add(SceneNode3D(name="SaturnOrbit", rotation=(0.0, 4.9, 0.0)))
    saturn_system = saturn_orbit.add_child(
        SceneNode3D(name="SaturnSystem", position=(8.4, 0.0, 0.0))
    )
    saturn_body = saturn_system.add_child(
        SceneNode3D(
            name="Saturn",
            mesh=Mesh3D.icosphere(radius=0.82, subdivisions=2, color="#fde047"),
            rotation=(0.46, 0.0, 0.15),
        )
    )
    saturn_rings = saturn_body.add_child(
        SceneNode3D(
            name="Saturn Rings",
            mesh=Mesh3D.torus(
                major_radius=1.35, minor_radius=0.11, segs=28, sides=8, color="#fb923c"
            ),
            scale=(1.0, 0.18, 1.0),  # Flatten torus into wide planetary ring disc
        )
    )
    titan_orbit = saturn_system.add_child(SceneNode3D(name="TitanOrbit"))
    titan = titan_orbit.add_child(
        SceneNode3D(
            name="Titan",
            mesh=Mesh3D.icosphere(radius=0.22, subdivisions=1, color="#4ade80"),
            position=(1.85, 0.12, 0.0),
        )
    )
    nodes["saturn_orbit"] = saturn_orbit
    nodes["saturn"] = saturn_body
    nodes["saturn_rings"] = saturn_rings
    nodes["titan_orbit"] = titan_orbit
    nodes["titan"] = titan
    info["Saturn"] = "6th Planet • Gas Giant • Iconic ice and rock ring system"
    info["Saturn Rings"] = "Planetary Ring System • Spans up to 282,000 km across"
    info["Titan"] = "Largest Moon of Saturn • Dense nitrogen atmosphere & methane lakes"

    graph.update()
    return graph, nodes, info


async def main(page: ft.Page):
    page.title = "Flet-3D — Hierarchical SceneGraph3D Solar System"
    page.bgcolor = "#020617"
    page.padding = 0
    page.theme_mode = ft.ThemeMode.DARK

    graph, nodes, info = build_solar_system()

    camera = Camera6DOF(pos=(0.0, 7.8, -14.5), yaw=0.0, pitch=-0.46)
    # Atmospheric depth fog fades distant outer-orbit geometry into deep space (#020617)
    engine = VectorizedEngine3D(
        quantize_step=4,
        specular_power=22.0,
        fog_color=(2.0, 6.0, 23.0),
        fog_start=15.0,
        fog_end=34.0,
    )

    state = {"paused": False, "speed": 1.0}
    keys: set[str] = set()

    selected_title = ft.Text(
        "Click any planet, moon, or ring to inspect",
        size=14,
        weight=ft.FontWeight.BOLD,
        color="#38bdf8",
    )
    selected_desc = ft.Text(
        "Drag to orbit (with inertia) • WASD + QE to fly • Scroll/Pinch to zoom",
        size=12,
        color="#94a3b8",
    )
    stats_text = ft.Text(size=11, color=ft.Colors.WHITE_70, font_family="monospace")

    def on_pick_celestial(hit: dict | None):
        node = graph.resolve_hit(hit)
        if node is None:
            return
        selected_title.value = f"Selected: {node.name}"
        selected_desc.value = info.get(node.name, f"3D SceneNode '{node.name}'")

    viewport = Viewport3D(
        graph.vertices,
        graph.faces,
        graph.colors,
        camera=camera,
        engine=engine,
        on_pick=on_pick_celestial,
        enable_inertia=True,
        auto_render=False,
    )

    def toggle_pause(_):
        state["paused"] = not state["paused"]
        pause_btn.icon = ft.Icons.PLAY_ARROW if state["paused"] else ft.Icons.PAUSE
        pause_btn.content = "Resume" if state["paused"] else "Pause"

    pause_btn = ft.FilledButton("Pause", icon=ft.Icons.PAUSE, on_click=toggle_pause)

    def on_key_down(e: ft.KeyboardEvent):
        k = e.key.upper() if len(e.key) == 1 else e.key
        keys.add(k)
        if k == "1":
            engine.show_wireframe = not engine.show_wireframe
        elif k == "2":
            engine.show_solid = not engine.show_solid

    page.on_keyboard_event = on_key_down
    page.on_key_up = lambda e: keys.discard(e.key.upper() if len(e.key) == 1 else e.key)

    hud = ft.Container(
        left=16,
        top=14,
        bgcolor="#CC0f172a",
        padding=14,
        border_radius=14,
        border=ft.Border.all(1, "#334155"),
        content=ft.Column(
            spacing=8,
            tight=True,
            controls=[
                ft.Row(
                    spacing=10,
                    controls=[
                        ft.Text(
                            "SceneGraph3D Solar System",
                            size=16,
                            weight=ft.FontWeight.BOLD,
                            color=ft.Colors.WHITE,
                        ),
                        pause_btn,
                        ft.Text("Speed", size=12, color="#cbd5e1"),
                        ft.Slider(
                            min=0.1,
                            max=4.0,
                            value=1.0,
                            width=130,
                            on_change=lambda e: state.update(
                                speed=float(e.control.value)
                            ),
                        ),
                        ft.Switch(
                            label="Wireframe",
                            value=False,
                            on_change=lambda e: setattr(
                                engine, "show_wireframe", e.control.value
                            ),
                        ),
                    ],
                ),
                selected_title,
                selected_desc,
                stats_text,
            ],
        ),
    )

    page.add(ft.Stack(expand=True, controls=[viewport, hud]))

    last_t = time.perf_counter()
    while True:
        now = time.perf_counter()
        dt = min(0.05, now - last_t)
        last_t = now

        camera.update_movement(keys, dt)

        if not state["paused"]:
            sim_dt = dt * state["speed"]
            # Update hierarchical rotations—children inherit parent transforms automatically
            nodes["sun"].rotation[1] += 0.25 * sim_dt
            nodes["mercury_orbit"].rotation[1] += 1.65 * sim_dt
            nodes["mercury"].rotation[1] += 0.60 * sim_dt

            nodes["earth_orbit"].rotation[1] += 0.95 * sim_dt
            nodes["earth"].rotation[1] += 2.20 * sim_dt
            nodes["moon_orbit"].rotation[1] += 3.80 * sim_dt

            nodes["mars_orbit"].rotation[1] += 0.68 * sim_dt
            nodes["mars"].rotation[1] += 2.00 * sim_dt
            nodes["phobos_orbit"].rotation[1] += 4.50 * sim_dt

            nodes["saturn_orbit"].rotation[1] += 0.38 * sim_dt
            nodes["saturn"].rotation[1] += 1.50 * sim_dt
            nodes["titan_orbit"].rotation[1] += 2.40 * sim_dt

            graph.update()
            viewport.set_mesh(graph.vertices, graph.faces, graph.colors)
        st = viewport.render_frame(dt=dt)
        stats_text.value = (
            f"Nodes: 15 | Visible Tris: {st.visible_tris:,}/{st.total_tris:,} | "
            f"Batched Draw Calls: {st.draw_calls}"
        )
        page.update()
        await asyncio.sleep(1 / 60)


if __name__ == "__main__":
    ft.run(main)
