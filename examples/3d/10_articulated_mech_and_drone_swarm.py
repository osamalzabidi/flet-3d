import asyncio
import math
import time

import flet as ft
import numpy as np

from flet_3d import (
    Camera6DOF,
    Mesh3D,
    SceneGraph3D,
    SceneNode3D,
    VectorizedEngine3D,
    Viewport3D,
)


def compute_node_world_matrix(node: SceneNode3D) -> np.ndarray:
    """Walks parent chain to compute a SceneNode3D's current 4x4 world matrix."""
    chain = []
    curr = node
    while curr is not None:
        chain.append(curr)
        curr = curr.parent
    mat = np.eye(4, dtype=np.float32)
    for n in reversed(chain):
        mat = mat @ n.get_local_matrix()
    return mat


def reparent_keep_world(node: SceneNode3D, new_parent: SceneNode3D):
    """Detaches node from its current parent and attaches to new_parent while preserving world position."""
    world_pos = compute_node_world_matrix(node)[:3, 3].copy()
    if node.parent is not None and node in node.parent.children:
        node.parent.children.remove(node)
    new_parent.add_child(node)
    inv_parent = np.linalg.inv(compute_node_world_matrix(new_parent))
    local_pos = (inv_parent @ np.append(world_pos, 1.0))[:3]
    node.position = local_pos.astype(np.float32)


async def main(page: ft.Page):
    page.title = "Flet 3D — Articulated Mech & Drone Swarm Showcase"
    page.theme_mode = ft.ThemeMode.DARK
    page.bgcolor = "#020617"
    page.padding = 0

    # --- Scene Graph ---
    scene = SceneGraph3D()

    # --- Arena Floor & Perimeter Pillars ---
    floor = SceneNode3D(
        name="ArenaFloor",
        mesh=Mesh3D.box(width=34.0, height=0.2, depth=34.0, color="#1e293b"),
        position=(0.0, -0.1, 0.0),
    )
    scene.add(floor)

    for i in range(8):
        angle = (i / 8.0) * math.tau
        pillar = SceneNode3D(
            name=f"Pillar_{i}",
            mesh=Mesh3D.cylinder(radius=0.55, height=4.6, segs=14, color="#334155"),
            position=(math.cos(angle) * 11.5, 2.3, math.sin(angle) * 11.5),
        )
        scene.add(pillar)

    # --- 5-Level Articulated Mech Hierarchy ---
    # Level 0: Root Mover
    mech_root = SceneNode3D(name="MechRoot", position=(0.0, 2.05, 0.0))
    scene.add(mech_root)

    # Level 1: Pelvis
    pelvis = mech_root.add_child(
        SceneNode3D(
            name="Pelvis",
            mesh=Mesh3D.box(width=1.3, height=0.45, depth=0.9, color="#475569"),
        )
    )

    # Level 2: Torso, Visor & Shoulder Dock
    torso = pelvis.add_child(
        SceneNode3D(
            name="Torso",
            mesh=Mesh3D.box(width=1.65, height=1.35, depth=1.1, color="#38bdf8"),
            position=(0.0, 0.92, 0.0),
        )
    )
    torso.add_child(
        SceneNode3D(
            name="Visor",
            mesh=Mesh3D.box(width=0.95, height=0.26, depth=0.2, color="#facc15"),
            position=(0.0, 0.28, 0.52),
        )
    )
    shoulder_dock = torso.add_child(
        SceneNode3D(
            name="ShoulderDock",
            mesh=Mesh3D.box(width=0.5, height=0.16, depth=0.5, color="#f97316"),
            position=(-0.95, 0.72, 0.0),
        )
    )

    # Level 3 -> 4 -> 5: Articulated Weapon Arm (Joint Pivot Nodes + Offset Meshes)
    r_shoulder_joint = torso.add_child(
        SceneNode3D(
            name="R_ShoulderJoint",
            mesh=Mesh3D.icosphere(radius=0.26, subdivisions=1, color="#64748b"),
            position=(1.05, 0.45, 0.0),
        )
    )
    r_shoulder_joint.add_child(
        SceneNode3D(
            name="R_UpperArm",
            mesh=Mesh3D.box(width=0.32, height=0.82, depth=0.32, color="#f97316"),
            position=(0.0, -0.42, 0.0),
        )
    )
    r_elbow_joint = r_shoulder_joint.add_child(
        SceneNode3D(
            name="R_ElbowJoint",
            mesh=Mesh3D.icosphere(radius=0.2, subdivisions=1, color="#64748b"),
            position=(0.0, -0.84, 0.0),
        )
    )
    r_elbow_joint.add_child(
        SceneNode3D(
            name="R_Forearm",
            mesh=Mesh3D.box(width=0.34, height=0.32, depth=0.95, color="#38bdf8"),
            position=(0.0, 0.0, 0.42),
        )
    )
    blaster_muzzle = r_elbow_joint.add_child(
        SceneNode3D(
            name="BlasterMuzzle",
            mesh=Mesh3D.octahedron(radius=0.2, color="#f472b6"),
            position=(0.0, 0.0, 0.98),
        )
    )

    # Level 2 -> 3 -> 4: Articulated Legs (Hip Joint -> Thigh -> Knee Joint -> Calf -> Foot)
    def build_leg(side: str, x_offset: float):
        hip_joint = pelvis.add_child(
            SceneNode3D(
                name=f"{side}_HipJoint",
                mesh=Mesh3D.icosphere(radius=0.23, subdivisions=1, color="#64748b"),
                position=(x_offset, -0.15, 0.0),
            )
        )
        hip_joint.add_child(
            SceneNode3D(
                name=f"{side}_Thigh",
                mesh=Mesh3D.box(width=0.38, height=0.92, depth=0.42, color="#38bdf8"),
                position=(0.0, -0.46, 0.0),
            )
        )
        knee_joint = hip_joint.add_child(
            SceneNode3D(
                name=f"{side}_KneeJoint",
                mesh=Mesh3D.icosphere(radius=0.19, subdivisions=1, color="#64748b"),
                position=(0.0, -0.92, 0.0),
            )
        )
        knee_joint.add_child(
            SceneNode3D(
                name=f"{side}_Calf",
                mesh=Mesh3D.box(width=0.32, height=0.92, depth=0.36, color="#f97316"),
                position=(0.0, -0.46, 0.0),
            )
        )
        knee_joint.add_child(
            SceneNode3D(
                name=f"{side}_Foot",
                mesh=Mesh3D.box(width=0.46, height=0.22, depth=0.72, color="#475569"),
                position=(0.0, -0.95, 0.14),
            )
        )
        return hip_joint, knee_joint

    l_hip, l_knee = build_leg("L", -0.52)
    r_hip, r_knee = build_leg("R", 0.52)

    # --- Scout Drone (Supports Dynamic Reparenting) ---
    drone = shoulder_dock.add_child(
        SceneNode3D(
            name="ScoutDrone",
            mesh=Mesh3D.icosphere(radius=0.26, subdivisions=1, color="#4ade80"),
            position=(0.0, 0.34, 0.0),
        )
    )
    drone_ring = drone.add_child(
        SceneNode3D(
            name="DroneRotorRing",
            mesh=Mesh3D.torus(
                major_radius=0.42, minor_radius=0.05, segs=16, sides=8, color="#facc15"
            ),
        )
    )

    # Initial scene compilation
    scene.update()

    # --- Engine, Camera & Viewport ---
    engine = VectorizedEngine3D(
        fog_color=(2, 6, 23),
        fog_start=14.0,
        fog_end=38.0,
    )
    camera = Camera6DOF(pos=(0.0, 5.2, -10.5), yaw=0.0, pitch=-0.32)

    picked_text = ft.Text(
        "Click any 3D part to inspect node", size=12, color=ft.Colors.AMBER_300
    )

    def handle_pick(hit: dict | None):
        node = scene.resolve_hit(hit)
        if node is not None:
            parent_name = node.parent.name if node.parent else "None"
            picked_text.value = f"Picked: {node.name} (Parent: {parent_name}) | Dist: {hit['distance']:.2f}"
        else:
            picked_text.value = "Picked: Empty Space"

    viewport = Viewport3D(
        vertices=scene.vertices,
        faces=scene.faces,
        colors=scene.colors,
        camera=camera,
        engine=engine,
        on_pick=handle_pick,
        auto_render=False,
        expand=True,
    )

    # --- Interactive Simulation State ---
    bolt_mesh = Mesh3D.octahedron(radius=0.16, color="#f43f5e")
    state = {
        "walking": True,
        "drone_deployed": False,
        "fog_enabled": True,
        "sim_time": 0.0,
        "projectiles": [],  # [SceneNode3D, np.ndarray_vel, float_ttl]
        "bolt_id": 0,
    }

    def toggle_walk(e):
        state["walking"] = not state["walking"]
        walk_btn.content = "Pause Gait" if state["walking"] else "Resume Gait"

    def toggle_drone(e):
        state["drone_deployed"] = not state["drone_deployed"]
        if state["drone_deployed"]:
            reparent_keep_world(drone, scene.root)
            drone_btn.content = "Dock Drone"
        else:
            reparent_keep_world(drone, shoulder_dock)
            drone.position = np.array([0.0, 0.34, 0.0], dtype=np.float32)
            drone.rotation = np.zeros(3, dtype=np.float32)
            drone_btn.content = "Deploy Drone"

    def fire_plasma(e):
        wm = compute_node_world_matrix(blaster_muzzle)
        spawn_pos = wm[:3, 3]
        forward = wm[:3, 2]
        norm = float(np.linalg.norm(forward))
        if norm > 1e-6:
            forward = forward / norm

        state["bolt_id"] += 1
        bolt = scene.add(
            SceneNode3D(
                name=f"PlasmaBolt_{state['bolt_id']}",
                mesh=bolt_mesh,
                position=tuple(spawn_pos + forward * 0.35),
            )
        )
        state["projectiles"].append([bolt, forward * 16.0, 2.0])

    def toggle_fog(e):
        state["fog_enabled"] = not state["fog_enabled"]
        engine.fog_color = (
            np.array([2.0, 6.0, 23.0], dtype=np.float32)
            if state["fog_enabled"]
            else None
        )
        fog_btn.content = "Fog: ON" if state["fog_enabled"] else "Fog: OFF"

    # --- HUD Controls ---
    stats_text = ft.Text(size=12, color=ft.Colors.CYAN_300, font_family="monospace")
    hierarchy_text = ft.Text(
        size=12, color=ft.Colors.GREEN_300, font_family="monospace"
    )

    walk_btn = ft.Button("Pause Gait", on_click=toggle_walk)
    drone_btn = ft.Button("Deploy Drone", on_click=toggle_drone)
    fire_btn = ft.Button("Fire Blaster", on_click=fire_plasma)
    fog_btn = ft.Button("Fog: ON", on_click=toggle_fog)

    hud = ft.Container(
        top=16,
        left=16,
        padding=12,
        border_radius=10,
        bgcolor=ft.Colors.with_opacity(0.78, "#0f172a"),
        border=ft.Border.all(1, "#334155"),
        content=ft.Column(
            spacing=8,
            tight=True,
            controls=[
                ft.Text(
                    "SceneGraph3D Articulated Kinematics",
                    weight=ft.FontWeight.BOLD,
                    size=15,
                ),
                stats_text,
                hierarchy_text,
                picked_text,
                ft.Row([walk_btn, drone_btn, fire_btn, fog_btn], spacing=8),
            ],
        ),
    )

    page.add(ft.Stack(expand=True, controls=[viewport, hud]))

    # --- 60 FPS Loop ---
    last_time = time.perf_counter()
    while True:
        now = time.perf_counter()
        dt = min(now - last_time, 0.05)
        last_time = now

        if state["walking"]:
            state["sim_time"] += dt * 3.2
            t = state["sim_time"]

            # Circular patrol path
            patrol_radius = 4.6
            heading = t * 0.28
            mech_root.position = np.array(
                [
                    math.cos(heading) * patrol_radius,
                    2.05 + abs(math.sin(t * 2.0)) * 0.14,
                    math.sin(heading) * patrol_radius,
                ],
                dtype=np.float32,
            )
            # Face tangent to circle
            mech_root.rotation = np.array([0.0, -heading, 0.0], dtype=np.float32)

            # Torso twist & weapon arm aiming sweep
            torso.rotation = np.array([0.06, math.sin(t) * 0.25, 0.0], dtype=np.float32)
            r_shoulder_joint.rotation = np.array(
                [
                    -0.35 + math.sin(t * 0.5) * 0.25,
                    math.cos(t * 0.7) * 0.3,
                    0.0,
                ],
                dtype=np.float32,
            )
            r_elbow_joint.rotation = np.array(
                [-0.45 + math.sin(t * 1.5) * 0.15, 0.0, 0.0], dtype=np.float32
            )

            # Procedural hip & knee joint gait
            l_swing = math.sin(t) * 0.55
            r_swing = math.sin(t + math.pi) * 0.55
            l_hip.rotation = np.array([l_swing, 0.0, 0.0], dtype=np.float32)
            r_hip.rotation = np.array([r_swing, 0.0, 0.0], dtype=np.float32)
            l_knee.rotation = np.array(
                [max(0.0, -l_swing * 1.1) + 0.12, 0.0, 0.0], dtype=np.float32
            )
            r_knee.rotation = np.array(
                [max(0.0, -r_swing * 1.1) + 0.12, 0.0, 0.0], dtype=np.float32
            )

        # Drone rotor spin & autonomous orbit when deployed
        drone_ring.rotation[1] += dt * 14.0
        if state["drone_deployed"]:
            orbit_t = time.perf_counter() * 1.8
            mx, my, mz = mech_root.position
            drone.position = np.array(
                [
                    mx + math.cos(orbit_t) * 2.3,
                    my + 1.85 + math.sin(orbit_t * 2.2) * 0.32,
                    mz + math.sin(orbit_t) * 2.3,
                ],
                dtype=np.float32,
            )
            drone.rotation = np.array([0.0, -orbit_t, 0.15], dtype=np.float32)

        # Update active plasma bolts & remove expired nodes from scene.root.children
        surviving = []
        for item in state["projectiles"]:
            bolt_node, vel, ttl = item
            ttl -= dt
            if ttl > 0.0:
                bolt_node.position += vel * dt
                item[2] = ttl
                surviving.append(item)
            else:
                if bolt_node in scene.root.children:
                    scene.root.children.remove(bolt_node)
        state["projectiles"] = surviving

        # Flatten hierarchy into world-space buffers & push to viewport
        scene.update()
        viewport.set_mesh(scene.vertices, scene.faces, scene.colors)

        st = viewport.render_frame(dt=dt)
        stats_text.value = (
            f"Visible Tris: {st.visible_tris:,}/{st.total_tris:,} | "
            f"Batched Draw Calls: {st.draw_calls}"
        )
        drone_parent = drone.parent.name if drone.parent else "None"
        hierarchy_text.value = (
            f"Drone Parent: {drone_parent} | Active Bolts: {len(state['projectiles'])}"
        )

        page.update()
        await asyncio.sleep(1 / 60)


if __name__ == "__main__":
    ft.run(main)
