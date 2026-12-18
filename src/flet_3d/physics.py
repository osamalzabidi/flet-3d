#!/usr/bin/python3
# -*- coding: utf-8 -*-

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class RigidBody2D:
    obj_id: int
    vert_indices: np.ndarray  # Indices into global vertices array
    local_verts: np.ndarray  # Vertices centered at body's local origin (N, 2)
    pos: np.ndarray  # World center of mass [x, y]
    vel: np.ndarray  # Linear velocity [vx, vy]
    angle: float = 0.0  # Radians
    angular_vel: float = 0.0  # Radians/sec
    radius: float = 20.0  # Bounding radius for broad-phase collisions
    mass: float = 1.0
    inv_mass: float = 1.0
    inv_inertia: float = 0.001
    restitution: float = 0.72  # Bounciness (0 = clay, 1 = superball)
    friction: float = 0.985
    is_static: bool = False

    def get_world_verts(self) -> np.ndarray:
        if self.is_static:
            return self.local_verts + self.pos
        c, s = math.cos(self.angle), math.sin(self.angle)
        rot = np.array([[c, -s], [s, c]], dtype=np.float32)
        return (self.local_verts @ rot.T) + self.pos


class PhysicsWorld2D:
    """2D rigid-body simulator supporting gravity, spinning floor/wall bounces, and body collisions."""

    def __init__(
        self,
        gravity=(0.0, -850.0),
        bounds=(-460.0, 460.0, -300.0, 340.0),  # (min_x, max_x, floor_y, ceiling_y)
    ):
        self.gravity = np.array(gravity, dtype=np.float32)
        self.bounds = bounds
        self.bodies: list[RigidBody2D] = []
        self.enabled = True

    @classmethod
    def from_buffers(
        cls,
        vertices: np.ndarray,
        faces: np.ndarray,
        object_ids: np.ndarray,
        static_ids: set[int] | None = None,
        bounds=(-460.0, 460.0, -300.0, 340.0),
    ) -> "PhysicsWorld2D":
        """Builds RigidBody2D instances automatically for every unique object_id in the mesh."""
        world = cls(bounds=bounds)
        static_ids = static_ids or {0}

        for oid in np.unique(object_ids):
            oid_int = int(oid)
            face_mask = object_ids == oid_int
            vert_indices = np.unique(faces[face_mask])
            if len(vert_indices) == 0:
                continue

            pts = vertices[vert_indices]
            center = pts.mean(axis=0)
            local_pts = pts - center
            radius = float(np.linalg.norm(local_pts, axis=1).max())
            radius = max(radius, 8.0)

            is_static = oid_int in static_ids
            mass = 0.0 if is_static else max(0.5, (radius / 30.0) ** 2)
            inv_mass = 0.0 if is_static else 1.0 / mass
            # Approximate moment of inertia I = 0.5 * m * r^2
            inv_inertia = 0.0 if is_static else 1.0 / (0.5 * mass * (radius**2))

            world.bodies.append(
                RigidBody2D(
                    obj_id=oid_int,
                    vert_indices=vert_indices,
                    local_verts=local_pts,
                    pos=center.copy(),
                    vel=np.zeros(2, dtype=np.float32),
                    radius=radius,
                    mass=mass,
                    inv_mass=inv_mass,
                    inv_inertia=inv_inertia,
                    is_static=is_static,
                )
            )
        return world

    def apply_impulse(
        self, obj_id: int, impulse: tuple[float, float], spin: float = 0.0
    ):
        for body in self.bodies:
            if body.obj_id == obj_id and not body.is_static:
                body.vel += np.array(impulse, dtype=np.float32) * body.inv_mass
                body.angular_vel += spin

    def step(self, dt: float, vertices: np.ndarray, substeps: int = 3):
        if not self.enabled or not self.bodies:
            return

        sub_dt = dt / substeps
        min_x, max_x, floor_y, ceil_y = self.bounds

        for _ in range(substeps):
            # 1. Integrate forces & velocities
            for b in self.bodies:
                if b.is_static:
                    continue
                b.vel += self.gravity * sub_dt
                b.pos += b.vel * sub_dt
                b.angle += b.angular_vel * sub_dt
                b.vel *= 0.999
                b.angular_vel *= 0.992

            # 2. Spatial-Hash Broad-Phase + Elastic Body-to-Body Collisions
            cell_size = max((b.radius for b in self.bodies), default=32.0) * 2.1
            inv_cell = 1.0 / max(1.0, cell_size)
            grid: dict[tuple[int, int], list[int]] = {}

            for idx, b in enumerate(self.bodies):
                cx, cy = int(math.floor(b.pos[0] * inv_cell)), int(
                    math.floor(b.pos[1] * inv_cell)
                )
                grid.setdefault((cx, cy), []).append(idx)

            checked_pairs: set[tuple[int, int]] = set()
            for (cx, cy), bucket in grid.items():
                for i in bucket:
                    a = self.bodies[i]
                    for dx in (-1, 0, 1):
                        for dy in (-1, 0, 1):
                            for j in grid.get((cx + dx, cy + dy), ()):
                                if j <= i:
                                    continue
                                pair = (i, j)
                                if pair in checked_pairs:
                                    continue
                                checked_pairs.add(pair)

                                b = self.bodies[j]
                                if a.is_static and b.is_static:
                                    continue

                                delta = b.pos - a.pos
                                min_dist = a.radius + b.radius
                                dist_sq = float(
                                    delta[0] * delta[0] + delta[1] * delta[1]
                                )

                                if 1e-10 < dist_sq < min_dist * min_dist:
                                    dist = math.sqrt(dist_sq)
                                    normal = delta / dist
                                    overlap = min_dist - dist
                                    total_inv_mass = a.inv_mass + b.inv_mass
                                    if total_inv_mass <= 0:
                                        continue

                                    correction = (
                                        normal * (overlap / total_inv_mass) * 0.8
                                    )
                                    a.pos -= correction * a.inv_mass
                                    b.pos += correction * b.inv_mass

                                    rel_vel = b.vel - a.vel
                                    vel_along_normal = float(np.dot(rel_vel, normal))
                                    if vel_along_normal < 0:
                                        e = min(a.restitution, b.restitution)
                                        j_imp = (
                                            -(1.0 + e)
                                            * vel_along_normal
                                            / total_inv_mass
                                        )
                                        impulse = j_imp * normal
                                        a.vel -= impulse * a.inv_mass
                                        b.vel += impulse * b.inv_mass

                                        tangent = np.array(
                                            [-normal[1], normal[0]], dtype=np.float32
                                        )
                                        tang_vel = float(np.dot(rel_vel, tangent))
                                        a.angular_vel -= tang_vel * 0.004
                                        b.angular_vel += tang_vel * 0.004

            # 3. Vertex-accurate floor & wall collision with torque
            for b in self.bodies:
                if b.is_static:
                    continue
                w_verts = b.get_world_verts()

                # Floor bounce (checks lowest actual rotated vertex)
                lowest_idx = int(np.argmin(w_verts[:, 1]))
                lowest_y = float(w_verts[lowest_idx, 1])
                if lowest_y < floor_y:
                    b.pos[1] += floor_y - lowest_y
                    if b.vel[1] < 0:
                        r_arm = w_verts[lowest_idx] - b.pos
                        b.vel[1] = -b.vel[1] * b.restitution
                        b.vel[0] *= b.friction
                        # Torque from off-center corner impact
                        b.angular_vel += (
                            float(r_arm[0] * b.vel[1]) * b.inv_inertia * 0.35
                        )
                        b.angular_vel *= 0.85

                # Ceiling bounce
                highest_y = float(w_verts[:, 1].max())
                if highest_y > ceil_y:
                    b.pos[1] -= highest_y - ceil_y
                    if b.vel[1] > 0:
                        b.vel[1] = -b.vel[1] * b.restitution

                # Left / Right walls
                left_x = float(w_verts[:, 0].min())
                if left_x < min_x:
                    b.pos[0] += min_x - left_x
                    if b.vel[0] < 0:
                        b.vel[0] = -b.vel[0] * b.restitution

                right_x = float(w_verts[:, 0].max())
                if right_x > max_x:
                    b.pos[0] -= right_x - max_x
                    if b.vel[0] > 0:
                        b.vel[0] = -b.vel[0] * b.restitution

        # 4. Write updated world positions back into the renderer's vertex buffer
        for b in self.bodies:
            if not b.is_static:
                vertices[b.vert_indices] = b.get_world_verts()
