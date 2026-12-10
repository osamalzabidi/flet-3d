#!/usr/bin/python3
# -*- coding: utf-8 -*-

import math

import numpy as np

from .primitives import Mesh3D


def _compose_trs(pos: np.ndarray, rot: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Builds a 4x4 Translation * Rotation(YXZ) * Scale matrix."""
    cx, sx = math.cos(rot[0]), math.sin(rot[0])
    cy, sy = math.cos(rot[1]), math.sin(rot[1])
    cz, sz = math.cos(rot[2]), math.sin(rot[2])

    rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]], dtype=np.float32)
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]], dtype=np.float32)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]], dtype=np.float32)

    rot_mat = (ry @ rx @ rz) * scale[None, :]
    mat = np.eye(4, dtype=np.float32)
    mat[:3, :3] = rot_mat
    mat[:3, 3] = pos
    return mat


class SceneNode3D:
    """Hierarchical 3D transform node that can hold a Mesh3D and child SceneNode3D objects."""

    def __init__(
        self,
        name: str = "Node",
        mesh: Mesh3D | None = None,
        position=(0.0, 0.0, 0.0),
        rotation=(0.0, 0.0, 0.0),
        scale=(1.0, 1.0, 1.0),
        visible: bool = True,
    ):
        self.name = name
        self.mesh = mesh
        self.position = np.array(position, dtype=np.float32)
        self.rotation = np.array(rotation, dtype=np.float32)
        self.scale = np.array(scale, dtype=np.float32)
        self.visible = visible
        self.children: list[SceneNode3D] = []
        self.parent: SceneNode3D | None = None

    def add_child(self, child: "SceneNode3D") -> "SceneNode3D":
        child.parent = self
        self.children.append(child)
        return child

    def get_local_matrix(self) -> np.ndarray:
        return _compose_trs(self.position, self.rotation, self.scale)


class SceneGraph3D:
    """
    Compiles a tree of SceneNode3D objects into flat, contiguous NumPy buffers
    for single-pass rendering and maps raycast face hits back to the owning node.
    """

    def __init__(self):
        self.root = SceneNode3D(name="Root")
        self.vertices = np.zeros((0, 3), dtype=np.float32)
        self.faces = np.zeros((0, 3), dtype=np.int32)
        self.colors = np.zeros((0, 3), dtype=np.float32)
        self.face_owners: list[SceneNode3D] = []

    def add(self, node: SceneNode3D) -> SceneNode3D:
        return self.root.add_child(node)

    def update(self):
        """Flattens visible hierarchy transforms into contiguous world-space NumPy arrays."""
        v_list: list[np.ndarray] = []
        f_list: list[np.ndarray] = []
        c_list: list[np.ndarray] = []
        owners: list[SceneNode3D] = []
        v_offset = 0

        def traverse(node: SceneNode3D, parent_mat: np.ndarray):
            nonlocal v_offset
            if not node.visible:
                return
            world_mat = parent_mat @ node.get_local_matrix()

            if node.mesh is not None and len(node.mesh.faces) > 0:
                lv = node.mesh.vertices
                ones = np.ones((len(lv), 1), dtype=np.float32)
                wv = (np.hstack([lv, ones]) @ world_mat.T)[:, :3]

                v_list.append(wv)
                f_list.append(node.mesh.faces + v_offset)
                c_list.append(node.mesh.colors)
                owners.extend([node] * len(node.mesh.faces))
                v_offset += len(lv)

            for child in node.children:
                traverse(child, world_mat)

        traverse(self.root, np.eye(4, dtype=np.float32))

        if v_list:
            self.vertices = np.vstack(v_list)
            self.faces = np.vstack(f_list)
            self.colors = np.vstack(c_list)
        else:
            self.vertices = np.zeros((0, 3), dtype=np.float32)
            self.faces = np.zeros((0, 3), dtype=np.int32)
            self.colors = np.zeros((0, 3), dtype=np.float32)
        self.face_owners = owners

    def resolve_hit(self, hit: dict | None) -> SceneNode3D | None:
        if hit is None:
            return None
        idx = hit["face_index"]
        return self.face_owners[idx] if 0 <= idx < len(self.face_owners) else None
