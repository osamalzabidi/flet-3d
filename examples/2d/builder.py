#!/usr/bin/python3
# -*- coding: utf-8 -*-

from flet_3d import SceneBuilder2D


def build_demo_scene_2d():
    builder = SceneBuilder2D()
    builder.add_rect(0.0, 0.0, 320.0, 200.0, (30, 41, 59), z_layer=0, obj_id=1)
    builder.add_polygon(
        -90.0, 20.0, 55.0, sides=6, color=(56, 189, 248), z_layer=1, obj_id=2
    )
    builder.add_polygon(
        85.0, -15.0, 60.0, sides=32, color=(244, 114, 182), z_layer=2, obj_id=3
    )
    builder.add_rect(0.0, 95.0, 140.0, 36.0, (74, 222, 128), z_layer=3, obj_id=4)
    return builder.build()
