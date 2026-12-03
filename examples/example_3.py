#!/usr/bin/python3
# -*- coding: utf-8 -*-
"""
Prism Studio — a real 3D product store built on flet_3d.
Run:  flet run test_2.py
"""

import asyncio
import math
import random
import sys
import time
import traceback

import flet as ft
import flet.canvas as cv
import numpy as np

from flet_3d import Camera6DOF, VectorizedEngine3D

# -----------------------------------------------------------------------------
# Product catalogue
# -----------------------------------------------------------------------------
PRODUCTS = [
    {
        "id": "aurora",
        "name": "Aurora Orb",
        "price": 49,
        "color": (56, 189, 248),
        "mesh": "octahedron",
    },
    {
        "id": "nebula",
        "name": "Nebula Cube",
        "price": 39,
        "color": (244, 114, 182),
        "mesh": "cube",
    },
    {
        "id": "prism",
        "name": "Prism Pyramid",
        "price": 59,
        "color": (250, 204, 21),
        "mesh": "pyramid",
    },
    {
        "id": "stellar",
        "name": "Stellar Gem",
        "price": 79,
        "color": (74, 222, 128),
        "mesh": "gem",
    },
    {
        "id": "warp",
        "name": "Warp Star",
        "price": 99,
        "color": (168, 85, 247),
        "mesh": "star",
    },
]


def product_by_id(pid):
    return next((p for p in PRODUCTS if p["id"] == pid), None)


# -----------------------------------------------------------------------------
# Procedural mesh builders
# -----------------------------------------------------------------------------
def fix_winding(verts, faces):
    """Flip faces whose normals point inward (assumes roughly convex mesh)."""
    arr = np.array(verts, dtype=np.float32)
    center = arr.mean(axis=0)
    out = []
    for tri in faces:
        a, b, c = arr[tri[0]], arr[tri[1]], arr[tri[2]]
        n = np.cross(b - a, c - a)
        centroid = (a + b + c) / 3.0 - center
        out.append((tri[0], tri[2], tri[1]) if np.dot(n, centroid) < 0 else tri)
    return verts, out


def build_mesh(name, scale=1.0):
    if name == "octahedron":
        r = scale
        verts = [(0, r, 0), (0, -r, 0), (r, 0, 0), (-r, 0, 0), (0, 0, r), (0, 0, -r)]
        faces = [
            (0, 4, 2),
            (0, 2, 5),
            (0, 5, 3),
            (0, 3, 4),
            (1, 2, 4),
            (1, 5, 2),
            (1, 3, 5),
            (1, 4, 3),
        ]
    elif name == "cube":
        s = 0.85 * scale
        verts = [
            (-s, -s, -s),
            (s, -s, -s),
            (s, s, -s),
            (-s, s, -s),
            (-s, -s, s),
            (s, -s, s),
            (s, s, s),
            (-s, s, s),
        ]
        faces = [
            (0, 1, 2),
            (0, 2, 3),
            (4, 5, 6),
            (4, 6, 7),
            (0, 4, 5),
            (0, 5, 1),
            (3, 2, 6),
            (3, 6, 7),
            (0, 3, 7),
            (0, 7, 4),
            (1, 5, 6),
            (1, 6, 2),
        ]
    elif name == "pyramid":
        s, h = 0.9 * scale, 1.4 * scale
        verts = [(-s, 0, -s), (s, 0, -s), (s, 0, s), (-s, 0, s), (0, h, 0)]
        faces = [(0, 1, 2), (0, 2, 3), (0, 1, 4), (1, 2, 4), (2, 3, 4), (3, 0, 4)]
    elif name == "gem":
        r, h = 0.9 * scale, 1.6 * scale
        verts = [
            (0, h, 0),
            (0, -h * 0.4, 0),
            (r, 0, 0),
            (-r, 0, 0),
            (0, 0, r),
            (0, 0, -r),
        ]
        faces = [
            (0, 4, 2),
            (0, 2, 5),
            (0, 5, 3),
            (0, 3, 4),
            (1, 2, 4),
            (1, 5, 2),
            (1, 3, 5),
            (1, 4, 3),
        ]
    elif name == "star":
        m = (1.1 * scale) / math.sqrt(3)
        verts = [
            (m, m, m),
            (m, -m, -m),
            (-m, m, -m),
            (-m, -m, m),
            (-m, -m, -m),
            (-m, m, m),
            (m, -m, m),
            (m, m, -m),
        ]
        faces = [
            (0, 1, 2),
            (0, 2, 3),
            (0, 3, 1),
            (1, 3, 2),
            (4, 5, 6),
            (4, 6, 7),
            (4, 7, 5),
            (5, 7, 6),
        ]
    else:
        raise ValueError(f"Unknown mesh: {name}")
    return fix_winding(verts, faces)


# -----------------------------------------------------------------------------
# App
# -----------------------------------------------------------------------------
class PrismApp:
    def __init__(self, page: ft.Page):
        self.page = page
        self.screen = "shop"
        self.cart: dict[str, int] = {}
        self.selected_id: str | None = None
        self.t = 0.0
        self.running = True

        self.engine3 = VectorizedEngine3D(quantize_step=4)

        self.shop_cam = Camera6DOF(pos=(0.0, 2.5, -12.0), pitch=-0.20)
        self.detail_cam = Camera6DOF(pos=(0.0, 0.9, -4.5), pitch=-0.19)

        # --- Shop: pre-built combined mesh template ---------------------------
        self.shop_mesh_cache = []  # per product: (verts, faces, color)
        self.shop_face_to_product = []
        offset = 0
        for i, prod in enumerate(PRODUCTS):
            v, f = build_mesh(prod["mesh"], scale=0.85)
            v_arr = np.array(v, dtype=np.float32)
            f_arr = np.array(f, dtype=np.int32) + offset
            self.shop_mesh_cache.append((v_arr, f_arr, prod["color"]))
            self.shop_face_to_product.extend([i] * len(f))
            offset += len(v_arr)

        self.shop_base_verts = np.vstack([m[0] for m in self.shop_mesh_cache])
        self.shop_base_faces = np.vstack([m[1] for m in self.shop_mesh_cache])
        self.shop_base_colors = np.vstack(
            [
                np.tile(np.array(m[2], dtype=np.float32), (len(m[1]), 1))
                for m in self.shop_mesh_cache
            ]
        )
        self.shop_verts = self.shop_base_verts.copy()

        # per-product vertex slices
        self.shop_vslices = []
        s = 0
        for v, _, _ in self.shop_mesh_cache:
            e = s + len(v)
            self.shop_vslices.append((s, e))
            s = e

        # --- Detail screen buffers -------------------------------------------
        self.detail_base_verts = None
        self.detail_verts = None
        self.detail_faces = None
        self.detail_colors = None

        # --- Payment ----------------------------------------------------------
        self.payment_start = 0.0
        self.payment_done = False

        # --- Success / confetti ----------------------------------------------
        self.confetti = []
        self.last_order_total = 0

        # --- UI refs ----------------------------------------------------------
        self.canvas: cv.Canvas | None = None
        self.content_slot = ft.Container(expand=True, bgcolor="#020617")
        self.bottom_slot = ft.Container()

        self.header_back = ft.IconButton(
            icon=ft.Icons.ARROW_BACK,
            icon_color="#e2e8f0",
            on_click=self._go_back,
            visible=False,
        )
        self.header_title = ft.Text(
            "Prism Studio",
            size=18,
            weight=ft.FontWeight.BOLD,
            color=ft.Colors.WHITE,
        )
        self.cart_badge = ft.Text("0", size=13, color="#e2e8f0")
        self.header_cart = ft.Container(
            on_click=lambda _: self.navigate("cart"),
            content=ft.Row(
                spacing=4,
                controls=[
                    ft.Icon(ft.Icons.SHOPPING_BAG_OUTLINED, size=18, color="#e2e8f0"),
                    self.cart_badge,
                ],
            ),
        )

        self.success_overlay: ft.Container | None = None

        self._build_shell()

    # -------------------------------------------------------------------------
    # Shell
    # -------------------------------------------------------------------------
    def _build_shell(self):
        header = ft.Container(
            bgcolor="#0f172a",
            padding=ft.Padding.symmetric(horizontal=12, vertical=8),
            content=ft.Row(
                alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                controls=[
                    ft.Row(spacing=4, controls=[self.header_back, self.header_title]),
                    self.header_cart,
                ],
            ),
        )

        self.page.add(
            ft.Column(
                expand=True,
                spacing=0,
                controls=[header, self.content_slot, self.bottom_slot],
            )
        )
        self.page.update()

    # -------------------------------------------------------------------------
    # Navigation
    # -------------------------------------------------------------------------
    def navigate(self, screen: str):
        self._remove_success_overlay()
        self.screen = screen

        self.header_back.visible = screen in ("detail", "cart")
        self.header_title.value = {
            "shop": "Prism Studio",
            "detail": (
                product_by_id(self.selected_id)["name"]
                if self.selected_id
                else "Product"
            ),
            "cart": "Your Cart",
            "payment": "Checkout",
            "success": "Order Confirmed",
        }.get(screen, "")

        if screen in ("shop", "detail", "payment", "success"):
            self.canvas = cv.Canvas(expand=True)
            self.content_slot.content = ft.GestureDetector(
                content=self.canvas,
                expand=True,
                on_pan_update=self._on_pan,
                on_tap_up=self._on_tap,
            )
        else:
            self.canvas = None
            self.content_slot.content = self._build_cart_view()

        self.bottom_slot.content = self._build_bottom_bar(screen)

        if screen == "detail":
            self._prepare_detail()
        elif screen == "payment":
            self.payment_start = time.time()
            self.payment_done = False
        elif screen == "success":
            self._enter_success()

        self._update_cart_badge()
        self.page.update()

    def _go_back(self, _):
        if self.screen == "detail":
            self.navigate("shop")
        elif self.screen == "cart":
            self.navigate("shop")

    def _update_cart_badge(self):
        self.cart_badge.value = str(sum(self.cart.values()))

    # -------------------------------------------------------------------------
    # Bottom bars
    # -------------------------------------------------------------------------
    def _build_bottom_bar(self, screen: str) -> ft.Container:
        if screen == "shop":
            return ft.Container(
                bgcolor="#0f172a",
                padding=ft.Padding.symmetric(horizontal=16, vertical=12),
                content=ft.Text(
                    "Tap a product · drag to orbit",
                    size=12,
                    color="#94a3b8",
                    text_align=ft.TextAlign.CENTER,
                ),
            )
        if screen == "detail":
            prod = product_by_id(self.selected_id)
            return ft.Container(
                bgcolor="#0f172a",
                padding=ft.Padding.symmetric(horizontal=16, vertical=10),
                content=ft.Row(
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    controls=[
                        ft.Column(
                            spacing=0,
                            tight=True,
                            controls=[
                                ft.Text(
                                    prod["name"],
                                    size=15,
                                    weight=ft.FontWeight.BOLD,
                                    color=ft.Colors.WHITE,
                                ),
                                ft.Text(f"${prod['price']}", size=13, color="#38bdf8"),
                            ],
                        ),
                        ft.FilledButton(
                            "Add to Cart",
                            icon=ft.Icons.ADD_SHOPPING_CART,
                            on_click=lambda _: self._add_to_cart(self.selected_id),
                        ),
                    ],
                ),
            )
        if screen == "cart":
            total = sum(product_by_id(p)["price"] * q for p, q in self.cart.items())
            return ft.Container(
                bgcolor="#0f172a",
                padding=ft.Padding.symmetric(horizontal=16, vertical=12),
                content=ft.Row(
                    alignment=ft.MainAxisAlignment.SPACE_BETWEEN,
                    controls=[
                        ft.Column(
                            spacing=0,
                            tight=True,
                            controls=[
                                ft.Text("Total", size=11, color="#94a3b8"),
                                ft.Text(
                                    f"${total}",
                                    size=18,
                                    weight=ft.FontWeight.BOLD,
                                    color=ft.Colors.WHITE,
                                ),
                            ],
                        ),
                        ft.FilledButton(
                            "Checkout",
                            icon=ft.Icons.LOCK,
                            disabled=(total == 0),
                            on_click=lambda _: self.navigate("payment"),
                        ),
                    ],
                ),
            )
        if screen == "payment":
            return ft.Container(
                bgcolor="#0f172a",
                padding=ft.Padding.symmetric(horizontal=16, vertical=16),
                content=ft.Text(
                    "Processing payment…",
                    size=13,
                    color="#94a3b8",
                    text_align=ft.TextAlign.CENTER,
                ),
            )
        if screen == "success":
            return ft.Container(
                bgcolor="#0f172a",
                padding=ft.Padding.symmetric(horizontal=16, vertical=12),
                content=ft.FilledButton(
                    "Continue Shopping",
                    icon=ft.Icons.STOREFRONT_OUTLINED,
                    on_click=lambda _: self.navigate("shop"),
                    expand=True,
                ),
            )
        return ft.Container()

    # -------------------------------------------------------------------------
    # Cart
    # -------------------------------------------------------------------------
    def _add_to_cart(self, pid: str):
        self.cart[pid] = self.cart.get(pid, 0) + 1
        self._update_cart_badge()
        self.page.show_dialog(
            ft.SnackBar(
                content=ft.Text(f"{product_by_id(pid)['name']} added to cart"),
                duration=1200,
            )
        )
        self.page.update()

    def _build_cart_view(self) -> ft.Control:
        if not self.cart:
            return ft.Container(
                alignment=ft.Alignment.CENTER,
                content=ft.Column(
                    horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                    spacing=12,
                    controls=[
                        ft.Icon(
                            ft.Icons.SHOPPING_BAG_OUTLINED, size=72, color="#334155"
                        ),
                        ft.Text("Your cart is empty", size=16, color="#94a3b8"),
                        ft.TextButton(
                            "Browse products", on_click=lambda _: self.navigate("shop")
                        ),
                    ],
                ),
            )
        rows = [self._cart_row(product_by_id(p), q) for p, q in self.cart.items()]
        return ft.ListView(
            expand=True,
            spacing=0,
            padding=ft.Padding.symmetric(horizontal=12, vertical=8),
            controls=rows,
        )

    def _cart_row(self, prod: dict, qty: int) -> ft.Container:
        r, g, b = (int(c) for c in prod["color"])
        swatch = f"#{r:02x}{g:02x}{b:02x}"
        return ft.Container(
            padding=12,
            bgcolor="#0f172a",
            border_radius=10,
            margin=ft.Margin.only(bottom=8),
            content=ft.Row(
                controls=[
                    ft.Container(
                        width=44,
                        height=44,
                        bgcolor=swatch,
                        border_radius=8,
                        alignment=ft.Alignment.CENTER,
                        content=ft.Icon(
                            ft.Icons.DIAMOND_OUTLINED, size=22, color="#020617"
                        ),
                    ),
                    ft.Column(
                        expand=True,
                        spacing=2,
                        controls=[
                            ft.Text(
                                prod["name"],
                                size=14,
                                weight=ft.FontWeight.W_600,
                                color=ft.Colors.WHITE,
                            ),
                            ft.Text(f"${prod['price']}", size=12, color="#38bdf8"),
                        ],
                    ),
                    ft.IconButton(
                        icon=ft.Icons.REMOVE,
                        icon_size=16,
                        on_click=lambda _, p=prod["id"]: self._change_qty(p, -1),
                    ),
                    ft.Text(
                        str(qty),
                        size=14,
                        color=ft.Colors.WHITE,
                        width=20,
                        text_align=ft.TextAlign.CENTER,
                    ),
                    ft.IconButton(
                        icon=ft.Icons.ADD,
                        icon_size=16,
                        on_click=lambda _, p=prod["id"]: self._change_qty(p, +1),
                    ),
                ],
            ),
        )

    def _change_qty(self, pid: str, delta: int):
        new_qty = self.cart.get(pid, 0) + delta
        if new_qty <= 0:
            self.cart.pop(pid, None)
        else:
            self.cart[pid] = new_qty
        self.content_slot.content = self._build_cart_view()
        self.bottom_slot.content = self._build_bottom_bar("cart")
        self._update_cart_badge()
        self.page.update()

    # -------------------------------------------------------------------------
    # Detail prep
    # -------------------------------------------------------------------------
    def _prepare_detail(self):
        prod = product_by_id(self.selected_id)
        v, f = build_mesh(prod["mesh"], scale=1.4)
        self.detail_base_verts = np.array(v, dtype=np.float32)
        self.detail_verts = self.detail_base_verts.copy()
        self.detail_faces = np.array(f, dtype=np.int32)
        self.detail_colors = np.tile(
            np.array(prod["color"], dtype=np.float32), (len(f), 1)
        )
        self.detail_cam.yaw = 0.6
        self.detail_cam.pitch = -0.19

    # -------------------------------------------------------------------------
    # Success
    # -------------------------------------------------------------------------
    def _enter_success(self):
        w = self.page.width if (self.page.width and self.page.width > 10) else 400

        self.confetti = []
        for _ in range(70):
            self.confetti.append(
                {
                    "x": random.uniform(0, w),
                    "y": random.uniform(-200, -20),
                    "vx": random.uniform(-70, 70),
                    "vy": random.uniform(-250, -50),
                    "rot": random.uniform(0, math.tau),
                    "rv": random.uniform(-7, 7),
                    "size": random.uniform(4, 9),
                    "color": random.choice(
                        [0x38BDF8, 0xF472B6, 0x4ADE80, 0xFACC15, 0xA855F7, 0xFB923C]
                    ),
                }
            )

        self.last_order_total = sum(
            product_by_id(p)["price"] * q for p, q in self.cart.items()
        )
        self.cart.clear()
        self._update_cart_badge()

        self.success_overlay = ft.Container(
            top=70,
            left=0,
            right=0,
            content=ft.Column(
                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                spacing=8,
                controls=[
                    ft.Icon(ft.Icons.CHECK_CIRCLE, size=64, color="#4ade80"),
                    ft.Text(
                        "Payment Successful!",
                        size=22,
                        weight=ft.FontWeight.BOLD,
                        color=ft.Colors.WHITE,
                    ),
                    ft.Text(
                        f"Order total: ${self.last_order_total}",
                        size=14,
                        color="#e2e8f0",
                    ),
                    ft.Text(
                        "A receipt has been sent to your email.",
                        size=11,
                        color="#94a3b8",
                    ),
                ],
            ),
        )
        self.page.overlay.append(self.success_overlay)

    def _remove_success_overlay(self):
        if (
            self.success_overlay is not None
            and self.success_overlay in self.page.overlay
        ):
            self.page.overlay.remove(self.success_overlay)
        self.success_overlay = None

    # -------------------------------------------------------------------------
    # Gesture handlers
    # -------------------------------------------------------------------------
    def _on_pan(self, e: ft.DragUpdateEvent):
        if self.screen == "shop":
            self.shop_cam.yaw += e.local_delta.x * 0.006
            self.shop_cam.pitch = max(
                -0.7, min(0.7, self.shop_cam.pitch - e.local_delta.y * 0.006)
            )
        elif self.screen == "detail":
            self.detail_cam.yaw += e.local_delta.x * 0.012
            self.detail_cam.pitch = max(
                -0.9, min(0.9, self.detail_cam.pitch - e.local_delta.y * 0.012)
            )

    def _on_tap(self, e: ft.TapEvent):
        if self.screen != "shop":
            return
        hit = self.engine3.pick(
            e.local_position.x,
            e.local_position.y,
            self.shop_verts,
            self.shop_base_faces,
            self.shop_cam,
        )
        if hit is None:
            return
        prod_idx = self.shop_face_to_product[hit["face_index"]]
        self.selected_id = PRODUCTS[prod_idx]["id"]
        self.navigate("detail")

    # -------------------------------------------------------------------------
    # Rendering
    # -------------------------------------------------------------------------
    def _viewport_size(self) -> tuple[int, int]:
        w = self.page.width if (self.page.width and self.page.width > 10) else 400
        h = self.page.height if (self.page.height and self.page.height > 10) else 750
        return int(w), max(200, int(h) - 120)

    def _render_shop(self, dt: float):
        vp_w, vp_h = self._viewport_size()
        self.engine3.width, self.engine3.height = vp_w, vp_h

        t = self.t
        for i, (vs, ve) in enumerate(self.shop_vslices):
            base = self.shop_base_verts[vs:ve]
            spin = t * 0.7 + i * 0.4
            ca, sa = math.cos(spin), math.sin(spin)
            x = base[:, 0]
            z = base[:, 2]
            nx = x * ca - z * sa
            nz = x * sa + z * ca
            px = (i - 2) * 2.5
            pz = -abs(i - 2) * 0.35
            py = math.sin(t * 1.5 + i * 0.8) * 0.15
            self.shop_verts[vs:ve, 0] = nx + px
            self.shop_verts[vs:ve, 1] = base[:, 1] + py
            self.shop_verts[vs:ve, 2] = nz + pz

        shapes, _ = self.engine3.render(
            self.shop_verts, self.shop_base_faces, self.shop_base_colors, self.shop_cam
        )
        if self.canvas is not None:
            self.canvas.shapes = shapes

    def _render_detail(self, dt: float):
        if self.detail_verts is None:
            return
        vp_w, vp_h = self._viewport_size()
        self.engine3.width, self.engine3.height = vp_w, vp_h

        spin = self.t * 1.1
        ca, sa = math.cos(spin), math.sin(spin)
        bv = self.detail_base_verts
        self.detail_verts[:, 0] = bv[:, 0] * ca - bv[:, 2] * sa
        self.detail_verts[:, 1] = bv[:, 1] + math.sin(self.t * 2.0) * 0.08
        self.detail_verts[:, 2] = bv[:, 0] * sa + bv[:, 2] * ca

        shapes, _ = self.engine3.render(
            self.detail_verts, self.detail_faces, self.detail_colors, self.detail_cam
        )
        if self.canvas is not None:
            self.canvas.shapes = shapes

    def _render_payment(self, dt: float):
        if self.canvas is None:
            return
        vp_w, vp_h = self._viewport_size()
        progress = min(1.0, (time.time() - self.payment_start) / 2.5)

        cx, cy = vp_w * 0.5, vp_h * 0.5
        radius = min(vp_w, vp_h) * 0.22
        shapes = []

        # Track
        shapes.append(
            cv.Circle(
                x=cx - radius,
                y=cy - radius,
                width=radius * 2,
                height=radius * 2,
                paint=ft.Paint(
                    color="#1e293b", style=ft.PaintingStyle.STROKE, stroke_width=6
                ),
            )
        )

        # Progress arc
        if progress > 0.005:
            steps = 90
            sweep = progress * math.tau
            pts = []
            for i in range(int(steps * progress) + 1):
                ang = -math.pi / 2 + (i / steps) * sweep
                pts.append((cx + math.cos(ang) * radius, cy + math.sin(ang) * radius))
            if len(pts) > 1:
                els = [cv.Path.MoveTo(*pts[0])]
                for p in pts[1:]:
                    els.append(cv.Path.LineTo(*p))
                shapes.append(
                    cv.Path(
                        elements=els,
                        paint=ft.Paint(
                            color="#38bdf8",
                            style=ft.PaintingStyle.STROKE,
                            stroke_width=6,
                        ),
                    )
                )

        # Spinning inner hexagon
        hex_r = radius * 0.5
        ang0 = self.t * 2.0
        hex_pts = [
            (
                cx + math.cos(ang0 + i * math.tau / 6) * hex_r,
                cy + math.sin(ang0 + i * math.tau / 6) * hex_r,
            )
            for i in range(6)
        ]
        els = [cv.Path.MoveTo(*hex_pts[0])]
        for p in hex_pts[1:]:
            els.append(cv.Path.LineTo(*p))
        els.append(cv.Path.Close())
        shapes.append(
            cv.Path(
                elements=els,
                paint=ft.Paint(color="#a855f7", style=ft.PaintingStyle.FILL),
            )
        )

        self.canvas.shapes = shapes

        if progress >= 1.0 and not self.payment_done:
            self.payment_done = True
            asyncio.create_task(self._finish_payment())

    async def _finish_payment(self):
        await asyncio.sleep(0.3)
        self.navigate("success")

    def _render_success(self, dt: float):
        if self.canvas is None:
            return
        vp_w, vp_h = self._viewport_size()
        shapes = []
        for c in self.confetti:
            c["vy"] += 400 * dt
            c["x"] += c["vx"] * dt
            c["y"] += c["vy"] * dt
            c["rot"] += c["rv"] * dt

            if c["y"] > vp_h - 30:
                c["y"] = vp_h - 30
                c["vy"] *= -0.45
                c["vx"] *= 0.98
                c["rv"] *= 0.9

            if c["x"] < -20:
                c["x"] = vp_w + 20
            elif c["x"] > vp_w + 20:
                c["x"] = -20

            s = c["size"]
            cs, sn = math.cos(c["rot"]), math.sin(c["rot"])
            corners = [(-s, -s), (s, -s), (s, s), (-s, s)]
            pts = [
                (c["x"] + x * cs - y * sn, c["y"] + x * sn + y * cs) for x, y in corners
            ]
            els = [cv.Path.MoveTo(*pts[0])]
            for p in pts[1:]:
                els.append(cv.Path.LineTo(*p))
            els.append(cv.Path.Close())
            shapes.append(
                cv.Path(
                    elements=els,
                    paint=ft.Paint(
                        color=f"#{c['color']:06x}", style=ft.PaintingStyle.FILL
                    ),
                )
            )
        self.canvas.shapes = shapes

    # -------------------------------------------------------------------------
    # Render loop
    # -------------------------------------------------------------------------
    async def loop(self):
        await asyncio.sleep(0.25)  # wait for first layout
        last_t = time.perf_counter()
        while self.running:
            now = time.perf_counter()
            dt = min(0.05, now - last_t)
            last_t = now
            self.t += dt

            try:
                if self.screen == "shop":
                    self._render_shop(dt)
                elif self.screen == "detail":
                    self._render_detail(dt)
                elif self.screen == "payment":
                    self._render_payment(dt)
                elif self.screen == "success":
                    self._render_success(dt)
            except Exception:
                print(traceback.format_exc(), file=sys.stderr)

            self.page.update()
            await asyncio.sleep(1 / 60)


# -----------------------------------------------------------------------------
# Entry
# -----------------------------------------------------------------------------
async def main(page: ft.Page):
    page.title = "Prism Studio"
    page.bgcolor = "#020617"
    page.padding = 0
    page.spacing = 0
    page.theme_mode = ft.ThemeMode.DARK

    app = PrismApp(page)
    app.navigate("shop")
    await app.loop()


if __name__ == "__main__":
    ft.run(main)
