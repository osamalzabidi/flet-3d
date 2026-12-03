import flet as ft

from flet_3d import Mesh3D, Shape2DWidget, Shape3DWidget


def main(page: ft.Page):
    page.title = "Flet-3D Custom UI Widgets"
    page.bgcolor = "#020617"
    page.padding = 24

    clicks = ft.Text("Clicks: 0", color=ft.Colors.WHITE_70, size=14)
    count = 0

    def handle_widget_click(_):
        nonlocal count
        count += 1
        clicks.value = f"Clicks: {count}"
        clicks.update()

    page.add(
        ft.Column(
            spacing=20,
            controls=[
                ft.Text(
                    "Interactive 3D & 2D Widgets",
                    size=22,
                    weight=ft.FontWeight.BOLD,
                    color=ft.Colors.WHITE,
                ),
                clicks,
                ft.Row(
                    spacing=16,
                    wrap=True,
                    controls=[
                        ft.Container(
                            padding=12,
                            bgcolor="#0f172a",
                            border_radius=16,
                            border=ft.Border.all(1, "#334155"),
                            content=ft.Column(
                                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[
                                    Shape3DWidget(
                                        mesh=Mesh3D.torus(color="#38bdf8"),
                                        width=180,
                                        height=180,
                                        on_click=handle_widget_click,
                                    ),
                                    ft.Text("3D Torus Card", color=ft.Colors.WHITE),
                                ],
                            ),
                        ),
                        ft.Container(
                            padding=12,
                            bgcolor="#0f172a",
                            border_radius=16,
                            border=ft.Border.all(1, "#334155"),
                            content=ft.Column(
                                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[
                                    Shape3DWidget(
                                        mesh=Mesh3D.icosphere(
                                            subdivisions=2, color="#f472b6"
                                        ),
                                        width=180,
                                        height=180,
                                        hover_highlight="#4ade80",
                                        on_click=handle_widget_click,
                                    ),
                                    ft.Text("3D Icosphere", color=ft.Colors.WHITE),
                                ],
                            ),
                        ),
                        ft.Container(
                            padding=12,
                            bgcolor="#0f172a",
                            border_radius=16,
                            border=ft.Border.all(1, "#334155"),
                            content=ft.Column(
                                horizontal_alignment=ft.CrossAxisAlignment.CENTER,
                                controls=[
                                    Shape2DWidget(
                                        shape="star",
                                        size=180,
                                        color="#facc15",
                                        on_click=handle_widget_click,
                                    ),
                                    ft.Text("2D Star Badge", color=ft.Colors.WHITE),
                                ],
                            ),
                        ),
                    ],
                ),
            ],
        )
    )


if __name__ == "__main__":
    ft.run(main)
