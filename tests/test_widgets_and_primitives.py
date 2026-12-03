from flet_3d import Mesh3D, Shape2DWidget, Shape3DWidget, SvgWidget, hex_to_rgb


def test_hex_to_rgb():
    assert hex_to_rgb("#38bdf8") == (56.0, 189.0, 248.0)
    assert hex_to_rgb("#f00") == (255.0, 0.0, 0.0)


def test_mesh3d_primitives():
    for mesh in [
        Mesh3D.box(),
        Mesh3D.pyramid(),
        Mesh3D.octahedron(),
        Mesh3D.icosphere(subdivisions=1),
        Mesh3D.torus(segs=12, sides=8),
        Mesh3D.cylinder(segs=12),
    ]:
        assert mesh.vertices.ndim == 2 and mesh.vertices.shape[1] == 3
        assert mesh.faces.ndim == 2 and mesh.faces.shape[1] == 3
        assert len(mesh.colors) == len(mesh.faces)
        assert mesh.faces.max() < len(mesh.vertices)


def test_declarative_widgets_instantiation(tmp_path):
    w3d = Shape3DWidget(mesh=Mesh3D.torus(), width=180, height=180)
    assert w3d.width == 180 and w3d.height == 180

    w2d = Shape2DWidget(shape="star", size=140, color="#facc15")
    assert len(w2d.faces) == 10

    svg_file = tmp_path / "icon.svg"
    svg_file.write_text(
        '<svg xmlns="http://w3.org"><rect width="50" height="50" fill="#38bdf8"/></svg>'
    )
    wsvg = SvgWidget(str(svg_file), width=120, height=120)
    assert len(wsvg.faces) == 2
