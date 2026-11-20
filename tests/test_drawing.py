"""mechanicskit.drawing: paper millimetres, view placement and sections."""
import numpy as np
import pytest
import matplotlib
matplotlib.use("Agg")
from mechanicskit import drawing as dw


def test_canvas_is_true_scale():
    fig, ax = dw.canvas(420, 297)
    assert np.allclose(fig.get_size_inches()*25.4, (420, 297))


def test_fmt_decimal_and_minus():
    assert dw.fmt(12.50) == "12.5"
    assert dw.fmt(-0.05) == "−0.05"


def test_sheet_frame_margins():
    fig, ax = dw.sheet("A3")
    assert ax.frame_mm == (20.0, 10.0, 410.0, 287.0)


b = pytest.importorskip("build123d")


def _bracket():
    A = (b.Align.MIN, b.Align.MIN, b.Align.MIN)
    part = b.Box(60, 40, 8, align=A) + b.Box(8, 40, 30, align=A)
    return part - b.Pos(38, 20, 0)*b.Cylinder(5, 8, align=(b.Align.CENTER, b.Align.CENTER, b.Align.MIN))


def test_views_agree():
    v = dw.ortho_views(_bracket(), ("front", "top", "left"))
    assert np.allclose(v["front"]["bbox"], (0, 0, 60, 30), atol=1e-6)      # x, z
    assert np.allclose(v["top"]["bbox"], (0, 0, 60, 40), atol=1e-6)        # x, y
    assert np.allclose(v["left"]["bbox"], (-40, 0, 0, 30), atol=1e-6)      # -y, z
    (c, r), = v["top"]["marks"]
    assert np.allclose(c, (38, 20)) and r == pytest.approx(5)
    assert v["front"]["hidden"]                                            # the hole


def test_first_angle_layout():
    v = dw.ortho_views(_bracket(), ("front", "top", "left"))
    o = dw.layout(v, gap=20, method="first")
    assert o["top"][1] < o["front"][1] and o["left"][0] > o["front"][0]
    o = dw.layout(v, gap=20, method="third")
    assert o["top"][1] > o["front"][1] and o["left"][0] < o["front"][0]


def test_section_cuts_through_hole():
    s = dw.section_view(_bracket(), (0, 20, 0), (0, -1, 0), "front")
    assert len(s["cut"]) == 2                     # the hole splits the cut face in two


def test_overlapping_hidden_lines_merge():
    # a ⌀20 and a ⌀26 bore meet at one step face: two collinear hidden segments
    outer = dw.revolved([(0, 0), (0, 20), (30, 20), (30, 0)])
    inner = dw.revolved([(-1, 0), (-1, 10), (15, 10), (15, 13), (31, 13), (31, 0)])
    v = dw.ortho_views(outer - inner, ("front",))["front"]
    at15 = [P for P in v["hidden"] if np.allclose(P[:, 0], 15)]
    assert len(at15) == 1 and np.isclose(np.ptp(at15[0][:, 1]), 26)


def test_half_section_drops_symmetry_edge():
    s = dw.half_section_view(dw.revolved([(0, 0), (0, 20), (30, 20), (30, 0)]),
                             (0, 0, 0), (0, -1, 0), (0, 0, -1))
    assert not [P for P in s["visible"] if np.allclose(P[:, 1], 0)]
    assert len(s["cut"]) == 1
