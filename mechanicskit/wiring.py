r"""Pictorial wiring diagrams: the modules of a small electromechanical build seen from
above, and the wires between them, in the flat style of ``mechanicskit.breadboard``.

A breadboard picture shows where every leg goes; a wiring diagram of a finished machine
shows which terminal of which module goes where. The parts here are the ones of a hobby
drive: an IBT-2 (BTS7960) motor driver, an XL4015 buck converter, a hobby servo, a 775
brushed motor, a LiPo pack with its XT60 plug, a blade fuse and a rocker switch. Each
function draws one part in a local frame and returns a dict terminal name -> page
position, so the wires can be routed between them with ``route``.

    from mechanicskit import breadboard as bb, wiring as wr
    fig, ax = bb.canvas((0, 110), (0, 80), unit_pt=6)
    ibt = wr.ibt2(ax, (27, 46))
    esp = bb.esp32_devkit(ax, (60, 48), angle=90)
    wr.route(ax, [ibt['RPWM'], (70, 62), esp['D16']], 'green')

**Units** are those of ``breadboard``: one unit is 0.1 inch (2.54 mm), and the parts are
drawn to their real size unless ``scale`` says otherwise.

**Wires.** ``route`` draws an orthogonal run with rounded corners and a white casing, so
a wire that crosses another one is seen to pass over it, and ``joint`` marks a soldered
junction. Power wires are drawn thicker than signal wires (``POWER`` and ``SIGNAL``).
"""

from __future__ import annotations

import numpy as np

from .breadboard import (LEG, LEG_EDGE, WIRE_COLORS, _bezier, _Frame, _circle, _dark, _light,
                         _line, _poly, _round_rect_pts, _text, _xy)

__all__ = ["ibt2", "buck_xl4015", "servo", "dc_motor", "lipo_pack", "xt60", "blade_fuse",
           "rocker_switch", "capacitor", "screw_terminal", "route", "joint", "tag", "perfboard",
           "solder_joint", "stranded_wire", "POWER", "SIGNAL"]

POWER = 0.62              # wire width of the power runs (AWG 16), in units
SIGNAL = 0.34             # wire width of the logic and signal runs (AWG 22)

PCB_BLUE = "#1d4f91"
PCB_RED = "#b3261e"
SILK = "#f2f2f2"
TERM_GREEN = "#3f9b4a"
TERM_BLUE = "#2a62c9"
METAL = "#c9ccd0"
CHIP = "#1b1b1d"
PERF_GREEN = "#2e7d4f"
SOLDER = "#c4c8cd"
COPPER = "#c87533"


class _ScaledFrame(_Frame):
    """A ``_Frame`` that also scales local coordinates by ``s``."""

    def __init__(self, origin, angle=0.0, s=1.0):
        super().__init__(origin, angle)
        self.s = s

    def __call__(self, *p):
        return super().__call__(_xy(p[0] if len(p) == 1 else p)*self.s)

    def pts(self, pts):
        return super().pts(np.asarray(pts, float)*self.s)


def _box(ax, F, x0, y0, x1, y1, fc, ec="none", lw=0.6, z=5.0, r=0.0, alpha=1.0):
    pts = (_round_rect_pts(x0, y0, x1 - x0, y1 - y0, r) if r
           else [(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
    return _poly(ax, F.pts(pts), fc, ec, lw, z, alpha=alpha)


def _txt(ax, F, xy, s, size, color=SILK, z=5.5, rot=0.0, weight="bold", ha="center"):
    """Printing on a part, turned with it but never upside down."""
    r = (F.angle + rot) % 360.0
    if 90.0 < r <= 270.0:
        r -= 180.0
        ha = {"left": "right", "right": "left"}.get(ha, ha)
    _text(ax, F(xy), s, size, color, weight=weight, rotation=r, zorder=z, ha=ha)


# --- terminals ------------------------------------------------------------------

def screw_terminal(ax, origin, n, pitch=1.97, angle=0.0, color=TERM_GREEN, depth=3.0,
                   zorder=6.0):
    """An ``n``-way screw terminal block seen from above, the wire entries facing -x of
    its frame. ``origin`` is the entry of the first way; the others follow along -y at
    ``pitch`` (5.0 mm). Returns the list of wire entry points, first to last."""
    F = _Frame(origin, angle)
    h = n*pitch
    _box(ax, F, 0.0, -h + pitch/2, depth, pitch/2, color, _dark(color, 0.4), 0.7, zorder,
         r=0.15)
    out = []
    for k in range(n):
        y = -k*pitch
        _box(ax, F, -0.05, y - 0.55, 0.55, y + 0.55, _dark(color, 0.45), z=zorder + 0.01)
        _circle(ax, F(1.85, y), 0.68, METAL, "#7d8187", 0.6, zorder + 0.02)
        _line(ax, F.pts([(1.85 - 0.5, y - 0.2), (1.85 + 0.5, y + 0.2)]), 0.14, "#6b6f74",
              zorder + 0.03, cap="butt")
        if k:
            _line(ax, F.pts([(0.6, y + pitch/2), (depth, y + pitch/2)]), 0.06,
                  _dark(color, 0.4), zorder + 0.01, cap="butt")
        out.append(F(0.0, y))
    return out


# --- modules --------------------------------------------------------------------

def ibt2(ax, origin, angle=0.0, labels=True, header_labels=True, zorder=5.0):
    """The IBT-2 motor driver (two BTS7960, 50 x 50 mm) from above, laid as in its
    pinout drawing: screw terminal on the left (Motor -, Motor +, B+, B- from the top),
    the 2 x 4 header on the right with pins 1 and 2 (RPWM, LPWM) at the top.

    ``origin`` is the lower left corner of the board. Returns the terminal entries
    ``'M-'``, ``'M+'``, ``'B+'``, ``'B-'``, the header pins ``'RPWM'``, ``'LPWM'``,
    ``'R_EN'``, ``'L_EN'``, ``'R_IS'``, ``'L_IS'``, ``'VCC'``, ``'GND'`` and
    ``'centre'``. ``header_labels=False`` leaves out the printed pin table beside the
    header, for a figure whose wires run over it and carry the names themselves.
    """
    F = _Frame(origin, angle)
    W = 19.7
    z = zorder
    pts = [(0.9, 0), (W - 0.9, 0), (W, 0.9), (W, W - 0.9), (W - 0.9, W), (0.9, W), (0, W - 0.9),
           (0, 0.9)]
    _poly(ax, F.pts(pts), PCB_BLUE, _dark(PCB_BLUE, 0.4), 0.9, z)
    for x, y in ((1.7, 1.7), (W - 1.7, 1.7), (1.7, W - 1.7), (W - 1.7, W - 1.7)):
        _circle(ax, F(x, y), 1.15, SILK, zorder=z + 0.01)
        _circle(ax, F(x, y), 0.65, "#11161d", zorder=z + 0.02)
    # silk: the trace outlines between the terminal and the chips
    for y in (9.5, 13.0):
        _line(ax, F.pts([(4.4, y), (7.2, y + 2.2)]), 0.08, "#123866", z + 0.01, cap="butt")
    # the two BTS7960 (TO-263-7) with their legs towards the header side
    for y0 in (4.6, 10.4):
        _box(ax, F, 6.8, y0 - 0.3, 7.6, y0 + 4.1, METAL, z=z + 0.02)
        _box(ax, F, 7.6, y0, 11.6, y0 + 3.8, CHIP, "#3a3b3f", 0.5, z + 0.03)
        for k in range(7):
            yy = y0 + 0.35 + k*0.52
            _box(ax, F, 11.6, yy - 0.12, 12.9, yy + 0.12, METAL, z=z + 0.02)
        _txt(ax, F, (9.6, y0 + 1.9), "BTS7960", 0.42, "#8d9096", z + 0.04, rot=90)
    # 74HC244 buffer, top right
    _box(ax, F, 12.4, 15.0, 17.6, 17.6, CHIP, "#3a3b3f", 0.5, z + 0.03)
    for k in range(10):
        x = 12.75 + k*0.5
        for y in (14.6, 17.6):
            _box(ax, F, x - 0.12, y, x + 0.12, y + 0.4, METAL, z=z + 0.02)
    _txt(ax, F, (15.0, 16.3), "74HC244", 0.42, "#8d9096", z + 0.04)
    # row of 0805 resistors in front of the header
    for k in range(8):
        y = 4.3 + k*0.95
        _box(ax, F, 13.8, y - 0.25, 14.9, y + 0.25, "#26282c", z=z + 0.02)
        _box(ax, F, 13.8, y - 0.25, 14.05, y + 0.25, METAL, z=z + 0.03)
        _box(ax, F, 14.65, y - 0.25, 14.9, y + 0.25, METAL, z=z + 0.03)
    _txt(ax, F, (5.5, 18.0), "IBT-2", 1.05, SILK, z + 0.02, ha="left")
    # screw terminal on the left edge, entries outside the board
    names = ["M-", "M+", "B+", "B-"]
    ents = screw_terminal(ax, F(-1.6, 16.0), 4, angle=angle, zorder=z + 0.1)
    out = dict(zip(names, ents))
    if labels:
        for name, y in zip(names, (16.0, 16.0 - 1.97, 16.0 - 2*1.97, 16.0 - 3*1.97)):
            _txt(ax, F, (3.3, y), name.replace("-", "−"), 0.62, SILK, z + 0.05,
                 ha="left")
    # bulk capacitor below the terminal
    c = F(2.6, 4.4)
    _circle(ax, c, 2.0, "#26272b", "#0f0f10", 0.7, z + 0.08)
    _circle(ax, c, 1.45, METAL, "#8b8f94", 0.5, z + 0.09)
    _line(ax, F.pts([(1.6, 4.4), (3.6, 4.4)]), 0.1, "#8b8f94", z + 0.1, cap="butt")
    _line(ax, F.pts([(2.6, 3.4), (2.6, 5.4)]), 0.1, "#8b8f94", z + 0.1, cap="butt")
    # the 2 x 4 header, pins 1/2 at the top; odd pins in the left column
    hdr = [("RPWM", "LPWM"), ("R_EN", "L_EN"), ("R_IS", "L_IS"), ("VCC", "GND")]
    x_odd, x_even, y_top = 17.2, 18.2, 12.2
    _box(ax, F, x_odd - 0.5, y_top - 3.5, x_even + 0.5, y_top + 0.5, "#141416", z=z + 0.04)
    for k, (a, b) in enumerate(hdr):
        y = y_top - k
        for x, name in ((x_odd, a), (x_even, b)):
            _box(ax, F, x - 0.18, y - 0.18, x + 0.18, y + 0.18, "#d4af37", z=z + 0.05)
            out[name] = F(x, y)
        if labels and header_labels:
            _txt(ax, F, (x_odd - 0.85, y), f"{a} {b}", 0.42, SILK,
                 z + 0.05, ha="right")
    out["centre"] = F(W/2, W/2)
    return out


def buck_xl4015(ax, origin, angle=0.0, volts="7.0 V", labels=True, zorder=5.0):
    """The XL4015 buck converter module (54 x 23 mm, red board) from above: input
    terminal on the left, output terminal on the right, the toroid, two electrolytic
    capacitors and the blue voltage and current trimmers. ``origin`` is the lower left
    corner. Returns ``'IN+'``, ``'IN-'``, ``'OUT+'``, ``'OUT-'`` (wire entries) and
    ``'centre'``."""
    F = _Frame(origin, angle)
    W, H = 21.3, 9.1
    z = zorder
    _box(ax, F, 0, 0, W, H, PCB_RED, _dark(PCB_RED, 0.45), 0.9, z, r=0.4)
    for x, y in ((1.0, 1.0), (W - 1.0, H - 1.0)):
        _circle(ax, F(x, y), 0.6, "#2b0d0b", METAL, 0.6, z + 0.01)
    # electrolytic capacitors, input and output side
    for x, y in ((5.2, 2.7), (16.6, 6.4)):
        _circle(ax, F(x, y), 2.0, "#1f2024", "#0e0e10", 0.6, z + 0.03)
        _circle(ax, F(x, y), 1.5, METAL, "#8b8f94", 0.5, z + 0.04)
        _txt(ax, F, (x, y), "470", 0.55, "#4a4d52", z + 0.05)
    # toroid with copper winding
    t = F(11.4, 4.3)
    _circle(ax, t, 2.6, "#b87333", "#6e3f17", 0.7, z + 0.03)
    _circle(ax, t, 1.0, PCB_RED, "#6e3f17", 0.6, z + 0.04)
    for a in np.linspace(0, 2*np.pi, 22, endpoint=False):
        p0 = t + 1.05*np.array([np.cos(a + np.radians(F.angle)), np.sin(a + np.radians(F.angle))])
        p1 = t + 2.55*np.array([np.cos(a + np.radians(F.angle)), np.sin(a + np.radians(F.angle))])
        _line(ax, [p0, p1], 0.06, "#7c4a1e", z + 0.05, cap="butt")
    # XL4015 chip and the two trimmers
    _box(ax, F, 5.0, 5.6, 8.4, 8.3, CHIP, "#3a3b3f", 0.5, z + 0.03)
    _txt(ax, F, (6.7, 6.95), "XL4015", 0.42, "#8d9096", z + 0.04)
    for x in (13.4, 15.9):
        _box(ax, F, x - 0.85, 7.0, x + 0.85, 8.6, "#2f6fd6", "#173d7a", 0.5, z + 0.03)
        _circle(ax, F(x + 0.55, 7.8), 0.3, "#d9b54a", zorder=z + 0.04)
    # terminals: input at the left edge, output at the right edge
    ins = screw_terminal(ax, F(-1.2, 6.0), 2, pitch=1.97, angle=angle, color=TERM_BLUE,
                         depth=2.6, zorder=z + 0.1)
    outs = screw_terminal(ax, F(W + 1.2, 4.03), 2, pitch=1.97, angle=angle + 180.0,
                          color=TERM_BLUE, depth=2.6, zorder=z + 0.1)
    out = {"IN+": ins[0], "IN-": ins[1], "OUT+": outs[1], "OUT-": outs[0]}
    if labels:
        _txt(ax, F, (2.2, 6.0), "IN+", 0.5, SILK, z + 0.05, ha="left")
        _txt(ax, F, (2.2, 4.03), "IN−", 0.5, SILK, z + 0.05, ha="left")
        _txt(ax, F, (W - 2.2, 6.0), "OUT+", 0.5, SILK, z + 0.05, ha="right")
        _txt(ax, F, (W - 2.2, 4.03), "OUT−", 0.5, SILK, z + 0.05, ha="right")
        _txt(ax, F, (11.4, 0.75), f"XL4015 buck, {volts}", 0.55, SILK, z + 0.05)
    out["centre"] = F(W/2, H/2)
    return out


def servo(ax, origin, angle=0.0, label="DS3218", body="#c0392b", pitch=0.42, zorder=5.0):
    """A standard-size hobby servo (DS3218 class, 40 x 20 mm) seen from the side, output
    spline up, mounting flanges at both ends and the three-wire cable leaving the left
    end, its leads ``pitch`` apart. ``origin`` is the lower left corner of the case. Returns the cable ends
    ``'GND'`` (brown), ``'V+'`` (red), ``'SIG'`` (orange), the spline ``'horn'`` and
    ``'centre'``."""
    F = _Frame(origin, angle)
    W, H = 15.7, 15.9
    z = zorder
    _box(ax, F, 0, 0, W, 2.4, "#1d1e21", "#000000", 0.6, z, r=0.3)                # bottom
    _box(ax, F, 0, 2.4, W, 11.0, body, _dark(body, 0.4), 0.7, z + 0.01)          # case
    _box(ax, F, -2.8, 10.2, W + 2.8, 11.4, "#1d1e21", "#000000", 0.6, z + 0.02, r=0.25)
    for x in (-1.8, -0.6, W + 0.6, W + 1.8):
        _circle(ax, F(x, 10.8), 0.32, "#ffffff", zorder=z + 0.03)
    _box(ax, F, 0.3, 11.4, W - 0.3, 14.0, "#1d1e21", "#000000", 0.6, z + 0.02, r=0.5)
    _box(ax, F, 2.4, 14.0, 6.6, 14.8, "#1d1e21", "#000000", 0.6, z + 0.02, r=0.3)
    _box(ax, F, 3.8, 14.8, 5.2, 16.1, "#d6b25a", "#8a6d1e", 0.6, z + 0.03, r=0.15)  # spline
    _txt(ax, F, (W/2, 7.6), label, 1.15, "#ffffff", z + 0.04)
    _txt(ax, F, (W/2, 4.9), "SERVO", 0.75, "#ffffff", z + 0.04, weight="normal")
    # the cable leaves the left end of the case
    out = {}
    for k, (name, col) in enumerate((("SIG", "orange"), ("V+", "red"), ("GND", "brown"))):
        y = 6.4 - k*pitch
        p0 = F(0.0, y)
        _line(ax, [p0, F(-2.4, y)], SIGNAL, WIRE_COLORS[col], z - 0.01,
              edge=_dark(WIRE_COLORS[col], 0.35), cap="butt")
        out[name] = F(-2.4, y)
    _box(ax, F, -0.6, 6.4 - 2*pitch - 0.6, 0.3, 7.0, "#1d1e21", z=z + 0.02, r=0.15)              # grommet
    out["horn"] = F(4.5, 16.1)
    out["centre"] = F(W/2, H/2)
    return out


def dc_motor(ax, origin, angle=0.0, label="775, 12 V", scale=1.0, plus_up=True, zorder=5.0):
    """A 775 brushed DC motor (42 mm diameter, 66 mm can) from the side, shaft to the
    left and the two terminal tabs on the rear cap to the right; the + tab, marked
    red, is the upper one unless ``plus_up=False``. ``origin`` is the centre of the rear cap. Returns ``'+'`` and ``'-'`` (the tab
    ends) and ``'shaft'``."""
    s = scale
    F = _ScaledFrame(origin, angle, s)
    z = zorder
    R, L = 8.27, 26.0
    _box(ax, F, -L, -R, -1.2, R, METAL, "#808489", 0.8, z, r=0.8)                  # can
    for y in (R - 1.6, -R + 1.0):                                                   # shading
        _box(ax, F, -L + 0.6, y, -1.8, y + 0.6, "#e4e6e9", z=z + 0.01)
    _box(ax, F, -L*0.62, -R, -L*0.25, R, "#9a9da2", "#6d7176", 0.6, z + 0.02)      # band
    for x in (-L + 3.0, -6.0):                                                      # vents
        _box(ax, F, x - 0.9, -3.0, x + 0.9, 3.0, "#3b3d41", z=z + 0.02, r=0.5)
    _box(ax, F, -1.2, -R + 0.8, 0.6, R - 0.8, "#f0f0ee", "#9ea2a6", 0.6, z + 0.01)  # rear cap
    _box(ax, F, -L - 1.2, -2.0, -L, 2.0, "#b4b7bb", "#7d8187", 0.6, z + 0.01)       # boss
    _box(ax, F, -L - 6.0, -0.98, -L - 1.2, 0.98, "#d7d9dc", "#7d8187", 0.6, z + 0.01)
    _txt(ax, F, (-L*0.435, 0), label, 0.95*s, "#2b2d31", z + 0.03, weight="normal")
    out = {}
    sp = 1 if plus_up else -1
    for name, y, col in (("+", 3.2*sp, "#d62828"), ("-", -3.2*sp, "#9a9da2")):
        _box(ax, F, 0.6, y - 0.7, 3.0, y + 0.7, "#c9a54a", "#8a6d1e", 0.6, z + 0.03)
        _circle(ax, F(1.9, y), 0.32, "#ffffff", zorder=z + 0.04)
        _circle(ax, F(-0.3, y), 0.45, col, zorder=z + 0.04)
        out[name] = F(3.0, y)
    out["shaft"] = F(-L - 6.0, 0)
    return out


def lipo_pack(ax, origin, angle=0.0, label="3S LiPo, 11.1 V", w=26.0, h=9.0, plus_up=True,
              zorder=5.0):
    """A LiPo pack as a wrapped block, its power leads leaving the left end. ``origin``
    is the lower left corner; the + lead is the upper one unless ``plus_up=False``.
    Returns ``'+'`` and ``'-'`` (the lead ends at the pack) and ``'centre'``."""
    F = _Frame(origin, angle)
    z = zorder
    _box(ax, F, 0, 0, w, h, "#1f3a5f", "#0f1d30", 0.8, z, r=0.6)
    _box(ax, F, 0.6, h - 1.6, w - 0.6, h - 0.9, "#2f5486", z=z + 0.01, r=0.3)
    _txt(ax, F, (w/2, h/2), label, 1.0, "#ffffff", z + 0.02)
    _box(ax, F, -0.4, h/2 - 1.6, 0.4, h/2 + 1.6, "#111111", z=z + 0.02, r=0.2)
    sp = 0.8 if plus_up else -0.8
    return {"+": F(-0.4, h/2 + sp), "-": F(-0.4, h/2 - sp), "centre": F(w/2, h/2)}


def xt60(ax, origin, angle=0.0, mated=True, zorder=6.0):
    """An XT60 plug and socket, mated, the pack side towards -x of the frame. ``origin``
    is the centre of the joint. Returns ``'+in'``, ``'-in'`` (pack side) and ``'+out'``,
    ``'-out'`` (car side); + is the bevelled corner's side, here +y."""
    F = _Frame(origin, angle)
    z = zorder
    Y = "#f2c014"
    for sgn in (-1, 1) if mated else (-1,):
        x0, x1 = (-4.2, -0.05) if sgn < 0 else (0.05, 4.2)
        pts = [(x0, -1.6), (x1, -1.6), (x1, 1.6), (x0 + (0.0 if sgn > 0 else 0.6), 1.6),
               (x0, 1.0 if sgn < 0 else 1.6)]
        _poly(ax, F.pts(pts), Y, _dark(Y, 0.45), 0.7, z + (0.01 if sgn > 0 else 0))
        for y in (-0.85, 0.85):
            _box(ax, F, x0 + 0.6 if sgn < 0 else x1 - 1.4, y - 0.35,
                 x0 + 1.4 if sgn < 0 else x1 - 0.6, y + 0.35, _dark(Y, 0.25), z=z + 0.02)
    _txt(ax, F, (-2.2, 0.0), "XT60", 0.55, "#5a4600", z + 0.03, weight="bold")
    return {"+in": F(-4.2, 0.85), "-in": F(-4.2, -0.85), "+out": F(4.2, 0.85),
            "-out": F(4.2, -0.85)}


def blade_fuse(ax, centre, angle=0.0, amps=20, label=True, zorder=6.0):
    """An inline blade-fuse holder with an ATO fuse, wire in at -x and out at +x of the
    frame. The fuse has the colour of its rating (20 A yellow, 15 A blue, 10 A red,
    25 A clear, 30 A green). Returns ``'in'`` and ``'out'``."""
    F = _Frame(centre, angle)
    z = zorder
    col = {5: "#e8b28c", 7.5: "#8d5524", 10: "#d62828", 15: "#1e88e5", 20: "#f2c014",
           25: "#e8e8e8", 30: "#43a047"}.get(amps, "#f2c014")
    _box(ax, F, -2.4, -1.25, 2.4, 1.25, "#202124", "#000000", 0.6, z, r=0.5)
    _box(ax, F, -1.55, -0.95, 1.55, 0.95, col, _dark(col, 0.45), 0.6, z + 0.01, r=0.2)
    _box(ax, F, -0.45, -0.95, 0.45, 0.95, _light(col, 0.35), z=z + 0.02)
    _txt(ax, F, (0, 0), f"{amps}", 0.8, "#202124", z + 0.03)
    if label:
        _txt(ax, F, (0, 1.85), f"fuse {amps} A", 0.62, "#333333", z + 0.03, weight="normal")
    return {"in": F(-2.4, 0), "out": F(2.4, 0)}


def rocker_switch(ax, centre, angle=0.0, on=True, label="main switch", zorder=6.0):
    """A panel rocker switch from above, two terminals: in at -x and out at +x of the
    frame. Returns ``'in'`` and ``'out'``."""
    F = _Frame(centre, angle)
    z = zorder
    _box(ax, F, -2.2, -1.5, 2.2, 1.5, "#1c1c1e", "#000000", 0.6, z, r=0.3)
    _box(ax, F, -1.7, -1.05, 1.7, 1.05, "#36373b", z=z + 0.01, r=0.2)
    x0, x1 = (0.0, 1.7) if on else (-1.7, 0.0)
    _box(ax, F, x0, -1.05, x1, 1.05, "#55575c", z=z + 0.02, r=0.2)
    _txt(ax, F, (-0.85, 0), "I", 0.8, "#ffffff", z + 0.03)
    _txt(ax, F, (0.85, 0), "O", 0.7, "#ffffff", z + 0.03)
    if label:
        _txt(ax, F, (0, 2.1), label, 0.62, "#333333", z + 0.03, weight="normal")
    return {"in": F(-2.2, 0), "out": F(2.2, 0)}


# --- wires ----------------------------------------------------------------------

def route(ax, pts, color="red", width=SIGNAL, radius=0.9, casing=0.32, ends=True,
          zorder=8.0):
    """An orthogonal wire through ``pts`` with rounded corners of ``radius`` units.

    A white casing ``casing`` units wide on each side shows the wire passing over
    anything drawn before it; ``ends`` puts a solder dot on both ends. Returns the
    sampled polyline.
    """
    P = [_xy(p) for p in pts]
    out = [P[0]]
    for a, b, c in zip(P[:-2], P[1:-1], P[2:]):
        u, v = b - a, c - b
        la, lb = np.linalg.norm(u), np.linalg.norm(v)
        if la < 1e-9 or lb < 1e-9:
            continue
        u, v = u/la, v/lb
        r = min(radius, la/2, lb/2)
        if abs(u[0]*v[1] - u[1]*v[0]) < 1e-9:
            out.append(b)
            continue
        p0, p1 = b - r*u, b + r*v
        t = np.linspace(0, 1, 10)[:, None]
        out.extend((1 - t)**2*p0 + 2*(1 - t)*t*b + t**2*p1)
    out.append(P[-1])
    pts = np.array(out)
    col = WIRE_COLORS.get(color, color)
    if casing:
        # the casing stops short of the ends, so it does not cut into the part a wire
        # is soldered to
        seg = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        trim = min(1.0, seg[-1]/3)
        keep = (seg >= trim) & (seg <= seg[-1] - trim)
        if keep.sum() >= 2:
            _line(ax, pts[keep], width + 2*casing, "white", zorder - 0.02, cap="butt")
    _line(ax, pts, width, col, zorder, edge=_dark(col, 0.35))
    if ends:
        for p in (P[0], P[-1]):
            joint(ax, p, color, width, zorder)
    return pts


def joint(ax, p, color="black", width=SIGNAL, zorder=8.0):
    """A soldered junction or end: a dot a little wider than the wire."""
    col = WIRE_COLORS.get(color, color)
    _circle(ax, p, 0.75*width + 0.12, _dark(col, 0.2), zorder=zorder + 0.03)


def tag(ax, p, text, color="black", size=0.8, ha="left", va="center", dx=0.6, dy=0.0,
        zorder=9.0):
    """A short text label for a wire or a terminal, in the wire's colour, with a white
    outline so it reads across other wires."""
    col = WIRE_COLORS.get(color, color)
    if col.lower() in ("#fdd835", "#f4f4f4"):
        col = _dark(col, 0.35)
    p = _xy(p) + np.array([dx, dy])
    _text(ax, p, text, size, col, ha=ha, va=va, zorder=zorder, halo=True, weight="bold")


def capacitor(ax, p1, p2, kind="electrolytic", zorder=6.0):
    """A capacitor soldered between ``p1`` and ``p2``, its legs ending there.

    ``kind='electrolytic'`` draws a can lying along p1 -> p2 with the light stripe and
    its minus signs on the ``p2`` side, so ``p2`` is the negative terminal (ground).
    ``kind='ceramic'`` draws a small orange disc, which has no polarity. Returns the
    page position of the body centre as ``'centre'``."""
    p1, p2 = _xy(p1), _xy(p2)
    u = (p2 - p1)/np.linalg.norm(p2 - p1)
    c = (p1 + p2)/2
    F = _Frame(c, np.degrees(np.arctan2(u[1], u[0])))
    z = zorder
    half = 1.7 if kind == "electrolytic" else 0.75
    for end, s in ((p1, -half), (p2, half)):
        _line(ax, [F(s, 0), end], 0.2, LEG, z, edge=LEG_EDGE, cap="butt")
    if kind == "electrolytic":
        can = "#1f3f8f"
        _box(ax, F, -half, -1.05, half, 1.05, can, _dark(can, 0.45), 0.7, z + 0.1, r=0.35)
        _box(ax, F, half - 0.75, -1.05, half - 0.1, 1.05, "#c9d3e6", z=z + 0.11)
        for y in (-0.5, 0.5):
            _txt(ax, F, (half - 0.42, y), "−", 0.55, can, z + 0.12, rot=90.0)
        _box(ax, F, -half + 0.35, -1.05, -half + 0.6, 1.05, _light(can, 0.25), z=z + 0.11)
    else:
        disc = "#d9962b"
        _circle(ax, c, 0.75, disc, _dark(disc, 0.4), 0.6, z + 0.1)
        _txt(ax, F, (0, 0), "104", 0.38, _dark(disc, 0.55), z + 0.11, weight="normal")
    return {"centre": c}


# --- close-ups of solder joints ---------------------------------------------------

def perfboard(ax, origin, cols, rows, pitch=1.0, margin=0.6, zorder=2.0):
    """A patch of perfboard seen from the copper side: a tinned ring around every hole,
    ``cols`` x ``rows`` of them, ``pitch`` units apart (one unit, 2.54 mm, as sold).

    ``origin`` is the centre of the hole in column 0, row 0. Returns a dict
    ``(col, row) -> page position`` of the hole centres."""
    o = _xy(origin)
    w, h = (cols - 1)*pitch, (rows - 1)*pitch
    _poly(ax, _round_rect_pts(o[0] - margin, o[1] - margin, w + 2*margin, h + 2*margin,
                              0.15), PERF_GREEN, _dark(PERF_GREEN, 0.3), 0.6, zorder)
    pads = {}
    for i in range(cols):
        for j in range(rows):
            c = o + np.array([i*pitch, j*pitch])
            _circle(ax, c, 0.36*pitch, _light(SOLDER, 0.25), _dark(SOLDER, 0.35), 0.5,
                    zorder + 0.1)
            _circle(ax, c, 0.2*pitch, "#3a2f24", zorder=zorder + 0.2)
            pads[(i, j)] = c
    return pads


def solder_joint(ax, p, r=0.4, pin=0.25, zorder=8.0):
    """A finished through-hole joint seen from above: a cone of solder ``r`` units in
    radius around the cut end of a square pin ``pin`` units wide (0.64 mm, a header
    pin, is 0.25). Draw it after a wire that ends in it, so the solder covers the
    wire's end."""
    c = _xy(p)
    _circle(ax, c, r, SOLDER, _dark(SOLDER, 0.45), 0.7, zorder)
    _circle(ax, c, 0.72*r, _light(SOLDER, 0.3), zorder=zorder + 0.01)
    _circle(ax, c + np.array([-0.3, 0.3])*r, 0.18*r, "white", zorder=zorder + 0.02,
            alpha=0.85)
    a = pin/2
    _poly(ax, c + np.array([(-a, -a), (a, -a), (a, a), (-a, a)]), "#9ea2a8",
          _dark(SOLDER, 0.5), 0.5, zorder + 0.03)


def _polyline_at(P, s):
    """Point and unit tangent at arc length ``s`` along the polyline ``P``."""
    seg = np.diff(P, axis=0)
    L = np.linalg.norm(seg, axis=1)
    cum = np.r_[0.0, np.cumsum(L)]
    k = int(np.clip(np.searchsorted(cum, s, side="right") - 1, 0, len(L) - 1))
    t = seg[k]/L[k]
    return P[k] + (s - cum[k])*t, t


def _polyline_cut(P, s0, s1):
    """The part of the polyline ``P`` between arc lengths ``s0`` and ``s1``."""
    L = np.linalg.norm(np.diff(P, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(L)]
    inner = [P[k] for k in range(len(P)) if s0 < cum[k] < s1]
    return np.array([_polyline_at(P, s0)[0], *inner, _polyline_at(P, s1)[0]])


def _offset(P, h):
    """The polyline ``P`` moved ``h`` to its left, joined at the mean normals."""
    t = np.diff(P, axis=0)
    t /= np.linalg.norm(t, axis=1)[:, None]
    n = np.c_[-t[:, 1], t[:, 0]]
    nv = np.r_[n[:1], n[:-1] + n[1:], n[-1:]]
    nv /= np.linalg.norm(nv, axis=1)[:, None]
    return P + h*nv


def stranded_wire(ax, tip, angle, bare, length=6.0, color="red", d=0.6, core=0.26,
                  tinned=True, loose=(), bends=(), zorder=7.0):
    """A stranded, insulated wire seen from above, ending at ``tip``.

    The wire leaves ``tip`` in the direction ``angle`` (degrees); the first ``bare``
    units are stripped conductor ``core`` wide, then ``length`` units of insulation
    ``d`` wide follow (AWG 22 in silicone: core 0.25, d 0.6). ``bends`` is a list of
    ``(s, angle)``: at ``s`` units from the tip the wire turns to the new direction, so
    a bare end bent over to its neighbour can be drawn. ``tinned=True`` draws the
    conductor coated with solder, ``tinned=False`` bare twisted copper strands.
    ``loose`` is a list of loose strands, each four page points of a cubic Bezier
    curve that starts on the conductor. Returns the page positions ``'tip'`` and
    ``'insulation'`` (where the insulation ends)."""
    col = WIRE_COLORS.get(color, color)
    z = zorder
    total = bare + length
    P, a, s = [_xy(tip)], angle, 0.0
    for sb, ab in [*sorted(bends), (total, None)]:
        r = np.radians(a)
        P.append(P[-1] + (sb - s)*np.array([np.cos(r), np.sin(r)]))
        s, a = sb, (a if ab is None else ab)
    P = np.array(P)
    ins = _polyline_cut(P, bare, total)
    _line(ax, ins, d, col, z, edge=_dark(col, 0.4), cap="butt")
    _line(ax, _offset(_polyline_cut(P, bare + 0.06, total), d*0.21), d*0.18,
          _light(col, 0.35), z + 0.01, cap="butt")
    cond = _polyline_cut(P, 0.0, bare + 0.04)
    if tinned:
        _line(ax, cond, core, SOLDER, z - 0.01, edge=_dark(SOLDER, 0.45))
        _line(ax, _offset(_polyline_cut(P, 0.06, bare), core*0.19), core*0.22,
              _light(SOLDER, 0.5), z - 0.005, cap="butt")
    else:
        _line(ax, cond, core, COPPER, z - 0.01, edge=_dark(COPPER, 0.4), cap="butt")
        for x in np.arange(0.06, bare, 0.14):       # the lay of the twisted strands
            q, t = _polyline_at(P, x)
            n = np.array([-t[1], t[0]])
            _line(ax, [q - n*core/2, q + 0.1*t + n*core/2], 0.02, _dark(COPPER, 0.45),
                  z - 0.005, cap="butt")
    for q in loose:
        pts = _bezier(*[_xy(v) for v in q])
        _line(ax, pts, 0.045, COPPER, z + 0.02, edge=_dark(COPPER, 0.5))
    return {"tip": P[0], "insulation": _polyline_at(P, bare)[0]}
