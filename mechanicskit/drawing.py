r"""Technical drawings to ISO: sheets, lines, views, sections, dimensions and symbols.

A drawing is made on paper, so everything here works in paper millimetres. The
canvas is sized so that one data unit is one millimetre on the printed sheet, and
the ISO line widths, arrow lengths and lettering heights come out at their true
size. A part drawn at a scale other than 1:1 goes through a ``View``, which maps
model millimetres to paper millimetres once.

    from mechanicskit import drawing as dw

    fig, ax = dw.sheet('A3', title={'Title': 'Motor bracket', 'Identification number': 'MB-001'},
                       scale='1:1')
    v = dw.View(ax, origin=(120, 180), scale=1)          # model (0, 0) at paper (120, 180)
    dw.line(ax, v([(0, 0), (60, 0), (60, 40), (0, 40), (0, 0)]))
    dw.dim(ax, v((0, 0)), v((60, 0)), offset=-10)
    dw.save(fig, 'bracket.svg')

Views of a 3D part come from the solid itself (``ortho_views``), with hidden-line
removal by OpenCascade, so the front, top and side views agree by construction.

Line types follow ISO 128-2, dimensions ISO 129-1, the sheet ISO 5457, the title
block ISO 7200, projection symbols ISO 5456-2, hatching ISO 128-50, surface texture
ISO 21920-1, geometrical tolerances ISO 1101 and ISO 5459, threads ISO 6410, item
references ISO 6433 and parts lists ISO 7573. Proportions that the standards give
in terms of the line width ``d`` or the lettering height ``h`` are module constants,
so a house style is one assignment away.
"""

from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Circle, PathPatch, Polygon, Rectangle
from matplotlib.path import Path as MPath

__all__ = [
    "WIDE", "NARROW", "H", "LINES", "SIZES", "DECIMAL",
    "canvas", "sheet", "frame", "title_block", "revision_table", "save",
    "View", "line", "circle", "on_circle", "arc", "text", "fmt",
    "centre_line", "centre_mark", "hatch", "break_line",
    "dim", "dim_chain", "dim_baseline", "dim_diameter", "dim_radius", "dim_angle", "leader",
    "cutting_plane", "view_label", "detail_circle",
    "projection_symbol", "surface_texture", "feature_frame", "datum", "balloon", "parts_list",
    "thread_side", "thread_end",
    "ortho_views", "draw_view", "section_view", "half_section_view", "layout", "dim_ordinate",
    "revolved",
]

# ---------------------------------------------------------------- house style
WIDE = 0.5            # mm, line group 0.5 of ISO 128-2: visible outlines
NARROW = 0.25         # mm, half of WIDE: dimension, extension, hatching, hidden, centre lines
FRAME = 0.7           # mm, the drawing frame and the centring marks (ISO 5457)
H = 3.5               # mm, lettering height of dimensions and notes (ISO 3098, ISO 129-1)
FONT = "DejaVu Sans"  # an ISO 3098 type B font such as osifont is used when installed
DECIMAL = "."         # ISO 80000-1 allows the point or the comma; Swedish drawings use ','

ARROW_LEN = 3.0       # mm, closed filled arrowhead (ISO 129-1: about 10 d)
ARROW_ANGLE = 15.0    # degrees, included angle of the arrowhead (ISO 129-1)
EXT_OVER = 2.0        # mm, extension line beyond the dimension line (ISO 129-1: about 8 d)
EXT_GAP = 0.0         # mm, gap between the feature and its extension line (ISO allows ~8 d)
TEXT_GAP = 0.8        # mm, between the dimension line and its value
TED_PAD = 0.6         # mm, between a theoretically exact value and its frame
TED_GAP = 0.4         # mm, extra space between that frame and the dimension line
DIM_FIRST = 12.0      # mm, outline to the first dimension line (Lundkvist 21.2, h = 3.5)
DIM_STEP = 10.0       # mm, between parallel dimension lines (same source)
TERMINATOR = "filled" # one kind per drawing: filled, closed, open, oblique, dot (ISO 129-1)
ORIGIN_D = 3.0        # mm, the origin circle of simplified baseline dimensioning
CENTRE_OVER = 3.0     # mm, centre lines run past the outline
HATCH_SPACING = 2.5   # mm, ISO 128-50: in proportion to the hatched area, at least 0.7 mm
HATCH_ANGLE = 45.0    # degrees

# ISO 128-2 line types. Dash patterns are in multiples of the line width d, which is
# how matplotlib scales them: dash 12d, long dash 24d, gap 3d, dot 0.5d.
LINES = {
    "visible": dict(lw=WIDE, dashes=None),                       # 01.2 continuous wide
    "thin": dict(lw=NARROW, dashes=None),                        # 01.1 continuous narrow
    "hidden": dict(lw=NARROW, dashes=(12, 3)),                   # 02.1 dashed narrow
    "centre": dict(lw=NARROW, dashes=(24, 3, 0.5, 3)),           # 04.1 long-dash dotted narrow
    "cutting": dict(lw=NARROW, dashes=(24, 3, 0.5, 3)),          # 04.1, with 04.2 wide ends
    "cutting_end": dict(lw=WIDE, dashes=None),                   # 04.2 the wide ends
    "phantom": dict(lw=NARROW, dashes=(24, 3, 0.5, 3, 0.5, 3)),  # 05.1 long-dash double-dotted
    "frame": dict(lw=FRAME, dashes=None),
}

# Trimmed sheet sizes (ISO 216, landscape) and grid-reference fields along the long and
# short side (ISO 5457).
SIZES = {"A0": (1189, 841, 24, 16), "A1": (841, 594, 16, 12), "A2": (594, 420, 12, 8),
         "A3": (420, 297, 8, 6), "A4": (297, 210, 6, 4)}

PT = 72/25.4          # points per millimetre


def _font():
    from matplotlib import font_manager
    for name in ("osifont", "ISOCPEUR", FONT):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except ValueError:
            continue
    return "DejaVu Sans"


def _xy(p):
    return np.asarray(p, float).reshape(-1)[:2]


def _pts(points):
    return np.atleast_2d(np.asarray(points, float))[:, :2]


def _unit(v):
    v = np.asarray(v, float)
    return v/np.linalg.norm(v)


def _perp(v):
    return np.array([-v[1], v[0]])


def _rot(v, deg):
    t = np.radians(deg)
    c, s = np.cos(t), np.sin(t)
    return np.array([c*v[0] - s*v[1], s*v[0] + c*v[1]])


# --------------------------------------------------------------------- canvas
def canvas(width, height, x0=0.0, y0=0.0):
    """A figure where one data unit is one millimetre of paper, ``width`` by ``height`` mm.

    Line widths in this module are in millimetres and convert to points through the
    figure size, so the canvas must keep its size: save with ``save``, which does not
    crop to the drawn content unless asked.
    """
    fig = plt.figure(figsize=(width/25.4, height/25.4))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(x0, x0 + width)
    ax.set_ylim(y0, y0 + height)
    ax.set_aspect("equal")
    ax.axis("off")
    ax._dw_font = _font()
    return fig, ax


def save(fig, path, tight=False, pad=2.0):
    """Save the drawing as SVG (or any format matplotlib knows) at its true size.

    ``tight=True`` crops to the drawn content plus ``pad`` mm, for a book figure of one
    view or one symbol; the scale stays one to one.
    """
    for ax in fig.axes:                  # nothing is clipped at the canvas edge but hatching
        for a in ax.get_children():
            if a.get_clip_path() is None:
                a.set_clip_on(False)
    kw = dict(bbox_inches=_content_bbox(fig, pad), pad_inches=0) if tight else {}
    fig.savefig(path, facecolor="white", **kw)


def _content_bbox(fig, pad):
    """The drawn content in inches: lines, patches, texts and hatching (by its clip
    patch), without the empty axes, so a generous canvas crops to the drawing."""
    from matplotlib.text import Text
    from matplotlib.transforms import Bbox
    r = fig.canvas.get_renderer()
    boxes = []
    for ax in fig.axes:
        for a in ax.get_children():
            if not a.get_visible() or a is ax.patch or a in ax.spines.values():
                continue
            if a in (ax.xaxis, ax.yaxis) or (isinstance(a, Text) and not a.get_text()):
                continue
            cp = a.get_clip_path()
            bb = (cp.get_fully_transformed_path().get_extents() if cp is not None
                  else a.get_window_extent(r))
            if bb.width > 0 or bb.height > 0:
                boxes.append(bb)
    bb = Bbox.union(boxes).transformed(fig.dpi_scale_trans.inverted())
    return bb.expanded(1, 1).padded(pad/25.4)


# ---------------------------------------------------------------------- lines
def line(ax, points, kind="visible", color="black", zorder=3, closed=False, **kw):
    """A polyline in one of the ISO 128-2 line types of ``LINES``."""
    P = _pts(points)
    if closed:
        P = np.vstack([P, P[:1]])
    style = LINES[kind]
    (ln,) = ax.plot(P[:, 0], P[:, 1], color=color, lw=style["lw"]*PT, zorder=zorder,
                    solid_capstyle="round", solid_joinstyle="round", dash_capstyle="butt", **kw)
    if style["dashes"]:
        ln.set_dashes(style["dashes"])
    return ln


def arc(ax, centre, r, a0, a1, kind="visible", n=None, **kw):
    """An arc from ``a0`` to ``a1`` degrees, anticlockwise."""
    n = n or max(16, int(abs(a1 - a0)/3))
    t = np.radians(np.linspace(a0, a1, n))
    c = _xy(centre)
    return line(ax, np.c_[c[0] + r*np.cos(t), c[1] + r*np.sin(t)], kind, **kw)


def circle(ax, centre, r, kind="visible", **kw):
    return arc(ax, centre, r, 0, 360, kind, n=120, **kw)


def on_circle(centre, r, deg):
    """The point at ``deg`` degrees on a circle: where a leader or a datum meets a hole."""
    return _xy(centre) + r*np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])


def fmt(value, decimals=None):
    """A dimension value: no trailing zeros, the house decimal sign, a true minus sign."""
    if isinstance(value, str):
        return value
    s = f"{value:.{decimals}f}" if decimals is not None else f"{value:.3f}".rstrip("0").rstrip(".")
    if s in ("-0", ""):
        s = "0"
    return s.replace(".", DECIMAL).replace("-", "−")


def text(ax, xy, s, h=H, angle=0.0, ha="center", va="baseline", zorder=6, **kw):
    """Lettering of height ``h`` mm (the capital height, as ISO 3098 measures it)."""
    # matplotlib sizes a font by its em; capitals of a sans font are about 0.72 em
    return ax.text(*_xy(xy), s, fontsize=h/0.72*PT, rotation=angle, rotation_mode="anchor",
                   ha=ha, va=va, family=getattr(ax, "_dw_font", FONT), zorder=zorder, **kw)


# ---------------------------------------------------------------- the sheet
def frame(ax, size="A3", portrait=False, title_width=0.0):
    """The ISO 5457 sheet: trimmed edge, drawing frame, grid reference and centring marks.

    The frame sits 20 mm from the left edge (the filing margin) and 10 mm from the
    others. The grid-reference fields run between the frame and a narrow line 5 mm
    outside it, numbered from the left and lettered from the top, counted from the
    centring marks so that the marks fall on field boundaries.
    ``title_width`` is the width of the title block in the lower right corner; where it
    covers the bottom centring mark (A4 portrait), the mark stops at the frame line so it
    does not run through the block.
    Returns the frame as (x0, y0, x1, y1).
    """
    W, Hh, nl, ns = SIZES[size]
    if portrait:
        W, Hh, nl, ns = Hh, W, ns, nl
    x0, y0, x1, y1 = 20.0, 10.0, W - 10.0, Hh - 10.0
    gx0, gy0, gx1, gy1 = x0 - 5, y0 - 5, x1 + 5, y1 + 5
    line(ax, [(0, 0), (W, 0), (W, Hh), (0, Hh)], "thin", closed=True, color="0.6")
    line(ax, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], "frame", closed=True)
    line(ax, [(gx0, gy0), (gx1, gy0), (gx1, gy1), (gx0, gy1)], "thin", closed=True)
    xm, ym = (x0 + x1)/2, (y0 + y1)/2
    # fields of equal length, symmetric about the centring marks
    xs = np.linspace(x0, x1, nl + 1)
    ys = np.linspace(y0, y1, ns + 1)
    for x in xs[1:-1]:
        line(ax, [(x, gy0), (x, y0)], "thin"); line(ax, [(x, y1), (x, gy1)], "thin")
    for y in ys[1:-1]:
        line(ax, [(gx0, y), (x0, y)], "thin"); line(ax, [(x1, y), (gx1, y)], "thin")
    for i in range(nl):
        xc = (xs[i] + xs[i + 1])/2
        for yc in ((y0 + gy0)/2, (y1 + gy1)/2):
            text(ax, (xc, yc), str(i + 1), h=2.5, va="center")
    letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"          # I and O are left out (ISO 5457)
    for j in range(ns):
        yc = (ys[ns - j] + ys[ns - j - 1])/2
        for xc in ((x0 + gx0)/2, (x1 + gx1)/2):
            text(ax, (xc, yc), letters[j], h=2.5, va="center")
    # centring marks: from the trimmed edge 5 mm into the frame
    bottom = y0 if x1 - title_width < xm else y0 + 5
    for p, q in (((xm, 0), (xm, bottom)), ((xm, Hh), (xm, y1 - 5)),
                 ((0, ym), (x0 + 5, ym)), ((W, ym), (x1 - 5, ym))):
        line(ax, [p, q], "frame")
    return x0, y0, x1, y1


TITLE_FIELDS = [
    # (key, x, y, w, h) in mm from the block's lower left corner; names from ISO 7200
    ("Legal owner", 0, 0, 60, 20),
    ("Title", 60, 0, 70, 10),
    ("Identification number", 130, 0, 50, 10),
    ("Document type", 60, 10, 40, 10),
    ("Document status", 100, 10, 30, 10),
    ("Revision", 130, 10, 15, 10),
    ("Date of issue", 145, 10, 35, 10),
    ("Technical reference", 0, 20, 30, 10),
    ("Created by", 30, 20, 30, 10),
    ("Approved by", 60, 20, 30, 10),
    ("Scale", 90, 20, 20, 10),
    ("Sheet", 110, 20, 20, 10),
    ("Projection", 130, 20, 50, 20),
    ("Material", 0, 30, 60, 10),
    ("General tolerances", 60, 30, 50, 10),
    ("Mass", 110, 30, 20, 10),
]


def title_block(ax, corner, fields=None, width=180.0):
    """An ISO 7200 title block, 180 mm wide, with its lower right corner at ``corner``.

    ``fields`` maps a field name of ``TITLE_FIELDS`` to its content. Every field
    carries its name in small lettering in the top left corner; the projection field
    holds the projection-method symbol (``fields['Projection'] = 'first'`` or
    ``'third'``, default first). Material, general tolerances and mass are not ISO 7200
    fields but almost every company block carries them.
    """
    fields = dict(fields or {})
    s = width/180.0
    x0, y0 = _xy(corner) - (width, 0)
    for key, x, y, w, h in TITLE_FIELDS:
        X, Y, Wd, Hd = x0 + s*x, y0 + s*y, s*w, s*h
        ax.add_patch(Rectangle((X, Y), Wd, Hd, fill=False, lw=NARROW*PT, ec="black", zorder=3))
        text(ax, (X + 1, Y + Hd - 1), key, h=1.8, ha="left", va="top", color="0.25")
        val = fields.get(key)
        if key == "Projection":
            projection_symbol(ax, (X + Wd/2, Y + Hd/2 - 1.5), val or "first", h=2.5)
        elif val:
            h = 5.0 if key in ("Title", "Identification number") else H
            h = min(h, (Wd - 3)/(0.62*len(str(val))))         # shrink to fit the field
            text(ax, (X + 1.5, Y + 1.8), str(val), h=h, ha="left")
    ax.add_patch(Rectangle((x0, y0), width, 40*s, fill=False, lw=FRAME*PT, ec="black", zorder=4))
    return x0, y0, x0 + width, y0 + 40*s


def revision_table(ax, corner, rows, widths=(15, 105, 30, 30)):
    """A revision table growing upwards from ``corner`` (its lower right corner).

    ``rows`` are (revision, description, date, approved), oldest first.
    """
    heads = ("Rev.", "Description", "Date", "Approved")
    W = sum(widths)
    x0, y0 = _xy(corner) - (W, 0)
    for i, row in enumerate(list(rows) + [heads]):
        y = y0 + 7*i
        x = x0
        for w, cell in zip(widths, row):
            ax.add_patch(Rectangle((x, y), w, 7, fill=False, lw=NARROW*PT, ec="black"))
            text(ax, (x + 1.5, y + 2), str(cell), h=2.5, ha="left")
            x += w
    return x0, y0, x0 + W, y0 + 7*(len(rows) + 1)


def sheet(size="A3", portrait=False, title=None, scale="1:1", projection="first"):
    """A drawing sheet ready to draw on: canvas, frame and title block.

    ``title`` fills the title block (see ``title_block``); ``scale`` and ``projection``
    go into their fields unless ``title`` sets them. Returns (fig, ax); the frame is
    ``ax.frame_mm`` = (x0, y0, x1, y1).
    """
    W, Hh = SIZES[size][:2]
    if portrait:
        W, Hh = Hh, W
    fig, ax = canvas(W, Hh)
    ax.frame_mm = frame(ax, size, portrait, title_width=180.0)
    f = {"Scale": scale, "Projection": projection, "Sheet": "1/1"}
    f.update(title or {})
    title_block(ax, (ax.frame_mm[2], ax.frame_mm[1]), f)
    return fig, ax


class View:
    """Model millimetres to paper millimetres: ``paper = origin + scale*model``.

    ``View(ax, origin, scale)(p)`` maps one point or an array of points; ``v.s`` is the
    scale, used to turn model lengths into paper lengths for radii and spacings.
    """

    def __init__(self, ax, origin, scale=1.0):
        self.ax, self.o, self.s = ax, _xy(origin), float(scale)

    def __call__(self, p):
        p = np.asarray(p, float)
        return self.o + self.s*p[..., :2]


# ------------------------------------------------------------ view elements
def centre_line(ax, p0, p1, over=CENTRE_OVER):
    """A centre line (04.1) from p0 to p1, extended ``over`` mm past both ends.

    The dash pattern is shifted so that a long dash sits on the midpoint: two centre
    lines of a centre mark then cross on dashes, never in a gap or on a dot.
    """
    p0, p1 = _xy(p0), _xy(p1)
    u = _unit(p1 - p0)
    a, b = p0 - over*u, p1 + over*u
    ln = line(ax, [a, b], "centre", zorder=2)
    seq = LINES["centre"]["dashes"]
    period = sum(seq)                                     # in line widths
    half_len = 0.5*np.linalg.norm(b - a)/LINES["centre"]["lw"]
    ln.set_linestyle((float((seq[0]/2 - half_len) % period), seq))
    return ln


def centre_mark(ax, centre, r, over=CENTRE_OVER, angle=0.0):
    """The two centre lines that cross at the centre of a circle of radius ``r``."""
    c = _xy(centre)
    for a in (angle, angle + 90):
        u = _rot(np.array([1.0, 0.0]), a)
        centre_line(ax, c - r*u, c + r*u, over)


def _path(polys):
    """A compound path from a list of closed polygons (outer and holes)."""
    verts, codes = [], []
    for P in polys:
        P = _pts(P)
        verts += list(P) + [P[0]]
        codes += [MPath.MOVETO] + [MPath.LINETO]*(len(P) - 1) + [MPath.CLOSEPOLY]
    return MPath(np.array(verts), codes)


def hatch(ax, polys, angle=HATCH_ANGLE, spacing=HATCH_SPACING, offset=0.0, outline=False,
          solid=False):
    """Section hatching (ISO 128-50): narrow lines at ``angle`` across a cut face.

    ``polys`` is the face's outer boundary followed by its holes, as closed polygons;
    the even-odd rule leaves the holes empty. Adjacent parts take a different angle
    (45 and 135 degrees) or a different spacing; ``offset`` shifts the lines so two
    sections of one part line up. ``solid=True`` blackens the face instead, for walls
    thinner than about 3 mm; adjacent blackened parts keep a 0.7 mm white gap.
    """
    polys = [_pts(P) for P in (polys if np.ndim(polys[0]) == 2 else [polys])]
    if solid:
        pp = PathPatch(_path(polys), fc="black", ec="none", zorder=2)
        ax.add_patch(pp)
        return pp
    allp = np.vstack(polys)
    c = allp.mean(axis=0)
    R = np.max(np.linalg.norm(allp - c, axis=1)) + spacing
    d = _rot(np.array([1.0, 0.0]), angle)
    n = _perp(d)
    segs = [[c + k*n - R*d, c + k*n + R*d]
            for k in np.arange(-R + offset % spacing, R, spacing)]
    path = _path(polys)
    # even-odd clip: matplotlib clips with the nonzero rule, so holes are reversed
    clip_polys = []
    for i, P in enumerate(polys):
        area = 0.5*np.sum(P[:, 0]*np.roll(P[:, 1], -1) - np.roll(P[:, 0], -1)*P[:, 1])
        want_ccw = i == 0
        clip_polys.append(P if (area > 0) == want_ccw else P[::-1])
    patch = PathPatch(_path(clip_polys), fc="none", ec="none", transform=ax.transData)
    ax.add_patch(patch)
    lc = LineCollection(segs, colors="black", linewidths=NARROW*PT, zorder=2)
    ax.add_collection(lc)
    lc.set_clip_path(patch)
    if outline:
        for P in polys:
            line(ax, P, "visible", closed=True)
    return lc


def break_line(ax, p0, p1, kind="zigzag", amp=2.5):
    """A break line between p0 and p1: a zigzag (01.1, for CAD) or freehand wave."""
    p0, p1 = _xy(p0), _xy(p1)
    u, n = _unit(p1 - p0), _perp(_unit(p1 - p0))
    L = np.linalg.norm(p1 - p0)
    if kind == "zigzag":
        m = p0 + 0.5*L*u
        pts = [p0 - 2*u, m - 1.2*amp*u, m - 0.4*amp*u + amp*n, m + 0.4*amp*u - amp*n,
               m + 1.2*amp*u, p1 + 2*u]
    else:
        t = np.linspace(0, 1, 60)
        pts = p0 + np.outer(t*L, u) + np.outer(0.4*amp*np.sin(2*np.pi*t*L/12), n)
    return line(ax, pts, "thin")


# --------------------------------------------------------------- dimensions
def _arrowhead(ax, tip, direction, zorder=5, kind=None):
    """A dimension line termination at ``tip``, pointing along ``direction``.

    ``kind`` (default ``TERMINATOR``) is 'filled', 'closed' or 'open' (15 degree arrows),
    'oblique' (a short stroke at 45 degrees) or 'dot'. One kind per drawing; the stroke
    or the dot stands in for arrows where a span is too short for them.
    """
    kind = kind or TERMINATOR
    u = _unit(direction)
    t = _xy(tip)
    if kind == "oblique":
        d = _rot(u, 45)
        line(ax, [t - 1.5*d, t + 1.5*d], "visible", zorder=zorder)
        return
    if kind == "dot":
        ax.add_patch(Circle(t, 0.5, fc="black", ec="none", zorder=zorder))
        return
    half = np.radians(ARROW_ANGLE/2)
    base = t - ARROW_LEN*u
    w = ARROW_LEN*np.tan(half)
    tri = [t, base + w*_perp(u), base - w*_perp(u)]
    if kind == "open":
        line(ax, [tri[1], t, tri[2]], "thin", zorder=zorder)
    else:
        ax.add_patch(Polygon(tri, closed=True, fc="black" if kind == "filled" else "white",
                             ec="black", lw=(0.1 if kind == "filled" else NARROW)*PT,
                             zorder=zorder))


def _readable(u):
    """The text direction for a dimension line along ``u``: read from below or the right."""
    a = np.degrees(np.arctan2(u[1], u[0])) % 180
    if a > 90 + 1e-6:
        a -= 180
    if abs(a - (-90)) < 1e-6:
        a = 90
    return a


def _value(value, tol=None, prefix=""):
    s = value if isinstance(value, str) else prefix + fmt(value)   # a string is complete
    if tol is None:
        return s, None
    if isinstance(tol, str):                       # a fit: 'H7', 'g6'
        return f"{s} {tol}", None
    if np.isscalar(tol):                           # symmetric: ±0.1
        return f"{s} ±{fmt(abs(tol))}", None
    up, lo = tol
    sgn = lambda v: ("+" if v > 0 else "") + fmt(v) if v != 0 else "0"
    return s, (sgn(up), sgn(lo))


def _place_value(ax, at, angle, s, tol, h=H, style=None):
    if style == "aux":                              # auxiliary dimension, for information
        s = f"({s})"
    t = text(ax, at, s, h=h, angle=angle, ha="center", va="bottom")
    if style == "ted":
        # theoretically exact: a frame around the value, clear of the dimension line.
        # The value moves out by the frame's padding, and the frame is drawn round the
        # measured lettering, so it fits any angle and any length of value.
        u = _rot(np.array([1.0, 0.0]), angle)
        t.set_position(tuple(_xy(at) + (TED_PAD + TED_GAP)*_perp(u)))
        bb = t.get_window_extent(ax.figure.canvas.get_renderer()).transformed(
            ax.transData.inverted())
        x0, y0, x1, y1 = bb.x0 - TED_PAD, bb.y0 - TED_PAD, bb.x1 + TED_PAD, bb.y1 + TED_PAD
        line(ax, [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], "thin", closed=True)
        return t
    if style == "nts":                              # not to scale: underlined
        fig = ax.figure
        bb = t.get_window_extent(fig.canvas.get_renderer())
        wmm = (bb.width if abs(angle) < 45 else bb.height)/fig.dpi*25.4
        u = _rot(np.array([1.0, 0.0]), angle)
        n = _perp(u)
        c = _xy(at)
        line(ax, [c - wmm/2*u - 0.5*n, c + wmm/2*u - 0.5*n], "thin")
    if tol:
        # deviations stacked after the value, in smaller lettering (ISO 14405-1 / 129-1)
        fig = ax.figure
        bb = t.get_window_extent(fig.canvas.get_renderer())
        wmm = max(bb.width, bb.height)/fig.dpi*25.4
        u = _rot(np.array([1.0, 0.0]), angle)
        n = _perp(u)
        x = _xy(at) + (wmm/2 + 0.8)*u
        text(ax, x + 0.0*n, tol[1], h=0.7*h, angle=angle, ha="left", va="bottom")
        text(ax, x + 0.75*h*n, tol[0], h=0.7*h, angle=angle, ha="left", va="bottom")
    return t


def dim(ax, p0, p1, offset, value=None, direction=None, tol=None, prefix="", scale=1.0,
        text_pos=0.5, arrows=None, h=H, gap=EXT_GAP, at=None, style=None, half=False,
        end=None):
    """A linear dimension between two feature points (ISO 129-1).

    ``direction`` is 'h' (horizontal distance), 'v' (vertical) or None (aligned with
    p0 to p1). The dimension line sits ``offset`` mm from the points, to the left of
    the measuring direction; a negative offset puts it on the other side. ``value``
    defaults to the measured paper length divided by ``scale`` (the view scale), so a
    view at 1:2 still reads model millimetres. ``tol`` is a fit ('H7'), a symmetric
    deviation (0.1) or a pair (upper, lower). ``arrows='outside'`` puts the arrows
    outside the extension lines for a short span; by default they go outside when the
    span is shorter than two arrowheads plus the value, and a value wider than the span
    moves out beyond the arrow at p1 (``text_pos`` >= 0.5) or at p0. ``at`` places the dimension
    line at that distance along the normal instead (used by chain dimensions).

    ``style`` marks the value: 'ted' (theoretically exact, framed), 'aux' (auxiliary,
    in parentheses) or 'nts' (not to scale, underlined). ``half=True`` dimensions a
    symmetric feature drawn in half: p0 lies on the symmetry line, the dimension line
    runs a little past it with no arrow there and no extension line. ``end`` overrides
    the termination (see ``_arrowhead``).
    """
    p0, p1 = _xy(p0), _xy(p1)
    if direction == "h":
        u = np.array([1.0, 0.0]) * (np.sign(p1[0] - p0[0]) or 1)
    elif direction == "v":
        u = np.array([0.0, 1.0]) * (np.sign(p1[1] - p0[1]) or 1)
    else:
        u = _unit(p1 - p0)
    n = _perp(u)
    # the dimension line lies offset along n from the farther of the two points
    base = max(p0 @ n, p1 @ n) if offset > 0 else min(p0 @ n, p1 @ n)
    lvl = base + offset if at is None else at
    q0 = p0 + (lvl - p0 @ n)*n
    q1 = p1 + (lvl - p1 @ n)*n
    sgn = np.sign(offset) or 1.0
    for p, q in ((p0, q0), (p1, q1)):
        if half and p is p0:
            continue
        if np.linalg.norm(q - p) > 1e-9:
            line(ax, [p + sgn*gap*n, q + sgn*EXT_OVER*n], "thin")
    L = abs((q1 - q0) @ u)
    if value is None:
        value = (2*L if half else L)/scale
    s, tl = _value(value, tol, prefix)
    if half:
        line(ax, [q0 - 4*u, q1], "thin")
        _arrowhead(ax, q1, u, kind=end)
        ang = _readable(u)
        tn = _perp(_rot(np.array([1.0, 0.0]), ang))
        return _place_value(ax, q0 + text_pos*(q1 - q0) + TEXT_GAP*tn, ang, s, tl, h, style)
    # arrows go outside when the span is too short for two of them; the value moves
    # out along the line when it is wider than the span
    outside = arrows == "outside" or (arrows is None and L < 2*ARROW_LEN + 1.5)
    if outside:
        line(ax, [q0 - 1.6*ARROW_LEN*u, q1 + 1.6*ARROW_LEN*u], "thin")
        _arrowhead(ax, q0, u, kind=end); _arrowhead(ax, q1, -u, kind=end)
    else:
        line(ax, [q0, q1], "thin")
        _arrowhead(ax, q0, -u, kind=end); _arrowhead(ax, q1, u, kind=end)
    ang = _readable(u)
    tn = _perp(_rot(np.array([1.0, 0.0]), ang))      # "up" for the text
    at = q0 + text_pos*(q1 - q0)
    if L < 0.6*h*len(s) + 1:                       # beyond the arrow at p1, or at p0
        shift = (2*ARROW_LEN + 0.35*h*len(s))*u     # when text_pos < 0.5
        at = q1 + shift if text_pos >= 0.5 else q0 - shift
    return _place_value(ax, at + TEXT_GAP*tn, ang, s, tl, h, style)


def dim_chain(ax, points, offset, direction="h", scale=1.0, **kw):
    """Chain dimensioning: each span from one feature to the next, all on one line
    ``offset`` mm beyond the outermost point."""
    P = [_xy(p) for p in points]
    u = np.array([1.0, 0.0]) if direction == "h" else np.array([0.0, 1.0])
    n = _perp(u)
    lvl = (max(p @ n for p in P) if offset > 0 else min(p @ n for p in P)) + offset
    P.sort(key=lambda p: p @ u)
    for a, b in zip(P[:-1], P[1:]):
        dim(ax, a, b, offset, direction=direction, scale=scale, at=lvl, **kw)


def dim_ordinate(ax, origin, points, offset, direction="h", scale=1.0, h=H, values=None):
    """Simplified baseline dimensioning (ISO 129-1 superimposed running dimensions).

    One dimension line from the origin, which carries a small circle; one arrow at each
    feature; the value of each feature written along its extension line at the arrow.
    ``points`` are the features, ``offset`` places the line as in ``dim``.
    """
    o = _xy(origin)
    u = np.array([1.0, 0.0]) if direction == "h" else np.array([0.0, 1.0])
    n = _perp(u)
    P = sorted((_xy(p) for p in points), key=lambda p: (p - o) @ u)
    allp = P + [o]
    lvl = (max(p @ n for p in allp) if offset > 0 else min(p @ n for p in allp)) + offset
    sgn = np.sign(offset) or 1.0
    on = lambda p: p + (lvl - p @ n)*n
    q0 = on(o)
    far = max(P, key=lambda p: abs((p - o) @ u))
    line(ax, [q0, on(far)], "thin")
    if np.linalg.norm(q0 - o) > 1e-9:
        line(ax, [o, q0 + sgn*EXT_OVER*n], "thin")
    ax.add_patch(Circle(q0, ORIGIN_D/2, fill=False, lw=NARROW*PT, ec="black", zorder=5))
    text(ax, q0 - 0.4*ORIGIN_D*u + sgn*(1.0 + 0.5*ORIGIN_D)*n, "0", h=h, ha="right",
         va="center")
    ang = _readable(n)
    for i, p in enumerate(P):
        q = on(p)
        line(ax, [p, q + sgn*EXT_OVER*n], "thin")
        _arrowhead(ax, q, (p - o) @ u * u)
        v = abs((p - o) @ u)/scale if values is None else values[i]
        # along the extension line, just beside it, starting at the dimension line
        side = -_perp(_rot(np.array([1.0, 0.0]), ang))
        text(ax, q + sgn*1.0*n + 0.6*side, fmt(v), h=h, angle=ang,
             ha="left" if sgn*(n @ _rot(np.array([1.0, 0.0]), ang)) > 0 else "right",
             va="bottom")


def dim_baseline(ax, base, points, offset, direction="h", step=DIM_STEP, scale=1.0, **kw):
    """Parallel dimensioning from one datum feature ``base``, nearest point first."""
    b = _xy(base)
    P = sorted((_xy(p) for p in points), key=lambda p: np.linalg.norm(p - b))
    sg = np.sign(offset) or 1
    for i, p in enumerate(P):
        dim(ax, b, p, offset + sg*i*step, direction=direction, scale=scale, **kw)


def dim_diameter(ax, centre, r, angle=45.0, value=None, scale=1.0, tol=None, through=True,
                 shoulder=None, h=H):
    """A diameter: ⌀ value on a line through the centre at ``angle`` degrees.

    ``through=True`` draws the line across the circle with an arrow at each side (a
    large circle); ``False`` brings a leader from outside with one arrow on the
    circle and a horizontal shoulder ``shoulder`` mm long for the value (a small hole).
    """
    c = _xy(centre)
    u = _rot(np.array([1.0, 0.0]), angle)
    value = 2*r/scale if value is None else value
    s, tl = _value(value, tol, "⌀")
    if through:
        line(ax, [c - r*u, c + r*u], "thin")
        _arrowhead(ax, c + r*u, u); _arrowhead(ax, c - r*u, -u)
        ang = _readable(u)
        tn = _perp(_rot(np.array([1.0, 0.0]), ang))
        return _place_value(ax, c + 0.35*r*u*np.sign(u[0] or 1) + TEXT_GAP*tn, ang, s, tl, h)
    tip = c + r*u
    knee = tip + (4 + ARROW_LEN)*u
    line(ax, [tip, knee], "thin")
    _arrowhead(ax, tip, -u)
    side = 1 if u[0] >= 0 else -1
    L = shoulder or 0.62*h*len(s) + 2
    end = knee + side*np.array([L, 0])
    line(ax, [knee, end], "thin")
    return _place_value(ax, (knee + end)/2 + (0, TEXT_GAP), 0, s, tl, h)


def dim_radius(ax, centre, r, angle=45.0, value=None, scale=1.0, from_centre=True, h=H):
    """A radius: one arrow on the arc, R value; the line starts at the centre or outside."""
    c = _xy(centre)
    u = _rot(np.array([1.0, 0.0]), angle)
    value = r/scale if value is None else value
    s, _ = _value(value, None, "R")
    tip = c + r*u
    if from_centre:
        line(ax, [c, tip], "thin")
        _arrowhead(ax, tip, u)
        ang = _readable(u)
        tn = _perp(_rot(np.array([1.0, 0.0]), ang))
        return _place_value(ax, c + 0.5*r*u + TEXT_GAP*tn, ang, s, None, h)
    tail = tip + (ARROW_LEN + 0.62*h*len(s) + 3)*u
    line(ax, [tip, tail], "thin")
    _arrowhead(ax, tip, -u)
    ang = _readable(u)
    tn = _perp(_rot(np.array([1.0, 0.0]), ang))
    return _place_value(ax, tip + (ARROW_LEN + 0.31*h*len(s) + 1.5)*u + TEXT_GAP*tn, ang, s, None, h)


def dim_angle(ax, vertex, r, a0, a1, value=None, h=H, ext=None):
    """An angle: an arc of radius ``r`` about ``vertex`` from a0 to a1 degrees.

    ``ext`` = (r0, r1) draws extension lines along both legs from radius r0 to just
    past the arc, for legs that stop short of it.
    """
    c = _xy(vertex)
    arc(ax, c, r, a0, a1, "thin")
    for a, sg in ((a0, -1), (a1, 1)):
        p = c + r*_rot(np.array([1.0, 0.0]), a)
        t = sg*_rot(np.array([0.0, 1.0]), a)
        _arrowhead(ax, p, t)
    if ext:
        for a in (a0, a1):
            e = _rot(np.array([1.0, 0.0]), a)
            line(ax, [c + ext[0]*e, c + (r + EXT_OVER)*e], "thin")
    am = (a0 + a1)/2
    s = fmt(abs(a1 - a0) if value is None else value) + "°"
    e = _rot(np.array([1.0, 0.0]), am)
    ang = _readable(_perp(e))
    return text(ax, c + (r + TEXT_GAP + 0.3*h)*e, s, h=h, angle=ang, ha="center", va="center")


def leader(ax, tip, knee, note=None, end="arrow", shoulder=None, h=H):
    """A leader (ISO 128-22) from ``tip`` to ``knee``, then a horizontal shoulder with a note.

    ``end`` is 'arrow' (ends on an outline), 'dot' (ends inside a surface) or None
    (ends on a dimension line).
    """
    tip, knee = _xy(tip), _xy(knee)
    line(ax, [tip, knee], "thin")
    if end == "arrow":
        _arrowhead(ax, tip, tip - knee)
    elif end == "dot":
        ax.add_patch(Circle(tip, 0.75, fc="black", ec="none", zorder=5))
    if note:
        side = 1 if knee[0] >= tip[0] else -1
        L = shoulder or 0.62*h*max(len(s) for s in note.split("\n")) + 2
        end_pt = knee + side*np.array([L, 0])
        line(ax, [knee, end_pt], "thin")
        return text(ax, (knee + end_pt)/2 + (0, TEXT_GAP), note, h=h, va="bottom")


# ------------------------------------------------------- sections and details
def cutting_plane(ax, points, label="A", toward=None, end_len=5.0, h=5.0):
    """A cutting plane (ISO 128-44): chain line, wide at the ends and bends, arrows, letters.

    ``points`` is the trace of the plane in the view (two points for a straight cut,
    more for a stepped one). ``toward`` is the side the material that remains lies
    on, the viewing direction of the section: +1 to the left of the first segment,
    -1 to the right. The arrows point that way.
    """
    P = _pts(points)
    line(ax, P, "cutting", zorder=2)
    for i in range(len(P)):
        if i == 0:
            d = _unit(P[1] - P[0]); seg = [P[0], P[0] + end_len*d]
        elif i == len(P) - 1:
            d = _unit(P[-1] - P[-2]); seg = [P[-1] - end_len*d, P[-1]]
        else:
            a, b = _unit(P[i] - P[i - 1]), _unit(P[i + 1] - P[i])
            seg = [P[i] - 0.5*end_len*a, P[i], P[i] + 0.5*end_len*b]
        line(ax, seg, "cutting_end", zorder=3)
    toward = 1 if toward is None else toward
    n = toward*_perp(_unit(P[1] - P[0]))
    for p, d in ((P[0], _unit(P[0] - P[1])), (P[-1], _unit(P[-1] - P[-2]))):
        q = p - 0.5*end_len*d                       # the arrow stands on the wide end
        line(ax, [q, q + 7*n], "thin")
        _arrowhead(ax, q + 7*n, n)
        text(ax, q + 5*n + 3.5*d, label, h=h, va="center")


def view_label(ax, xy, label, scale=None, h=5.0):
    """The identifier above a section or detail view: 'A-A', 'B (2:1)'."""
    s = label if scale is None else f"{label} ({scale})"
    return text(ax, xy, s, h=h, va="bottom")


def detail_circle(ax, centre, r, label="B", angle=45.0, h=5.0):
    """The narrow circle round a detail drawn elsewhere at a larger scale, with its letter."""
    c = _xy(centre)
    circle(ax, c, r, "thin")
    u = _rot(np.array([1.0, 0.0]), angle)
    return text(ax, c + (r + 0.8*h)*u, label, h=h, va="center")


# ----------------------------------------------------------------- symbols
def projection_symbol(ax, centre, method="first", h=3.5):
    """The projection-method symbol of ISO 5456-2: a truncated cone in two views.

    Proportions in the lettering height h: the large diameter 2h, the small one h,
    the cone 2h long, the views about h apart. First angle (ISO method E, Europe) puts
    the end view to the right of the side view; third angle (method A, US) to the left.
    """
    c = _xy(centre)
    D, d, L, g = 2*h, h, 2*h, 1.2*h
    w = L + g + D
    left = c[0] - w/2
    if method == "first":
        xs, xe = left, left + L + g + D/2
    else:
        xe, xs = left + D/2, left + D + g
    trap = [(xs, c[1] - d/2), (xs + L, c[1] - D/2), (xs + L, c[1] + D/2), (xs, c[1] + d/2)]
    line(ax, trap, "visible", closed=True)
    circle(ax, (xe, c[1]), D/2)
    circle(ax, (xe, c[1]), d/2)
    line(ax, [(left - 1.5, c[1]), (left + w + 1.5, c[1])], "centre")
    line(ax, [(xe, c[1] - D/2 - 1.5), (xe, c[1] + D/2 + 1.5)], "centre")


def surface_texture(ax, point, angle=90.0, note=None, process="removal", h=H, all_around=False):
    """The surface texture symbol (ISO 21920-1, as ISO 1302 before it).

    The vertex touches the surface at ``point``; ``angle`` is the direction the symbol
    stands in, away from the material (90 = on top of a horizontal surface).
    ``process`` is 'any', 'removal' (a bar closes the V: machined) or 'no_removal'
    (a circle in the V). ``note`` ('Ra 1,6') goes under the long leg's extension.
    """
    v = _xy(point)
    up = _rot(np.array([1.0, 0.0]), angle)
    side = -_perp(up)                      # the long leg leans this way
    H1, H2 = 1.4*h, 3.0*h
    a = np.radians(30)
    short = v + H1/np.cos(a)*(np.cos(a)*up - np.sin(a)*side)
    long_ = v + H2/np.cos(a)*(np.cos(a)*up + np.sin(a)*side)
    line(ax, [short, v, long_], "thin")
    if process == "removal":
        line(ax, [short, short + 2*H1*np.tan(a)*side], "thin")
    elif process == "no_removal":
        rr = 0.45*H1*np.tan(a)
        circle(ax, v + (H1 - rr/np.sin(a))*0 * up + 0.62*H1*up, rr, "thin")
    if note or all_around:
        L = 0.62*h*len(note or "") + 3
        line(ax, [long_, long_ + L*side], "thin")
        if note:
            ang = _readable(side)
            tn = _perp(_rot(np.array([1.0, 0.0]), ang))
            text(ax, long_ + 1.0*side - (h + 1.0)*tn, note, h=h, angle=ang, ha="left",
                 va="baseline")
        if all_around:
            circle(ax, long_, 0.9, "thin")


def _gdt_glyph(ax, c, kind, s):
    """The ISO 1101 characteristic symbols, drawn as geometry in a cell of size s."""
    x, y = c
    a = 0.32*s
    if kind == "straightness":
        line(ax, [(x - a, y), (x + a, y)], "thin")
    elif kind == "flatness":
        line(ax, [(x - 1.1*a, y - 0.4*a), (x + 0.6*a, y - 0.4*a), (x + 1.1*a, y + 0.4*a),
                  (x - 0.6*a, y + 0.4*a)], "thin", closed=True)
    elif kind == "circularity":
        circle(ax, c, 0.8*a, "thin")
    elif kind == "cylindricity":
        # a circle between two parallel strokes that touch it on either side
        r = 0.55*a
        circle(ax, c, r, "thin")
        t = np.array([np.cos(np.radians(60)), np.sin(np.radians(60))])
        for sg in (-1, 1):
            m = np.array(c) + sg*r*_perp(t)
            line(ax, [m - 1.05*a*t, m + 1.05*a*t], "thin")
    elif kind == "parallelism":
        for dx in (-0.35*a, 0.35*a):
            line(ax, [(x + dx - 0.4*a, y - a), (x + dx + 0.4*a, y + a)], "thin")
    elif kind == "perpendicularity":
        line(ax, [(x - a, y - 0.8*a), (x + a, y - 0.8*a)], "thin")
        line(ax, [(x, y - 0.8*a), (x, y + a)], "thin")
    elif kind == "angularity":
        line(ax, [(x + a, y - 0.8*a), (x - a, y - 0.8*a), (x + 0.8*a, y + 0.6*a)], "thin")
    elif kind == "position":
        circle(ax, c, 0.6*a, "thin")
        line(ax, [(x - a, y), (x + a, y)], "thin")
        line(ax, [(x, y - a), (x, y + a)], "thin")
    elif kind == "concentricity":
        circle(ax, c, 0.85*a, "thin"); circle(ax, c, 0.45*a, "thin")
    elif kind == "symmetry":
        line(ax, [(x - a, y), (x + a, y)], "thin")
        line(ax, [(x - 0.6*a, y + 0.5*a), (x + 0.6*a, y + 0.5*a)], "thin")
        line(ax, [(x - 0.6*a, y - 0.5*a), (x + 0.6*a, y - 0.5*a)], "thin")
    elif kind == "runout":
        p0, p1 = np.array([x - 0.7*a, y - 0.8*a]), np.array([x + 0.6*a, y + 0.8*a])
        line(ax, [p0, p1], "thin")
        _arrowhead_small(ax, p1, p1 - p0, 0.6*a)
    elif kind == "total_runout":
        # two arrows whose tails are joined by a base line
        d = np.array([0.8*a, 1.6*a])
        b0 = np.array([x - a, y - 0.8*a])
        b1 = b0 + (1.1*a, 0)
        line(ax, [b0 + d, b0, b1, b1 + d], "thin")
        for b_ in (b0, b1):
            _arrowhead_small(ax, b_ + d, d, 0.6*a)
    elif kind == "profile_line":
        arc(ax, (x, y - 0.4*a), a, 0, 180, "thin")
    elif kind == "profile_surface":
        arc(ax, (x, y - 0.4*a), a, 0, 180, "thin")
        line(ax, [(x - a, y - 0.4*a), (x + a, y - 0.4*a)], "thin")
    else:
        raise ValueError(f"unknown characteristic {kind!r}")


def _arrowhead_small(ax, tip, d, L):
    u = _unit(d)
    w = L*np.tan(np.radians(15))          # a stubby head, legible at symbol size
    b = _xy(tip) - L*u
    ax.add_patch(Polygon([_xy(tip), b + w*_perp(u), b - w*_perp(u)], fc="black", ec="none",
                         zorder=5))


def feature_frame(ax, xy, characteristic, tolerance, datums=(), h=H, to=None, diameter=False,
                  modifier=None):
    """A geometrical tolerance frame (ISO 1101): symbol | tolerance | datums.

    The frame's lower left corner is at ``xy``; cells are 2h high. ``characteristic``
    names the symbol ('flatness', 'perpendicularity', 'position', ...). ``to`` is a
    point on the toleranced feature; a leader with an arrow runs to it from the
    frame's nearer short side. ``modifier`` is a letter drawn in a circle after the
    tolerance: 'M' for the maximum material requirement, 'L' for the least material
    requirement (ISO 2692). It is drawn, since few fonts carry the circled letters.
    """
    x, y = _xy(xy)
    hh = 2*h
    tol = ("⌀" if diameter else "") + fmt(tolerance)
    mod_w = 1.3*h if modifier else 0.0
    widths = ([hh, max(hh, 0.62*h*len(tol) + 2.5 + mod_w)]
              + [max(hh, 0.62*h*len(d) + 2.5) for d in datums])   # common datum A-B
    X = x
    for i, w in enumerate(widths):
        ax.add_patch(Rectangle((X, y), w, hh, fill=False, lw=NARROW*PT, ec="black", zorder=4))
        cx = X + w/2
        if i == 0:
            _gdt_glyph(ax, (cx, y + hh/2), characteristic, hh)
        elif i == 1:
            text(ax, (cx - mod_w/2, y + hh/2 - 0.5*h), tol, h=h)
            if modifier:
                mc = np.array([X + w - 1.0 - 0.55*h, y + hh/2])
                ax.add_patch(Circle(mc, 0.55*h, fill=False, lw=NARROW*PT, ec="black",
                                    zorder=4))
                text(ax, mc - (0, 0.33*h), modifier, h=0.65*h)
        else:
            text(ax, (cx, y + hh/2 - 0.5*h), datums[i - 2], h=h)
        X += w
    if to is not None:
        to = _xy(to)
        start = np.array([x, y + hh/2]) if to[0] < x else np.array([X, y + hh/2])
        knee = np.array([to[0], start[1]])
        line(ax, [start, knee, to], "thin")
        _arrowhead(ax, to, to - knee)
    return x, y, X, y + hh


def datum(ax, point, direction, letter, h=H, length=8.0):
    """A datum feature indicator (ISO 5459): a filled triangle on the feature at
    ``point``, a line ``length`` mm along ``direction``, and the letter in a square."""
    if set(letter) & set("IOQXYZ"):
        raise ValueError("ISO 5459: avoid the datum letters I, O, Q, X, Y and Z")
    p = _xy(point)
    u = _unit(direction)
    s = 0.75*h
    # equilateral, its base on the feature; filled or open are both allowed
    ax.add_patch(Polygon([p - s*_perp(u), p + s*_perp(u), p + np.sqrt(3)*s*u], fc="black",
                         ec="black", lw=0.1, zorder=5))
    q = p + length*u
    line(ax, [p, q], "thin")
    b = 2*h
    centre = q + 0.5*b*u
    ax.add_patch(Rectangle(centre - b/2, b, b, fill=False, lw=NARROW*PT, ec="black", zorder=4))
    text(ax, centre - (0, 0.5*h), letter, h=h)


def balloon(ax, tip, centre, item, r=None, h=5.0):
    """An item reference (ISO 6433): the number in a circle, a leader ending in a dot
    inside the part at ``tip``."""
    c, t = _xy(centre), _xy(tip)
    r = r or 1.1*h
    u = _unit(t - c)
    line(ax, [c + r*u, t], "thin")
    ax.add_patch(Circle(t, 0.75, fc="black", ec="none", zorder=5))
    ax.add_patch(Circle(c, r, fill=False, lw=NARROW*PT, ec="black", zorder=4))
    text(ax, c - (0, 0.5*h), str(item), h=h)


def parts_list(ax, corner, rows, widths=(12, 12, 60, 40, 56),
               heads=("Item", "Qty", "Title", "Part number", "Material")):
    """A parts list (ISO 7573) growing upwards from ``corner``, its lower right corner,
    which normally sits on top of the title block. The header row is at the bottom,
    so items are added above it; ``rows`` are given with item 1 first."""
    W = sum(widths)
    x0, y0 = _xy(corner) - (W, 0)
    for i, row in enumerate([heads] + list(rows)):
        y, x = y0 + 7*i, x0
        for w, cell in zip(widths, row):
            ax.add_patch(Rectangle((x, y), w, 7, fill=False,
                                   lw=(WIDE if i == 0 else NARROW)*PT, ec="black"))
            text(ax, (x + 1.5, y + 2), str(cell), h=2.5, ha="left")
            x += w
    return x0, y0, x0 + W, y0 + 7*(len(rows) + 1)


# ------------------------------------------------------------------ threads
def thread_side(ax, x0, x1, axis_y, d, d_root, external=True, end=True):
    """A thread seen from the side (ISO 6410-1), along x from x0 to x1.

    Crests wide, roots narrow: for an external thread the outline (d) is wide and the
    root (d_root) narrow; for an internal thread in section the reverse. ``end`` draws
    the wide line that ends the full thread at x1.
    """
    crest, root = (d, d_root) if external else (d_root, d)
    for sg in (1, -1):
        line(ax, [(x0, axis_y + sg*crest/2), (x1, axis_y + sg*crest/2)], "visible")
        line(ax, [(x0, axis_y + sg*root/2), (x1, axis_y + sg*root/2)], "thin")
    if end:
        line(ax, [(x1, axis_y - max(d, d_root)/2), (x1, axis_y + max(d, d_root)/2)], "visible")


def thread_end(ax, centre, d, d_root, external=True, gap_at=25.0):
    """A thread seen end on (ISO 6410-1): the crest circle wide and whole, the root
    circle narrow and about three quarters, open at ``gap_at`` degrees."""
    crest, root = (d, d_root) if external else (d_root, d)
    circle(ax, centre, crest/2, "visible")
    arc(ax, centre, root/2, gap_at + 90, gap_at + 360, "thin")


# ---------------------------------------------------------- views from a solid
_VIEW_DIRS = {
    # name: (e towards the viewer, screen X)
    "front": ((0, -1, 0), (1, 0, 0)),
    "rear": ((0, 1, 0), (-1, 0, 0)),
    "top": ((0, 0, 1), (1, 0, 0)),
    "bottom": ((0, 0, -1), (1, 0, 0)),
    "left": ((-1, 0, 0), (0, -1, 0)),
    "right": ((1, 0, 0), (0, 1, 0)),
}

# where each view goes relative to the front view, as (column, row)
_PLACE = {
    "first": {"front": (0, 0), "top": (0, -1), "bottom": (0, 1), "left": (1, 0),
              "right": (-1, 0), "rear": (2, 0)},
    "third": {"front": (0, 0), "top": (0, 1), "bottom": (0, -1), "left": (-1, 0),
              "right": (1, 0), "rear": (2, 0)},
}


def _hlr(shape, e, X):
    from OCP.HLRBRep import HLRBRep_Algo, HLRBRep_HLRToShape
    from OCP.HLRAlgo import HLRAlgo_Projector
    from OCP.gp import gp_Ax2, gp_Pnt, gp_Dir
    from .scene3d import _edges
    algo = HLRBRep_Algo()
    algo.Add(shape.wrapped if hasattr(shape, "wrapped") else shape)
    algo.Projector(HLRAlgo_Projector(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*e), gp_Dir(*X))))
    algo.Update()
    algo.Hide()
    h = HLRBRep_HLRToShape(algo)
    vis = _clean(_edges(h.VCompound(), 0.02) + _edges(h.OutLineVCompound(), 0.02))
    hid = _clean(_edges(h.HCompound(), 0.02) + _edges(h.OutLineHCompound(), 0.02))
    vis = _merge_collinear(vis)
    # where a hidden edge lies on a visible one the visible line takes precedence
    hid = _merge_collinear(hid, subtract=vis)
    return {"visible": vis, "hidden": hid}


def _line_key(P, nd=3):
    d = _unit(P[1] - P[0])
    if d[0] < -1e-9 or (abs(d[0]) < 1e-9 and d[1] < 0):
        d = -d
    n = _perp(d)
    return (round(float(np.degrees(np.arctan2(d[1], d[0]))) % 180, nd), round(float(P[0] @ n), nd)), d


def _merge_collinear(polys, subtract=()):
    """Merge straight segments on one line into maximal pieces, so overlapping dashed
    lines draw one dash pattern; optionally remove the parts covered by ``subtract``."""
    curved = [P for P in polys if len(P) != 2]
    groups = {}
    for P in polys:
        if len(P) == 2:
            k, d = _line_key(P)
            g = groups.setdefault(k, {"d": d, "p": P[0], "iv": []})
            t = sorted(((P[0] - g["p"]) @ d, (P[1] - g["p"]) @ d))
            g["iv"].append(t)
    cover = {}
    for P in subtract:
        if len(P) == 2:
            k, d = _line_key(P)
            cover.setdefault(k, []).append((P[0], P[1]))
    out = list(curved)
    for k, g in groups.items():
        iv = sorted(g["iv"])
        merged = [list(iv[0])]
        for a, b_ in iv[1:]:
            if a <= merged[-1][1] + 1e-6:
                merged[-1][1] = max(merged[-1][1], b_)
            else:
                merged.append([a, b_])
        for P0, P1 in cover.get(k, []):
            ta, tb = sorted(((P0 - g["p"]) @ g["d"], (P1 - g["p"]) @ g["d"]))
            nxt = []
            for a, b_ in merged:
                if tb <= a + 1e-6 or ta >= b_ - 1e-6:
                    nxt.append([a, b_]); continue
                if ta > a + 1e-6:
                    nxt.append([a, ta])
                if tb < b_ - 1e-6:
                    nxt.append([tb, b_])
            merged = nxt
        for a, b_ in merged:
            if b_ - a > 1e-6:
                out.append(np.array([g["p"] + a*g["d"], g["p"] + b_*g["d"]]))
    return out


def _seg_key(P, nd=3):
    a, b = (tuple(np.round(q, nd)) for q in P)
    return (a, b) if a <= b else (b, a)


def _clean(polys, tol=1e-6):
    """Straighten edges seen edge on and drop duplicates.

    A circle seen edge on projects to a segment traced twice, down and back up; drawn
    as is, its two dash patterns fill each other's gaps and a hidden line looks solid.
    Every polyline whose points lie on one straight line becomes that segment.
    """
    out, seen = [], set()
    for P in polys:
        P = np.asarray(P, float)
        if len(P) > 2:
            c = P.mean(axis=0)
            _, sv, vt = np.linalg.svd(P - c)
            if sv[-1] < tol*max(1.0, sv[0]) or np.max(np.abs((P - c) @ vt[1])) < 1e-6:
                t = (P - c) @ vt[0]
                P = np.array([c + t.min()*vt[0], c + t.max()*vt[0]])
        if len(P) == 2:
            if np.linalg.norm(P[1] - P[0]) < 1e-6:
                continue
            k = _seg_key(P)
            if k in seen:
                continue
            seen.add(k)
        out.append(P)
    return out


def _v(v):
    return np.array([v.X, v.Y, v.Z], float)


def _project(p, e, X):
    e, X = np.asarray(e, float), np.asarray(X, float)
    Y = np.cross(e, X)
    p = np.asarray(p, float)
    return np.array([p @ X, p @ Y])


def _axes_of_holes(solid, e, X, tol=1e-6):
    """Cylindrical faces of the solid as centre marks (axis along e) or centre lines
    (axis across e), in screen coordinates, one per axis."""
    import build123d as b
    e = np.asarray(e, float)
    marks, lines = {}, {}
    for f in solid.faces():
        if f.geom_type != b.GeomType.CYLINDER:
            continue
        ax3 = f.axis_of_rotation if hasattr(f, "axis_of_rotation") else None
        if ax3 is None:
            continue
        o = _v(ax3.position)
        d = _v(ax3.direction)
        r = f.radius
        if r is None:                            # a cylinder OCC cannot give a radius for
            continue
        if abs(abs(d @ e) - 1) < 1e-6:
            c = _project(o, e, X)
            key = tuple(np.round(c, 4))
            marks[key] = max(marks.get(key, 0), r)
        elif abs(d @ e) < 1e-6:
            vs = np.array([_v(v) for v in f.vertices()]) if f.vertices() else None
            if vs is None or len(vs) == 0:
                continue
            t = (vs - o) @ d
            p0, p1 = _project(o + t.min()*d, e, X), _project(o + t.max()*d, e, X)
            key = tuple(np.round(_project(o, e, X) - (_project(o, e, X) @ _unit(p1 - p0 + 1e-12))
                                 * _unit(p1 - p0 + 1e-12), 4)) + tuple(np.round(np.abs(_unit(p1 - p0 + 1e-12)), 4))
            if key in lines:
                a0, a1 = lines[key]
                u = _unit(p1 - p0)
                pts = [a0, a1, p0, p1]
                s = [q @ u for q in pts]
                lines[key] = (pts[int(np.argmin(s))], pts[int(np.argmax(s))])
            else:
                lines[key] = (p0, p1)
    return marks, list(lines.values())


def ortho_views(solid, names=("front", "top", "left"), centre_lines=True):
    """The orthographic views of a build123d solid: visible and hidden edges per view.

    The model's z is up and the front view looks along +y. Each view is a dict with
    'visible' and 'hidden' (lists of polylines in model mm, screen coordinates),
    'marks' (centre, radius) of holes seen end on, 'axes' (p0, p1) of holes seen from
    the side, and 'bbox' (xmin, ymin, xmax, ymax).
    """
    out = {}
    for name in names:
        e, X = _VIEW_DIRS[name]
        v = _hlr(solid, e, X)
        allp = np.vstack(v["visible"] + v["hidden"]) if (v["visible"] or v["hidden"]) else np.zeros((1, 2))
        v["bbox"] = (*allp.min(axis=0), *allp.max(axis=0))
        if centre_lines:
            marks, axes = _axes_of_holes(solid, e, X)
            v["marks"] = [(np.array(k), r) for k, r in marks.items()]
            v["axes"] = axes
        else:
            v["marks"], v["axes"] = [], []
        out[name] = v
    return out


def draw_view(ax, view, origin, scale=1.0, hidden=True, centre_lines=True, cut=False):
    """Draw one view of ``ortho_views`` with its model origin at paper ``origin``.

    ``cut=True`` also hatches the cut faces of a ``section_view`` or ``half_section_view``.
    """
    V = View(ax, origin, scale)
    if cut:
        for polys in view.get("cut", []):
            hatch(ax, [V(P) for P in polys])
    for P in view["visible"]:
        line(ax, V(P), "visible")
    if hidden:
        for P in view["hidden"]:
            line(ax, V(P), "hidden", zorder=2)
    if centre_lines:
        for c, r in view.get("marks", []):
            centre_mark(ax, V(c), scale*r)
        for p0, p1 in view.get("axes", []):
            centre_line(ax, V(p0), V(p1))
    return V


def layout(views, gap=25.0, scale=1.0, method="first", front_at=(0.0, 0.0)):
    """Paper origins for the views of ``ortho_views`` so that they line up.

    Views share their coordinates with the front view (x with the top view, z with
    the side views), so each one is shifted only across, by its bounding box plus
    ``gap`` mm of paper. Returns {name: origin}.
    """
    place = _PLACE[method]
    f = views["front"]["bbox"]
    fx, fy = _xy(front_at)
    out = {"front": np.array([fx, fy])}
    for name, v in views.items():
        if name == "front":
            continue
        col, row = place[name]
        b = v["bbox"]
        ox, oy = fx, fy
        if col > 0:
            ox = fx + scale*(f[2] - b[0]) + gap
        elif col < 0:
            ox = fx + scale*(f[0] - b[2]) - gap
        if row < 0:
            oy = fy + scale*(f[1] - b[3]) - gap
        elif row > 0:
            oy = fy + scale*(f[3] - b[1]) + gap
        out[name] = np.array([ox, oy])
    return out


def section_view(solid, origin, normal, view="front"):
    """A full section: the part behind the cutting plane, seen along ``view``.

    The plane passes through ``origin`` with ``normal`` pointing towards the viewer
    (the material on that side is removed). Returns the view dict of ``ortho_views``
    without hidden lines, plus 'cut': the cut faces, each a list of closed polygons
    (outer boundary then holes) ready for ``hatch``.
    """
    import build123d as b
    e, X = _VIEW_DIRS[view]
    n = _unit(normal)
    pl = b.Plane(origin=tuple(origin), z_dir=tuple(-n))
    kept = solid.split(pl, keep=b.Keep.TOP)
    if isinstance(kept, (list, tuple)) or hasattr(kept, "solids"):
        kept = b.Compound(kept.solids()) if hasattr(kept, "solids") else b.Compound(kept)
    v = _hlr(kept, e, X)
    v["hidden"] = []
    big = max(_v(solid.bounding_box().size))*4
    sheet_face = b.Face.make_rect(big, big, b.Plane(origin=tuple(origin), z_dir=tuple(n)))
    cut = solid & sheet_face
    faces = []
    for f in cut.faces():
        polys = []
        for w in [f.outer_wire()] + list(f.inner_wires()):
            pts = [w.position_at(t) for t in np.linspace(0, 1, 200)]
            polys.append(np.array([_project(_v(p), e, X) for p in pts]))
        faces.append(polys)
    v["cut"] = faces
    allp = np.vstack(v["visible"]) if v["visible"] else np.zeros((1, 2))
    v["bbox"] = (*allp.min(axis=0), *allp.max(axis=0))
    marks, axes = _axes_of_holes(kept, e, X)
    v["marks"] = [(np.array(k), r) for k, r in marks.items()]
    v["axes"] = axes
    return v


def half_section_view(solid, origin, normal, half, view="front", tol=1e-3):
    """A half section: one quarter removed, so one half of the view shows the outside
    and the other half the section, split by the symmetry line.

    The cutting plane passes through ``origin`` with ``normal`` towards the viewer;
    ``half`` points to the half that is drawn in section (ISO 128-3 prefers below a
    horizontal symmetry line, or right of a vertical one). Hidden lines are left out,
    and so is the edge the removed quarter leaves on the symmetry line, where the
    drawing has a centre line instead. Returns a view dict like ``section_view``.
    """
    import build123d as b
    e, X = _VIEW_DIRS[view]
    n, hd = _unit(normal), _unit(half)
    o = np.asarray(origin, float)
    bb = solid.bounding_box()
    big = 4*max(_v(bb.size))
    w = np.cross(n, hd)
    centre = o + 0.5*big*n + 0.5*big*hd
    box = b.Box(big, big, big)
    rot = b.Location(b.Plane(origin=tuple(centre), x_dir=tuple(n), z_dir=tuple(w)))
    kept = solid - rot*box
    v = _hlr(kept, e, X)
    o_s, hd_s = _project(o, e, X), _project(hd, e, X)

    def on_axis(P):
        return np.all(np.abs((P - o_s) @ _unit(hd_s)) < tol)
    v["visible"] = [P for P in v["visible"] if not on_axis(P)]
    v["hidden"] = []
    face = b.Face.make_rect(big, big, b.Plane(origin=tuple(o + 0.5*big*hd), x_dir=tuple(hd),
                                              z_dir=tuple(n)))
    cut = solid & face
    faces = []
    for f in cut.faces():
        polys = []
        for wire in [f.outer_wire()] + list(f.inner_wires()):
            pts = [wire.position_at(t) for t in np.linspace(0, 1, 200)]
            polys.append(np.array([_project(_v(p), e, X) for p in pts]))
        faces.append(polys)
    v["cut"] = faces
    allp = np.vstack(v["visible"]) if v["visible"] else np.zeros((1, 2))
    v["bbox"] = (*allp.min(axis=0), *allp.max(axis=0))
    marks, axes = _axes_of_holes(solid, e, X)
    v["marks"] = [(np.array(k), r) for k, r in marks.items()]
    v["axes"] = axes
    return v


def revolved(profile, axis="x"):
    """A solid of revolution from an (axial, radial) polygon, about the x (or z) axis.

    The profile is a turned part's outline above its axis, e.g. [(0, 0), (0, 25),
    (14, 25), ..., (56, 0)]; the ends on the axis close it.
    """
    import build123d as b
    if axis == "x":
        pts, ax3 = [(a, 0, r) for a, r in profile], b.Axis.X
    else:
        pts, ax3 = [(r, 0, a) for a, r in profile], b.Axis.Z
    return b.revolve(b.make_face(b.Polyline(*pts, close=True)), ax3, 360)
