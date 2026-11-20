"""Every element of mechanicskit.drawing on one A3 sheet, for checking against the standards."""
from pathlib import Path
import numpy as np
import build123d as b
from mechanicskit import drawing as dw

out = Path(__file__).with_name("symbols.svg")
fig, ax = dw.sheet("A3", title={"Title": "Symbol test sheet", "Identification number": "MK-DRW-001",
                                "Document type": "Part drawing", "Material": "PETG",
                                "General tolerances": "ISO 2768-m", "Created by": "MC",
                                "Legal owner": "Jönköping University", "Revision": "A",
                                "Date of issue": "2026-11-12", "Document status": "Draft"})

# a bracket: plate 60 x 40 x 8 with an upright 8 x 40 x 30 and two holes
plate = b.Box(60, 40, 8, align=(b.Align.MIN, b.Align.MIN, b.Align.MIN))
up = b.Box(8, 40, 30, align=(b.Align.MIN, b.Align.MIN, b.Align.MIN))
part = plate + up
part -= b.Pos(38, 20, 0)*b.Cylinder(5, 8, align=(b.Align.CENTER, b.Align.CENTER, b.Align.MIN))
part -= b.Pos(0, 20, 20)*b.Rot(0, 90, 0)*b.Cylinder(4, 8, align=(b.Align.CENTER, b.Align.CENTER, b.Align.MIN))

views = dw.ortho_views(part, ("front", "top", "left"))
org = dw.layout(views, gap=20, method="first", front_at=(40, 190))
V = {k: dw.draw_view(ax, views[k], org[k]) for k in views}
F, T = V["front"], V["top"]
dw.dim(ax, F((0, 0)), F((60, 0)), offset=-10, direction="h")
dw.dim(ax, F((60, 0)), F((60, 8)), offset=8, direction="v")
dw.dim(ax, F((0, 0)), F((0, 30)), offset=8, direction="v")
dw.dim_chain(ax, [T((0, 0)), T((8, 0)), T((38, 0)), T((60, 0))], offset=-10)
dw.dim(ax, T((0, 20)), T((38, 20)), offset=-37, direction="h", tol=0.1)
dw.dim_diameter(ax, T((38, 20)), 5, angle=125, through=False, tol="H7")
dw.dim(ax, T((60, 0)), T((60, 40)), offset=10, direction="v", tol=(0.1, -0.05))
dw.dim_radius(ax, (300, 230), 10, angle=60, from_centre=True)
dw.arc(ax, (300, 230), 10, 0, 120)
dw.dim_angle(ax, (280, 160), 25, 0, 30)
dw.line(ax, [(280, 160), (310, 160)]); dw.line(ax, [(280, 160), (280 + 30*np.cos(np.pi/6), 160 + 30*np.sin(np.pi/6))])

# section of the bracket through the hole, seen from the front
sec = dw.section_view(part, (0, 20, 0), (0, -1, 0), "front")
S = dw.draw_view(ax, sec, (200, 230))
for faces in sec["cut"]:
    dw.hatch(ax, [S(P) for P in faces])
dw.view_label(ax, S((30, 40)), "A-A")
dw.cutting_plane(ax, [T((-5, 20)), T((65, 20))], "A", toward=1)

# symbols row
dw.projection_symbol(ax, (40, 60), "first", h=5); dw.text(ax, (40, 48), "first angle", h=2.5)
dw.projection_symbol(ax, (80, 60), "third", h=5); dw.text(ax, (80, 48), "third angle", h=2.5)
dw.line(ax, [(110, 55), (160, 55)])
dw.surface_texture(ax, (120, 55), 90, "Ra 1.6")
dw.surface_texture(ax, (150, 55), 90, process="no_removal")
for i, k in enumerate(["straightness", "flatness", "circularity", "cylindricity", "parallelism",
                       "perpendicularity", "angularity", "position", "concentricity", "symmetry",
                       "runout", "total_runout", "profile_line", "profile_surface"]):
    dw.feature_frame(ax, (30 + 30*(i % 7), 95 - 12*(i//7)), k, 0.05, ("A",) if i % 2 else ())
dw.line(ax, [(170, 60), (200, 60)])
dw.datum(ax, (185, 60), (0, -1), "A")
dw.balloon(ax, (230, 60), (240, 75), 3)
dw.thread_side(ax, 260, 290, 120, 10, 8.4)
dw.thread_end(ax, (305, 120), 10, 8.4)
dw.centre_line(ax, (260, 120), (290, 120))
dw.thread_end(ax, (330, 120), 10, 8.4, external=False)
dw.break_line(ax, (350, 140), (350, 100))
dw.detail_circle(ax, F((8, 8)), 6, "B")
dw.leader(ax, (330, 230), (345, 245), "2x 45°")
dw.parts_list(ax, (ax.frame_mm[2], ax.frame_mm[1] + 40), [(1, 1, "Bracket", "MB-001", "PETG"),
                                                         (2, 2, "Screw M5x12", "ISO 4762", "Steel 8.8")])
dw.save(fig, out)
print("wrote", out)
