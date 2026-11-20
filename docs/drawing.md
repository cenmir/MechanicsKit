# mechanicskit.drawing

Technical drawings to ISO, for the Technical Drawings part of the mechanics book.

**Units.** Everything is in paper millimetres. `canvas(w, h)` and `sheet(size)` make a figure
where one data unit is one millimetre of paper, so line widths (`WIDE` 0.5, `NARROW` 0.25),
arrowheads (`ARROW_LEN` 3) and lettering (`H` 3.5) come out at their true size. A view at a
scale other than 1:1 goes through `View(ax, origin, scale)`; give dimensions `scale=` so they
print model millimetres. Save with `drawing.save(fig, path)` (not `sketch_extra.save_svg`,
which crops), or `tight=True` for a book figure of a single view or symbol.

**Views from a solid.** Model z is up and the front view looks along +y.

```python
views = dw.ortho_views(part, ("front", "top", "left"))
org = dw.layout(views, gap=20, method="first", front_at=(60, 180))
V = {k: dw.draw_view(ax, views[k], org[k]) for k in views}
dw.dim(ax, V["front"]((0, 0)), V["front"]((60, 0)), offset=-10, direction="h")
sec = dw.section_view(part, origin=(0, 20, 0), normal=(0, -1, 0), view="front")
S = dw.draw_view(ax, sec, (250, 180))
for face in sec["cut"]:
    dw.hatch(ax, [S(P) for P in face])
```

Hidden lines, centre marks (holes seen end on) and centre lines (holes seen from the side)
come from the solid, so views always agree.

**House style.** The proportions the standards give in terms of the line width or the
lettering height are module constants (`ARROW_ANGLE`, `EXT_OVER`, `EXT_GAP`, `HATCH_SPACING`,
`DECIMAL`, ...). Values still to be checked against the standard texts are marked in
`~/mechanics/Drawings/_PLAN.md`.

**Test sheet.** `examples/drawing/symbols.py` draws every element on one A3 sheet.
