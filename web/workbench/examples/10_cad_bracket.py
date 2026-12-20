# label: CAD · plate with a filleted bore (skfemx.cad)
# %% geometry
# Programmable CAD on the springrep B-rep kernel. Every face carries the names
# of the operations that made it ("plate.end", "bore.side", "round.round_0"),
# and later operations pick faces and edges by these names. Click a face in
# the viewer to insert its name into the script at the cursor.
from skfemx.cad import *

plate = extrude(rect(60, 40), 8, name="plate")
bore = extrude(circle(12), 10, plane=XY.offset(-1), name="bore")
part = (plate - bore).fillet(("plate.end", "bore.side"), 1.5, name="round")

# %% analysis
# Exact measures of the solid, and a STEP file (listed under Files)
print(part)
print("faces:", ", ".join(part.names()))
print("volume %.4f  area %.4f" % (part.volume, part.area))
print("centroid", part.centroid.round(6))
print("valid:", not part.check())
part.save("bracket.step")
