# label: CAD · flanged tube: unions, fillets, holes, chamfers
# %% geometry
import numpy as np
from skfemx.cad import *

LEN, FLANGE = 56.0, 6.0
top = LEN - FLANGE
body = cylinder(32, FLANGE, name="base")
body = body + cylinder(14, top - FLANGE, base=(0, 0, FLANGE), name="tube")
body = body + cylinder(32, FLANGE, base=(0, 0, top), name="top")
body = body.fillet([("base.end", "tube.side"), ("top.start", "tube.side")], 4, name="root")
body = body - cylinder(10.5, LEN + 2, base=(0, 0, -1), name="bore")
# six bolt holes through each flange, cut at once
holes = [cylinder(3.3, FLANGE + 2, base=(24.5 * np.cos(a), 24.5 * np.sin(a), z), name="bolt")
         for z in (-1, top - 1) for a in np.arange(6) * np.pi / 3]
body = difference(body, holes)
tube = body.chamfer([("base.start", "bore.side"), ("top.end", "bore.side")], 1.5, name="lead")

# %% analysis
print(tube)
print("bolt holes:", len(tube.faces("bolt.side")))
print("mass properties (unit density): volume %.3f, centroid %s" % (tube.volume, tube.centroid.round(9)))
print("inertia about the centroid:\n", tube.inertia.round(1))
