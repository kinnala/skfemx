# label: CAD · two parts imprinted: conformal contact faces
# %% geometry
# A block resting on a plate. assembly() keeps the parts apart but splits the
# plate's top face where the block stands on it, so both parts share the
# contact face: a mesh of the assembly will conform across it.
from skfemx.cad import *

plate = box((40, 30, 4), origin=(-20, -15, -4), name="plate")
block = box((16, 10, 12), origin=(-8, -5, 0), name="block").fillet(("block.end", "block.u_max"), 2, name="r")
asm = assembly(plate=plate, block=block)

# %% analysis
print(asm)
for a, fa, b, fb in asm.contacts:
    print("contact: %s %s  <->  %s %s" % (a, asm[a].face_names[fa], b, asm[b].face_names[fb]))
print("the plate's top is now", len(asm["plate"].faces("plate.end")), "faces")
asm.show(title="assembly · coloured by part")
