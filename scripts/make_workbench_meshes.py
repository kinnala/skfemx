"""Generate the Gmsh meshes of the Workbench examples (web/workbench/examples).

Requires the ``gmsh`` Python package. Run from the repository root:

    python scripts/make_workbench_meshes.py
"""
import gmsh

OUT = "web/workbench/examples/"


def plate_with_hole():
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("plate")
    occ = gmsh.model.occ
    rect = occ.addRectangle(0, 0, 0, 4, 1)
    hole = occ.addDisk(1.5, 0.5, 0, 0.25, 0.25)
    occ.cut([(2, rect)], [(2, hole)])
    occ.synchronize()
    curves = {"left": [], "right": [], "top": [], "bottom": [], "hole": []}
    for _, c in gmsh.model.getEntities(1):
        x0, y0, _, x1, y1, _ = gmsh.model.getBoundingBox(1, c)
        if x1 < 1e-6:
            curves["left"].append(c)
        elif x0 > 4 - 1e-6:
            curves["right"].append(c)
        elif y0 > 1 - 1e-6:
            curves["top"].append(c)
        elif y1 < 1e-6:
            curves["bottom"].append(c)
        else:
            curves["hole"].append(c)
    for name, cs in curves.items():
        gmsh.model.addPhysicalGroup(1, cs, name=name)
    surf = [s for _, s in gmsh.model.getEntities(2)]
    gmsh.model.addPhysicalGroup(2, surf, name="plate")
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.12)
    gmsh.model.mesh.field.add("Distance", 1)
    gmsh.model.mesh.field.setNumbers(1, "CurvesList", curves["hole"])
    gmsh.model.mesh.field.add("Threshold", 2)
    gmsh.model.mesh.field.setNumber(2, "InField", 1)
    gmsh.model.mesh.field.setNumber(2, "SizeMin", 0.04)
    gmsh.model.mesh.field.setNumber(2, "SizeMax", 0.12)
    gmsh.model.mesh.field.setNumber(2, "DistMin", 0.02)
    gmsh.model.mesh.field.setNumber(2, "DistMax", 0.6)
    gmsh.model.mesh.field.setAsBackgroundMesh(2)
    gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
    gmsh.model.mesh.generate(2)
    gmsh.option.setNumber("Mesh.MshFileVersion", 4.1)
    gmsh.write(OUT + "plate_with_hole.msh")
    gmsh.finalize()


def two_materials():
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("block")
    occ = gmsh.model.occ
    a = occ.addBox(0, 0, 0, 1, 1, 1)
    b = occ.addBox(1, 0, 0, 1, 1, 1)
    occ.fragment([(3, a)], [(3, b)])
    occ.synchronize()
    gmsh.model.addPhysicalGroup(3, [a], name="copper")
    gmsh.model.addPhysicalGroup(3, [b], name="steel")
    hot, cold = [], []
    for _, s in gmsh.model.getEntities(2):
        x0, _, _, x1, _, _ = gmsh.model.getBoundingBox(2, s)
        if x1 < 1e-6:
            hot.append(s)
        elif x0 > 2 - 1e-6:
            cold.append(s)
    gmsh.model.addPhysicalGroup(2, hot, name="hot")
    gmsh.model.addPhysicalGroup(2, cold, name="cold")
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.16)
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.2)
    gmsh.model.mesh.generate(3)
    gmsh.option.setNumber("Mesh.MshFileVersion", 2.2)
    gmsh.write(OUT + "two_materials.msh")
    gmsh.finalize()


if __name__ == "__main__":
    plate_with_hole()
    two_materials()
