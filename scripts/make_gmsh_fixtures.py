"""Generate the small Gmsh test fixtures in tests/data/ (needs `pip install gmsh`).

    python scripts/make_gmsh_fixtures.py

Files: <shape>_<order>_<version>_<ascii|bin>.msh for a unit square (triangles,
quadrilaterals) and a unit cube (tetrahedra, hexahedra) with named physical
groups for the sides and two subdomains.
"""
import os
import sys

import gmsh

OUT = os.path.join(os.path.dirname(__file__), "..", "tests", "data")


def square(recombine):
    occ = gmsh.model.occ
    a = occ.addRectangle(0, 0, 0, 0.5, 1)
    b = occ.addRectangle(0.5, 0, 0, 0.5, 1)
    occ.fragment([(2, a)], [(2, b)])
    occ.synchronize()
    surfs = gmsh.model.getEntities(2)
    left_s = [s for d, s in surfs if gmsh.model.occ.getCenterOfMass(2, s)[0] < 0.5]
    right_s = [s for d, s in surfs if gmsh.model.occ.getCenterOfMass(2, s)[0] > 0.5]
    gmsh.model.addPhysicalGroup(2, left_s, 10, "left_half")
    gmsh.model.addPhysicalGroup(2, right_s, 11)  # unnamed: tag "11"
    curves = gmsh.model.getEntities(1)
    side = {}
    for _, c in curves:
        x, y, _ = gmsh.model.occ.getCenterOfMass(1, c)
        key = "left" if x < 1e-9 else "right" if x > 1 - 1e-9 else "bottom" if y < 1e-9 else "top" if y > 1 - 1e-9 else "middle"
        side.setdefault(key, []).append(c)
    for i, (k, cs) in enumerate(sorted(side.items())):
        gmsh.model.addPhysicalGroup(1, cs, 20 + i, k)
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.25)
    if recombine:
        for _, c in curves:
            gmsh.model.mesh.setTransfiniteCurve(c, 4)
        for s in left_s + right_s:
            gmsh.model.mesh.setTransfiniteSurface(s)
            gmsh.model.mesh.setRecombine(2, s)


def cube(hexes):
    occ = gmsh.model.occ
    a = occ.addBox(0, 0, 0, 0.5, 1, 1)
    b = occ.addBox(0.5, 0, 0, 0.5, 1, 1)
    occ.fragment([(3, a)], [(3, b)])
    occ.synchronize()
    vols = gmsh.model.getEntities(3)
    gmsh.model.addPhysicalGroup(3, [v for _, v in vols if occ.getCenterOfMass(3, v)[0] < 0.5], 1, "left_half")
    gmsh.model.addPhysicalGroup(3, [v for _, v in vols if occ.getCenterOfMass(3, v)[0] > 0.5], 2, "right_half")
    faces = gmsh.model.getEntities(2)
    side = {}
    for _, f in faces:
        x, y, z = occ.getCenterOfMass(2, f)
        key = ("left" if x < 1e-9 else "right" if x > 1 - 1e-9 else "bottom" if z < 1e-9 else
               "top" if z > 1 - 1e-9 else "front" if y < 1e-9 else "back" if y > 1 - 1e-9 else "middle")
        side.setdefault(key, []).append(f)
    for i, (k, fs) in enumerate(sorted(side.items())):
        gmsh.model.addPhysicalGroup(2, fs, 30 + i, k)
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.5 if hexes else 1.2)
    gmsh.option.setNumber("Mesh.MeshSizeMin", 0.5 if hexes else 1.0)
    if hexes:
        for _, c in gmsh.model.getEntities(1):
            gmsh.model.mesh.setTransfiniteCurve(c, 3)
        for _, f in faces:
            gmsh.model.mesh.setTransfiniteSurface(f)
            gmsh.model.mesh.setRecombine(2, f)
        for _, v in vols:
            gmsh.model.mesh.setTransfiniteVolume(v)


def main():
    gmsh.initialize(sys.argv[:1], readConfigFiles=False)
    gmsh.option.setNumber("General.Terminal", 0)
    os.makedirs(OUT, exist_ok=True)
    for shape, build, dim in [("tri", lambda: square(False), 2), ("quad", lambda: square(True), 2),
                              ("tet", lambda: cube(False), 3), ("hex", lambda: cube(True), 3)]:
        for order in (1, 2):
            gmsh.model.add(f"{shape}{order}")
            build()
            gmsh.model.mesh.generate(dim)
            if order == 2:
                gmsh.model.mesh.setOrder(2)
            for version in ("2.2", "4.1"):
                for binary in (0, 1):
                    if order == 2 and binary:
                        continue
                    gmsh.option.setNumber("Mesh.MshFileVersion", float(version))
                    gmsh.option.setNumber("Mesh.Binary", binary)
                    name = f"{shape}_p{order}_v{version.replace('.', '')}_{'bin' if binary else 'ascii'}.msh"
                    gmsh.write(os.path.join(OUT, name))
            gmsh.model.remove()
    gmsh.finalize()


if __name__ == "__main__":
    main()
