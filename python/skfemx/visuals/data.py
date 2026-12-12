"""Sampling of meshes and fields for visualization (see ``sample``)."""

import numpy as np


class FacetMesh:
    """A set of facets of a mesh as a mesh of one dimension lower, embedded in
    the space of the parent mesh (returned by ``Mesh.boundary_tags``)."""

    def __init__(self, mesh, facets):
        self.parent = mesh
        self.facet_indices = np.asarray(facets, dtype=np.int64)
        self.p = mesh.p
        self.t = mesh.facets[:, self.facet_indices]
        self.nelements = len(self.facet_indices)
        self.nvertices = self.p.shape[1]

    def dim(self):
        return self.parent.dim() - 1

    def __repr__(self):
        return f"<FacetMesh with {self.nelements} facets of {self.parent!r}>"
