import numpy as np

class DMesh:
    def compute(self, mesh):

        degenerate = np.sum(mesh.area_faces < 1e-6)
        m4 = degenerate / len(mesh.faces) if len(mesh.faces) else 0

        edges = mesh.edges_sorted
        unique_edges, counts = np.unique(edges, return_counts=True, axis=0)

        nonmanifold = np.sum(counts > 2)
        m1 = nonmanifold / len(unique_edges) if len(unique_edges) else 0

        boundary = np.sum(counts == 1)
        m5 = boundary / len(unique_edges) if len(unique_edges) else 0

        gamma = [0.25, 0.30, 0.15, 0.15, 0.15]

        d_mesh = (
            gamma[0]*m1 +
            gamma[3]*m4 +
            gamma[4]*m5
        )

        return d_mesh
