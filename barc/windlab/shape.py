"""Cartesian lattice and polygon intersection."""
import numpy as np

C = np.array(((0, 0), (1, 0), (0, 1), (-1, 0), (0, -1),
              (1, 1), (-1, 1), (-1, -1), (1, -1)), dtype=np.int32)
CX, CY = C.T
OPP = np.array([0, 3, 4, 1, 2, 7, 8, 5, 6], dtype=np.int32)


def _clip(dist, normals, eps):
    """Clip p-t*C[q] against all supporting half planes, 0 <= t <= 1."""
    cuts = np.zeros((len(dist), 9), dtype=np.float64)
    for q in range(1, 9):
        # For each face, points in the solid satisfy dist - t * speed <= 0.
        speed = normals @ C[q]
        pos, neg = speed > 1e-14, speed < -1e-14
        entry = np.max(dist[:, pos] / speed[pos], axis=1)
        leave = np.min(dist[:, neg] / speed[neg], axis=1)
        hit = ((entry > 0) & (entry <= 1 + eps) & (leave >= entry - eps)
               & np.all(dist[:, ~(pos | neg)] <= eps, axis=1))
        cuts[hit, q] = np.minimum(1.0, entry[hit])
    return cuts
