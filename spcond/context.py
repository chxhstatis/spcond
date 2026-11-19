"""Spatial context shared by all tests: neighbour graphs, kNN pooling for the technical field, and 150 µm blocks.

Defaults: statistic radius 30 µm, covariate (large-scale composition) radius 150 µm, block size 150 µm, kNN pool of up
to 400 cells. These are the values the tests were benchmarked with; other values are outside the benchmarked range.
"""
import numpy as np
from scipy import sparse
from scipy.spatial import cKDTree

R_STAT = 30.0      # µm, neighbourhood used by the niche / evolution statistics
L_REG = 150.0      # µm, neighbourhood used for the large-scale composition covariates
L_BLOCK = 150.0    # µm, block size of the evolution null (and of block permutations in general)
KMAX = 400         # max cells pooled when estimating the technical field
MAX_CELLS_VALIDATED = 8000   # the tests are calibrated for regions of up to 8,000 cells


def zs(v):
    v = np.asarray(v, float)
    return (v - np.mean(v)) / (np.std(v) + 1e-12)


def _radius_graph(tree, n, r):
    P = tree.sparse_distance_matrix(tree, r, output_type="coo_matrix")
    A = sparse.coo_matrix((np.ones(len(P.data), np.float32), (P.row, P.col)), shape=(n, n)).tocsr()
    A.setdiag(0)
    A.eliminate_zeros()
    return A


class SpatialContext:
    """Geometry of one analysis region (one window of ≤8000 cells in the validated setting).

    Parameters
    ----------
    xy : (n, 2) array, cell centroids in µm.
    depth : (n,) array, per-cell total gene-expression counts (must be >0).
    r_stat, l_reg, l_block, kmax : see module constants (benchmarked defaults).
    """

    def __init__(self, xy, depth, r_stat=R_STAT, l_reg=L_REG, l_block=L_BLOCK, kmax=KMAX):
        self.xy = np.asarray(xy, float)
        self.D = np.asarray(depth, float)
        if self.xy.ndim != 2 or self.xy.shape[1] != 2:
            raise ValueError("xy must be (n, 2)")
        if len(self.D) != len(self.xy):
            raise ValueError("depth and xy differ in length")
        if np.any(self.D <= 0):
            raise ValueError("depth must be positive (filter cells first)")
        self.n = n = len(self.xy)
        self.r_stat, self.l_reg, self.l_block = r_stat, l_reg, l_block
        lg = np.log(self.D)
        self.lDc = lg - lg.mean()
        self.tree = cKDTree(self.xy)
        self.NB = _radius_graph(self.tree, n, r_stat)
        self.deg = np.asarray(self.NB.sum(1)).ravel()
        self.NBreg = _radius_graph(self.tree, n, l_reg)
        self.degreg = np.maximum(np.asarray(self.NBreg.sum(1)).ravel(), 1)
        _, self.idxK = self.tree.query(self.xy, min(kmax, n))         # includes the cell itself, sorted by distance
        self.cumD = np.cumsum(self.D[self.idxK], 1)
        self.RI = np.arange(n)
        gx = np.floor((self.xy[:, 0] - self.xy[:, 0].min()) / l_block).astype(int)
        gy = np.floor((self.xy[:, 1] - self.xy[:, 1].min()) / l_block).astype(int)
        self.block_id = gx * (gy.max() + 1) + gy
        self.blocks = [np.where(self.block_id == u)[0] for u in np.unique(self.block_id)]

    # ---------------- technical field ----------------
    def technical_field(self, neg_counts, M=20):
        """Adaptive-pooled technical field T̂ from per-cell counts of non-gene (negative-control / blank) probes.

        For each cell, pool its nearest neighbours (≥21 cells, up to `kmax`) until the expected probe count reaches M,
        then T̂ = z-score of log((pooled probe counts + 0.5) / pooled depth).
        """
        F = np.asarray(neg_counts, float)
        if len(F) != self.n:
            raise ValueError("neg_counts length differs from n")
        lam_hat = float(F.sum() / self.D.sum())
        ok = lam_hat * self.cumD >= M
        k = np.where(ok.any(1), ok.argmax(1) + 1, self.idxK.shape[1])
        k = np.maximum(k, 21)
        pooled = np.log((np.cumsum(F[self.idxK], 1)[self.RI, k - 1] + 0.5) / self.cumD[self.RI, k - 1])
        return zs(pooled)

    def check(self, warn=True):
        """Report whether the region is inside the validated range."""
        msg = []
        if self.n > MAX_CELLS_VALIDATED:
            msg.append(f"region has {self.n} cells > {MAX_CELLS_VALIDATED}: use spcond.wholeslide_*")
        if (self.deg > 0).mean() < 0.5:
            msg.append("fewer than half of the cells have a neighbour within r_stat: check units (µm)")
        if warn:
            for m in msg:
                print("[spcond] warning:", m)
        return msg
