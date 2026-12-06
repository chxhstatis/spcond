"""Spatial context shared by all tests: neighbour graphs, kNN pooling for the technical field, and 150 µm blocks.

Defaults: statistic radius 30 µm, covariate (large-scale composition) radius 150 µm, block size 150 µm, kNN pool of up
to 400 cells. These are the values the tests were benchmarked with; other values are outside the benchmarked range.
"""
import warnings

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
    # Both radii are open at zero: coincident centroids are not positive-distance edges.
    keep = P.data > 0
    return sparse.csr_matrix((np.ones(np.count_nonzero(keep), np.float32),
                              (P.row[keep], P.col[keep])), shape=(n, n))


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
        if not len(self.xy) or not np.isfinite(self.xy).all():
            raise ValueError("xy must contain at least one cell and finite coordinates")
        if self.D.shape != (len(self.xy),) or not np.isfinite(self.D).all() or np.any(self.D <= 0):
            raise ValueError("depth must be a finite positive vector with one value per cell")
        if not np.isfinite([r_stat, l_reg, l_block]).all() or not 0 < r_stat < l_reg or l_block <= 0:
            raise ValueError("require finite 0 < r_stat < l_reg and positive l_block")
        if not isinstance(kmax, (int, np.integer)) or kmax < 1:
            raise ValueError("kmax must be a positive integer")
        self.n = n = len(self.xy)
        self.r_stat, self.l_reg, self.l_block = r_stat, l_reg, l_block
        lg = np.log(self.D)
        self.lDc = lg - lg.mean()
        self.tree = cKDTree(self.xy)
        self.NB = _radius_graph(self.tree, n, r_stat)
        self.deg = np.asarray(self.NB.sum(1)).ravel()
        self.NBreg_full = self.NBreg = _radius_graph(self.tree, n, l_reg)
        self.degreg = np.maximum(np.asarray(self.NBreg_full.sum(1)).ravel(), 1)
        self.NBann = (self.NBreg_full - self.NB).tocsr()
        self.NBann.eliminate_zeros()
        self.degann = np.maximum(np.asarray(self.NBann.sum(1)).ravel(), 1)
        self.RI = np.arange(n)
        k = min(kmax, n)
        self.idxK = self.tree.query(self.xy, k)[1].reshape(n, k)
        # Include the focal cell exactly once, first, even if a zero-distance tie
        # excluded it at the query cutoff. Other entries stay in distance order.
        tied = np.flatnonzero(self.idxK[:, 0] != self.RI)
        if tied.size:
            pos = (self.idxK[tied] == tied[:, None]).argmax(axis=1)
            self.idxK[tied, pos] = self.idxK[tied, 0]
            self.idxK[tied, 0] = tied
        self.cumD = np.cumsum(self.D[self.idxK], 1)
        gx = np.floor((self.xy[:, 0] - self.xy[:, 0].min()) / l_block).astype(int)
        gy = np.floor((self.xy[:, 1] - self.xy[:, 1].min()) / l_block).astype(int)
        self.block_id = gx * (gy.max() + 1) + gy
        self.blocks = [np.where(self.block_id == u)[0] for u in np.unique(self.block_id)]

    # ---------------- technical field ----------------
    def technical_field(self, neg_counts, M=20):
        """Adaptive-pooled technical field T̂ from per-cell counts of non-gene (negative-control / blank) probes.

        For each cell, pool the focal cell and its nearest neighbours (minimum 21 cells when available,
        up to `kmax`) until the expected probe count reaches M, then z-score the log probe/depth ratio.
        All-zero counts warn and return None: no technical field is identifiable.
        """
        F = np.asarray(neg_counts, float)
        if F.shape != (self.n,) or not np.isfinite(F).all() or np.any(F < 0):
            raise ValueError("neg_counts must be a finite nonnegative vector with one value per cell")
        if not np.isfinite(M) or M <= 0:
            raise ValueError("M must be positive and finite")
        total = F.sum()
        if total == 0:
            warnings.warn("All control counts are zero; no technical field is available (use N3_comp).",
                          UserWarning, stacklevel=2)
            return None
        lam_hat = float(total / self.D.sum())
        ok = lam_hat * self.cumD >= M
        k = np.where(ok.any(1), ok.argmax(1) + 1, self.idxK.shape[1])
        k = np.maximum(k, min(21, self.idxK.shape[1]))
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
