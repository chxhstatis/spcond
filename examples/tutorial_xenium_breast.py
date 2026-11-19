"""Run the fixed Xenium v1 Replicate 1 tutorial. Input folder is pinned by SHA-256."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import spcond as sc
from spcond.io import central_window, read_xenium


# Provider's numeric Cluster codes from clusters.csv; they are not cell-type annotations.
# Chosen before any spatial statistic is computed. Do not substitute another pair.
A, B = 1, 2
DRAWS = 199
FILES = {
    "cell_feature_matrix.h5": "681e1c1dfce0e517aa63a43dcdbe25df3de81498a3684f4168c9a8e166a48404",
    "cells.csv.gz": "8fc6f2b4c000c42ca97a1bb904a8d7608b33fa69ff86b1be0291016acbc2649c",
    "clusters.csv": "5075d153d93db0f36a47692be1ba44a0a3f0413363c4026e86bff949cfca096d",
    "experiment.xenium": "9ae8b95739f4b475e01c2f7d22ce17609813e76290794f190d8d9efe4235eac8",
}


def rng(seed):
    return np.random.Generator(np.random.PCG64(seed))


def finite(value):
    return float(value) if np.isfinite(value) else None


def run(path):
    if list(path.rglob("clusters.csv")) != [path / "clusters.csv"]:
        raise ValueError("Expected one unambiguous clusters.csv at input root")
    for name, expected in FILES.items():
        digest = sha256()
        with (path / name).open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Input checksum mismatch: {name}")
    declared = json.loads((path / "experiment.xenium").read_text())
    d = read_xenium(path, min_counts=20)
    xy, depth, neg, labels = (d[k] for k in ("xy", "depth", "neg", "clusters"))
    if not np.isfinite(labels).all():
        raise ValueError("Missing provider cluster after depth/coordinate filtering")
    w = central_window(xy, 8000)
    ctx = sc.SpatialContext(xy[w], depth[w])
    th = ctx.technical_field(neg[w], M=20)
    free = sc.niche_test(ctx, labels[w], A, B, technical=None, n_null=DRAWS, rng=rng(1))
    cond = sc.niche_test(ctx, labels[w], A, B, technical=th, n_null=DRAWS, rng=rng(2))
    axis = sc.evolution_test(ctx, labels[w], xy[w, 0], A, B, n_null=DRAWS, rng=rng(3), n_segments=5)
    single = dict(n=len(w), n_A=cond["n_A"], n_B=cond["n_B"], ratio=finite(cond["statistic"]),
                  p_free=finite(free["p"]), p_cond=finite(cond["p"]),
                  x_slope=finite(axis["statistic"]), p_x_slope=finite(axis["p"]))
    del ctx
    # A central 64k-cell region, not the entire section or eight independent samples.
    # Never silently substitute a smaller dataset for this demonstration.
    multi = None
    if len(xy) >= 64000:
        W = central_window(xy, 64000)
        result = sc.wholeslide_niche(xy[W], depth[W], neg[W], labels[W], A, B,
                                     cap=8000, n_null=DRAWS, method="acat", rng=rng(4))
        windows = [dict(n=x["n"], ratio=finite(x["statistic"]), p=finite(x["p"]))
                   for x in result["windows"]]
        multi = dict(n=len(W), windows=windows, n_finite=sum(x["p"] is not None for x in windows),
                     acat=finite(result["p"]))
    return dict(accession="GSM7780153", version=sc.__version__, declared_cells=declared["num_cells"],
                filtered_cells=len(xy), pair=[A, B], single=single, multi=multi)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.input), allow_nan=False, indent=2))
