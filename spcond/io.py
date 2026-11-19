"""Readers for vendor outputs, with the cell filtering used in the benchmark:
keep cells with ≥20 gene-expression counts and finite coordinates; depth = gene counts; neg = summed counts of all
non-gene features (negative-control probes, negative-control codewords, blank / unassigned codewords).
"""
import glob
import numpy as np
import pandas as pd
from scipy import sparse


def read_xenium(path, min_counts=20):
    """10x Xenium output folder with cell_feature_matrix.h5 and cells.csv.gz (optionally clusters.csv)."""
    import h5py
    with h5py.File(f"{path}/cell_feature_matrix.h5", "r") as f:
        m = f["matrix"]
        M = sparse.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=tuple(m["shape"][:])).T.tocsr()
        ft = np.array([x.decode() for x in m["features"]["feature_type"][:]])
        bc = np.array([x.decode() for x in m["barcodes"][:]])
    c = pd.read_csv(f"{path}/cells.csv.gz")
    c.columns = [x.strip('"') for x in c.columns]
    c["cell_id"] = c["cell_id"].astype(str)
    c = c.set_index("cell_id").reindex(bc)
    xy = c[["x_centroid", "y_centroid"]].to_numpy(float)
    ge = ft == "Gene Expression"
    depth = np.asarray(M[:, np.where(ge)[0]].sum(1)).ravel().astype(float)
    neg = np.asarray(M[:, np.where(~ge)[0]].sum(1)).ravel().astype(float)
    ok = np.isfinite(xy).all(1) & (depth >= min_counts)
    out = dict(xy=xy[ok], depth=depth[ok], neg=neg[ok], barcodes=bc[ok], platform="Xenium")
    try:
        cl = pd.read_csv(glob.glob(f"{path}/**/clusters.csv", recursive=True)[0])
        cl["Barcode"] = cl["Barcode"].astype(str)
        out["clusters"] = cl.set_index("Barcode").reindex(bc[ok])["Cluster"].to_numpy()
    except (IndexError, KeyError):
        pass
    return out


def read_cosmx(path, min_counts=20, pixel_um=0.18):
    """NanoString CosMx flat files (*_exprMat_file.csv, *_metadata_file.csv). Pixel size per the vendor README of the
    dataset (0.18 µm for the public NSCLC set; check yours)."""
    e = glob.glob(f"{path}/**/*_exprMat_file.csv", recursive=True)[0]
    mt = glob.glob(f"{path}/**/*_metadata_file.csv", recursive=True)[0]
    E = pd.read_csv(e); E.columns = [c.strip('"') for c in E.columns]
    Mt = pd.read_csv(mt); Mt.columns = [c.strip('"') for c in Mt.columns]
    E = E[E["cell_ID"] != 0]
    J = E.merge(Mt[["fov", "cell_ID", "CenterX_global_px", "CenterY_global_px"]], on=["fov", "cell_ID"], how="inner")
    feat = [c for c in E.columns if c not in ("fov", "cell_ID")]
    ge = ~np.char.startswith(np.array(feat).astype(str), "NegPrb")
    X = J[feat].to_numpy(np.float32)
    xy = J[["CenterX_global_px", "CenterY_global_px"]].to_numpy(float) * pixel_um
    depth = X[:, ge].sum(1).astype(float); neg = X[:, ~ge].sum(1).astype(float)
    ok = depth >= min_counts
    return dict(xy=xy[ok], depth=depth[ok], neg=neg[ok], cell=(J["fov"].astype(str) + "_" + J["cell_ID"].astype(str)).to_numpy()[ok],
                platform="CosMx")


def central_window(xy, n_cells):
    """Indices of a spatially contiguous square window of `n_cells` cells around the coordinate median (density kept)."""
    xy = np.asarray(xy, float)
    if len(xy) <= n_cells:
        return np.arange(len(xy))
    c0 = np.median(xy, 0); d = np.abs(xy - c0).max(1); h = np.partition(d, n_cells - 1)[n_cells - 1]
    return np.where(d <= h)[0][:n_cells]
