"""Spatial count readers. Gene depth never includes control counts.

Rule R-x excludes non-gene targets from a Xenium add-on design, not all
deprecated codewords, nor all features marked ``source.category=current``.
Composition is reported as a fraction of *counts*, before and after R-x.
"""
import glob
import json
from pathlib import Path
import re
import warnings
import numpy as np
import pandas as pd
from scipy import sparse


_TYPES = {
    "gene": "gene", "gene expression": "gene",
    "negative control": "targetless_negative", "negative control probe": "targetless_negative",
    "negative control codeword": "negative_control_codeword",
    "blank": "blank_codeword", "blank codeword": "blank_codeword", "unassigned codeword": "blank_codeword",
    "deprecated codeword": "deprecated_codeword", "genomic control": "genomic_control",
    "genomic control probe": "genomic_control",
}


def _kind(value):
    return _TYPES.get(str(value).lower().replace("_", " ").strip(), "unknown")


def _name_kind(name):
    # Name-only calls are used by flat-file readers and are never called verified.
    for prefix, kind in (("negcontrolprobe", "targetless_negative"), ("negprb", "targetless_negative"),
                         ("negcontrolcodeword", "negative_control_codeword"), ("blank", "blank_codeword"),
                         ("unassignedcodeword", "blank_codeword"), ("deprecatedcodeword", "deprecated_codeword"),
                         ("intergenic_region_", "genomic_control")):
        if name.lower().startswith(prefix):
            return kind
    return "gene"


def _panel_name(name):
    # Vendor releases differ in zero-padding of numeric codeword IDs.
    return re.sub(r"(?i)(codeword_)0+(?=\d+$)", r"\1", str(name))


def rule_rx(feature_names, feature_types=None, *, panel=None, feature_ids=None):
    """Build column-aligned masks from matrix features and a Xenium panel (dict or JSON path).

    Blank/unassigned and negative control codewords need not appear in the design
    target list. Unknown feature types are reported but not pooled. A missing
    panel, unmapped designed features, or ambiguous provenance is unverified.
    ``probe_bearing`` is a separate annotation, not an exclusion rule.
    """
    names = np.asarray(feature_names, str)
    if names.ndim != 1:
        raise ValueError("feature_names must be one-dimensional")
    if feature_types is not None and np.shape(feature_types) != names.shape:
        raise ValueError("feature_types must align with feature_names")
    ids = names if feature_ids is None else np.asarray(feature_ids, str)
    if ids.shape != names.shape:
        raise ValueError("feature_ids must align with feature_names")
    category = np.array([_kind(t) for t in feature_types] if feature_types is not None
                        else [_name_kind(s) for s in names], dtype=object)
    add_on = np.zeros(len(names), bool)
    coverage = np.full(len(names), np.nan)
    matched = np.zeros(len(names), bool)
    panel_type = None
    source = "feature_types_only" if feature_types is not None else "name_inference_only"
    verified = False
    if panel is not None:
        if isinstance(panel, (str, Path)):
            with open(panel, encoding="utf-8") as stream:
                panel = json.load(stream)
        payload = panel.get("payload", panel)
        targets = payload.get("targets")
        if not isinstance(targets, list) or not targets:
            raise ValueError("gene_panel.json missing non-empty targets list")
        panel_type = payload.get("panel", {}).get("type", {}).get("descriptor")
        source = "gene_panel.json"
        lookup = {}
        for target in targets:
            spec = target["type"]
            record = (_kind(spec["descriptor"]), target.get("source", {}).get("category"),
                      target.get("info", {}).get("gene_coverage"))
            for key in {spec["data"].get("name"), spec["data"].get("id")} - {None}:
                lookup.setdefault(_panel_name(key), []).append(record)
        verified = panel_type in {"predesigned", "add_on", "standalone", "custom"}
        for i, (name, fid) in enumerate(zip(names, ids)):
            records = lookup.get(_panel_name(name)) or lookup.get(_panel_name(fid))
            if not records:
                # These codes have no designed target record; all others need a match.
                verified &= feature_types is not None and category[i] in {"blank_codeword", "negative_control_codeword"}
                continue
            matched[i] = True
            kinds = {r[0] for r in records}
            if len(kinds) != 1:
                raise ValueError(f"conflicting target descriptors in gene_panel.json for {name}")
            kind = kinds.pop()
            if feature_types is not None and category[i] != "unknown" and kind != category[i]:
                raise ValueError(f"matrix and panel disagree about the feature type of {name}")
            category[i] = kind
            provenance = {r[1] for r in records}
            verified &= provenance <= {"base", "current"} and kind != "unknown"
            add_on[i] = panel_type == "add_on" and "current" in provenance
            known = [r[2] for r in records if r[2] is not None]
            if known:
                coverage[i] = sum(known)
    gene = category == "gene"
    return dict(feature_names=names, category=category, gene_mask=gene,
                control_mask=~gene & ~add_on & (category != "unknown"),
                add_on=add_on, panel_matched=matched, probe_bearing=coverage > 0,
                gene_coverage=coverage, metadata_verified=bool(verified), source=source,
                panel_type=panel_type)


def _slide(matrix, xy, ids, rule, platform, min_counts, warn):
    X = sparse.csr_matrix(matrix)
    xy = np.asarray(xy, float)
    ids = np.asarray(ids, str)
    if X.shape != (len(ids), len(rule["category"])) or xy.shape != (len(ids), 2):
        raise ValueError("matrix, feature metadata, coordinates and cell IDs must align")
    if not np.isfinite(min_counts) or min_counts < 0 or (X.data.size and X.data.min() < 0):
        raise ValueError("min_counts and counts must be finite and nonnegative")
    if np.issubdtype(X.dtype, np.floating):
        for chunk in np.array_split(X.data, max(1, (len(X.data) + 999999) // 1000000)):
            if not np.isfinite(chunk).all() or np.any(chunk != np.floor(chunk)):
                raise ValueError("expected finite raw integer counts, not normalized expression")
    gene = rule["gene_mask"]
    genes = X if gene.all() else X[:, gene]
    depth = np.asarray(genes.sum(1)).ravel()
    ok = np.isfinite(xy).all(1) & (depth >= min_counts) & (depth > 0)
    nongene = ~gene
    included = rule["control_mask"]
    others = X[:, nongene]
    if not ok.all():
        genes = genes[ok]
        others = others[ok]
    keep = included[nongene]
    controls = others if keep.all() else others[:, keep]
    totals = np.zeros(len(gene), dtype=float)
    totals[nongene] = np.asarray(others.sum(0)).ravel()
    total = float(totals[nongene].sum())
    kept = float(totals[included].sum())
    composition = {}
    for kind in np.unique(rule["category"][nongene]):
        m = rule["category"] == kind
        counts, retained = float(totals[m].sum()), float(totals[m & included].sum())
        composition[kind] = dict(n_features=int(m.sum()), counts=counts,
                                 fraction=counts/total if total else np.nan,
                                 retained_counts=retained, retained_fraction=retained/kept if kept else np.nan)
    excluded_addon = nongene & rule["add_on"]
    addon_counts = float(totals[excluded_addon].sum())
    dep_probes = (rule["category"] == "deprecated_codeword") & rule["probe_bearing"]
    dep_counts = float(totals[dep_probes].sum())
    messages = []
    if not rule["metadata_verified"]:
        messages.append(f"unverified metadata ({rule['source']}); control provenance cannot be certified")
    if excluded_addon.any():
        messages.append(f"Rule R-x excluded {excluded_addon.sum()} add-on non-gene features ({addon_counts:g} counts)")
    if "deprecated_codeword" in composition and composition["deprecated_codeword"]["retained_counts"]:
        messages.append(f"deprecated codewords supply {composition['deprecated_codeword']['retained_fraction']:.1%}"
                        " of retained control counts; these need not be biologically inert")
    if "unknown" in composition:
        messages.append("unclassified non-gene features excluded from the control field")
    if not kept:
        messages.append("no retained control counts")
    elif composition:
        messages.append("retained control count fractions: " + ", ".join(
            f"{kind}={v['retained_fraction']:.1%}" for kind, v in composition.items() if v["retained_counts"]))
    rule.update(composition=composition, count_scope="QC-passing input cells", non_gene_counts=total,
                retained_counts=kept, excluded_addon_counts=addon_counts,
                excluded_addon_fraction=addon_counts/total if total else np.nan,
                n_probe_bearing_deprecated=int(dep_probes.sum()), probe_bearing_deprecated_counts=dep_counts,
                probe_bearing_deprecated_fraction=dep_counts/total if total else np.nan,
                retained_probe_bearing_deprecated_fraction=float(totals[dep_probes & included].sum())/kept if kept else np.nan,
                dropped_features=rule["feature_names"][excluded_addon].tolist(), warnings=messages)
    if warn and messages:
        warnings.warn("; ".join(messages), UserWarning, stacklevel=3)
    return dict(xy=xy[ok], depth=depth[ok].astype(float), neg=np.asarray(controls.sum(1)).ravel().astype(float),
                genes=genes, neg_matrix=controls, barcodes=ids[ok], platform=platform, rule_rx=rule)


def read_xenium(path, min_counts=20, *, panel=None, warn=True):
    """Read aligned Xenium H5 raw counts and centroids (µm); auto-read gene_panel.json."""
    import h5py
    with h5py.File(f"{path}/cell_feature_matrix.h5", "r") as f:
        m = f["matrix"]
        M = sparse.csc_matrix((m["data"][:], m["indices"][:], m["indptr"][:]), shape=tuple(m["shape"][:])).T.tocsr()
        features = m["features"]
        ft = features["feature_type"].asstr()[:]
        names = features["name"].asstr()[:]
        ids = features["id"].asstr()[:] if "id" in features else names
        bc = m["barcodes"].asstr()[:]
    c = pd.read_csv(f"{path}/cells.csv.gz")
    c.columns = [x.strip('"') for x in c.columns]
    c["cell_id"] = c["cell_id"].astype(str)
    c = c.set_index("cell_id").reindex(bc)
    xy = c[["x_centroid", "y_centroid"]].to_numpy(float)
    if panel is None and (Path(path) / "gene_panel.json").is_file():
        panel = Path(path) / "gene_panel.json"
    out = _slide(M, xy, bc, rule_rx(names, ft, panel=panel, feature_ids=ids), "Xenium", min_counts, warn)
    paths = sorted(Path(path).rglob("clusters.csv"))
    if paths:
        cl = pd.read_csv(paths[0], dtype={"Barcode": str})
        if {"Barcode", "Cluster"} <= set(cl):
            out["clusters"] = cl.set_index("Barcode").reindex(out["barcodes"])["Cluster"].to_numpy()
    return out


def read_cosmx(path, min_counts=20, pixel_um=0.18, *, warn=True):
    """NanoString CosMx flat files (*_exprMat_file.csv, *_metadata_file.csv). Pixel size per the vendor README of the
    dataset (0.18 µm for the public NSCLC set; check yours)."""
    e = glob.glob(f"{path}/**/*_exprMat_file.csv", recursive=True)[0]
    mt = glob.glob(f"{path}/**/*_metadata_file.csv", recursive=True)[0]
    E = pd.read_csv(e); E.columns = [c.strip('"') for c in E.columns]
    Mt = pd.read_csv(mt); Mt.columns = [c.strip('"') for c in Mt.columns]
    E = E[E["cell_ID"] != 0]
    J = E.merge(Mt[["fov", "cell_ID", "CenterX_global_px", "CenterY_global_px"]], on=["fov", "cell_ID"],
                how="inner", validate="one_to_one")
    feat = [c for c in E.columns if c not in ("fov", "cell_ID")]
    xy = J[["CenterX_global_px", "CenterY_global_px"]].to_numpy(float) * pixel_um
    ids = J["fov"].astype(str) + "_" + J["cell_ID"].astype(str)
    out = _slide(J[feat].to_numpy(), xy, ids, rule_rx(feat), "CosMx", min_counts, warn)
    out["cell"] = out["barcodes"]
    return out


def from_anndata(adata, *, spatial_key="spatial", layer=None, feature_type_key=None, panel=None,
                 min_counts=20, coordinate_scale=1., platform="AnnData", warn=True):
    """Read an AnnData-like raw-count matrix without densifying it.

    ``obsm[spatial_key]`` must be x/y centroids; ``coordinate_scale`` converts
    them to µm. Choose ``layer='counts'`` if X is normalized. Without feature
    types or a design, name-derived assignments are explicitly unverified.
    """
    if not np.isfinite(coordinate_scale) or coordinate_scale <= 0:
        raise ValueError("coordinate_scale must be positive and finite")
    if feature_type_key is None:
        feature_type_key = next((k for k in ("feature_types", "feature_type") if k in adata.var), None)
    types = adata.var[feature_type_key] if feature_type_key is not None else None
    ids = adata.var["gene_ids"] if "gene_ids" in adata.var else None
    rule = rule_rx(adata.var_names, types, panel=panel, feature_ids=ids)
    xy = np.asarray(adata.obsm[spatial_key], float) * coordinate_scale
    return _slide(adata.X if layer is None else adata.layers[layer], xy, adata.obs_names, rule,
                  platform, min_counts, warn)


def read_merfish(path, min_counts=20, *, metadata_path=None, x_key="center_x", y_key="center_y",
                 coordinate_scale=1., warn=True, **adata_kwargs):
    """Read Vizgen cell_by_gene.csv + cell_metadata.csv (first column: cell ID), or a .h5ad.

    Directory mode assumes Vizgen global coordinates in µm; set the scale and
    column names explicitly for other units. Blank columns are retained as
    controls, not counted toward gene depth. Name-only blank calls are unverified.
    """
    path = Path(path)
    if path.suffix == ".h5ad":
        import anndata
        return from_anndata(anndata.read_h5ad(path), platform="MERFISH", min_counts=min_counts,
                            coordinate_scale=coordinate_scale, warn=warn, **adata_kwargs)
    if adata_kwargs:
        raise TypeError("AnnData options apply only to .h5ad inputs")
    if not np.isfinite(coordinate_scale) or coordinate_scale <= 0:
        raise ValueError("coordinate_scale must be positive and finite")
    counts_path = path / "cell_by_gene.csv" if path.is_dir() else path
    meta_path = Path(metadata_path) if metadata_path is not None else counts_path.with_name("cell_metadata.csv")
    def indexed_csv(file):
        id_col = pd.read_csv(file, nrows=0).columns[0]
        frame = pd.read_csv(file, dtype={id_col: str})
        return frame.set_index(id_col, verify_integrity=True)
    counts = indexed_csv(counts_path)
    xy = indexed_csv(meta_path).reindex(counts.index)[[x_key, y_key]].to_numpy(float) * coordinate_scale
    return _slide(counts.to_numpy(), xy, counts.index, rule_rx(counts.columns), "MERFISH", min_counts, warn)


def central_window(xy, n_cells):
    """Indices of a spatially contiguous square window of `n_cells` cells around the coordinate median (density kept)."""
    xy = np.asarray(xy, float)
    if len(xy) <= n_cells:
        return np.arange(len(xy))
    c0 = np.median(xy, 0); d = np.abs(xy - c0).max(1); h = np.partition(d, n_cells - 1)[n_cells - 1]
    return np.where(d <= h)[0][:n_cells]
