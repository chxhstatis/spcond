# spcond 0.3.0 | Reviewer source archive

This is the Python source and fixed-pair tutorial supplied for initial peer review. It is not a public deposit and has no repository DOI. Run the commands below from the extracted directory containing this README. Shell examples use POSIX syntax.

## 1. Check the attachment without installing anything

```sh
shasum -a 256 -c SHA256SUMS
python3 -I redraw_frozen.py receipt/raw_statistics.json > reviewer-window-ratios.svg && cmp reviewer-window-ratios.svg receipt/window_ratios.svg
```

On Linux, `sha256sum -c SHA256SUMS` is equivalent. The second command uses only the Python standard library; a successful `cmp` prints nothing. It redraws the eight-window tutorial plot **from aggregate results already in the archive**. It does not fit a model, reproduce a manuscript figure, or validate a biological result.

## 2. Install from source and check the installed API (no tissue data)

```sh
python3.10 -m venv .venv && . .venv/bin/activate
python -m pip install '.[io]' && python -I check_install.py
```

Use a fresh virtual environment. Installation requires access to dependencies and build tools from a trusted package source (or your own compatible local cache). The archive does not contain wheels. The check verifies the installed distribution version and exercises window p-value combination on numeric constants, not simulated patient observations. Expected final line: `PASS: spcond 0.3.0; finite-window ACAT and empty-window handling`.

**Matching the recorded runtime.** The reference calculation used native Apple Silicon macOS (arm64, wheels require macOS 14 or later), CPython 3.10.5 and the wheel hashes in `requirements.lock`. This is an environment record, not a universal lock: it includes the original locally built `spcond` wheel, which is neither needed nor supplied here. For a closer source installation, use a fresh CPython 3.10 virtual environment on the matching platform and run the following **instead of** the unpinned install above:

```sh
grep -v '^spcond==' requirements.lock > third-party.lock && python -m pip install --only-binary=:all: --require-hashes -r third-party.lock && python -m pip install --no-deps . && python -I check_install.py
```

The original build backend was setuptools 84.2.1. Rebuilding from source does not recreate the archived wheel byte for byte. If a matching dependency wheel is unavailable, the hash-locked install should fail. Do not bypass a mismatch and call the environment matched. Other platforms or dependency versions may support source inspection and the install check, but their numerical equivalence has not been established.

## 3. Obtain the input independently (optional numerical run)

Use the supplementary archive for NCBI GEO [sample GSM7780153](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSM7780153), [series GSE243280](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE243280): Xenium v1 FFPE human breast cancer **Replicate 1** (`Xenium-1.0.1`; 167,780 declared cells). On 19 November 2026, the four official archive members named below were retrieved over HTTPS using byte ranges. Each extracted member matched the corresponding project input byte for byte by SHA-256. This verification concerns the four members, not a checksum of the entire ZIP; `receipt/input.sha256` records project-computed digests, not hashes issued by GEO.

The commands below download the full GEO ZIP but extract only the four required members into a **new** `input/` directory. Allow enough disk space for the archive. Observe the data provider's terms; the inputs are not distributed in this reviewer attachment.

```sh
(
  set -eu
  archive=GSM7780153_Xenium_FFPE_Human_Breast_Cancer_Rep1_outs.zip
  mkdir input
  curl --fail --location --output "$archive" "https://ftp.ncbi.nlm.nih.gov/geo/samples/GSM7780nnn/GSM7780153/suppl/$archive"
  unzip -j "$archive" \
    outs/cell_feature_matrix.h5 \
    outs/cells.csv.gz \
    outs/experiment.xenium \
    outs/analysis/clustering/gene_expression_graphclust/clusters.csv \
    -d input
  shasum -a 256 -c receipt/input.sha256
)
```

The cluster labels come from the official **gene-expression graph clustering** table (`Barcode,Cluster`, 166,363 rows; integer codes 1–20), **not** a k-means table or cell-type annotations. Do not re-cluster, re-export the table, or recompress `cells.csv.gz`. If any input is missing or a digest differs, stop: the numerical comparison below is not warranted. The data-free checks in sections 1 and 2 remain available.

Only **after all four digests pass** and the source has been installed, run:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1
python -I examples/tutorial_xenium_breast.py input > candidate.json && python -I compare_results.py candidate.json
python -I examples/support_counts.py input > candidate-support.json && cmp candidate-support.json receipt/support_counts.json
```

The tutorial itself checks all four SHA-256 digests and rejects ambiguous cluster files. It aligns labels by barcode, requires finite coordinates and ≥20 gene-expression counts, and fixes the ordered pair as A=1, B=2 before calculation. The 8,000 cells nearest the coordinate-wise median by Chebyshev distance are used for the free-label (N0), conditional niche (N3c) and separate x-axis slope (N4) examples. A central 64,000-cell region is split into eight windows for window-local N3c and equal-weight ACAT over finite p-values. The statistic radius is 30 µm; the composition radius and block side are 150 µm. Each calculation uses 199 draws (PCG64 seeds 1–4 for N0, N3c, N4 and multi-window N3c, respectively).

**Expected aggregate results.** Of 167,780 declared cells, 162,023 pass filtering. The 8,000-cell window contains 470 A and 2,075 B cells (observed ratio 0.0940391; both upper-tail p-values 1). The fourth x-axis segment contains only three A cells with a neighbour, below the minimum of five, so the slope and its p-value are JSON `null`. Window 7 contains no A cells; seven of eight window p-values are finite and ACAT is 0.9975.

`compare_results.py` checks structure, counts and nulls against `receipt/raw_statistics.json`. Absolute tolerances are 10⁻⁶ for ratios/slopes, 10⁻¹² for ACAT, and zero for other numeric results. `receipt/support_counts.json` reports the counts behind the missing estimates. No cell-level data accompany these aggregates.

## Coverage and licensing

The nine `spcond/` modules, `pyproject.toml`, `LICENSE` and both `examples/` scripts come from the verified 0.3.0 working source. The Python API includes niche and axis tests, windowing/combination, coupling and pseudo-type diagnostics, dynamics routines, and Xenium/CosMx input readers. **The demonstrated run is narrower than the API**: it does not run the coupling, pseudo-type or dynamics analyses; the x coordinate is not a measured progression axis. Windows from one section are not independent specimens. Neither the effect ratio nor the p-values establish direct cell contact or patient-level conclusions.

This is not the workflow for all manuscript benchmarks, clinical analyses or figures. No R implementation, manuscript, raw/clinical data, tissue images, full vendor output directories, third-party wheels, or case-level source tables are distributed here. MIT terms in `LICENSE` apply to the spcond source, not to independently acquired datasets or external dependencies.
