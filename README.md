# spcond 0.4.0 — Conditional spatial inference for cellular micro-niches

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24887628.svg)](https://doi.org/10.5281/zenodo.24887628)

Test whether labels are preferentially near each other after conditioning on broader tissue composition, per-cell detection depth, and an adaptively pooled non-target assay field. A positive result reflects conditional spatial association, not cell–cell signaling or physical contact.

## Install and test

From the repository root (Python ≥ 3.10):

```bash
python -m pip install '.[test,io]'
python -m pytest tests
```

Input coordinates must be in micrometers, not pixels. Cells, counts, labels, and covariates must refer to the same rows. Do not pass independent sections as one spatial graph.

```python
import numpy as np
import spcond as sc
from spcond.io import read_xenium, central_window

d = read_xenium('path/to/output')
w = central_window(d['xy'], 8000)
ctx = sc.SpatialContext(d['xy'][w], d['depth'][w])
field = ctx.technical_field(d['neg'][w])
# Define a and b prospectively from the assay's actual labels.
r = sc.niche_test(
    ctx,
    d['clusters'][w],
    a=a,
    b=b,
    technical=field,
    cov_geometry='annulus',
    n_null=1999,
    rng=np.random.default_rng(41),
)
```

## Methodological notes

- The default background is the (30, 150] µm annulus; the outcome uses the inner 30 µm disk. `cov_geometry='disk'` is provided for sensitivity analyses. Missing probe information uses depth and composition, **not** global permutation; specify `null_mode='N0'` for global permutation.
- For multiple windows, inspect `median_window_effect`, `n_pos_windows`, and `n_windows` beside the combined p-value. ACAT clips the two tails symmetrically. Monte Carlo p-values have finite resolution; ACAT is an approximation, not an exact randomization test. Record seeds and the multiplicity family.
- `audit_slide` checks control composition, density, nonzero support, and coupling. A sparse control split is not a negative result. A ratio with a probe slope not demonstrably positive is not identifiable.
- `local_contrast` estimates an observed difference for cells in shared local strata, not a whole-patient causal effect. Aggregate sections/cores within patient before cohort inference. Do not substitute anchor counts for sampling variances. Test results, intervals, excluded strata, and direction are distinct quantities.
- `spcond.io` provides Xenium, CosMx, MERFISH, and AnnData readers. Distinguish verified targetless controls from physically probed deprecated features in the panel metadata.

## Scope, license, and citation

This repository distributes the `spcond 0.4.0` Python research software, unit tests (`tests/`), and public-data tutorials (`examples/`). It does not contain patient data, individual human oral cell coordinates, or manuscript files. Released under the MIT License (see [LICENSE](LICENSE)); citation metadata are provided in [CITATION.cff](CITATION.cff).
