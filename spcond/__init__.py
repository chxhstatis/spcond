"""spcond: calibrated tests for spatial niches and their change along disease axes in imaging-based spatial
transcriptomics (Xenium, CosMx, MERFISH).

The tests compare an observed neighbourhood statistic with null models that keep what tissue compartments and uneven
detection impose on cell labels, and randomise only the local arrangement. Uneven detection is measured from the
features that every platform records but that match no transcript (negative-control probes, blank or unassigned
codewords): the "technical field".

Supported setting (benchmarked on 14 tissue regions from four platforms):
- regions of up to 8,000 cells per test; larger regions are split into windows (wholeslide_*), up to 64,000 cells;
- statistic radius 30 µm; covariate radius and block size 150 µm;
- coupling of gene-defined labels to the technical field c <= 0.5 (measure_c), and a passed pseudotype_control.
"""
from .context import SpatialContext, zs, R_STAT, L_REG, L_BLOCK, MAX_CELLS_VALIDATED
from .niche import niche_test, niche_ratio, conditional_null, collapse_labels
from .evolution import evolution_test, evolution_slope, block_permute, rank01
from .wholeslide import split_windows, combine_pvalues, wholeslide_niche, wholeslide_evolution
from .controls import pseudotype_control
from .measure_c import measure_c, tier_of
from . import dynamics
from .dynamics import dynamics_test, block_majority_grade

__version__ = "0.3.0"
__all__ = ["SpatialContext", "niche_test", "evolution_test", "dynamics_test", "wholeslide_niche", "wholeslide_evolution",
           "pseudotype_control", "measure_c", "tier_of", "combine_pvalues", "split_windows", "niche_ratio",
           "evolution_slope", "conditional_null", "block_permute", "collapse_labels", "rank01", "zs",
           "block_majority_grade", "dynamics"]
