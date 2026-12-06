"""spcond: calibrated tests for spatial niches and their change along disease axes in imaging-based spatial
transcriptomics (Xenium, CosMx, MERFISH).

The tests compare an observed neighbourhood statistic with null models that keep what tissue compartments and uneven
detection impose on cell labels, and randomise only the local arrangement. Uneven detection is measured from the
assay's non-target features when a supported field exists. A depth-and-composition null is
available for assays without probes. Historical disk-based calibrations do not validate a
new field, annotation or annular model on another specimen.
"""
from .context import SpatialContext, zs, R_STAT, L_REG, L_BLOCK, MAX_CELLS_VALIDATED
from .niche import niche_test, niche_ratio, conditional_null, collapse_labels
from .evolution import evolution_test, evolution_slope, block_permute, rank01
from .wholeslide import split_windows, combine_pvalues, wholeslide_niche, wholeslide_evolution
from .controls import pseudotype_control
from .measure_c import measure_c, tier_of
from . import dynamics
from .dynamics import dynamics_test, block_majority_grade
from .audit import audit_slide
from .io import from_anndata, read_merfish
from .local_contrast import local_contrast, aggregate_patients, summarize_patients

__version__ = "0.4.0"
__all__ = ["SpatialContext", "niche_test", "evolution_test", "dynamics_test", "wholeslide_niche", "wholeslide_evolution",
           "pseudotype_control", "measure_c", "tier_of", "combine_pvalues", "split_windows", "niche_ratio",
           "evolution_slope", "conditional_null", "block_permute", "collapse_labels", "rank01", "zs",
           "block_majority_grade", "dynamics", "audit_slide", "read_merfish", "from_anndata",
           "local_contrast", "aggregate_patients", "summarize_patients"]
