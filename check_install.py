"""Check the installed distribution and one numerical API without any sample inputs."""
from importlib.metadata import distribution
from math import isclose, isnan
from pathlib import Path

import spcond


def main():
    package = distribution("spcond")
    if spcond.__version__ != "0.3.0" or package.version != spcond.__version__:
        raise SystemExit("Version mismatch: expected spcond 0.3.0")
    installed = package.locate_file("spcond/__init__.py")
    if Path(spcond.__file__).resolve() != Path(installed).resolve():
        raise SystemExit("Imported module does not match the installed distribution")
    # Equal unit p-values are clipped to 1 - 0.5/(199 + 1); NaN is omitted.
    combined = spcond.combine_pvalues([1.0, float("nan"), 1.0], n_null=199)
    if not isclose(combined, 0.9975, rel_tol=0, abs_tol=1e-12):
        raise SystemExit("Unexpected finite-window ACAT result")
    if not isnan(spcond.combine_pvalues([], n_null=199)):
        raise SystemExit("Expected NaN for no finite windows")
    print("PASS: spcond 0.3.0; finite-window ACAT and empty-window handling")


if __name__ == "__main__":
    main()
