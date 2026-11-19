"""Compare an independent run to the pinned receipt; no rerun, no adaptive tolerance."""
import argparse
import json
import math
from pathlib import Path


def compare(ref, new, path=''):
    if isinstance(ref, dict) and isinstance(new, dict) and ref.keys() == new.keys():
        for k in ref:
            compare(ref[k], new[k], path + '/' + k)
    elif isinstance(ref, list) and isinstance(new, list) and len(ref) == len(new):
        for i, (a, b) in enumerate(zip(ref, new)):
            compare(a, b, path + '/' + str(i))
    elif isinstance(ref, float) and isinstance(new, (int, float)):
        key = path.rsplit('/', 1)[-1]
        tol = 1e-6 if key in ('ratio', 'x_slope') else 1e-12 if key == 'acat' else 0.0
        if not math.isclose(ref, new, rel_tol=0.0, abs_tol=tol):
            raise SystemExit(f'{path}: expected {ref}, got {new} (atol={tol})')
    elif type(ref) != type(new) or ref != new:
        raise SystemExit(f'{path}: expected {ref!r}, got {new!r}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('candidate', type=Path)
    args = parser.parse_args()
    reference = Path(__file__).resolve().parent / 'receipt' / 'raw_statistics.json'
    compare(json.loads(reference.read_text()), json.loads(args.candidate.read_text()))
    print('PASS: counts, pair, labels, p grid and statistics agree within fixed tolerances.')
