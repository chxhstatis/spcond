"""Count support for the fixed pair and explain unavailable statistics; no null draws or model fit."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial import cKDTree
from spcond.evolution import rank01
from spcond.io import central_window, read_xenium
from spcond.wholeslide import split_windows

p = Path(sys.argv[1])
d = read_xenium(p)
xy, lab = d['xy'], d['clusters']


def neighbours(pos):
    return cKDTree(pos).query(pos, k=2)[0][:, 1] <= 30


def counts(labels, eligible):
    return dict(n_A=int((labels == 1).sum()), n_A_with_neighbour=int(((labels == 1) & eligible).sum()),
                n_B=int((labels == 2).sum()))


w = central_window(xy, 8000)
ok = neighbours(xy[w])
bins = np.minimum((5 * rank01(xy[w, 0])).astype(int), 4)
axis = [counts(lab[w][bins == i], ok[bins == i]) for i in range(5)]
W = central_window(xy, 64000)
windows = [counts(lab[W[i]], neighbours(xy[W[i]])) for i in split_windows(xy[W], cap=8000)]
print(json.dumps(dict(x_segments=axis, multi_windows=windows), indent=2))
