"""Tutorial on a public dataset: 10x Xenium v1 human breast cancer, replicate 1 (GEO GSM7780153).

Shows the intended workflow. The two clusters are chosen only by abundance, to demonstrate the API; nothing here is a
biological claim.
Run: python examples/tutorial_xenium_breast.py <Xenium output folder>
"""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import spcond as sc
from spcond.io import read_xenium, central_window

path = sys.argv[1]
d = read_xenium(path)
print(f"cells after filtering: {len(d['xy'])}; non-gene probe counts per cell (median): {np.median(d['neg']):.1f}")
cl = d["clusters"]

# 1) one validated-size region (≤8000 cells)
w = central_window(d["xy"], 8000)
ctx = sc.SpatialContext(d["xy"][w], d["depth"][w]); ctx.check()
# demo pair: among the 6 most abundant clusters in this window, the ordered pair with the highest raw ratio statistic
u, k = np.unique(cl[w], return_counts=True); top = u[np.argsort(-k)[:6]]
best = max(((sc.niche_ratio(ctx, sc.collapse_labels(cl[w], x, y)), x, y) for x in top for y in top if x != y))
_, a, b = best; a, b = int(a), int(b)
print(f"demo pair (highest raw ratio among the top-6 clusters): cluster {a} (A) next to cluster {b} (B)")
th = ctx.technical_field(d["neg"][w])                       # technical field from the non-gene probes
rng = np.random.default_rng(1)
t0 = time.time()
r_free = sc.niche_test(ctx, cl[w], a, b, null_mode="N0", rng=rng)       # unconditional comparator, not the probe-free default
r_cond = sc.niche_test(ctx, cl[w], a, b, technical=th, rng=rng)        # conditional null
print(f"[8000 cells] ratio statistic {r_cond['statistic']:.3f}; free permutation p = {r_free['p']:.3f}; "
      f"conditional null p = {r_cond['p']:.3f}  ({time.time()-t0:.1f}s)")

# 2) along an axis (here: the x coordinate, an arbitrary demo axis; in practice a pathology-grade map)
r_ev = sc.evolution_test(ctx, cl[w], d["xy"][w][:, 0], a, b, rng=rng)
print(f"[8000 cells] along-x slope {r_ev['statistic']:+.3f}, p = {r_ev['p']:.3f}")

# 3) a larger region: 64,000 cells → 8 windows, combined by ACAT
W = central_window(d["xy"], 64000)
t0 = time.time()
r_ws = sc.wholeslide_niche(d["xy"][W], d["depth"][W], d["neg"][W], cl[W], a, b, rng=rng)
print(f"[64,000 cells] {len(r_ws['windows'])} windows, window p = " + ", ".join(f"{q['p']:.3f}" for q in r_ws["windows"]) +
      f"; ACAT p = {r_ws['p']:.3f}  ({time.time()-t0:.1f}s)")
