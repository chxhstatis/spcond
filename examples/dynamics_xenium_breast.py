"""Minimal demo of spcond.dynamics_test on a public slice (10x Xenium v1 human breast cancer, rep 1, GEO GSM7780153).

There is no pathology grading for this slice, so the grade map is synthetic: the central 8000-cell window is cut into three
bands along its principal axis and each 150 µm block takes the majority band (the layout used in the validation).
Part 1 runs real clusters against this arbitrary grade map. Part 2 keeps the real geometry, depth and technical field but
simulates labels with a niche that strengthens from grade 1 to 3, to show what a detected change looks like.
Nothing here is a biological claim.
Run: python examples/dynamics_xenium_breast.py <Xenium output folder>
"""
import sys, os, time
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import spcond as sc
from spcond.io import read_xenium, central_window

d = read_xenium(sys.argv[1])
w = central_window(d["xy"], 8000)
xy = d["xy"][w]; ctx = sc.SpatialContext(xy, d["depth"][w]); ctx.check()
th = ctx.technical_field(d["neg"][w])
pc = np.linalg.svd(xy - xy.mean(0), full_matrices=False)[2][0]
s = pd.Series(xy @ pc).rank().to_numpy() / ctx.n
_, grade = sc.block_majority_grade(ctx, np.minimum((s * 3).astype(int), 2))     # synthetic 3-grade band map
print("cells per grade:", np.bincount(grade).tolist())

def show(tag, r):
    ch = r["changes"]
    if not np.isfinite(r["p"]):
        print(f"[{tag}] two-sided Monte Carlo test not estimable: {r['note']}; "
              f"valid null draws {r['n_null_valid']}/{r['n_null']}, sinkhorn={r['sinkhorn']}")
        return
    print(f"[{tag}] A cells per grade {r['n_A_by_grade']}; transport statistic {r['statistic']:.3f}, "
          f"two-sided Monte Carlo p = {r['p']:.3f} ({r['n_null_valid']}/{r['n_null']} valid null draws)")
    if ch is not None and ch["n_significant"]:
        print(f"    significant states {ch['n_significant']} (up {ch['n_increasing']}, down {ch['n_decreasing']}); "
              f"direction (B-richer > 0) {ch['direction_B']:+.3f}, by pair {['%+.3f' % v if np.isfinite(v) else 'n.s.' for v in ch['direction_B_by_pair']]}")
        for t in ch["transitions"]:
            f = t["top_flows"][0]
            print(f"    grades {t['pair'][0]+1}→{t['pair'][1]+1}: largest flow state {f['source']} (B {f['source_B']:+.2f}) → "
                  f"state {f['target']} (B {f['target_B']:+.2f}), mass {f['mass']:.3f}  [descriptive, no p-value]")
    else:
        print("    no state-level change reported (layer 2 is shown only when the global test is significant)")

# 1) real clusters, arbitrary grade map: the two most abundant clusters as A and B
cl = d["clusters"][w]; u, k = np.unique(cl, return_counts=True); a, b = (int(x) for x in u[np.argsort(-k)[:2]])
t0 = time.time()
show(f"real clusters {a}→{b}", sc.dynamics_test(ctx, cl, grade, a, b, technical=th, rng=np.random.default_rng(1)))
print(f"    ({time.time()-t0:.1f}s)")

# 2) semi-synthetic: real geometry, labels simulated with a niche that strengthens along the grades
#    (the validated scenario D3: strength 0.3 + 0.9·s), 10 independent replicates; one replicate alone can mislead
g = np.random.default_rng(2); n = ctx.n; res = []
for rep in range(10):
    B = np.zeros(n, bool); B[g.choice(n, n // 10, replace=False)] = True
    Bd = sc.zs(np.asarray(ctx.NB @ B.astype(np.float32)).ravel())
    wA = np.exp((0.3 + 0.9 * s) * Bd); wA[B] = 0
    A = np.zeros(n, bool); A[g.choice(n, n // 10, replace=False, p=wA / wA.sum())] = True
    lab = np.zeros(n, np.int8); lab[A] = 1; lab[B] = 2
    r = sc.dynamics_test(ctx, lab, grade, technical=th, rng=g, collapse=False)
    res.append(r)
    if rep == 0: show("simulated strengthening niche, replicate 1", r)
estimable = [r for r in res if np.isfinite(r["p"])]
rep_ = [r for r in estimable if r["changes"] is not None and r["changes"]["n_significant"]]
print(f"[simulated strengthening niche, {len(res)} replicates] estimable: {len(estimable)}/{len(res)}; "
      f"global p < 0.05 among estimable: {sum(r['p'] < 0.05 for r in estimable)}/{len(estimable)}; "
      f"state changes reported: {len(rep_)}; direction > 0 among those: {sum(r['changes']['direction_B'] > 0 for r in rep_)}")
for i, r in enumerate(res):
    if not np.isfinite(r["p"]):
        print(f"    replicate {i+1} not estimable: {r['note']}; sinkhorn={r['sinkhorn']}")
