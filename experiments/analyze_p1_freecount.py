"""Added baseline (2026-10-11, post hoc): rank correlation of accuracy with the unmasked-token COUNT
(free tokens per example), next to the charged budget, across the 18 P1 configurations; item-level bootstrap with the
same seed and resample count as analyze_p1.py. Writes experiments/analysis_p1_freecount.json (or --out).
Error rows count as wrong in accuracy; b and the free count are averaged over decoded items (analyze_p1.dmean)."""
import argparse, json, math, random, sys
sys.path.insert(0, "experiments")
from analyze_p1 import spearman, dmean, check_items

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="experiments/results_p1.json")
ap.add_argument("--out", default="experiments/analysis_p1_freecount.json")
args = ap.parse_args()
D = json.load(open(args.results)); C = D["configs"]; names = sorted(C); n = D["n"]
for nm in names:
    check_items(nm, C[nm]["examples"], n)
def stats(items):
    acc, b, free = [], [], []
    for nm in names:
        ex = C[nm]["examples"]; sel = [ex[i] for i in items]
        acc.append(sum(e["ok"] for e in sel) / len(sel))
        b.append(dmean(sel, lambda e: e["b"]))
        free.append(dmean(sel, lambda e: e["n_free"]))
    return spearman(acc, b), spearman(acc, free)
base = stats(list(range(n)))
rng = random.Random(20261010); boot = []
for _ in range(2000):
    boot.append(stats([rng.randrange(n) for _ in range(n)]))
def ci(v):
    """Same rule as analyze_p1: None if fewer than 95% of resamples are defined."""
    ok = sorted(x for x in v if not math.isnan(x))
    if len(ok) < 0.95 * len(v):
        return None
    return ok[int(0.025 * len(ok))], ok[int(0.975 * len(ok)) - 1]
nan = lambda v: None if math.isnan(v) else v
defined = not any(math.isnan(v) for v in base)
out = {"note": "post hoc", "acc_vs_b": nan(base[0]), "acc_vs_free_count": nan(base[1]),
       "acc_vs_free_count_ci": ci([t[1] for t in boot]) if defined else None,
       "b_minus_free_count": nan(base[0] - base[1]),
       "b_minus_free_count_ci": ci([t[0] - t[1] for t in boot]) if defined else None,
       "boot_undefined": sum(any(math.isnan(x) for x in t) for t in boot)}
json.dump(out, open(args.out, "w"), indent=2)
print(json.dumps(out, indent=1))
