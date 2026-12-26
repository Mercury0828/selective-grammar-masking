"""
analyze_p1.py -- the pre-registered P1 analysis (P1 pre-registration + Amendment A1).
No GPU. Reads experiments/results_p1.json, writes experiments/analysis_p1.json and prints a summary.

- Wilson 95% CI per config (accuracy, validity).
- Primary pairs: R_k vs S_k (k in {0,32,128}) and S_k vs F_k (k in {0,16,32,64,96,128}); exact McNemar,
  Newcombe hybrid-score 95% CI for the paired difference, Holm correction over the 9 pairs.
- TOST for silent-padding neutrality: 90% Newcombe CI of acc(S_k) - acc(F_k) inside +-0.10.
- Spearman of accuracy vs mean b, vs mean tokens, vs (1 - intervention) across configs; item-level bootstrap
  (2000 resamples, items resampled jointly across configs) for the differences of correlations.
"""
import argparse, json, math, random, re

# Error rows (decode raised; recorded by cosio and scored as wrong): they count in accuracy/validity and in the paired
# tests with ok = 0; per-item token/budget statistics are averaged over the decoded items only; ids stay 0..n-1.
def decoded(sel):
    return [e for e in sel if "error" not in e]

def dmean(sel, f):
    ok = decoded(sel)
    return sum(f(e) for e in ok) / len(ok) if ok else float("nan")

def check_items(name, ex, n):
    if [e.get("id", j) for j, e in enumerate(ex)] != list(range(n)):
        raise ValueError(f"{name}: item ids are not 0..{n - 1} in order")

Z95, Z90 = 1.959964, 1.644854

def wilson(k, n, z=Z95):
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)

def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)

def newcombe_paired(a, b, c, d, z=Z95):
    """Newcombe (1998) method 10 CI for p1 - p2 with paired 2x2 counts:
    a = both correct, b = only first correct, c = only second correct, d = both wrong."""
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z); l2, u2 = wilson(a + c, n, z)
    num = a * d - b * c
    phi = 0.0
    den = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    if den > 0:
        if num > n / 2:
            num -= n / 2
        elif num < 0:
            num = num
        else:
            num = 0.0
        phi = num / den
    diff = p1 - p2
    dl = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    du = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return diff - dl, diff + du

def holm(pvals):
    order = sorted(range(len(pvals)), key=lambda i: pvals[i])
    adj = [0.0] * len(pvals); m = len(pvals); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
    return adj

def ranks(x):
    idx = sorted(range(len(x)), key=lambda i: x[i]); r = [0.0] * len(x); i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[idx[j + 1]] == x[idx[i]]:
            j += 1
        for t in range(i, j + 1):
            r[idx[t]] = (i + j) / 2 + 1
        i = j + 1
    return r

def spearman(x, y):
    """NaN (undefined) if any input is NaN, e.g. a config with no decoded item: a missing mean is never ranked."""
    if any(math.isnan(v) for v in list(x) + list(y)):
        return float("nan")
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    sxy = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = math.sqrt(sum((a - mx) ** 2 for a in rx)); sy = math.sqrt(sum((b - my) ** 2 for b in ry))
    return sxy / (sx * sy) if sx > 0 and sy > 0 else float("nan")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="experiments/results_p1.json")
    ap.add_argument("--out", default="experiments/analysis_p1.json")
    args = ap.parse_args()
    d = json.load(open(args.results))
    C = d["configs"]; n = d["n"]
    out = {"n": n, "configs": {}, "pairs": [], "tost": [], "spearman": {}}
    for name, r in C.items():
        ex = r["examples"]; check_items(name, ex, n)
        k = sum(e["ok"] for e in ex); v = sum(e["valid"] for e in ex)
        out["configs"][name] = {"acc": k / n, "acc_ci": wilson(k, n), "valid": v / n, "valid_ci": wilson(v, n),
                                "errors": r.get("errors", 0),
                                "mean_b": r["mean_b"], "mean_b_scratch": r["mean_b_scratch"],
                                "mean_tokens": r["mean_tokens"], "interv": r["intervention_rate"],
                                "mean_silent": r["mean_silent"], "mean_answer_steps": r["mean_answer_steps"]}
    def paired(x, y):
        ex, ey = C[x]["examples"], C[y]["examples"]
        a = b = c = dd = 0
        for e1, e2 in zip(ex, ey):
            assert e1["id"] == e2["id"]
            if e1["ok"] and e2["ok"]: a += 1
            elif e1["ok"]: b += 1
            elif e2["ok"]: c += 1
            else: dd += 1
        return a, b, c, dd
    pairs = [(f"R{k}", f"S{k}") for k in (0, 32, 128)] + [(f"S{k}", f"F{k}") for k in (0, 16, 32, 64, 96, 128)]
    pairs = [p for p in pairs if p[0] in C and p[1] in C]
    pv = []
    for x, y in pairs:
        a, b, c, dd = paired(x, y)
        p = mcnemar_exact(b, c); pv.append(p)
        out["pairs"].append({"pair": f"{x}-{y}", "diff": (b - c) / n, "ci95": newcombe_paired(a, b, c, dd),
                             "discordant": [b, c], "p_exact": p})
    for row, padj in zip(out["pairs"], holm(pv)):
        row["p_holm"] = padj
    for x, y in pairs:
        if x.startswith("S"):
            a, b, c, dd = paired(x, y)
            lo, hi = newcombe_paired(a, b, c, dd, Z90)
            out["tost"].append({"pair": f"{x}-{y}", "ci90": (lo, hi), "equivalent_within_0.10": lo > -0.10 and hi < 0.10})
    names = sorted(C)
    def corr_set(items):
        acc, b, tok, unm = [], [], [], []
        for nm in names:
            ex = C[nm]["examples"]; sel = [ex[i] for i in items]
            acc.append(sum(e["ok"] for e in sel) / len(sel))
            b.append(dmean(sel, lambda e: e["b"]))
            tok.append(dmean(sel, lambda e: e["n_tok"]))
            unm.append(dmean(sel, lambda e: 1 - e["n_mask"] / max(e["n_tok"], 1)))
        return spearman(acc, b), spearman(acc, tok), spearman(acc, unm)
    base = corr_set(list(range(n)))
    rng = random.Random(20261010); boot = []
    for _ in range(2000):
        items = [rng.randrange(n) for _ in range(n)]
        boot.append(corr_set(items))
    def ci(vals):
        """Percentile CI over the resamples where the statistic is defined; None if the base value is undefined
        or fewer than 95% of resamples are defined (the count is reported in boot_undefined)."""
        ok = sorted(v for v in vals if not math.isnan(v))
        if len(ok) < 0.95 * len(vals):
            return None
        return ok[int(0.025 * len(ok))], ok[int(0.975 * len(ok)) - 1]
    nan = lambda v: None if math.isnan(v) else v
    defined = not any(math.isnan(v) for v in base)
    out["spearman"] = {"acc_vs_b": nan(base[0]), "acc_vs_tokens": nan(base[1]), "acc_vs_unmasked_frac": nan(base[2]),
                       "acc_vs_b_ci": ci([t[0] for t in boot]) if defined else None,
                       "b_minus_tokens": nan(base[0] - base[1]),
                       "b_minus_tokens_ci": ci([t[0] - t[1] for t in boot]) if defined else None,
                       "b_minus_unmasked": nan(base[0] - base[2]),
                       "b_minus_unmasked_ci": ci([t[0] - t[2] for t in boot]) if defined else None,
                       "boot_undefined": sum(any(math.isnan(v) for v in t) for t in boot),
                       "n_configs": len(names), "boot": 2000, "seed": 20261010}
    # ---- EXPLORATORY (post hoc, NOT pre-registered): per-item chain length vs free prefix -------------------
    if "F160" in C:
        ref = C["F160"]["examples"]
        chain = [e.get("n_free") for e in ref]                 # free tokens before the marker (or the 160 cap)
        solved = [e["ok"] for e in ref]                        # None for an F160 error row: chain unavailable
        expl = {"note": "post hoc; chain = free tokens emitted by F160 before #### or the cap",
                "f160_chain_unavailable": sum(c is None for c in chain),
                "f160_solved": sum(solved),
                "f160_solved_chain_min": min((c for c, s in zip(chain, solved) if s), default=None),
                "f160_solved_chain_median": sorted(c for c, s in zip(chain, solved) if s)[sum(solved) // 2] if sum(solved) else None,
                "per_k": {}}
        for name in sorted(C):
            mm = re.fullmatch(r"F(\d+)", name)
            if not mm or name == "F160":
                continue
            k = int(mm.group(1)); ex = C[name]["examples"]
            fits = [i for i in range(n) if chain[i] is not None and chain[i] <= k]
            longer = [i for i in range(n) if chain[i] is not None and chain[i] > k]
            expl["per_k"][name] = {"k": k, "items_chain_le_k": len(fits),
                                   "solved_with_chain_le_k": sum(ex[i]["ok"] for i in fits),
                                   "solved_with_chain_gt_k": sum(ex[i]["ok"] for i in longer)}
        out["exploratory_chain"] = expl
        print(json.dumps(expl, indent=1))
    json.dump(out, open(args.out, "w"), indent=2)
    print(f"{'config':>8} {'acc':>6} {'95% CI':>15} {'b':>7} {'b_scr':>6} {'toks':>6} {'interv':>6} {'silent':>6}")
    for nm in sorted(out["configs"], key=lambda s: (s[0], int(''.join(ch for ch in s[1:] if ch.isdigit()) or 0), s)):
        r = out["configs"][nm]
        print(f"{nm:>8} {r['acc']:6.3f} [{r['acc_ci'][0]:.3f},{r['acc_ci'][1]:.3f}] {r['mean_b']:7.1f} "
              f"{r['mean_b_scratch']:6.1f} {r['mean_tokens']:6.1f} {r['interv']:6.3f} {r['mean_silent']:6.1f}")
    for row in out["pairs"]:
        print(f"{row['pair']:>9} diff={row['diff']:+.3f} CI95=[{row['ci95'][0]:+.3f},{row['ci95'][1]:+.3f}] "
              f"disc={row['discordant']} p={row['p_exact']:.3g} holm={row['p_holm']:.3g}")
    for row in out["tost"]:
        print(f"TOST {row['pair']:>9} CI90=[{row['ci90'][0]:+.3f},{row['ci90'][1]:+.3f}] equiv={row['equivalent_within_0.10']}")
    print(json.dumps(out["spearman"], indent=1))

if __name__ == "__main__":
    main()
