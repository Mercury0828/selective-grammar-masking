"""
analysis_tpcA.py -- CPU analyses on the compute-os outputs of earlier jobs (registration of
2026-12-22, Job G). No GPU, no model. Reads every *.json under --inputs (default
$COS_INPUTS: the files of earlier jobs that compute-os stages read-only) and writes one JSON into out/.

Parts (--part existing): on the recomputed P1 grid (J-0325 original, J-0326 repaired), E2 (J-0327 Qwen 160, J-0328
Qwen 512, J-0329 Phi-3) and E3 (J-0331):
  A03  the P1 budgets under three fixed declarations: none (S = bottom: every step charged, b = n_tok + 1), grammar-
       forced singletons only (a step is silent iff its legal set is a singleton), and the schedule declaration of the
       frozen meter; Spearman of accuracy with the mean budget across the 18 configurations under each, with the frozen
       item bootstrap (2000 resamples, seed 20261010, the frozen undefined-value guard).
  A05  the check n10 - n01 = n * (acc_x - acc_y) for every paired comparison the paper reports from these inputs.
  A06  realized exposure per P1 configuration: problems whose run reached the designated positions (at least one
       masked reasoning step: n_silent + n_resid > 0), realized masked and charged counts; the matched contrasts on
       all problems and on the problems that reached the designated positions in both arms.
  A07  every filler-vs-free pair S_k - F_k: paired 95% interval and the tightest symmetric margin it supports
       (descriptive sensitivity; no multiplicity adjustment here, the frozen family is reported elsewhere).
  A04  sensitivity: one Holm family over the nine registered original P1 pairs and the three repaired pairs (12).
  A14  E2: the per-problem audit score (pathwise clipped KL of the masked policy) against the paired correctness loss
       relative to the unconstrained run; E3: calibration and test sizes, thresholds, score saturation at 0 and at the
       attainable ceiling of each score, and the overlap of the 20 random calibration/test splits.
"""
import argparse, glob, itertools, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cosio                      # puts the repository root on sys.path (cos_kit lives there)
from cosio import job
from analyze_p1 import holm, mcnemar_exact, newcombe_paired, spearman   # the frozen statistics code

CLIP = 12.0
E3_R, E3_A = 32, 6                # run_e3.gated_scores: 32 free steps (score 0) then 6 masked steps, span mean
E3_CEIL = {"clipped_kl": E3_A * CLIP / (E3_R + E3_A), "tv": E3_A * 1.0 / (E3_R + E3_A)}
TOL = 1e-9
EXPECTED_E2 = {"qwen160": {"unconstrained", "always_gcd", "gate"}, "qwen512": {"unconstrained", "gate"},
               "phi3160": {"unconstrained", "always_gcd", "gate"}}
N_ITEMS = 150
QWEN = ("Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28")
PHI3 = ("microsoft/Phi-3-mini-4k-instruct", "f39ac1d28e925b323eae81227eaba4464caced4e")
E2_MODELS = {(QWEN, 160): "qwen160", (QWEN, 512): "qwen512", (PHI3, 160): "phi3160"}


# Source jobs of --part existing and their result-file counts (the inputs of compute/jobs/analysis-tpca-existing.yaml).
SOURCES = {"J-0325": 18, "J-0326": 3, "J-0327": 3, "J-0328": 2, "J-0329": 3, "J-0331": 1}


def nn(v):
    """JSON-safe: NaN / inf -> None."""
    return None if isinstance(v, float) and not math.isfinite(v) else v


def load(inputs):
    P1, P1R, E2, E3 = {}, {}, {}, None
    # $COS_INPUTS is shared by all of the project's jobs on a server (compute-os M-1477), so read only the result
    # files of the source jobs this analysis declares, and require every declared shard.
    files = []
    for src, n_exp in SOURCES.items():
        pats = [os.path.join(inputs, f"{src}.*", "out", "*.json"), os.path.join(inputs, src, "*", "out", "*.json"),
                os.path.join(inputs, src, "out", "*.json")]
        got = sorted({os.path.normpath(f) for pat in pats for f in glob.glob(pat)})
        if len(got) != n_exp:
            raise SystemExit(f"source {src}: {len(got)} result files staged, {n_exp} declared")
        files += got
    print(f"[tpcA] staged inputs: {len(files)} files", flush=True)
    for f in files:
        print(f"[tpcA]   {os.path.relpath(f, inputs)}", flush=True)
    seen = {}
    for f in files:
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)                                   # an unreadable staged input stops the analysis
        mid = (d.get("model"), d.get("revision"))
        if str(d.get("version", "")).startswith("p1-") and "configs" in d:
            if mid != QWEN:
                raise SystemExit(f"P1 input with model {mid}")
            tgt = P1R if d.get("expr_no_bold") else P1
            for c, r in d["configs"].items():
                if c in tgt:
                    raise SystemExit(f"P1 config {c} staged twice: {seen[(id(tgt), c)]} and {os.path.relpath(f, inputs)}")
                tgt[c] = r
                seen[(id(tgt), c)] = os.path.relpath(f, inputs)
        elif "policies" in d and "max_reason" in d:
            key = E2_MODELS.get((mid, d["max_reason"]))
            if key is None:
                raise SystemExit(f"E2 input with model {mid} and horizon {d['max_reason']} is not registered")
            for p, r in d["policies"].items():
                if p in E2.setdefault(key, {}):
                    raise SystemExit(f"E2 {key}/{p} staged twice")
                E2[key][p] = r
        elif "scores" in d and "coverage" in d:
            if mid != QWEN:
                raise SystemExit(f"E3 input with model {mid}")
            if E3 is not None:
                raise SystemExit("E3 staged twice")
            E3 = d
        else:
            raise SystemExit(f"unrecognized staged input {os.path.relpath(f, inputs)}")
    if len(P1) != 18 or sorted(P1R) != ["R0", "R128", "R32"] or E3 is None:
        raise SystemExit(f"missing inputs: P1 {len(P1)}, repaired {sorted(P1R)}, E3 {E3 is not None}")
    if {k: set(v) for k, v in E2.items()} != EXPECTED_E2:
        raise SystemExit(f"E2 inputs {sorted((k, sorted(v)) for k, v in E2.items())} differ from {EXPECTED_E2}")
    for name, rows in [(f"P1 {c}", r) for c, r in P1.items()] + [(f"P1rep {c}", r) for c, r in P1R.items()] + \
            [(f"E2 {k}/{p}", r) for k, v in E2.items() for p, r in v.items()]:
        if [e["id"] for e in rows["examples"]] != list(range(N_ITEMS)):
            raise SystemExit(f"{name}: item ids are not 0..{N_ITEMS - 1}")
    return P1, P1R, E2, E3


def counts(ex, ey):
    assert len(ex) == len(ey) and all(a["id"] == b["id"] for a, b in zip(ex, ey))
    a = b = c = dd = 0
    for e1, e2 in zip(ex, ey):
        if e1["ok"] and e2["ok"]:
            a += 1
        elif e1["ok"]:
            b += 1
        elif e2["ok"]:
            c += 1
        else:
            dd += 1
    return a, b, c, dd


def contrast(name, ex, ey, checks=None):
    n = len(ex)
    if n == 0:
        return {"pair": name, "n": 0}
    a, b, c, dd = counts(ex, ey)
    acc_x, acc_y = sum(e["ok"] for e in ex) / n, sum(e["ok"] for e in ey) / n
    if checks is not None:
        checks.append({"pair": name, "n10": b, "n01": c, "n": n, "acc_x": acc_x, "acc_y": acc_y,
                       "consistent": abs((b - c) - n * (acc_x - acc_y)) < 1e-9})
    return {"pair": name, "n": n, "acc_x": acc_x, "acc_y": acc_y, "diff": (b - c) / n,
            "ci95": list(newcombe_paired(a, b, c, dd)), "discordant": [b, c], "p_exact": mcnemar_exact(b, c)}


def kval(cfg):
    import re
    m = re.match(r"^[FSR](\d+)", cfg)
    return int(m.group(1)) if m else None


def a03(P1):
    names = sorted(P1)
    n = N_ITEMS
    decl = {
        "none": lambda e: e["n_tok"] + 1,
        # singletons only: in the P1 grammar the only singleton legal sets are the filler steps (answer steps keep
        # >= 10 digit tokens, free and expression steps more), so this equals the schedule declaration here; the
        # equality is checked per item from the counts rather than assumed.
        "singletons": lambda e: e["n_tok"] - e["n_silent"] + 1,
        "schedule": lambda e: e["b"],
    }
    eq = all(decl["singletons"](e) == e["b"] for r in P1.values() for e in r["examples"] if "error" not in e)

    def corr(items, f):
        acc, bb = [], []
        for nm in names:
            sel = [P1[nm]["examples"][i] for i in items]
            acc.append(sum(e["ok"] for e in sel) / len(sel))
            dec = [e for e in sel if "error" not in e]
            bb.append(sum(f(e) for e in dec) / len(dec) if dec else float("nan"))
        return spearman(acc, bb), bb
    out = {"n_configs": len(names), "singletons_equal_schedule_per_item": eq, "declarations": {}}
    rng = random.Random(20261010)
    boots = [[rng.randrange(n) for _ in range(n)] for _ in range(2000)]
    for dn, f in decl.items():
        rho, bb = corr(range(n), f)
        vals = []
        for it in boots:
            vals.append(corr(it, f)[0])
            cosio.tick()
        ok = sorted(v for v in vals if not math.isnan(v))
        defined = not math.isnan(rho) and len(ok) >= 0.95 * len(vals)      # the frozen guard of analyze_p1.py
        out["declarations"][dn] = {"spearman_acc_b": nn(rho),
                                   "ci95": [ok[int(0.025 * len(ok))], ok[int(0.975 * len(ok)) - 1]] if defined else None,
                                   "boot_undefined": len(vals) - len(ok),
                                   "mean_b": {k: nn(v) for k, v in zip(names, bb)},
                                   "rank_by_b": [x for _, x in sorted(zip(bb, names))]}
    return out


def reached(e):
    return e["n_silent"] + e["n_resid"] > 0


def a06(P1, P1R, checks):
    rows = {}
    for tag, src in (("original", P1), ("repaired", P1R)):
        for c, r in src.items():
            k, arm = kval(c), c[0]
            ex = [e for e in r["examples"] if "error" not in e]
            nd = len(ex) or float("nan")
            row = {"n": len(r["examples"]), "decoded": len(ex), "k": k, "arm": arm,
                   "mean_charged_free": sum(e["n_free"] for e in ex) / nd,
                   "mean_charged_designated": sum(e["n_resid"] for e in ex) / nd,
                   "mean_charged_reasoning": sum(e["n_free"] + e["n_resid"] for e in ex) / nd,
                   "mean_silent": sum(e["n_silent"] for e in ex) / nd}
            if arm in "SR":
                rch = [e for e in ex if reached(e)]
                row.update({"reached_designated": len(rch), "not_reached": len(ex) - len(rch),
                            "mean_masked_designated": sum(e["n_silent"] + e["n_resid"] for e in ex) / nd,
                            "mean_masked_designated_if_reached":
                                sum(e["n_silent"] + e["n_resid"] for e in rch) / (len(rch) or float("nan"))})
            rows[f"{tag}:{c}"] = {kk: nn(v) for kk, v in row.items()}
    pairs = []
    for k in (0, 32, 128):
        for tag, R in (("original", P1), ("repaired", P1R)):
            er, es = R[f"R{k}"]["examples"], P1[f"S{k}"]["examples"]
            pairs.append(dict(contrast(f"{tag} R{k} - S{k} (all)", er, es), subset="all"))
            both = [i for i in range(N_ITEMS) if "error" not in er[i] and "error" not in es[i]]
            keep = [i for i in both if reached(er[i]) and reached(es[i])]
            same = all(reached(er[i]) == reached(es[i]) for i in both)
            pairs.append(dict(contrast(f"{tag} R{k} - S{k} (reached)", [er[i] for i in keep], [es[i] for i in keep],
                                       checks if keep else None),
                              subset="reached in both arms", reach_identical_across_arms=same))
    return {"configs": rows, "pairs": pairs}


def a07(P1):
    out = []
    for c in sorted(P1):
        if c.startswith("S") and c[1:].isdigit() and f"F{c[1:]}" in P1:
            r = contrast(f"{c} - F{c[1:]}", P1[c]["examples"], P1[f"F{c[1:]}"]["examples"])
            r["tightest_symmetric_margin"] = max(abs(r["ci95"][0]), abs(r["ci95"][1]))
            out.append(r)
    return out


def a05(P1, P1R, E2):
    """Every paired comparison the paper reports from these inputs."""
    checks = []
    for k in (0, 32, 128):
        contrast(f"P1 R{k} - S{k}", P1[f"R{k}"]["examples"], P1[f"S{k}"]["examples"], checks)
        contrast(f"P1 repaired R{k} - S{k}", P1R[f"R{k}"]["examples"], P1[f"S{k}"]["examples"], checks)
    for k in (0, 16, 32, 64, 96, 128):
        contrast(f"P1 S{k} - F{k}", P1[f"S{k}"]["examples"], P1[f"F{k}"]["examples"], checks)
    for key in ("qwen160", "phi3160"):
        e = E2[key]
        contrast(f"E2 {key} unconstrained - gate", e["unconstrained"]["examples"], e["gate"]["examples"], checks)
        contrast(f"E2 {key} unconstrained - always", e["unconstrained"]["examples"], e["always_gcd"]["examples"], checks)
        contrast(f"E2 {key} gate - always", e["gate"]["examples"], e["always_gcd"]["examples"], checks)
    contrast("E2 qwen512 unconstrained - gate", E2["qwen512"]["unconstrained"]["examples"],
             E2["qwen512"]["gate"]["examples"], checks)
    contrast("E2 gate 512 - gate 160", E2["qwen512"]["gate"]["examples"], E2["qwen160"]["gate"]["examples"], checks)
    return {"all_consistent": all(c["consistent"] for c in checks), "n_pairs": len(checks), "pairs": checks}


def a14(E2, E3):
    out = {"e2": {}, "e3": None}
    for key, pols in sorted(E2.items()):
        eu = pols["unconstrained"]["examples"]
        for p, r in sorted(pols.items()):
            if p == "unconstrained":
                continue
            ep = r["examples"]
            c = contrast(f"{key} unconstrained - {p}", eu, ep)
            pairs = [(u["ok"] - q["ok"], q["pathwise"]) for u, q in zip(eu, ep) if "pathwise" in q]
            grp = {}
            for l_, s in pairs:
                grp.setdefault(str(l_), []).append(s)
            c["score_available"] = len(pairs)
            c["score_by_loss"] = {g: {"n": len(v), "mean_score": sum(v) / len(v)} for g, v in sorted(grp.items())}
            c["spearman_score_loss"] = nn(spearman([s for _, s in pairs], [l_ for l_, _ in pairs])) if pairs else None
            c["score_zero"] = sum(s == 0 for _, s in pairs)
            dec = [q for q in ep if "error" not in q]
            c["mean_masked_steps"] = sum(q.get("n_mask", 0) for q in dec) / len(dec) if dec else None
            out["e2"].setdefault(key, {})[p] = c
    n_cal, n_test = E3["n_cal"], E3["n_test"]
    N = n_cal + n_test
    tests = []
    for sp in range(E3["n_splits"]):
        idx = list(range(N)); random.Random(sp).shuffle(idx)   # the split rule of run_e3.py
        tests.append(set(idx[n_cal:]))
    ov = [len(a & b) / n_test for a, b in itertools.combinations(tests, 2)]
    times = [sum(i in t for t in tests) for i in range(N)]
    out["e3"] = {"n_cal": n_cal, "n_test": n_test, "n_splits": E3["n_splits"], "coverage": E3["coverage"],
                 "score_ceiling": E3_CEIL,
                 "score_zero": {k: sum(s <= TOL for s in v) for k, v in E3["scores"].items()},
                 "score_at_ceiling": {k: sum(s >= E3_CEIL[k] - TOL for s in v) for k, v in E3["scores"].items()},
                 "threshold_over_ceiling": {k: {eps: c["tau_hat_mean"] / E3_CEIL[k] for eps, c in v.items()}
                                            for k, v in E3["coverage"].items()},
                 "score_range": {k: [min(v), max(v)] for k, v in E3["scores"].items()},
                 "test_overlap_between_splits": {"mean": sum(ov) / len(ov), "min": min(ov), "max": max(ov)},
                 "times_in_test": {"min": min(times), "max": max(times), "mean": sum(times) / N}}
    return out


def a04_joint(P1, P1R):
    """A04 sensitivity: one Holm family over the nine registered original pairs and the three repaired pairs (12)."""
    pairs = [(f"R{k}", f"S{k}", P1) for k in (0, 32, 128)] + [(f"S{k}", f"F{k}", P1) for k in (0, 16, 32, 64, 96, 128)]
    rows = [contrast(f"{x}-{y}", P1[x]["examples"], P1[y]["examples"]) for x, y, _ in pairs]
    rows += [contrast(f"R{k}rep-S{k}", P1R[f"R{k}"]["examples"], P1[f"S{k}"]["examples"]) for k in (0, 32, 128)]
    for r, padj in zip(rows, holm([r["p_exact"] for r in rows])):
        r["p_holm12"] = padj
    return {"note": "sensitivity analysis (A04); one Holm family over all 12 pairs", "pairs": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default=os.environ.get("COS_INPUTS", "inputs"))
    ap.add_argument("--part", default="existing", choices=["existing"])
    ap.add_argument("--out", default="analysis_tpcA_existing.json")
    args = ap.parse_args()
    job.heartbeat(0, 5, force=True, phase="load")
    P1, P1R, E2, E3 = load(args.inputs)
    print(f"[tpcA] P1 {len(P1)} configs, repaired {len(P1R)}, E2 {sorted(E2)}, E3 {E3 is not None}", flush=True)
    res = {"part": args.part}
    res["a05_checks"] = a05(P1, P1R, E2); job.heartbeat(1, 5, force=True)
    res["a03"] = a03(P1); job.heartbeat(2, 5, force=True)
    sub = []
    res["a06"] = a06(P1, P1R, sub); job.heartbeat(3, 5, force=True)
    res["a05_checks"]["pairs"] += sub                     # the reached-subset contrasts of A06 (non-empty ones)
    res["a05_checks"]["n_pairs"] = len(res["a05_checks"]["pairs"])
    res["a05_checks"]["all_consistent"] = all(c["consistent"] for c in res["a05_checks"]["pairs"])
    res["a07"] = a07(P1)
    res["a14"] = a14(E2, E3); job.heartbeat(4, 5, force=True)
    res["a04_joint"] = a04_joint(P1, P1R)
    for r in res["a04_joint"]["pairs"]:
        print(f"[tpcA] a04 joint holm12: {r['pair']} diff={r['diff']:+.3f} disc={r['discordant']} "
              f"p={r['p_exact']:.3g} p_holm12={r['p_holm12']:.3g}", flush=True)
    path = os.path.join(job.out_dir, os.path.basename(args.out))
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, allow_nan=False)
    os.replace(path + ".tmp", path)
    job.heartbeat(5, 5, force=True, phase="done")
    print(json.dumps({"a03": {k: v["spearman_acc_b"] for k, v in res["a03"]["declarations"].items()},
                      "a05_all_consistent": res["a05_checks"]["all_consistent"]}), flush=True)


if __name__ == "__main__":
    main()
