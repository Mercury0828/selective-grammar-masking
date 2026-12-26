"""Pre-registered analyses for P2 (Qwen3-8B thinking on/off) and the P1 repair run (results_p1_repair.json).
Wilson 95% CIs; exact McNemar with Holm correction; paired Newcombe 95% intervals.
Error rows (cosio) count as wrong in accuracy and in the paired tests; marker diagnostics use decoded items only and
the error count is reported next to them."""
import argparse, json, os, sys
sys.path.insert(0, "experiments")
from analyze_p1 import wilson, mcnemar_exact, newcombe_paired, holm

ap = argparse.ArgumentParser()
ap.add_argument("--p2", default="experiments/results_p2.json")
ap.add_argument("--repair", default="experiments/results_p1_repair.json")
ap.add_argument("--p1", default="experiments/results_p1.json")
ap.add_argument("--out", default="experiments/analysis_p2.json")
args = ap.parse_args()

def paired(ex1, ex2):
    a = b = c = d = 0
    for e1, e2 in zip(ex1, ex2):
        assert e1["id"] == e2["id"]
        if e1["ok"] and e2["ok"]: a += 1
        elif e1["ok"]: b += 1
        elif e2["ok"]: c += 1
        else: d += 1
    return a, b, c, d

def contrasts(pairs, n):
    rows, pv = [], []
    for name, e1, e2 in pairs:
        a, b, c, d = paired(e1, e2); p = mcnemar_exact(b, c); pv.append(p)
        rows.append({"pair": name, "diff": (b - c) / n, "ci95": newcombe_paired(a, b, c, d), "disc": [b, c], "p": p})
    for r, ph in zip(rows, holm(pv)):
        r["p_holm"] = ph
    return rows

out = {}
if os.path.exists(args.p2):
    P = json.load(open(args.p2)); C = P["configs"]; n = P["n"]
    out["p2"] = {"configs": {k: {"acc": v["accuracy"], "acc_ci": wilson(round(v["accuracy"] * n), n),
                                 "valid": v["validity"], "marker": v["marker_rate"], "mean_b": v["mean_b"],
                                 "mean_tokens": v["mean_tokens"]} for k, v in C.items()}}
    pairs = [(f"{x}-{y}", C[x]["examples"], C[y]["examples"]) for x, y in
             (("ON-struct", "OFF-struct"), ("OFF-struct", "OFF-all")) if x in C and y in C]
    out["p2"]["pairs"] = contrasts(pairs, n)
    if "ON-hash" in C:                         # registered repair of ON-struct: one test, ON-hash vs OFF-struct
        out["p2"]["onhash_pair"] = contrasts([("ON-hash-OFF-struct", C["ON-hash"]["examples"],
                                               C["OFF-struct"]["examples"])], n)[0]
        for k in ("ON-hash", "OFF-struct"):
            ex = C[k]["examples"]; dec = [e for e in ex if "error" not in e]; nat = [e for e in dec if e["marker"]]
            out["p2"]["configs"][k].update({"n_marker": len(nat), "acc_marker_k": sum(e["ok"] for e in nat),
                                            "acc_cap_k": sum(e["ok"] for e in dec if not e["marker"]),
                                            "n_error": len(ex) - len(dec)})
if os.path.exists(args.repair):
    RR = json.load(open(args.repair)); R = RR["configs"]
    P1 = json.load(open(args.p1))["configs"]; n = RR["n"]
    out["repair"] = {"configs": {k: {"acc": v["accuracy"], "acc_ci": wilson(round(v["accuracy"] * n), n),
                                     "mean_b": v["mean_b"], "mean_tokens": v["mean_tokens"],
                                     "interv": v["intervention_rate"]} for k, v in R.items()}}
    pairs = [(f"{k}rep-S{k[1:]}", R[k]["examples"], P1["S" + k[1:]]["examples"]) for k in ("R0", "R32", "R128") if k in R]
    out["repair"]["pairs"] = contrasts(pairs, n)
json.dump(out, open(args.out, "w"), indent=2)
print(json.dumps(out, indent=1))
