"""P3 analysis (pre-registered, P3). Writes experiments/analysis_p3.json.
P3a: results_e2_cap512.json (unconstrained + structural trigger, 512-step window) against the frozen 160-step run.
P3b: results_sql_argmax.json (argmax-legality gate on text-to-SQL) against always-constrain.
Error rows (cosio) count as wrong; marker diagnostics use decoded items and report the error count."""
import argparse, json, os, sys
sys.path.insert(0, "experiments")
from analyze_p1 import wilson, mcnemar_exact

ap = argparse.ArgumentParser()
ap.add_argument("--cap512", default="experiments/results_e2_cap512.json")
ap.add_argument("--e2", default="experiments/results_e2_v2.json")
ap.add_argument("--sql", default="experiments/results_sql_argmax.json")
ap.add_argument("--sql_ref", default="experiments/results_sql_v4.json")
ap.add_argument("--out", default="experiments/analysis_p3.json")
args = ap.parse_args()

out = {}
if os.path.exists(args.cap512):
    R = json.load(open(args.cap512))
    old = json.load(open(args.e2))["policies"]
    cap = 512
    P = R["policies"]; n = R["n"]
    a = {}
    for pol, row in P.items():
        ex = row["examples"]
        if [e.get("id", j) for j, e in enumerate(ex)] != list(range(n)):
            raise ValueError(f"{pol}: item ids are not 0..{n - 1}")
        k = sum(e["ok"] for e in ex)
        dec = [e for e in ex if "error" not in e]
        nat = [e for e in dec if e["marker"]]; capped = [e for e in dec if not e["marker"]]
        a[pol] = {"acc": k / n, "acc_ci": wilson(k, n), "validity": row["validity"], "errors": n - len(dec),
                  "natural_rate": len(nat) / n, "cap_rate": len(capped) / n,
                  "acc_natural": (sum(e["ok"] for e in nat) / len(nat)) if nat else None, "n_natural": len(nat),
                  "acc_cap": (sum(e["ok"] for e in capped) / max(len(capped), 1)),
                  "mean_tokens": row["mean_tokens"], "mean_b": row["mean_tokens"] + 1,
                  "intervention_rate": row["intervention_rate"]}
    g, u = P["gate"]["examples"], P["unconstrained"]["examples"]
    b_ = sum(1 for x, y in zip(g, u) if x["ok"] and not y["ok"]); c_ = sum(1 for x, y in zip(g, u) if y["ok"] and not x["ok"])
    a["gate_vs_unconstrained"] = {"disc": [b_, c_], "p": mcnemar_exact(b_, c_)}
    go = old["gate"]["examples"]
    b2 = sum(1 for x, y in zip(g, go) if x["ok"] and not y["ok"]); c2 = sum(1 for x, y in zip(g, go) if y["ok"] and not x["ok"])
    a["gate512_vs_gate160"] = {"disc": [b2, c2], "p": mcnemar_exact(b2, c2)}
    out["P3a_cap512"] = a
if os.path.exists(args.sql):
    S = json.load(open(args.sql))
    v4 = json.load(open(args.sql_ref))
    am = [r for r in S["e4"] if r["signal"] == "argmax"][0]
    ag = S["refs"]["always_gcd"]
    same = sum(1 for x, y in zip(am["per_ok"], ag["per_ok"]) if x == y)
    out["P3b_sql_argmax"] = {
        "argmax": {k: am[k] for k in ("exact", "grammar_valid", "strict_valid", "intervention", "mean_tokens",
                                      "mean_charged_budget", "exact_extract")},
        "always_gcd": {k: ag[k] for k in ("exact", "grammar_valid", "strict_valid", "intervention", "mean_tokens",
                                          "mean_charged_budget")},
        "same_outcome_vs_always": same, "n": S["n"],
        "repro_vs_v4": {"always_exact": [ag["exact"], v4["refs"]["always_gcd"]["exact"]],
                        "uncon_exact_extract": [S["refs"]["unconstrained"]["exact_extract"],
                                                v4["refs"]["unconstrained"]["exact_extract"]]}}
json.dump(out, open(args.out, "w"), indent=2)
print(json.dumps(out, indent=1))
