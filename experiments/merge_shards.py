"""Merge config-sharded compute-os outputs (P1 / P1-repair: key `configs`; E2: key `policies`) into one file
in the schema of the old single-run results file, so the frozen analyses run unchanged on runs/ data.

Checks (each a hard error): every shard has the same run signature apart from the per-shard run list; the
same resolved model revisions; no config/policy appears twice; with --expect, exactly the registered set is
present (in that order). Per-shard env, unit seconds and source path (relative) are kept under `shards`.

usage: python experiments/merge_shards.py --key configs --expect F0,F16,... --out OUT shard1.json shard2.json ...
"""
import argparse, json, os, sys

RUN_LIST = {"configs": "configs_run", "policies": "policies_run"}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key", required=True, choices=sorted(RUN_LIST))
    ap.add_argument("--expect", default=None, help="comma-separated registered set, in output order")
    ap.add_argument("--out", required=True)
    ap.add_argument("shards", nargs="+")
    a = ap.parse_args()
    run_list = RUN_LIST[a.key]
    merged, base_sig, revs, shards = {}, None, None, []
    for p in a.shards:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        sig = {k: v for k, v in d["run_sig"].items() if k != run_list}
        if base_sig is None:
            base_sig, revs = sig, d.get("resolved_revisions")
        elif sig != base_sig:
            raise ValueError(f"{p}: run signature differs from the first shard")
        elif d.get("resolved_revisions") != revs:
            raise ValueError(f"{p}: resolved revisions differ")
        for c, row in d[a.key].items():
            if c in merged:
                raise ValueError(f"{p}: {c} appears twice")
            merged[c] = row
        shards.append({"path": os.path.relpath(p).replace("\\", "/"), run_list: list(d[a.key]),
                       "env": d.get("env"), "unit_seconds_total": d.get("unit_seconds_total")})
    order = a.expect.split(",") if a.expect else list(merged)
    if a.expect and set(order) != set(merged):
        raise ValueError(f"set mismatch: missing {sorted(set(order) - set(merged))}, "
                         f"extra {sorted(set(merged) - set(order))}")
    out = dict(base_sig)
    out[run_list] = order
    out[a.key] = {c: merged[c] for c in order}
    out["resolved_revisions"] = revs
    out["shards"] = shards
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"merged {len(order)} {a.key} from {len(shards)} shards -> {a.out}")

if __name__ == "__main__":
    sys.exit(main())
