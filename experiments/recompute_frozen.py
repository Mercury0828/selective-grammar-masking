"""
recompute_frozen.py -- rebuild, inside one compute-os job, the merged result files and the statistics files of
results/frozen/ from the decoding runs in runs/ (CPU only, no model).

Why: on 2026-12-21 the shard outputs of J-0325, J-0326, J-0327, J-0328, J-0330 and J-0333 were merged and their
statistics computed with the scripts below outside compute-os. This job reruns the same scripts on the staged
outputs of those jobs, so that every statistic the paper takes from these files comes from a compute-os run, and
compares each rebuilt file with the frozen copy in the repository.

Steps (each one a subprocess of the unchanged script):
  1. merge_shards.py   J-0325 -> work/results_p1.json, J-0326 -> work/results_p1_repair.json,
                       J-0327 -> work/results_e2_v2.json, J-0328 -> work/results_e2_cap512.json
  2. run_p2.py --merge J-0330 -> work/results_p2.json
  3. analyze_p1.py, analyze_p1_freecount.py, analyze_p2.py (repair block alone, then P2 + repair), analyze_p3.py
     -> out/analysis_p1.json, analysis_p1_freecount.json, analysis_p1_repair.json, analysis_p2.json, analysis_p3.json
  4. out/compare.json: for every rebuilt file, whether it equals results/frozen/<same name> (merged files compared
     without their `shards` provenance list, which records paths), and the first differing keys if not.

usage (compute-os): python experiments/recompute_frozen.py      inputs from $COS_INPUTS, outputs to $COS_OUT
"""
import glob
import json
import os
import re
import shutil
import subprocess
import sys

import cosio                      # puts the repository root on sys.path (cos_kit lives there)
from cosio import job

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXP = os.path.join(ROOT, "experiments")
FROZEN = os.path.join(ROOT, "results", "frozen")
# source job -> (result-file stem, number of files)
SOURCES = {"J-0325": ("p1", 18), "J-0326": ("p1rep", 3), "J-0327": ("e2q160", 3), "J-0328": ("e2q512", 2),
           "J-0330": ("p2", 9), "J-0333": ("sql", 1)}
P1_ORDER = "F0,F16,F32,F64,F96,F128,F160,S0,S16,S32,S64,S96,S128,R0,R32,R128,S32L96,S32x"


def staged(inputs, src):
    stem, n_exp = SOURCES[src]
    pats = [os.path.join(inputs, f"{src}.*", "out", f"{stem}*.json"), os.path.join(inputs, src, "*", "out", f"{stem}*.json"),
            os.path.join(inputs, src, "out", f"{stem}*.json")]
    got = sorted({os.path.normpath(f) for pat in pats for f in glob.glob(pat)
                  if re.fullmatch(stem + r"(_\d+)?\.json", os.path.basename(f))},
                 key=lambda f: int(re.findall(r"\d+", os.path.basename(f))[-1]) if re.search(r"_\d+\.json$", f) else 0)
    if len(got) != n_exp:
        raise SystemExit(f"source {src}: {len(got)} result files staged, {n_exp} declared")
    return got


def run(args, step, total, phase):
    job.heartbeat(step, total, force=True, phase=phase)
    print("[recompute] " + " ".join(os.path.relpath(a, ROOT) if os.path.isabs(a) else a for a in args), flush=True)
    subprocess.run([sys.executable] + args, cwd=ROOT, check=True, stdout=subprocess.DEVNULL)


def first_diffs(a, b, path="", out=None, limit=10):
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out.append(f"{path}/{k}: present in {'rebuilt' if k in a else 'frozen'} only")
            else:
                first_diffs(a[k], b[k], f"{path}/{k}", out, limit)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            first_diffs(x, y, f"{path}[{i}]", out, limit)
    elif a != b:
        out.append(f"{path}: rebuilt {json.dumps(a)[:80]} vs frozen {json.dumps(b)[:80]}")
    return out


def main():
    inputs = os.environ.get("COS_INPUTS", "inputs")
    work = os.path.join(job.work_dir, "work_recompute")
    os.makedirs(work, exist_ok=True)
    out = job.out_dir
    job.checkpoint_done(0)
    files = {src: staged(inputs, src) for src in SOURCES}
    total = 10
    W = lambda name: os.path.join(work, name)
    O = lambda name: os.path.join(out, name)
    run([os.path.join(EXP, "merge_shards.py"), "--key", "configs", "--expect", P1_ORDER, "--out", W("results_p1.json")]
        + files["J-0325"], 0, total, "merge P1")
    run([os.path.join(EXP, "merge_shards.py"), "--key", "configs", "--expect", "R0,R32,R128",
         "--out", W("results_p1_repair.json")] + files["J-0326"], 1, total, "merge P1 repair")
    run([os.path.join(EXP, "merge_shards.py"), "--key", "policies", "--out", W("results_e2_v2.json")]
        + files["J-0327"], 2, total, "merge E2 160")
    run([os.path.join(EXP, "merge_shards.py"), "--key", "policies", "--out", W("results_e2_cap512.json")]
        + files["J-0328"], 3, total, "merge E2 512")
    run([os.path.join(EXP, "run_p2.py"), "--merge"] + files["J-0330"] + ["--out", W("results_p2.json")],
        4, total, "merge P2")
    run([os.path.join(EXP, "analyze_p1.py"), "--results", W("results_p1.json"), "--out", O("analysis_p1.json")],
        5, total, "analyze P1")
    run([os.path.join(EXP, "analyze_p1_freecount.py"), "--results", W("results_p1.json"),
         "--out", O("analysis_p1_freecount.json")], 6, total, "analyze P1 free count")
    run([os.path.join(EXP, "analyze_p2.py"), "--p2", W("no_p2_for_the_repair_block.json"), "--repair",
         W("results_p1_repair.json"), "--p1", W("results_p1.json"), "--out", O("analysis_p1_repair.json")],
        7, total, "analyze P1 repair")
    run([os.path.join(EXP, "analyze_p2.py"), "--p2", W("results_p2.json"), "--repair", W("results_p1_repair.json"),
         "--p1", W("results_p1.json"), "--out", O("analysis_p2.json")], 8, total, "analyze P2")
    sql = files["J-0333"][0]
    run([os.path.join(EXP, "analyze_p3.py"), "--cap512", W("results_e2_cap512.json"), "--e2", W("results_e2_v2.json"),
         "--sql", sql, "--sql_ref", sql, "--out", O("analysis_p3.json")], 9, total, "analyze P3")
    for name in ("results_p1.json", "results_p1_repair.json", "results_e2_v2.json", "results_e2_cap512.json",
                 "results_p2.json"):
        shutil.copyfile(W(name), O(name))
    cmp = {}
    for name in sorted(os.listdir(out)):
        if not name.endswith(".json") or name == "compare.json":
            continue
        a = json.load(open(O(name), encoding="utf-8"))
        b = json.load(open(os.path.join(FROZEN, name), encoding="utf-8"))
        if name.startswith("results_"):
            a.pop("shards", None), b.pop("shards", None)
        d = first_diffs(a, b)
        cmp[name] = {"equal_to_frozen": not d, "first_differences": d}
        print(f"[recompute] {name}: {'equal to the frozen copy' if not d else 'DIFFERS: ' + '; '.join(d[:3])}", flush=True)
    cmp["all_equal"] = all(v["equal_to_frozen"] for v in cmp.values())
    with open(O("compare.json"), "w", encoding="utf-8") as f:
        json.dump(cmp, f, indent=2)
    job.heartbeat(total, total, force=True, phase="done")


if __name__ == "__main__":
    main()
