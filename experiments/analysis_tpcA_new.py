"""
analysis_tpcA_new.py -- the registered statistics of the jobs A-F and the A10 competing-measures analysis
(registration of 2026-12-22). CPU only, no model. Reads the staged outputs of the jobs named
below ($COS_INPUTS/<job>.<shard>/out/*.json; outside compute-os runs/<job>/<shard>/out/*.json) and writes one JSON into
out/.

--job A  p1-replication-test (J-0485): primary R128 - S128; secondary Holm over {R0 - S0, R128 - F128}; descriptive:
         accuracies, budgets, F160 - F128.
--job B  p1-controls (J-0486; references J-0325 S128 and J-0326 R128): primary R128 - A128; secondary Holm over
         {R128 - N128, N128 - S128, D128 - S128, A128 - S128}; filler identities S128y, S128z vs S128 (TOST: 90%
         Newcombe interval inside +-0.10, and the paired 95% interval); k = 0 rows: accuracies and budgets only; reproducibility of
         S128 / R128 against the frozen rows (items whose prediction or correctness differs).
--job C  p1-horizon-256 (J-0487, two item halves per config, pooled per example): primary family Holm over
         {R128L256 - S128L256, R192L256 - S192L256}; decomposition of every discordant pair by whether the free prefix
         had already finished the chain ('####' or EOS before the designated positions = no masked reasoning step);
         accuracies (F128 of J-0325 shown as the region-independent reference).
--job D  p1-llama (J-0512): primary R128 - S128; descriptive: accuracies, budgets, the other pairs with intervals.
--job E  p2-off-hash (J-0488; J-0330 for ON-hash and OFF-struct): primary ON-hash - OFF-hash; descriptive
         OFF-hash - OFF-struct.
--job F  track-s5-cups (J-0490): primary slots - filler on m in {16, 32}; secondary Holm over {free - filler on
         m in {16, 32}, slots - filler on m in {4, 8}}; descriptive: accuracy by policy and m with the majority-class
         rate of each m, filler - answer, mean b per policy and m, the slot state agreement.
--job P  CPU analyses on existing outputs (registration "Job P", 2026-12-25): B12 the free reference arm
         (R128 - F160 on the training problems J-0326 / J-0325 and the test problems J-0485; R192L256 - F256L256 on
         J-0487); B24 off-path agreement of the K4 counterfactual units (J-1368) against 1/5 by m; B46 identical
         predicted answers of Q128 (J-0611) and S128 (J-0325, and the repeat in J-0486). All descriptive.
--job A10  (Jobs A, B, C): per configuration the mean of each competing measure and its Spearman correlation with
         accuracy across the configurations, each data set separately (test: Job A; train: Jobs B and C).

Statistics (registration, all jobs): accuracy over all n problems (a decode error is scored wrong, ok = 0); exact
two-sided McNemar test; Newcombe 95% interval for the paired difference; Holm within each declared family; alpha .05;
the check n10 - n01 = n * dacc for every pair. A directional contrast "x - y > 0" is supported when diff > 0 and the
(Holm-adjusted, in a family) p < .05.
"""
import argparse, glob, hashlib, json, math, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cosio                      # puts the repository root on sys.path (cos_kit lives there)
from cosio import job
from analyze_p1 import holm, newcombe_paired, spearman, Z90      # the frozen statistics code
from analysis_tpcA import contrast, counts, nn, QWEN

ALPHA = 0.05
N_ITEMS = 150
LLAMA = ("NousResearch/Meta-Llama-3.1-8B-Instruct", "d10aef7999a2b5ba950ab3974312feeedbfe0b77")
QWEN3 = ("Qwen/Qwen3-8B", "b968826d9c46dd6066d109eabc6255188de91218")
TEST_SRC = ("github:openai/grade-school-math@b0bb162abedc65e1fdd8e93ed090fd7598ee68bc:"
            "grade_school_math/data/test.jsonl")
TEST_DATA = {"source": TEST_SRC, "git_blob_sha1": "e4c2ff4942b9a78bd74f04141224c11e28d12dc9", "split_size": 1319,
             "selection": "first 150 problems in file order"}
# data_sha256 = sha256 of the problem list the run decoded (run_p1.py / run_p2.py): registered test selection and the
# frozen 150 training problems (the value of J-0325 / J-0326 / J-0330)
TEST_SHA = "caaf60f5e4f65196b5c53fc97a6a0fdd5325816a315f0e80e2261b273c076bd7"
TRAIN_SHA = "6ffc969f3cf049a5b8386e5cd2b1997bc514ad63a87215c95b70e54ba229a461"
REPRO_SKIP = {"steps", "text"}    # fields the frozen rows do not have (new logging)
MS = (4, 8, 16, 32)

# job -> source jobs and, per source, the expected configurations (P1 / P2) or policies (track)
PLAN = {
    "A": {"J-0485": ["F0", "S0", "R0", "F128", "S128", "R128", "F160"]},
    "B": {"J-0486": ["N0", "N128", "D0", "D128", "A0", "A128", "S0y", "S0z", "S128y", "S128z", "S128", "R128"],
          "J-0325": None, "J-0326": None},
    "C": {"J-0487": ["F192L256", "F256L256", "S128L256", "R128L256", "S192L256", "R192L256"], "J-0325": None},
    "D": {"J-0512": ["F0", "S0", "R0", "F128", "S128", "R128"]},
    "E": {"J-0488": ["OFF-hash"], "J-0330": None},
    "F": {"J-0490": ["free", "slots", "filler", "answer"]},
}
PLAN["H"] = {"J-0611": ["Q0", "Q128"], "J-0486": PLAN["B"]["J-0486"]}
QSEED, Q_SIZE = 20261223, 1000
PLAN["A14"] = {"J-0485": PLAN["A"]["J-0485"], "J-0486": PLAN["B"]["J-0486"]}
PLAN["A10"] = {"J-0485": PLAN["A"]["J-0485"], "J-0486": PLAN["B"]["J-0486"], "J-0487": PLAN["C"]["J-0487"]}
PLAN["A10X"] = PLAN["A10"]
PLAN["I"] = {"J-0707": ["ON", "OFF"], "J-0330": None, "J-0488": None}
PLAN["K"] = {"J-TRACK2": ["free", "slots", "filler", "fixed", "answer"]}
PLAN["K3"] = {"J-TRACK3": PLAN["K"]["J-TRACK2"]}
TRACK4_SRC = "J-1368"      # the compute-os id of track4-full (loader only); PLAN and SHARD_COUNT use this constant
PLAN["K4"] = {TRACK4_SRC: PLAN["K"]["J-TRACK2"] + [f"cf{q}" for q in range(1, 6)]}
PLAN["P"] = {"J-0325": None, "J-0326": None, "J-0486": None, "J-0611": None, "J-0485": None, "J-0487": None,
             TRACK4_SRC: None}


# $COS_INPUTS is shared by all of the project's jobs on a server, so a source job may have more shards staged than
# this analysis declares. Per job, the declared shards of each source (the spec's inputs); a source not listed here is
# declared with all of its array shards, SHARD_COUNT of them.
SHARDS = {"B": {"J-0325": [12], "J-0326": [2]}, "C": {"J-0325": [5]}, "E": {"J-0330": [1, 5, 6, 7, 8]},
          "I": {"J-0330": [1, 5, 6, 7, 8]},
          "P": {"J-0325": [6, 12], "J-0326": [2], "J-0486": [10], "J-0611": [1], "J-0485": [5, 6],
                "J-0487": [0, 1, 2, 3, 8, 9, 10, 11]}}
SHARD_COUNT = {"J-0485": 7, "J-0486": 12, "J-0487": 12, "J-0488": 4, "J-0490": 7, "J-0512": 6, "J-0611": 2, "J-0707": 17,
               "J-TRACK2": 13, "J-TRACK3": 15, TRACK4_SRC: 10}
CUR_JOB = None


def shard_of(f, src):
    """Shard index of a staged file: <src>.<i>/out/x.json ($COS_INPUTS) or <src>/<i>/out/x.json (runs/)."""
    d = os.path.basename(os.path.dirname(os.path.dirname(f)))
    if d.startswith(src + "."):
        return int(d[len(src) + 1:])
    if os.path.basename(os.path.dirname(os.path.dirname(os.path.dirname(f)))) == src:
        return int(d)
    return None


def src_files(inputs, src):
    """The staged jsons of the declared shards of source job `src`, exactly one per declared shard."""
    pats = [os.path.join(inputs, f"{src}.*", "out", "*.json"), os.path.join(inputs, src, "*", "out", "*.json"),
            os.path.join(inputs, src, "out", "*.json")]
    files = sorted({f for p in pats for f in glob.glob(p, recursive=True)})
    want = SHARDS.get(CUR_JOB, {}).get(src)
    if want is None:
        want = list(range(SHARD_COUNT[src])) if src in SHARD_COUNT else None
    if want is not None:
        files = [f for f in files if shard_of(f, src) in want]
        got = sorted(shard_of(f, src) for f in files)
        if got != sorted(want):
            raise SystemExit(f"{src}: staged shards {got}, declared {sorted(want)}")
    if not files:
        raise SystemExit(f"no staged input of {src} under {inputs}")
    print(f"[tpcA-new] {src}: {len(files)} files " + " ".join(os.path.relpath(f, inputs) for f in files), flush=True)
    return files


def load_rows(files, key, model_ok, meta_check, n):
    """Pool the examples of every configuration over the shard files; reject duplicates, gaps, foreign models."""
    ex, meta = {}, {}
    for f in files:
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        if key not in d:
            raise SystemExit(f"{os.path.basename(f)}: no '{key}'")
        if (d.get("model"), d.get("revision")) not in model_ok:
            raise SystemExit(f"{os.path.basename(f)}: model {d.get('model')}@{d.get('revision')} is not registered")
        meta_check(d, f)
        for c, r in d[key].items():
            meta.setdefault(c, {"model": d["model"], "data_sha256": d.get("data_sha256")})
            if meta[c]["data_sha256"] != d.get("data_sha256"):
                raise SystemExit(f"{c}: shards on different data")
            for e in r["examples"]:
                if e["id"] in ex.setdefault(c, {}):
                    raise SystemExit(f"{c}: item {e['id']} staged twice")
                ex[c][e["id"]] = e
    if len({m["data_sha256"] for m in meta.values()}) > 1:
        raise SystemExit("configurations of one source on different data")
    gold = {}
    for c, d in ex.items():
        for i, e in d.items():
            if gold.setdefault(i, e.get("gold")) != e.get("gold"):
                raise SystemExit(f"{c}: item {i} has a different gold answer from another configuration")
    out = {}
    for c, d in ex.items():
        ids = sorted(d, key=str)
        if n is not None and sorted(d) != list(range(n)):
            raise SystemExit(f"{c}: item ids are not 0..{n - 1}")
        out[c] = [d[i] for i in (range(n) if n is not None else ids)]
    return out, meta


def p1_meta(data_kind, expr_no_bold=True, new=True, single_digit=False):
    def chk(d, f):
        if not str(d.get("version", "")).startswith("p1-"):
            raise SystemExit(f"{os.path.basename(f)}: not a P1 output")
        if expr_no_bold is not None and bool(d.get("expr_no_bold")) != expr_no_bold:
            raise SystemExit(f"{os.path.basename(f)}: expr_no_bold = {d.get('expr_no_bold')}")
        if data_kind == "test":
            if d.get("data") != TEST_DATA or d.get("data_sha256") != TEST_SHA:
                raise SystemExit(f"{os.path.basename(f)}: not the registered GSM8K test problems")
        elif d.get("data_sha256") != TRAIN_SHA:
            raise SystemExit(f"{os.path.basename(f)}: not the frozen training problems")
        if bool(d.get("single_digit_answer")) != single_digit:
            raise SystemExit(f"{os.path.basename(f)}: single_digit_answer = {d.get('single_digit_answer')}")
        if new:
            if not (d.get("log_steps") and d.get("save_text")):
                raise SystemExit(f"{os.path.basename(f)}: new P1 job without --log_steps / --save_text")
    return chk


def expect(rows, cfgs, src):
    if sorted(rows) != sorted(cfgs):
        raise SystemExit(f"{src}: configurations {sorted(rows)} differ from the registered {sorted(cfgs)}")


def describe(rows):
    out = {}
    for c, ex in rows.items():
        dec = [e for e in ex if "error" not in e]
        nd = len(dec) or float("nan")
        out[c] = {"n": len(ex), "errors": len(ex) - len(dec), "accuracy": sum(e["ok"] for e in ex) / len(ex),
                  "mean_b": nn(sum(e["b"] for e in dec) / nd), "mean_tokens": nn(sum(e["n_tok"] for e in dec) / nd)}
    return out


def family(rows_x, rows_y, names, checks, adjust=True):
    """Contrasts x - y; Holm-adjusted p within the family (adjust=False: a single declared test)."""
    res = [contrast(nm, rows_x[i], rows_y[i], checks) for i, nm in enumerate(names)]
    padj = holm([r["p_exact"] for r in res]) if adjust else [r["p_exact"] for r in res]
    for r, p in zip(res, padj):
        r["p_holm" if adjust else "p"] = p
        r["supported_x_gt_y"] = r["diff"] > 0 and p < ALPHA
    return res


def tost(ex, ey, name):
    a, b, c, d = counts(ex, ey)
    lo, hi = newcombe_paired(a, b, c, d, Z90)
    return {"pair": name, "ci90": [lo, hi], "equivalent_within_0.10": lo > -0.10 and hi < 0.10}


def fam(rows, prs, checks, adjust=True):
    return family([rows[x] for x, _ in prs], [rows[y] for _, y in prs], [f"{x} - {y}" for x, y in prs], checks,
                  adjust)


def reached(e):
    return e["n_silent"] + e["n_resid"] > 0


# ---------------------------------------------------------------------------------------------------- jobs
def job_A(I, checks):
    rows, _ = load_rows(src_files(I, "J-0485"), "configs", {QWEN}, p1_meta("test"), N_ITEMS)
    expect(rows, PLAN["A"]["J-0485"], "J-0485")
    return {"model": QWEN, "data": "GSM8K test, first 150", "configs": describe(rows),
            "primary": fam(rows, [("R128", "S128")], checks, adjust=False)[0],
            "secondary_holm2": fam(rows, [("R0", "S0"), ("R128", "F128")], checks),
            "descriptive": [contrast("F160 - F128", rows["F160"], rows["F128"], checks)]}


def job_B(I, checks):
    rows, _ = load_rows(src_files(I, "J-0486"), "configs", {QWEN}, p1_meta("train"), N_ITEMS)
    expect(rows, PLAN["B"]["J-0486"], "J-0486")
    old, _ = load_rows(src_files(I, "J-0325"), "configs", {QWEN}, p1_meta("train", False, new=False), N_ITEMS)
    rep, _ = load_rows(src_files(I, "J-0326"), "configs", {QWEN}, p1_meta("train", True, new=False), N_ITEMS)
    repro = {}
    for c, ref in (("S128", old["S128"]), ("R128", rep["R128"])):
        ids, fields = [], {}
        for e, f in zip(rows[c], ref):
            keys = (set(e) | set(f)) - REPRO_SKIP
            bad = sorted(k for k in keys if e.get(k) != f.get(k))
            for k in bad:
                fd = fields.setdefault(k, {"items": 0, "max_abs_diff": None})
                fd["items"] += 1
                if isinstance(e.get(k), (int, float)) and isinstance(f.get(k), (int, float)):
                    dv = abs(e[k] - f[k])
                    fd["max_abs_diff"] = dv if fd["max_abs_diff"] is None else max(fd["max_abs_diff"], dv)
            if bad:
                ids.append(e["id"])
        repro[c] = {"items_differing": len(ids), "ids": ids, "fields": fields,
                    "accuracy_new": sum(e["ok"] for e in rows[c]) / N_ITEMS,
                    "accuracy_frozen": sum(e["ok"] for e in ref) / N_ITEMS}
    return {"model": QWEN, "data": "frozen 150 training problems", "configs": describe(rows),
            "primary": fam(rows, [("R128", "A128")], checks, adjust=False)[0],
            "secondary_holm4": fam(rows, [("R128", "N128"), ("N128", "S128"), ("D128", "S128"), ("A128", "S128")],
                                   checks),
            "filler_identity": [dict(tost(rows[x], rows["S128"], f"{x} - S128"),
                                     paired95=contrast(f"{x} - S128", rows[x], rows["S128"], checks))
                                for x in ("S128y", "S128z")],
            "reproducibility": repro}


def job_C(I, checks):
    rows, _ = load_rows(src_files(I, "J-0487"), "configs", {QWEN}, p1_meta("train"), N_ITEMS)
    expect(rows, PLAN["C"]["J-0487"], "J-0487")
    old, _ = load_rows(src_files(I, "J-0325"), "configs", {QWEN}, p1_meta("train", False, new=False), N_ITEMS)
    prs = [("R128L256", "S128L256"), ("R192L256", "S192L256")]
    decomp = {}
    for x, y in prs:
        ex, ey = rows[x], rows[y]
        dd = {s_: {"finished_in_free_prefix": 0, "reached_designated": 0, "reach_differs": 0,
                   "reach_unknown_error": 0} for s_ in ("x_only_correct", "y_only_correct")}
        for e, f in zip(ex, ey):
            if e["ok"] == f["ok"]:
                continue
            side = dd["x_only_correct" if e["ok"] else "y_only_correct"]
            if "error" in e or "error" in f:
                side["reach_unknown_error"] += 1
            elif reached(e) != reached(f):
                side["reach_differs"] += 1
            elif reached(e):
                side["reached_designated"] += 1
            else:
                side["finished_in_free_prefix"] += 1
        decomp[f"{x} - {y}"] = dd
    d = describe(rows)
    d["F128 (J-0325, region-independent)"] = describe({"F128": old["F128"]})["F128"]
    return {"model": QWEN, "data": "frozen 150 training problems, region 256", "configs": d,
            "primary_holm2": fam(rows, prs, checks), "decomposition": decomp}


def job_D(I, checks):
    rows, _ = load_rows(src_files(I, "J-0512"), "configs", {LLAMA}, p1_meta("test", single_digit=True), N_ITEMS)
    expect(rows, PLAN["D"]["J-0512"], "J-0512")
    return {"model": LLAMA, "data": "GSM8K test, first 150", "configs": describe(rows),
            "primary": fam(rows, [("R128", "S128")], checks, adjust=False)[0],
            "descriptive": [contrast(f"{x} - {y}", rows[x], rows[y], checks)
                            for x, y in (("R0", "S0"), ("R128", "F128"), ("S128", "F128"), ("S0", "F0"))]}


def p2_meta(d, f):
    if "configs" not in d or "think_cap" not in d:
        raise SystemExit(f"{os.path.basename(f)}: not a P2 output")
    if d.get("data_sha256") != TRAIN_SHA or d.get("think_cap") != 1024 or d.get("off_cap") != 160:
        raise SystemExit(f"{os.path.basename(f)}: not the registered P2 problems / caps")


def job_E(I, checks):
    new, mn = load_rows(src_files(I, "J-0488"), "configs", {QWEN3}, p2_meta, N_ITEMS)
    expect(new, PLAN["E"]["J-0488"], "J-0488")
    old, mo = load_rows(src_files(I, "J-0330"), "configs", {QWEN3}, p2_meta, N_ITEMS)
    if len({m["data_sha256"] for m in list(mn.values()) + list(mo.values())}) != 1:
        raise SystemExit("J-0488 and J-0330 are not on the same problems")
    for c in ("ON-hash", "OFF-struct"):
        if c not in old:
            raise SystemExit(f"J-0330 has no {c}")
    rows = {"OFF-hash": new["OFF-hash"], "ON-hash": old["ON-hash"], "OFF-struct": old["OFF-struct"]}
    return {"model": QWEN3, "data": "frozen 150 training problems", "configs": describe(rows),
            "primary": fam(rows, [("ON-hash", "OFF-hash")], checks, adjust=False)[0],
            "descriptive": [contrast("OFF-hash - OFF-struct", rows["OFF-hash"], rows["OFF-struct"], checks)]}


TRACK_IDS = [f"m{m}_{j}" for m in MS for j in range(50)]
TRACK_SHA = "f026182fe8e31d50dac1bf412c5977a34730c3800cc7ea3bb1f5c78114144c2c"   # run_track.make_data(), seed 20261222


def track_meta(d, f):
    if not str(d.get("version", "")).startswith("track-") or "policies" not in d:
        raise SystemExit(f"{os.path.basename(f)}: not a track output")
    if d.get("seed") != 20261222 or d.get("ms") != list(MS) or d.get("n_per_m") != 50 or \
            d.get("data_sha256") != TRACK_SHA:
        raise SystemExit(f"{os.path.basename(f)}: not the registered instances (seed / m / n per m)")


def job_F(I, checks):
    rows, _ = load_rows(src_files(I, "J-0490"), "policies", {QWEN}, track_meta, None)
    expect(rows, PLAN["F"]["J-0490"], "J-0490")
    ref = {e["id"]: e for e in rows["answer"]}
    if sorted(ref) != sorted(TRACK_IDS):
        raise SystemExit("track: the instances are not the registered m4_0 .. m32_49")
    for p, r in rows.items():
        if sorted(e["id"] for e in r) != sorted(TRACK_IDS):
            raise SystemExit(f"track {p}: instances differ from the registered set")
        for e in r:
            q = ref[e["id"]]
            if (e["m"], e["gold"], e["trace"]) != (q["m"], q["gold"], q["trace"]) or \
                    e["m"] != int(e["id"][1:].split("_")[0]) or len(e["trace"]) != e["m"] or \
                    any(type(t) is not int or not 1 <= t <= 5 for t in e["trace"]) or e["gold"] != e["trace"][-1]:
                raise SystemExit(f"track {p}/{e['id']}: m, gold or trace differ")
        rows[p] = sorted(r, key=lambda e: TRACK_IDS.index(e["id"]))
    sub = {}
    for tag, ms in (("m16_32", (16, 32)), ("m4_8", (4, 8))):
        sub[tag] = {p: [e for e in r if e["m"] in ms] for p, r in rows.items()}
        if any(len(v) != 100 for v in sub[tag].values()):
            raise SystemExit(f"track {tag}: not 100 instances per policy")
    primary = family([sub["m16_32"]["slots"]], [sub["m16_32"]["filler"]], ["slots - filler (m 16, 32)"], checks,
                     adjust=False)[0]
    sec = family([sub["m16_32"]["free"], sub["m4_8"]["slots"]], [sub["m16_32"]["filler"], sub["m4_8"]["filler"]],
                 ["free - filler (m 16, 32)", "slots - filler (m 4, 8)"], checks)
    by = {}
    for m in MS:
        gold = [e["gold"] for e in rows["answer"] if e["m"] == m]
        by[str(m)] = {"n": len(gold), "majority_rate": max(gold.count(g) for g in set(gold)) / len(gold)}
        for p, r in rows.items():
            rr = [e for e in r if e["m"] == m]
            dec = [e for e in rr if "error" not in e]
            by[str(m)][p] = {"accuracy": sum(e["ok"] for e in rr) / len(rr), "errors": len(rr) - len(dec),
                             "mean_b": nn(sum(e["b"] for e in dec) / (len(dec) or float("nan")))}
        agree = []
        for e in rows["slots"]:
            if e["m"] != m or "error" in e:
                continue
            digs = [s.strip() for s in e["text"].split(",")]
            if len(digs) != m or any(d_ not in ("1", "2", "3", "4", "5") for d_ in digs):
                raise SystemExit(f"slots {e['id']}: the text is not {m} state digits separated by ','")
            agree.append(sum(d_ == str(t) for d_, t in zip(digs, e["trace"])) / m)
        by[str(m)]["slots_state_agreement"] = nn(sum(agree) / (len(agree) or float("nan")))
    return {"model": QWEN, "primary": primary, "secondary_holm2": sec, "by_m": by,
            "descriptive": [contrast(f"filler - answer ({tag})", s["filler"], s["answer"], checks)
                            for tag, s in sub.items()] +
                           [contrast("filler - answer (all)", rows["filler"], rows["answer"], checks)]}


MEASURES = {   # per decoded example; phase sums from --log_steps
    "b": lambda e: e["b"],
    "tokens": lambda e: e["n_tok"],
    "masked_fraction": lambda e: e["n_mask"] / max(e["n_tok"], 1),
    "unmasked_count": lambda e: e["n_tok"] - e["n_mask"],
    "multi_legal_steps": lambda e: sum(s["n_multi"] for s in e["steps"].values()),
    "sum_log_legal": lambda e: sum(s["sum_logL"] for s in e["steps"].values()),
    "sum_entropy": lambda e: sum(s["sum_H"] for s in e["steps"].values()),
    "sum_removed_mass": lambda e: sum(s["sum_removed"] for s in e["steps"].values()),
    "changed_argmax": lambda e: sum(s["n_changed"] for s in e["steps"].values()),
    "free_count": lambda e: e["n_free"],
}


def job_A10(I, checks):
    sets = {"test (Job A)": {}, "train (Jobs B, C)": {}}
    for src, cfgs in PLAN["A10"].items():
        kind = "test" if src == "J-0485" else "train"
        rows, _ = load_rows(src_files(I, src), "configs", {QWEN}, p1_meta(kind), N_ITEMS)
        expect(rows, cfgs, src)
        tgt = sets["test (Job A)" if kind == "test" else "train (Jobs B, C)"]
        for c, ex in rows.items():
            tgt[f"{src}:{c}"] = ex
    out = {}
    for sn, rows in sets.items():
        names = sorted(rows)
        acc = [sum(e["ok"] for e in rows[c]) / len(rows[c]) for c in names]
        per, rho = {}, {}
        for mn, f in MEASURES.items():
            vals = []
            for c in names:
                dec = [e for e in rows[c] if "error" not in e]
                vals.append(sum(f(e) for e in dec) / len(dec) if dec else float("nan"))
            per[mn] = dict(zip(names, map(nn, vals)))
            rho[mn] = nn(spearman(acc, vals))
        out[sn] = {"n_configs": len(names), "accuracy": dict(zip(names, acc)), "means": per, "spearman_acc": rho}
    return out


def changed_frac(e):
    """Fraction of the masked steps (masked reasoning positions and answer) at which the mask changed the argmax."""
    n = sum(e["steps"][ph]["n"] for ph in ("mask", "ans"))
    return sum(e["steps"][ph]["n_changed"] for ph in ("mask", "ans")) / n if n else float("nan")


def job_A14(I, checks):
    """A14 (descriptive, after the fact): per problem, the pathwise score of Definition def:score (capped KL,
    averaged over the trajectory, as logged) against the fraction of masked steps where the mask changed the model's
    argmax, and against the paired loss of correctness ok(F_k) - ok(x) where the run has F_k at the same k."""
    out = {}
    for src, kind in (("J-0485", "test"), ("J-0486", "train")):
        rows, _ = load_rows(src_files(I, src), "configs", {QWEN}, p1_meta(kind), N_ITEMS)
        expect(rows, PLAN["A10"][src], src)
        for c in sorted(rows):
            dec = [e for e in rows[c] if "error" not in e and "steps" in e]
            fr = [changed_frac(e) for e in dec]
            keep = [(e, f) for e, f in zip(dec, fr) if not math.isnan(f)]
            r = {"n": len(rows[c]), "with_masked_steps": len(keep),
                 "mean_score": nn(sum(e["pathwise"] for e, _ in keep) / len(keep)) if keep else None,
                 "mean_changed_frac": nn(sum(f for _, f in keep) / len(keep)) if keep else None,
                 "spearman_score_changed": nn(spearman([e["pathwise"] for e, _ in keep], [f for _, f in keep]))
                 if len(keep) > 2 else None}
            k = c[1:]
            ref = f"F{k}" if c[0] in "SR" and f"F{k}" in rows else None
            if ref:
                byid = {e["id"]: e for e in rows[ref]}
                pr = [(byid[e["id"]]["ok"] - e["ok"], e["pathwise"]) for e in rows[c] if "error" not in e]
                r["loss_reference"] = ref
                r["loss_counts"] = {str(v): sum(l_ == v for l_, _ in pr) for v in (-1, 0, 1)}
                r["spearman_score_loss"] = nn(spearman([s_ for _, s_ in pr], [l_ for l_, _ in pr]))
            out[f"{src}:{c}"] = r
    return {"note": "descriptive, after the fact (A14); E2/E3 traces do not log the model's argmax", "configs": out}


def partial_rho(a, b, m):
    """Rank partial correlation of a and b given m (Pearson on ranks); NaN if undefined."""
    rab, ram, rbm = spearman(a, b), spearman(a, m), spearman(b, m)
    if any(math.isnan(v) for v in (rab, ram, rbm)) or abs(ram) >= 1 or abs(rbm) >= 1:
        return float("nan")
    return (rab - ram * rbm) / math.sqrt((1 - ram ** 2) * (1 - rbm ** 2))


def job_A10X(I, checks):
    """A10 increment (descriptive, after the fact): on each held-out set, for every competing measure m, the excess
    rho(acc, b) - rho(acc, m) and the rank partial correlation of accuracy and b given m, with item-bootstrap 95%
    intervals (2,000 resamples, problems resampled jointly across configurations, seed 20261010, the convention of
    analyze_p1.py)."""
    sets = {"test (Job A)": {}, "train (Jobs B, C)": {}}
    for src, cfgs in PLAN["A10"].items():
        kind = "test" if src == "J-0485" else "train"
        rows, _ = load_rows(src_files(I, src), "configs", {QWEN}, p1_meta(kind), N_ITEMS)
        expect(rows, cfgs, src)
        for c, ex in rows.items():
            sets["test (Job A)" if kind == "test" else "train (Jobs B, C)"][f"{src}:{c}"] = {e["id"]: e for e in ex}
    others = [m for m in MEASURES if m != "b"]
    out = {}
    for sn, rows in sets.items():
        names = sorted(rows)
        ids = sorted(next(iter(rows.values())))
        if any(sorted(rows[c]) != ids for c in names):
            raise SystemExit(f"{sn}: configurations are not on the same problems")

        def stats(items):
            acc, val = [], {m: [] for m in MEASURES}
            for c in names:
                sel = [rows[c][ids[i]] for i in items]
                acc.append(sum(e["ok"] for e in sel) / len(sel))
                dec = [e for e in sel if "error" not in e]
                for m, f in MEASURES.items():
                    val[m].append(sum(f(e) for e in dec) / len(dec) if dec else float("nan"))
            rb = spearman(acc, val["b"])
            return {m: (rb - spearman(acc, val[m]), partial_rho(acc, val["b"], val[m])) for m in others}
        n = len(ids)
        base = stats(list(range(n)))
        rng = random.Random(20261010)
        boot = []
        for r_ in range(2000):
            boot.append(stats([rng.randrange(n) for _ in range(n)]))
            if r_ % 100 == 0:
                job.heartbeat(r_, 2000, phase=f"bootstrap {sn}")

        def ci(vals):
            ok = sorted(v for v in vals if not math.isnan(v))
            if len(ok) < 0.95 * len(vals):
                return None
            return [ok[int(0.025 * len(ok))], ok[int(0.975 * len(ok)) - 1]]
        out[sn] = {"n_configs": len(names), "boot": 2000, "seed": 20261010,
                   "measures": {m: {"excess": nn(base[m][0]), "excess_ci": ci([t[m][0] for t in boot]),
                                    "partial_b_given_m": nn(base[m][1]),
                                    "partial_ci": ci([t[m][1] for t in boot]),
                                    "boot_undefined": sum(math.isnan(t[m][0]) or math.isnan(t[m][1]) for t in boot)}
                                for m in others}}
    return {"note": "descriptive, after the fact (A10 increment of b over the competing measures)", "sets": out}


def job_H(I, checks):
    """A01 (b): silent multi-token control arm Q (registration Job H)."""
    base = p1_meta("train")

    qsets = set()

    def qmeta(d, f):
        base(d, f)
        ci, ctl = d.get("controls_info") or {}, d.get("controls") or {}
        if ctl.get("qseed") != QSEED or ci.get("q_size") != Q_SIZE:
            raise SystemExit(f"{os.path.basename(f)}: arm Q set differs from the registered one "
                             f"(qseed {ctl.get('qseed')}, size {ci.get('q_size')})")
        qsets.add((ci.get("q_ids_sha256"), tuple(ctl.get("q_scripts") or ()), tuple(ci.get("filler_ids") or ())))
    rows, _ = load_rows(src_files(I, "J-0611"), "configs", {QWEN}, qmeta, N_ITEMS)
    expect(rows, PLAN["H"]["J-0611"], "J-0611")
    if len(qsets) != 1 or None in next(iter(qsets)):
        raise SystemExit(f"J-0611 shards differ in the Q set, scripts or fillers: {sorted(map(str, qsets))}")
    ref, _ = load_rows(src_files(I, "J-0486"), "configs", {QWEN}, base, N_ITEMS)
    expect(ref, PLAN["H"]["J-0486"], "J-0486")
    real = {}
    for c in ("Q0", "Q128"):
        dec = [e for e in rows[c] if "error" not in e]
        sil, res_ = sum(e["n_silent"] for e in dec), sum(e["n_resid"] for e in dec)
        real[c] = {"silent_steps": sil, "charged_masked_steps": res_,
                   "silent_share": nn(sil / (sil + res_)) if sil + res_ else None}
    share = real["Q128"]["silent_share"]
    prim = dict(tost(rows["Q128"], ref["S128"], "Q128 - S128"),
                paired95=contrast("Q128 - S128", rows["Q128"], ref["S128"], checks))
    sec = family([ref["R128"]], [rows["Q128"]], ["R128 - Q128"], checks, adjust=False)[0]
    a10 = {}
    for c in ("Q0", "Q128"):
        dec = [e for e in rows[c] if "error" not in e]
        a10[c] = {mn: nn(sum(f(e) for e in dec) / len(dec)) if dec else None for mn, f in MEASURES.items()}
    return {"model": QWEN, "data": "frozen 150 training problems", "configs": describe(rows),
            "q_set": {"q_ids_sha256": next(iter(qsets))[0]}, "a10_means": a10,
            "references": describe({c: ref[c] for c in ("S128", "R128")}),
            "realization": dict(real, threshold=0.90, realized=share is not None and share >= 0.90),
            "primary_tost": prim, "secondary": sec}



# ---------------------------------------------------------------------------------------------- Job I (A15 grid)
GRID_CAPS = (160, 512, 1152, 2048, 4096, 8192)
GRID_FIELDS = ("pred", "ok", "n_tok", "marker")     # compared with the frozen runs at the caps that exist


def grid_rows(I):
    """(mode, cap) -> the 150 examples of run_p2_grid.py, a decode error scored wrong; per mode the item records."""
    items = {"ON": {}, "OFF": {}}
    for f in src_files(I, GRID_SRC):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        if not str(d.get("version", "")).startswith("p2grid-") or (d.get("model"), d.get("revision")) != QWEN3 or \
                d.get("data_sha256") != TRAIN_SHA or d.get("caps") != list(GRID_CAPS):
            raise SystemExit(f"{os.path.basename(f)}: not the registered grid run (model, problems, caps)")
        for mode, v in d["modes"].items():
            for e in v["examples"]:
                if e["id"] in items[mode]:
                    raise SystemExit(f"grid {mode}: item {e['id']} staged twice")
                items[mode][e["id"]] = e
    rows = {}
    for mode, d in items.items():
        if sorted(d) != list(range(N_ITEMS)):
            raise SystemExit(f"grid {mode}: item ids are not 0..{N_ITEMS - 1}")
        for c in GRID_CAPS:
            r = []
            for i in range(N_ITEMS):
                e = d[i]
                if "caps" not in e:
                    r.append({"id": i, "gold": e["gold"], "ok": 0, "error": e.get("error")})
                else:
                    r.append(dict(e["caps"][str(c)], id=i, gold=e["gold"]))
            rows[(mode, c)] = r
    return rows, items


def job_I(I, checks):
    rows, items = grid_rows(I)
    tag = lambda mode, c: f"{mode}@{c}"
    primary = family([rows[("ON", 8192)]], [rows[("ON", 1152)]], ["ON@8192 - ON@1152"], checks, adjust=False)[0]
    secondary = family([rows[("ON", 8192)]], [rows[("OFF", 8192)]], ["ON@8192 - OFF@8192"], checks, adjust=False)[0]
    curve = {}
    for (mode, c), r in rows.items():
        dec = [e for e in r if "error" not in e]
        nd = len(dec) or float("nan")
        curve[tag(mode, c)] = {
            "accuracy": sum(e["ok"] for e in r) / len(r), "errors": len(r) - len(dec),
            "ends": {k: sum(e.get("end") == k for e in dec) for k in ("marker", "eos", "cap")},
            "mean_b": nn(sum(e["b"] for e in dec) / nd), "mean_free": nn(sum(e["n_free"] for e in dec) / nd),
            "correct_by_end": {k: sum(e["ok"] for e in dec if e.get("end") == k) for k in ("marker", "eos", "cap")}}
    reach = {}
    for mode, d in items.items():
        rec = [e for e in d.values() if "caps" in e]
        done = [e for e in rec if not e.get("free_error")]          # completed free paths only
        reach[mode] = {
            "think_closed_by_cap": {str(c): sum(e["think_pos"] is not None and e["think_pos"] <= c for e in rec)
                                    for c in GRID_CAPS},
            "marker_by_cap": {str(c): sum(e["hash_pos"] is not None and e["hash_pos"] <= c for e in rec)
                              for c in GRID_CAPS},
            "free_len_quartiles": [sorted(e["free_len"] for e in done)[int(q * (len(done) - 1))]
                                   for q in (0.25, 0.5, 0.75)] if done else None,
            "free_path_errors": len(rec) - len(done),
            "min_cap_accuracy_ge_0.90": next((c for c in GRID_CAPS
                                              if curve[tag(mode, c)]["accuracy"] >= 0.90), None)}
    by_cap = [contrast(f"ON@{c} - OFF@{c}", rows[("ON", c)], rows[("OFF", c)], checks) for c in GRID_CAPS]
    both = [i for i in range(N_ITEMS)        # marker reached by 8192 in both modes; answer errors stay in, scored 0
            if all(items[m][i].get("hash_pos") is not None and items[m][i]["hash_pos"] <= 8192 for m in ("ON", "OFF"))]
    completed = {"n": len(both), **{m: sum(rows[(m, 8192)][i]["ok"] for i in both) for m in ("ON", "OFF")}}
    completed.update({f"{m}_accuracy": nn(completed[m] / len(both)) if both else None for m in ("ON", "OFF")})
    # reproduction of the frozen runs at the caps that exist (descriptive; every item kept)
    old, mo = load_rows(src_files(I, "J-0330"), "configs", {QWEN3}, p2_meta, N_ITEMS)
    oh, mh = load_rows(src_files(I, "J-0488"), "configs", {QWEN3}, p2_meta, N_ITEMS)
    if len({m["data_sha256"] for m in list(mo.values()) + list(mh.values())} | {TRAIN_SHA}) != 1:
        raise SystemExit("grid references are not on the frozen problems")
    repro = {}
    for name, ref, key in (("ON@1152 vs ON-hash (J-0330)", old["ON-hash"], ("ON", 1152)),
                           ("OFF@1152 vs OFF-hash (J-0488)", oh["OFF-hash"], ("OFF", 1152)),
                           ("OFF@160 vs OFF-struct (J-0330)", old["OFF-struct"], ("OFF", 160))):
        new = rows[key]
        diff = [i for i in range(N_ITEMS) if any(new[i].get(k) != ref[i].get(k) for k in GRID_FIELDS)]
        repro[name] = {"items_identical": N_ITEMS - len(diff), "items_differ": diff,
                       "accuracy_new": sum(e["ok"] for e in new) / N_ITEMS,
                       "accuracy_frozen": sum(e["ok"] for e in ref) / N_ITEMS}
    return {"model": QWEN3, "data": "frozen 150 training problems", "caps": list(GRID_CAPS),
            "primary": primary, "secondary": secondary, "curve": curve, "reach": reach,
            "on_minus_off_by_cap": by_cap, "both_marker_at_8192": completed, "reproduction": repro}


# ---------------------------------------------------------------------------------------------- Job K (A12 v2)
TRACK2_N = {4: 50, 8: 50, 16: 210, 32: 210}
TRACK2_IDS = [f"m{m}_{j}" for m in MS for j in range(TRACK2_N[m])]
TRACK2_SHA = "324561a83348efa5d7d21653995c0195bdbcdea1966bbf36f034653526124305"   # run_track2.make_instances(FULL_SEED)
TRACK2_POL = ("free", "slots", "filler", "fixed", "answer")


def t2_step(pos, a, b):
    return b if pos == a else a if pos == b else pos


QWEN14 = ("Qwen/Qwen2.5-14B-Instruct", "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8")


def job_K(I, checks, v3=False):
    """v2 (run_track2.py, Qwen2.5-7B) or, with v3=True, v3 (run_track3.py, Qwen2.5-14B): same instances, statistics."""
    import re
    ex = {p: {} for p in TRACK2_POL}
    cfg = ("track-v3-", QWEN14, [20261223, 20261226], "pilot_overlap") if v3 else \
           ("track-v2-", QWEN, [20261223, 20261224], "pilot_full_overlap")
    for f in src_files(I, TRACK3_SRC if v3 else TRACK2_SRC):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        if not str(d.get("version", "")).startswith(cfg[0]) or (d.get("model"), d.get("revision")) != cfg[1] or \
                d.get("mode") != "full" or d.get("full_sha256") != TRACK2_SHA or \
                d.get("seeds") != cfg[2] or d.get(cfg[3]) != 0:
            raise SystemExit(f"{os.path.basename(f)}: not the registered full run (model, instances, seeds)")
        for e in d["rows"]:
            if e["id"] in ex[e["kind"]]:
                raise SystemExit(f"track2 {e['kind']}: {e['id']} staged twice")
            ex[e["kind"]][e["id"]] = e
    rows = {}
    for p, d in ex.items():
        if sorted(d) != sorted(TRACK2_IDS):
            raise SystemExit(f"track2 {p}: instances differ from the registered set")
        rows[p] = [d[i] for i in TRACK2_IDS]
    for p, r in rows.items():
        for e, q in zip(r, rows["answer"]):
            pos, tr = 1, []
            for a, b in e["swaps"]:
                pos = t2_step(pos, a, b); tr.append(pos)
            if (e["swaps"], e["trace"], e["gold"]) != (q["swaps"], q["trace"], q["gold"]) or tr != e["trace"] or \
                    e["gold"] != tr[-1] or len(tr) != e["m"]:
                raise SystemExit(f"track2 {p}/{e['id']}: swaps, trace or gold differ")
    sub = {tag: {p: [e for e in r if e["m"] in ms] for p, r in rows.items()}
           for tag, ms in (("m16_32", (16, 32)), ("m4_8", (4, 8)))}
    primary = family([sub["m16_32"]["slots"]], [sub["m16_32"]["filler"]], ["slots - filler (m 16, 32)"], checks,
                     adjust=False)[0]
    sec = family([sub["m16_32"]["free"], sub["m4_8"]["slots"]], [sub["m16_32"]["filler"], sub["m4_8"]["filler"]],
                 ["free - filler (m 16, 32)", "slots - filler (m 4, 8)"], checks)
    line = re.compile(r"Swap \(([1-5]),\s*([1-5])\) else keep -> Ball at ([1-5])\.?" if v3 else
                      r"\(([1-5]),\s*([1-5])\):\s*([1-5])\.?")
    by = {}
    for m in MS:
        gold = [e["gold"] for e in rows["answer"] if e["m"] == m]
        row = {"n": len(gold), "majority_rate": max(gold.count(g) for g in set(gold)) / len(gold)}
        for p, r in rows.items():
            rr = [e for e in r if e["m"] == m]
            dec = [e for e in rr if "error" not in e]
            want = {"slots": m + 2, "filler": 2, "fixed": 2, "answer": 2}.get(p)
            row[p] = {"accuracy": sum(e["ok"] for e in rr) / len(rr), "errors": len(rr) - len(dec),
                      "mean_b": nn(sum(e["b"] for e in dec) / (len(dec) or float("nan"))),
                      "b_off_schedule": None if want is None else sum(e["b"] != want for e in dec)}
        sl = [e for e in rows["slots"] if e["m"] == m and "error" not in e]
        if any(len(e["slots"]) != m for e in sl):
            raise SystemExit(f"slots m={m}: not m written slots")
        own = [(prev, s, a, b) for e in sl
               for prev, s, (a, b) in zip([1] + e["slots"][:-1], e["slots"], e["swaps"])]
        mv = [x for x in own if x[0] in (x[2], x[3])]
        st = [x for x in own if x[0] not in (x[2], x[3])]
        ok_t = lambda xs: nn(sum(t2_step(x[0], x[2], x[3]) == x[1] for x in xs) / (len(xs) or float("nan")))
        row["slots_diag"] = {
            "state_agreement": nn(sum(sum(s == t for s, t in zip(e["slots"], e["trace"])) / m for e in sl) /
                                  (len(sl) or float("nan"))),
            "own_transition_accuracy": ok_t(own), "own_moves": [len(mv), ok_t(mv)], "own_stays": [len(st), ok_t(st)],
            "answer_last_slot_agreement": nn(sum(e["pred"] == e["slots"][-1] for e in sl) / (len(sl) or float("nan")))}
        fr = [e for e in rows["free"] if e["m"] == m and "error" not in e]
        tmpl = []
        for e in fr:
            lines = [x.strip() for x in e["text"].split("####")[0].splitlines()]
            lines = [x for x in lines if x.startswith("Swap" if v3 else "(")]   # swap lines; each must match exactly
            got = [line.fullmatch(x) for x in lines]
            got = [(int(g[1]), int(g[2]), int(g[3])) for g in got] if all(got) else []
            if got and [(a, b) for a, b, _ in got] == [tuple(s) for s in e["swaps"]]:
                tmpl.append(sum(p == t for (_, _, p), t in zip(got, e["trace"])) / m)
        row["free_diag"] = {"template_followed": len(tmpl), "of": len(fr),
                            "state_agreement_when_followed": nn(sum(tmpl) / (len(tmpl) or float("nan"))),
                            "cap_reached": sum(e["free_steps"] >= 20 * m + 64 for e in fr)}
        by[str(m)] = row
    desc = []
    for tg, s in sub.items():
        desc += [contrast(f"fixed - filler ({tg})", s["fixed"], s["filler"], checks),
                 contrast(f"filler - answer ({tg})", s["filler"], s["answer"], checks),
                 contrast(f"slots - fixed ({tg})", s["slots"], s["fixed"], checks)]
    return {"model": cfg[1], "primary": primary, "secondary_holm2": sec, "by_m": by, "descriptive": desc}


TRACK4_LABELS_SHA = "b74f89a76339e123d406ba1ae22bbdcd9d19194d94635bd3387685b9d5e610c4"   # registered label list
TRACK4_SEEDS = {"full": 20261223, "pilot": 20261228, "labels": 20261227, "rows": 20261229}
TRACK4_VERSION, TRACK4_CAP = "track-v4-2026-12-25", 136    # run_track4.VERSION; longest m = 32 gold trace (72) + 64


def job_K4(I, checks):
    """A12-alt1 (v4, run_track4.py, Qwen2.5-14B, layered pointer chasing): Job K4 of the registration."""
    import re
    kinds = PLAN["K4"][TRACK4_SRC]
    ex = {k: {} for k in kinds}
    labels, caps = None, set()
    for f in src_files(I, TRACK4_SRC):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("version") != TRACK4_VERSION or (d.get("model"), d.get("revision")) != QWEN14 or \
                d.get("mode") != "full" or d.get("full_sha256") != TRACK2_SHA or d.get("seeds") != TRACK4_SEEDS or \
                d.get("labels_sha256") != TRACK4_LABELS_SHA or d.get("pilot_overlap") != 0:
            raise SystemExit(f"{os.path.basename(f)}: not the registered full run (model, instances, labels, seeds)")
        if hashlib.sha256(json.dumps(d["labels"]).encode()).hexdigest() != TRACK4_LABELS_SHA:
            raise SystemExit(f"{os.path.basename(f)}: label list differs from its sha256")
        labels = d["labels"]
        caps.add(d["free_cap"])
        for e in d["rows"]:
            if e["id"] in ex[e["kind"]]:
                raise SystemExit(f"track4 {e['kind']}: {e['id']} staged twice")
            ex[e["kind"]][e["id"]] = e
    rows = {}
    for k, d in ex.items():
        if sorted(d) != sorted(TRACK2_IDS):
            raise SystemExit(f"track4 {k}: instances differ from the registered set")
        rows[k] = [d[i] for i in TRACK2_IDS]
    for k, r in rows.items():
        for e, q in zip(r, rows["answer"]):
            pos, tr = 1, []
            for a, b in e["swaps"]:
                pos = t2_step(pos, a, b); tr.append(pos)
            if (e["swaps"], e["trace"], e["gold"]) != (q["swaps"], q["trace"], q["gold"]) or tr != e["trace"] or \
                    e["gold"] != tr[-1] or len(tr) != e["m"]:
                raise SystemExit(f"track4 {k}/{e['id']}: swaps, trace or gold differ")
            want = e["gold"]
            if k.startswith("cf"):
                want = int(k[2:])
                for a, b in e["swaps"][2:]:
                    want = t2_step(want, a, b)
            if e["gold_scored"] != want or ("error" not in e and e["ok"] != int(e["pred"] == want)):
                raise SystemExit(f"track4 {k}/{e['id']}: scored against the wrong target")
    pol = {k: rows[k] for k in TRACK2_POL}
    sub = {tag: {p: [e for e in r if e["m"] in ms] for p, r in pol.items()}
           for tag, ms in (("m16_32", (16, 32)), ("m4_8", (4, 8)))}
    primary = family([sub["m16_32"]["slots"]], [sub["m16_32"]["filler"]], ["slots - filler (m 16, 32)"], checks,
                     adjust=False)[0]
    sec = family([sub["m16_32"]["free"], sub["m4_8"]["slots"]], [sub["m16_32"]["filler"], sub["m4_8"]["filler"]],
                 ["free - filler (m 16, 32)", "slots - filler (m 4, 8)"], checks)
    if caps != {TRACK4_CAP}:
        raise SystemExit(f"track4: free caps {sorted(caps)}, registered {TRACK4_CAP}")
    cap = TRACK4_CAP
    if any("error" not in e and e["free_steps"] > cap for e in rows["free"]):
        raise SystemExit("track4 free: a decode ran past the cap")
    words = [labels[5 * t:5 * t + 5] for t in range(max(MS))]
    by = {}
    for m in MS:
        gold = [e["gold"] for e in pol["answer"] if e["m"] == m]
        row = {"n": len(gold), "majority_rate": max(gold.count(g) for g in set(gold)) / len(gold)}
        for k, r in rows.items():
            rr = [e for e in r if e["m"] == m]
            dec = [e for e in rr if "error" not in e]
            row[k] = {"accuracy": sum(e["ok"] for e in rr) / len(rr), "errors": len(rr) - len(dec),
                      "mean_b": nn(sum(e["b"] for e in dec) / (len(dec) or float("nan"))),
                      "budget_mismatches": sum(e["b_ok"] == 0 for e in dec)}
        sl = [e for e in pol["slots"] if e["m"] == m and "error" not in e]
        if any(len(e["slots"]) != m for e in sl):
            raise SystemExit(f"slots m={m}: not m written slots")
        own = [(prev, s_, a, b) for e in sl
               for prev, s_, (a, b) in zip([1] + e["slots"][:-1], e["slots"], e["swaps"])]
        mv = [x for x in own if x[0] in (x[2], x[3])]
        st = [x for x in own if x[0] not in (x[2], x[3])]
        ok_t = lambda xs: nn(sum(t2_step(x[0], x[2], x[3]) == x[1] for x in xs) / (len(xs) or float("nan")))
        row["slots_diag"] = {
            "state_agreement": nn(sum(sum(a == b for a, b in zip(e["slots"], e["trace"])) / m for e in sl) /
                                  (len(sl) or float("nan"))),
            "own_transition_accuracy": ok_t(own), "own_moves": [len(mv), ok_t(mv)], "own_stays": [len(st), ok_t(st)],
            "answer_last_slot_agreement": nn(sum(e["pred"] == e["slots"][-1] for e in sl) / (len(sl) or float("nan")))}
        cfr = [e for q in range(1, 6) for e in rows[f"cf{q}"] if e["m"] == m]
        row["counterfactual_propagation"] = sum(e["ok"] for e in cfr) / len(cfr)
        fr = [e for e in pol["free"] if e["m"] == m and "error" not in e]
        follow = []
        for e in fr:
            mt = re.search(r"Path:(.*?)(?:\n|####|$)", e["text"])
            toks = [x.strip() for x in mt.group(1).split("->")] if mt else []
            want_lab = [words[0][0]] + [words[t][p - 1] if t < m else str(p) for t, p in enumerate(e["trace"], 1)]
            valid = (len(toks) == m + 1 and toks[0] == words[0][0] and toks[m] in ("1", "2", "3", "4", "5") and
                     all(toks[t] in words[t] for t in range(1, m)))     # one label of each layer, in order
            if valid:
                follow.append(sum(a == b for a, b in zip(toks[1:], want_lab[1:])) / m)
        row["free_diag"] = {"path_format_followed": len(follow), "of": len(fr),
                            "label_agreement_when_followed": nn(sum(follow) / (len(follow) or float("nan"))),
                            "mean_free_steps": nn(sum(e["free_steps"] for e in fr) / (len(fr) or float("nan"))),
                            "cap_reached": sum(e["free_steps"] >= cap for e in fr)}
        by[str(m)] = row
    allcf = [e for q in range(1, 6) for e in rows[f"cf{q}"]]
    desc = []
    for tg, s_ in sub.items():
        desc += [contrast(f"fixed - filler ({tg})", s_["fixed"], s_["filler"], checks),
                 contrast(f"filler - answer ({tg})", s_["filler"], s_["answer"], checks),
                 contrast(f"slots - fixed ({tg})", s_["slots"], s_["fixed"], checks)]
    return {"model": QWEN14, "primary": primary, "secondary_holm2": sec, "by_m": by, "descriptive": desc,
            "counterfactual_propagation": {"correct": sum(e["ok"] for e in allcf), "of": len(allcf)},
            "budget_mismatches": sum(e.get("b_ok", 1) == 0 for r in rows.values() for e in r)}


GRID_SRC = "J-0707"        # p2-cap-grid
TRACK2_SRC = "J-TRACK2"    # set to the compute-os id of track2-full once it is submitted (loader only)
TRACK3_SRC = "J-TRACK3"    # set to the compute-os id of track3-full once it is submitted (loader only)


def binom_sf(x, n, p):
    """P(X >= x) for X ~ Binomial(n, p), exact (log-space terms)."""
    if x <= 0:
        return 1.0
    lp, lq = math.log(p), math.log1p(-p)
    terms = [math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1) + k * lp + (n - k) * lq
             for k in range(x, n + 1)]
    mx = max(terms)
    return min(1.0, math.exp(mx) * sum(math.exp(t - mx) for t in terms))


def job_P(I, checks):
    """B12, B24, B46 (registration "Job P"): descriptive analyses on existing outputs."""
    out = {}
    tr = {}
    for src, kind in (("J-0325", "train"), ("J-0326", "train"), ("J-0486", "train"), ("J-0611", "train"),
                      ("J-0485", "test"), ("J-0487", "train")):
        rows, _ = load_rows(src_files(I, src), "configs", {QWEN}, p1_meta(kind, expr_no_bold=None, new=False), N_ITEMS)
        tr[src] = rows
    out["B12_free_reference"] = [
        contrast("R128 (repaired, J-0326) - F160 (J-0325), training problems", tr["J-0326"]["R128"],
                 tr["J-0325"]["F160"], checks),
        contrast("R128 - F160 (J-0485), test problems", tr["J-0485"]["R128"], tr["J-0485"]["F160"], checks),
        contrast("R192L256 - F256L256 (J-0487), training problems", tr["J-0487"]["R192L256"],
                 tr["J-0487"]["F256L256"], checks),
        contrast("S192L256 - F192L256 (J-0487), training problems", tr["J-0487"]["S192L256"],
                 tr["J-0487"]["F192L256"], checks)]
    q = tr["J-0611"]["Q128"]
    b46 = {}
    for name, ref in (("S128 (J-0325)", tr["J-0325"]["S128"]), ("S128 repeated (J-0486)", tr["J-0486"]["S128"])):
        same = sum("error" not in a and "error" not in b and a.get("pred") == b.get("pred") for a, b in zip(q, ref))
        b46[name] = {"identical_predictions": same, "of": len(q),
                     "differing_ids": [a["id"] for a, b in zip(q, ref) if a.get("pred") != b.get("pred")],
                     "contrast": contrast(f"Q128 - {name}", q, ref, checks)}
    out["B46_q128_vs_filler"] = b46
    cf = []
    for f in src_files(I, TRACK4_SRC):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("version") != TRACK4_VERSION or (d.get("model"), d.get("revision")) != QWEN14 or \
                d.get("mode") != "full" or d.get("full_sha256") != TRACK2_SHA:
            raise SystemExit(f"{os.path.basename(f)}: not the registered K4 full run")
        cf += [e for e in d["rows"] if e["kind"].startswith("cf")]
    if len(cf) != 5 * len(TRACK2_IDS) or len({(e["kind"], e["id"]) for e in cf}) != len(cf):
        raise SystemExit(f"K4 counterfactual units: {len(cf)}, expected {5 * len(TRACK2_IDS)} distinct")
    b24 = {}
    for m in MS + ("all",):
        rr = [e for e in cf if m == "all" or e["m"] == m]
        on = [e for e in rr if int(e["kind"][2:]) == e["trace"][1]]
        off = [e for e in rr if int(e["kind"][2:]) != e["trace"][1]]
        k_off = sum(e["ok"] for e in off)
        b24[str(m)] = {"on_path": [sum(e["ok"] for e in on), len(on)], "off_path": [k_off, len(off)],
                       "off_path_rate": nn(k_off / (len(off) or float("nan"))),
                       "p_off_path_above_one_in_five": binom_sf(k_off, len(off), 0.2) if off else None,
                       "errors": sum("error" in e for e in rr)}
    out["B24_counterfactual_off_path"] = b24
    return out


PHI3 = ("microsoft/Phi-3-mini-4k-instruct", "f39ac1d28e925b323eae81227eaba4464caced4e")
E2_POL = ("unconstrained", "always_gcd", "gate")
PLAN["L"] = {"J-1523": list(E2_POL), "J-0329": list(E2_POL)}
SHARD_COUNT.update({"J-1523": 3, "J-0329": 3})


def e2_meta(answer_end):
    def chk(d, f):
        if "policies" not in d or d.get("max_reason") != 160 or d.get("n") != N_ITEMS:
            raise SystemExit(f"{os.path.basename(f)}: not a registered E2 output (150 problems, 160-step window)")
        if d.get("answer_end", "eos") != answer_end:
            raise SystemExit(f"{os.path.basename(f)}: answer_end = {d.get('answer_end')}, expected {answer_end}")
    return chk


def e2_describe(rows):
    out = {}
    for p, ex in rows.items():
        dec = [e for e in ex if "error" not in e]
        nd = len(dec) or float("nan")
        r = {"n": len(ex), "errors": len(ex) - len(dec), "accuracy": sum(e["ok"] for e in ex) / len(ex),
             "validity": sum(e["valid"] for e in ex) / len(ex), "mean_tokens": nn(sum(e["n_tok"] for e in dec) / nd)}
        if p == "gate":
            r["marker_fired"] = sum(e["marker"] == 1 for e in dec)
            r["cap_fired"] = sum(e["marker"] == 0 for e in dec)
        if p != "unconstrained" and all("ended" in e for e in dec):
            r["answer_ended_before_limit"] = sum(e["n_mask"] > 0 and e["ended"] == 1 for e in dec)
            r["answer_at_8_digits"] = sum(e.get("n_digits") == 8 for e in dec)
        out[p] = r
    return out


def job_L(I, checks):
    """B01 (registration "Job L"): Phi-3-mini with the model's end set, against J-0329."""
    new, _ = load_rows(src_files(I, "J-1523"), "policies", {PHI3}, e2_meta("model"), N_ITEMS)
    expect(new, PLAN["L"]["J-1523"], "J-1523")
    old, _ = load_rows(src_files(I, "J-0329"), "policies", {PHI3}, e2_meta("eos"), N_ITEMS)
    expect(old, PLAN["L"]["J-0329"], "J-0329")
    prim = contrast("gate - unconstrained (model end set)", new["gate"], new["unconstrained"], checks)
    prim["p"] = prim["p_exact"]
    prim["supported_x_gt_y"] = prim["diff"] > 0 and prim["p"] < ALPHA
    prim["significant"] = prim["p"] < ALPHA
    lost_old = [a["id"] for a, b in zip(old["gate"], old["unconstrained"]) if b["ok"] and not a["ok"]]
    by_id = {e["id"]: e for e in new["gate"]}
    return {"model": PHI3, "data": "first 150 GSM8K training problems (experiments/gsm8k_qa.json)",
            "policies": e2_describe(new), "policies_J0329": e2_describe(old),
            "primary": prim,
            "descriptive": [contrast("always_gcd - unconstrained (model end set)", new["always_gcd"],
                                     new["unconstrained"], checks),
                            contrast("gate - unconstrained (J-0329, tokenizer end token)", old["gate"],
                                     old["unconstrained"], checks)],
            "vs_J0329": {p: {"contrast": contrast(f"{p}: model end set - J-0329", new[p], old[p], checks),
                             "identical_predictions": sum(a.get("pred") == b.get("pred")
                                                          for a, b in zip(new[p], old[p]))} for p in E2_POL},
            "J0329_trigger_losses": {"ids": lost_old,
                                     "now": [{"id": i, "ok": by_id[i]["ok"], "marker": by_id[i].get("marker"),
                                              "ended": by_id[i].get("ended"), "n_digits": by_id[i].get("n_digits"),
                                              "pred": by_id[i].get("pred")} for i in lost_old]}}


DENSITY_SRC = "J-1524"     # track4-density (Job N)
DENSITY_POL = ("slots", "every2", "every4", "two", "filler")
PLAN["N"] = {DENSITY_SRC: list(DENSITY_POL), TRACK4_SRC: ["slots", "filler"]}
SHARD_COUNT[DENSITY_SRC] = 4


def density_charged(p, m):
    return {"slots": m, "every2": m // 2, "every4": m // 4, "two": 2, "filler": 0}[p]


def k4_rows(I, kinds, ids):
    ex = {k: {} for k in kinds}
    for f in src_files(I, TRACK4_SRC):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("version") != TRACK4_VERSION or (d.get("model"), d.get("revision")) != QWEN14 or \
                d.get("mode") != "full" or d.get("full_sha256") != TRACK2_SHA or d.get("seeds") != TRACK4_SEEDS:
            raise SystemExit(f"{os.path.basename(f)}: not the registered K4 full run")
        for e in d["rows"]:
            if e["kind"] in ex and e["id"] in ids:
                if e["id"] in ex[e["kind"]]:
                    raise SystemExit(f"K4 {e['kind']}: {e['id']} staged twice")
                ex[e["kind"]][e["id"]] = e
    for k, d in ex.items():
        if sorted(d) != sorted(ids):
            raise SystemExit(f"K4 {k}: instances differ from the registered set")
    return {k: [d[i] for i in ids] for k, d in ex.items()}


def job_N(I, checks):
    """B23 (registration "Job N"): charged-slot density on the m in {16, 32} instances."""
    ids = [i for i in TRACK2_IDS if int(i[1:].split("_")[0]) in (16, 32)]
    ex = {p: {} for p in DENSITY_POL}
    for f in src_files(I, DENSITY_SRC):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("version") != TRACK4_VERSION or (d.get("model"), d.get("revision")) != QWEN14 or \
                d.get("mode") != "density" or d.get("full_sha256") != TRACK2_SHA or \
                d.get("seeds") != TRACK4_SEEDS or d.get("labels_sha256") != TRACK4_LABELS_SHA or \
                d.get("density_policies") != list(DENSITY_POL):
            raise SystemExit(f"{os.path.basename(f)}: not the registered density run (model, instances, policies)")
        for e in d["rows"]:
            if e["id"] in ex[e["kind"]]:
                raise SystemExit(f"density {e['kind']}: {e['id']} staged twice")
            ex[e["kind"]][e["id"]] = e
    rows = {}
    for p, d in ex.items():
        if sorted(d) != sorted(ids):
            raise SystemExit(f"density {p}: instances differ from the 420 registered m 16 / 32 instances")
        rows[p] = [d[i] for i in ids]
    for p, r in rows.items():
        for e in r:
            pos, tr = 1, []
            for a, b in e["swaps"]:
                pos = t2_step(pos, a, b); tr.append(pos)
            if tr != e["trace"] or e["gold"] != tr[-1] or e["gold_scored"] != e["gold"] or len(tr) != e["m"] or \
                    ("error" not in e and e["ok"] != int(e["pred"] == e["gold"])):
                raise SystemExit(f"density {p}/{e['id']}: trace, gold or score differ")
            if "error" not in e and e["b_expected"] != density_charged(p, e["m"]) + 2:
                raise SystemExit(f"density {p}/{e['id']}: expected budget {e['b_expected']} is not |C| + 2")
    primary = family([rows["slots"]], [rows["every4"]], ["slots - every4 (m 16, 32)"], checks, adjust=False)[0]
    sec = family([rows["slots"], rows["every2"], rows["every4"]], [rows["every2"], rows["every4"], rows["two"]],
                 ["slots - every2", "every2 - every4", "every4 - two"], checks)
    by = {}
    for m in (16, 32):
        row = {}
        for p, r in rows.items():
            rr = [e for e in r if e["m"] == m]
            dec = [e for e in rr if "error" not in e]
            row[p] = {"n": len(rr), "charged_slots": density_charged(p, m),
                      "accuracy": sum(e["ok"] for e in rr) / len(rr), "errors": len(rr) - len(dec),
                      "mean_b": nn(sum(e["b"] for e in dec) / (len(dec) or float("nan"))),
                      "budget_mismatches": sum(e["b_ok"] == 0 for e in dec)}
        by[str(m)] = row
    k4 = k4_rows(I, ("slots", "filler"), ids)
    agree = {}
    for p in ("slots", "filler"):
        agree[p] = {"identical_predictions": sum("error" not in a and "error" not in b and a["pred"] == b["pred"]
                                                 for a, b in zip(rows[p], k4[p])), "of": len(ids),
                    "contrast": contrast(f"{p}: density run - K4 (J-1368)", rows[p], k4[p], checks)}
    return {"model": QWEN14, "primary": primary, "secondary_holm3": sec, "by_m": by, "agreement_with_K4": agree,
            "budget_mismatches": sum(e.get("b_ok", 1) == 0 for r in rows.values() for e in r),
            "errors": sum("error" in e for r in rows.values() for e in r)}


SAMP_SRC = "J-1539"        # p1-sampling-test (Job O)
SAMP_ARMS, SAMP_SEEDS, SAMP_T = ("R128", "S128", "F128", "F160"), (1, 2, 3, 4, 5), 0.7
PLAN["O"] = {SAMP_SRC: list(SAMP_ARMS), "J-0485": list(SAMP_ARMS)}
SHARD_COUNT[SAMP_SRC] = 20
SHARDS["O"] = {"J-0485": [3, 4, 5, 6]}   # F128, S128, R128, F160 of PLAN["A"]


def signflip_p(d, n_perm=100000, seed=20261225):
    """Two-sided sign-flip permutation p of sum(d) (integer d): n_perm random sign vectors plus the identity."""
    import numpy as np
    d = np.asarray(d, dtype=np.int64)
    obs = abs(int(d.sum()))
    rng = np.random.default_rng(seed)
    hit = 1                                                        # the identity
    for lo in range(0, n_perm, 10000):
        sg = rng.integers(0, 2, size=(min(10000, n_perm - lo), len(d)), dtype=np.int64) * 2 - 1
        hit += int((np.abs(sg @ d) >= obs).sum())
    return hit / (n_perm + 1)


def boot_ci(d, level, n_boot=10000, seed=20261226):
    """Problem-level percentile bootstrap interval of mean(d)."""
    import numpy as np
    d = np.asarray(d, dtype=float)
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    a = (1 - level) / 2
    return [float(np.quantile(m, a)), float(np.quantile(m, 1 - a))]


def samp_contrast(rows, x, y):
    n = N_ITEMS
    d = [sum(rows[x][s][i]["ok"] - rows[y][s][i]["ok"] for s in SAMP_SEEDS) for i in range(n)]   # integer, 5 seeds
    per_seed = {str(s): {"acc_x": sum(e["ok"] for e in rows[x][s]) / n, "acc_y": sum(e["ok"] for e in rows[y][s]) / n,
                         "discordant": list(counts(rows[x][s], rows[y][s])[1:3])} for s in SAMP_SEEDS}
    return {"pair": f"{x} - {y} (mean over {len(SAMP_SEEDS)} seeds)", "n": n,
            "diff": sum(d) / (n * len(SAMP_SEEDS)), "ci95": boot_ci([v / len(SAMP_SEEDS) for v in d], 0.95),
            "p_signflip": signflip_p(d), "per_seed": per_seed, "_d": d}


def job_O(I, checks):
    """B29 (registration "Job O"): sampling replication of the main contrast, GSM8K test problems."""
    rows = {a: {} for a in SAMP_ARMS}
    chk = p1_meta("test", expr_no_bold=True, new=False)
    for f in src_files(I, SAMP_SRC):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        if (d.get("model"), d.get("revision")) != QWEN:
            raise SystemExit(f"{os.path.basename(f)}: model {d.get('model')}@{d.get('revision')} is not registered")
        chk(d, f)
        if d.get("temperature") != SAMP_T or d.get("sample_seed") not in SAMP_SEEDS or not d.get("save_text"):
            raise SystemExit(f"{os.path.basename(f)}: temperature {d.get('temperature')}, seed {d.get('sample_seed')}")
        i = shard_of(f, SAMP_SRC)
        want = (SAMP_ARMS[i // len(SAMP_SEEDS)], SAMP_SEEDS[i % len(SAMP_SEEDS)])
        if list(d["configs"]) != [want[0]] or d["sample_seed"] != want[1]:
            raise SystemExit(f"{os.path.basename(f)}: shard {i} holds {list(d['configs'])} seed {d['sample_seed']}, "
                             f"expected {want}")
        ex = d["configs"][want[0]]["examples"]
        if [e["id"] for e in ex] != list(range(N_ITEMS)):
            raise SystemExit(f"{os.path.basename(f)}: item ids are not 0..{N_ITEMS - 1}")
        if want[1] in rows[want[0]]:
            raise SystemExit(f"{want}: staged twice")
        rows[want[0]][want[1]] = ex
    for a in SAMP_ARMS:
        if sorted(rows[a]) != list(SAMP_SEEDS):
            raise SystemExit(f"{a}: seeds {sorted(rows[a])}, registered {list(SAMP_SEEDS)}")
    gold = [e["gold"] for e in rows["R128"][1]]
    if any([e["gold"] for e in rows[a][s]] != gold for a in SAMP_ARMS for s in SAMP_SEEDS):
        raise SystemExit("arms or seeds on different gold answers")
    greedy, _ = load_rows(src_files(I, "J-0485"), "configs", {QWEN}, p1_meta("test"), N_ITEMS)
    if [e["gold"] for e in greedy["R128"]] != gold:
        raise SystemExit("J-0485 is not on the same problems")
    prim = samp_contrast(rows, "R128", "S128")
    prim["p"] = prim["p_signflip"]
    prim["supported_x_gt_y"] = prim["diff"] > 0 and prim["p"] < ALPHA
    sec = [samp_contrast(rows, "R128", "F128"), samp_contrast(rows, "F160", "R128")]
    for r, p in zip(sec, holm([r["p_signflip"] for r in sec])):
        r["p_holm"] = p
        r["supported_x_gt_y"] = r["diff"] > 0 and p < ALPHA
    sf = samp_contrast(rows, "S128", "F128")
    sf["ci90"] = boot_ci([v / len(SAMP_SEEDS) for v in sf["_d"]], 0.90)
    sf["equivalent_within_0.10"] = sf["ci90"][0] > -0.10 and sf["ci90"][1] < 0.10
    arms = {}
    for a in SAMP_ARMS:
        per = {str(s): {"accuracy": sum(e["ok"] for e in rows[a][s]) / N_ITEMS,
                        "mean_b": nn(sum(e["b"] for e in rows[a][s] if "error" not in e) /
                                     (sum("error" not in e for e in rows[a][s]) or float("nan"))),
                        "errors": sum("error" in e for e in rows[a][s])} for s in SAMP_SEEDS}
        mean_ok = [sum(rows[a][s][i]["ok"] for s in SAMP_SEEDS) / len(SAMP_SEEDS) for i in range(N_ITEMS)]
        g = [e["ok"] for e in greedy[a]]
        arms[a] = {"per_seed": per, "mean_accuracy": sum(mean_ok) / N_ITEMS, "greedy_accuracy_J0485": sum(g) / N_ITEMS,
                   "sampled_minus_greedy": {"diff": (sum(mean_ok) - sum(g)) / N_ITEMS,
                                            "ci95": boot_ci([x - y for x, y in zip(mean_ok, g)], 0.95)}}
    greedy_pairs = [contrast(f"greedy J-0485 {x} - {y}", greedy[x], greedy[y], checks)
                    for x, y in (("R128", "S128"), ("R128", "F128"), ("F160", "R128"), ("S128", "F128"))]
    for r in [prim, sf] + sec:
        r.pop("_d")
    return {"model": QWEN, "data": "GSM8K test, first 150", "temperature": SAMP_T, "seeds": list(SAMP_SEEDS),
            "primary": prim, "secondary_holm2": sec, "descriptive_S128_F128": sf, "arms": arms,
            "greedy_J0485": greedy_pairs}


GATE_SRC = "J-1582"         # track5-gate (Job M)
GATE_VERSION = "track-v5-gate-2026-12-25"
GATE_TAUS = [0.0, 2.611088234516501e-09, 2.204586381860036, 12.0]   # frozen from M0 J-1533 (registration)
GATE_ETA = GATE_GAMMA = 1e-6
PLAN["M"] = {GATE_SRC: ["gate", "probe"]}
SHARD_COUNT[GATE_SRC] = 8


def binom_sf_half(k, n):
    return binom_sf(k, n, 0.5) if n else 1.0


def audit(row, tau, def_id, gate_prefix):
    """Assumption A_tau audit on the scratch slots of one run: (complete pass, first failure t, its type, slots, uncertified)."""
    m, n_unc, audited = row["m"], 0, 0
    for r in row["steps"]:
        if r["t"] > m:
            break
        audited += 1
        if 3 * r["eps"] >= 1e-6:
            n_unc += 1
            return False, r["t"], "numerical", audited, n_unc
        if r["K"] > tau - GATE_ETA:
            return False, r["t"], "statistic", audited, n_unc
        if r["d"] < GATE_GAMMA:
            return False, r["t"], "margin", audited, n_unc
        if gate_prefix and r["y"] != def_id:     # the first departure from the default is audited, later slots not
            break
    return True, None, None, audited, n_unc


def job_M(I, checks):
    """B04 + B05 (registration "Jobs M0 and M", Job M): the alignment gate on the scratch-grammar task."""
    ex = {}
    for f in src_files(I, GATE_SRC):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("version") != GATE_VERSION or (d.get("model"), d.get("revision")) != QWEN14 or \
                d.get("mode") != "full" or d.get("full_sha256") != TRACK2_SHA or d.get("taus") != GATE_TAUS or \
                d.get("labels_sha256") != TRACK4_LABELS_SHA or d.get("eta") != GATE_ETA or d.get("gamma") != GATE_GAMMA:
            raise SystemExit(f"{os.path.basename(f)}: not the registered Job M run (model, instances, grid)")
        for e in d["rows"]:
            k = (e["kind"], e["prompt"], e["tau_index"], e["id"])
            if k in ex:
                raise SystemExit(f"track5 {k} staged twice")
            ex[k] = e
    want = [(k, p, g, i) for i in TRACK2_IDS for p in ("trace", "blank")
            for k, g in [("gate", 0), ("gate", 1), ("gate", 2), ("gate", 3), ("probe", -1)]]
    if sorted(ex) != sorted(want):
        raise SystemExit(f"track5: {len(ex)} units staged, {len(want)} registered")
    def_ids = {s["y"] for e in ex.values() if e["kind"] == "probe" and "error" not in e
               for s in e["steps"] if s["mode"] == "forced"}
    if len(def_ids) != 1:
        raise SystemExit(f"track5: forced default tokens {sorted(def_ids)}")
    def_id = def_ids.pop()
    big = [i for i in TRACK2_IDS if int(i[1:].split("_")[0]) in (16, 32)]
    R = lambda k, p, g, ids: [ex[(k, p, g, i)] for i in ids]
    tr12, bl12 = R("gate", "trace", 3, big), R("gate", "blank", 3, big)
    primary = family([tr12], [bl12], ["TRACE - BLANK at tau = 12 (m 16, 32)"], checks, adjust=False)[0]
    nm = len(big)
    dec_ok = lambda e: "error" not in e
    k1 = sum(dec_ok(a) and dec_ok(b) and a["decl"]["default"]["b"] - b["decl"]["default"]["b"] >= a["m"] / 2
             for a, b in zip(tr12, bl12))
    k2 = sum(dec_ok(a) and a["decl"]["lookup"]["n_silent"] >= a["m"] / 4 for a in tr12)
    pt, pb = R("probe", "trace", -1, big), R("probe", "blank", -1, big)
    pass_t = [dec_ok(e) and audit(e, 12.0, def_id, False)[0] for e in pt]
    pass_b = [dec_ok(e) and audit(e, 12.0, def_id, False)[0] for e in pb]
    b_only = sum(b and not t for t, b in zip(pass_t, pass_b))
    t_only = sum(t and not b for t, b in zip(pass_t, pass_b))
    sec = [{"pair": "default budget TRACE - BLANK >= m/2 on more than half (tau = 12, m 16, 32)", "count": k1, "n": nm,
            "p_one_sided": binom_sf_half(k1, nm)},
           {"pair": "lookup certifies >= m/4 scratch slots on TRACE on more than half (tau = 12, m 16, 32)",
            "count": k2, "n": nm, "p_one_sided": binom_sf_half(k2, nm)},
           {"pair": "complete audit pass on the probes BLANK > TRACE (tau = 12, m 16, 32)",
            "discordant_blank_only_trace_only": [b_only, t_only], "pass_counts": [sum(pass_b), sum(pass_t)], "n": nm,
            "p_one_sided": binom_sf_half(b_only, b_only + t_only)}]
    for r, pv in zip(sec, holm([r["p_one_sided"] for r in sec])):
        r["p_holm"] = pv
        r["supported"] = pv < ALPHA
    arms = {}
    for p in ("trace", "blank"):
        for g, tau in list(enumerate(GATE_TAUS)) + [(-1, 12.0)]:
            kind = "probe" if g < 0 else "gate"
            for m in MS + ("all",):
                ids = [i for i in TRACK2_IDS if m == "all" or int(i[1:].split("_")[0]) == m]
                rr = R(kind, p, g, ids)
                dd = [e for e in rr if dec_ok(e)]
                nd = len(dd) or float("nan")
                au = [audit(e, tau, def_id, kind == "gate") for e in dd]
                fails = {}
                for a in au:
                    if not a[0]:
                        fails[a[2]] = fails.get(a[2], 0) + 1
                arms[f"{kind}/{p}/tau{g}/m{m}"] = {
                    "n": len(rr), "errors": len(rr) - len(dd), "accuracy": sum(e["ok"] for e in rr) / len(rr),
                    "halts": sum(e.get("halted") is not None for e in dd),
                    "mask_rate": nn(sum(e["mask_rate"] for e in dd) / nd),
                    "legal_count": nn(sum(e["legal_count"] for e in dd) / nd),
                    "b_default": nn(sum(e["decl"]["default"]["b"] for e in dd) / nd),
                    "b_lookup": nn(sum(e["decl"]["lookup"]["b"] for e in dd) / nd),
                    "records_default": nn(sum(e["decl"]["default"]["records"] for e in dd) / nd),
                    "lookup_silent": nn(sum(e["decl"]["lookup"]["n_silent"] for e in dd) / nd),
                    "n_default_written": nn(sum(e["n_default"] for e in dd) / nd),
                    "gold_label_share": nn(sum(e["n_gold_labels"] / e["m"] for e in dd) / nd),
                    "audit_complete_pass": sum(a[0] for a in au), "audit_failures_by_type": fails,
                    "audit_mean_first_failure_t": nn(sum(a[1] for a in au if not a[0]) /
                                                     (sum(not a[0] for a in au) or float("nan"))),
                    "uncertified_slots": sum(a[4] for a in au)}
    probe_vs_gate = [contrast(f"{p}: gate tau = 12 - forced-default probe (m 16, 32)", R("gate", p, 3, big),
                              R("probe", p, -1, big), checks) for p in ("trace", "blank")]
    joint = {"ok_and_cert": 0, "ok_not_cert": 0, "wrong_cert": 0, "wrong_not_cert": 0}
    for e in tr12:
        c = dec_ok(e) and e["decl"]["lookup"]["n_silent"] >= e["m"] / 4
        joint[("ok" if e["ok"] else "wrong") + ("_and_cert" if (c and e["ok"]) else "_cert" if c else "_not_cert")] += 1
    return {"model": QWEN14, "taus": GATE_TAUS, "primary": primary, "secondary_holm3_one_sided": sec, "arms": arms,
            "descriptive_gate_vs_probe": probe_vs_gate, "joint_trace_tau12_correct_by_lookup_cert": joint,
            "errors": sum("error" in e for e in ex.values())}



PLAN["MX"] = PLAN["M"]


def job_MX(I, checks):
    """Job M descriptive completion (registration amendment 2026-12-26): the registered transition accuracy of TRACE,
    long-instance means, and post-result diagnostics. Logs of J-1582 only; the tokenizer gives the word ids."""
    import run_track5 as T5
    tok = cosio.load_tokenizer(*QWEN14)
    one = lambda s: tok.encode(s, add_special_tokens=False)
    wid = {}
    for w in T5.LABELS + T5.NUMW:
        t = one(" " + w)
        assert len(t) == 1, w
        wid[w] = t[0]
    def_id = one(" " + T5.DEF)[0]
    ex = {}
    for f in src_files(I, GATE_SRC):
        with open(f, encoding="utf-8") as fh:
            d = json.load(fh)
        if d.get("version") != GATE_VERSION or (d.get("model"), d.get("revision")) != QWEN14 or d.get("taus") != GATE_TAUS:
            raise SystemExit(f"{os.path.basename(f)}: not the registered Job M run")
        for e in d["rows"]:
            ex[(e["kind"], e["prompt"], e["tau_index"], e["id"])] = e
    if len(ex) != 5200:
        raise SystemExit(f"track5: {len(ex)} units, 5200 registered")
    out = {"transition": {}, "long_means": {}, "diagnostics": {}}
    big = lambda e: e["m"] in (16, 32)
    def layer_ids(m):
        return [set(wid[T5.label(T5.LAYER_WORDS, t, m, q)] for q in range(1, 6)) for t in range(m + 1)]
    def succ(sw):
        tabs = T5.tables([tuple(x) for x in sw], T5.LAYER_WORDS)
        return [None] + [{wid[x]: wid[y] for x, y in tab} for tab in tabs]
    # transition accuracy, by prompt (trace only is registered), tau and m, over reached scratch slots
    tr = {}
    first_err = {}
    ans_last = {}
    for (kind, p, g, i), e in ex.items():
        if kind != "gate" or p != "trace" or "error" in e:
            continue
        m, sw = e["m"], e["swaps"]
        S = succ(sw)
        prev = wid[T5.label(T5.LAYER_WORDS, 0, m, 1)]
        ok_n = reach = 0
        fe = None
        for r in e["steps"]:
            t = r["t"]
            if t > m:
                break
            reach += 1
            good = S[t].get(prev) == r["y"]
            ok_n += good
            if not good and fe is None:
                fe = t
            prev = r["y"]
        key = f"tau{g}/m{m}"
        a = tr.setdefault(key, [0, 0, 0])
        a[0] += ok_n; a[1] += reach; a[2] += 1
        if g == 3:
            first_err.setdefault(m, []).append(fe)
            last = [r for r in e["steps"] if r["t"] == m][0]["y"]
            numw = [wid[w] for w in T5.NUMW]
            ans_last.setdefault(m, [0, 0])
            ans_last[m][0] += int(e["pred"] is not None and last in numw and numw.index(last) + 1 == e["pred"])
            ans_last[m][1] += 1
    out["transition"] = {k: {"follows": v[0], "reached_slots": v[1], "runs": v[2], "share": v[0] / v[1] if v[1] else None}
                         for k, v in sorted(tr.items())}
    out["diagnostics"]["post_result"] = True
    out["diagnostics"]["answer_equals_last_number_word_tau12"] = {str(m): v for m, v in sorted(ans_last.items())}
    out["diagnostics"]["first_transition_error_tau12"] = {
        str(m): {"runs": len(v), "no_error": sum(x is None for x in v), "by_slot_5": sum(x is not None and x <= 5 for x in v),
                 "before_last_slot": sum(x is not None and x < m for x in v)} for m, v in sorted(first_err.items())}
    # unrestricted argmax outside the legal set on long TRACE tau = 12 runs; layer of the halting token at tau = 0
    n_sl = n_ill = n_prev = 0
    halt_prev = halt_n = halt_repeat = 0
    for (kind, p, g, i), e in ex.items():
        if kind != "gate" or p != "trace" or not big(e) or "error" in e:
            continue
        m = e["m"]
        L = layer_ids(m)
        if g == 3:
            for r in e["steps"]:
                if r["t"] > m:
                    break
                n_sl += 1
                if not r["top_legal"]:
                    n_ill += 1
                    n_prev += int(r["top"] in L[r["t"] - 1])
        if g == 0 and e.get("halted") is not None:
            r = e["steps"][-1]
            if r["t"] <= m:
                halt_n += 1
                halt_prev += int(r["y"] in L[r["t"] - 1])
                if r["t"] >= 2:
                    halt_repeat += int(r["y"] == e["steps"][-2]["y"])
    out["diagnostics"]["long_trace_tau12_top_outside_legal"] = {"scratch_slots": n_sl, "top_outside": n_ill,
                                                                 "of_which_layer_t_minus_1": n_prev}
    out["diagnostics"]["long_trace_tau0_halts"] = {"halts_in_scratch": halt_n, "token_of_layer_t_minus_1": halt_prev,
                                                   "repeats_preceding_written_word": halt_repeat}
    # long-instance means by prompt and tau
    for p in ("trace", "blank"):
        for g in list(range(len(GATE_TAUS))) + [-1]:
            kind = "probe" if g < 0 else "gate"
            rr = [e for (k, pp, gg, i), e in ex.items() if k == kind and pp == p and gg == g and big(e)]
            dd = [e for e in rr if "error" not in e]
            n = len(dd)
            out["long_means"][f"{kind}/{p}/tau{g}"] = {
                "n": len(rr), "accuracy": sum(e["ok"] for e in rr) / len(rr),
                "halts": sum(e.get("halted") is not None for e in dd),
                "mask_rate": sum(e["mask_rate"] for e in dd) / n,
                "legal_count": sum(e["legal_count"] for e in dd) / n,
                "b_default": sum(e["decl"]["default"]["b"] for e in dd) / n,
                "b_lookup": sum(e["decl"]["lookup"]["b"] for e in dd) / n,
                "lookup_silent": sum(e["decl"]["lookup"]["n_silent"] for e in dd) / n,
                "default_silent": sum(e["decl"]["default"]["n_silent"] for e in dd) / n,
                "n_default_written": sum(e["n_default"] for e in dd) / n,
                "gold_label_share": sum(e["n_gold_labels"] / e["m"] for e in dd) / n}
    return {"model": QWEN14, "def_id_checked": def_id, **out}

JOBS = {"A": job_A, "B": job_B, "C": job_C, "D": job_D, "E": job_E, "F": job_F, "A10": job_A10, "H": job_H,
        "A14": job_A14, "A10X": job_A10X, "I": job_I, "K": job_K, "K3": lambda I, c: job_K(I, c, v3=True),
        "K4": job_K4, "P": job_P, "L": job_L, "N": job_N, "O": job_O, "M": job_M, "MX": job_MX}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", default=os.environ.get("COS_INPUTS", "runs"))
    ap.add_argument("--job", required=True, choices=sorted(JOBS))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    global CUR_JOB
    CUR_JOB = args.job
    job.heartbeat(0, 2, force=True, phase="load")
    checks = []
    res = {"job": args.job, "sources": sorted(PLAN[args.job]), "result": JOBS[args.job](args.inputs, checks)}
    job.heartbeat(1, 2, force=True)
    res["pair_checks"] = {"all_consistent": all(c["consistent"] for c in checks), "n_pairs": len(checks),
                          "pairs": checks}
    if not res["pair_checks"]["all_consistent"]:
        raise SystemExit("a pair fails n10 - n01 = n * dacc")
    path = os.path.join(job.out_dir, args.out or f"analysis_tpcA_job{args.job}.json")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, allow_nan=False)
    os.replace(path + ".tmp", path)
    job.heartbeat(2, 2, force=True, phase="done")
    r = res["result"]
    if args.job == "A10X":
        for sn, v in r["sets"].items():
            for m, row in v["measures"].items():
                print(f"[tpcA-new] A10X {sn} {m}: excess={row['excess']} ci={row['excess_ci']} "
                      f"partial={row['partial_b_given_m']} ci={row['partial_ci']}", flush=True)
    if args.job == "A14":
        for c, row in r["configs"].items():
            print(f"[tpcA-new] A14 {c}: score={row['mean_score']} changed={row['mean_changed_frac']} "
                  f"rho(score,changed)={row['spearman_score_changed']} rho(score,loss)={row.get('spearman_score_loss')} "
                  f"loss={row.get('loss_counts')}", flush=True)
    if args.job == "H":
        q = r["realization"]["Q128"]
        print(f"[tpcA-new] realization Q128: silent share={q['silent_share']} realized={r['realization']['realized']}",
              flush=True)
        t = r["primary_tost"]
        print(f"[tpcA-new] primary_tost: {t['pair']} ci90=[{t['ci90'][0]:+.3f},{t['ci90'][1]:+.3f}] "
              f"equivalent={t['equivalent_within_0.10']}", flush=True)
        row = r["secondary"]
        print(f"[tpcA-new] secondary: {row['pair']} diff={row['diff']:+.3f} disc={row['discordant']} p={row['p']:.3g} "
              f"supported={row['supported_x_gt_y']}", flush=True)
    if args.job == "I":
        for k, v in r["reproduction"].items():
            print(f"[tpcA-new] I reproduction {k}: identical={v['items_identical']} differ={v['items_differ']}", flush=True)
        print("[tpcA-new] I curve: " + " ".join(f"{k}:{v['accuracy']:.3f}" for k, v in r["curve"].items()), flush=True)
    if args.job in ("K", "K3", "K4"):
        for m, v in r["by_m"].items():
            print(f"[tpcA-new] {args.job} m={m}: " + " ".join(f"{p}:{v[p]['accuracy']:.3f}" for p in TRACK2_POL) +
                  f" slots_diag={v['slots_diag']}", flush=True)
    for k in ("primary", "secondary", "secondary_holm2", "secondary_holm3", "secondary_holm4", "primary_holm2"):
        if k in r:
            for row in (r[k] if isinstance(r[k], list) else [r[k]]):
                print(f"[tpcA-new] {k}: {row['pair']} diff={row['diff']:+.3f} ci95=[{row['ci95'][0]:+.3f},"
                      f"{row['ci95'][1]:+.3f}] disc={row.get('discordant')} p={row.get('p', row.get('p_holm')):.3g} "
                      f"supported={row['supported_x_gt_y']}", flush=True)


if __name__ == "__main__":
    main()
