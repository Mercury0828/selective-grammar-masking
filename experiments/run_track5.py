"""
run_track5.py -- B04 + B05: the alignment gate pi_tau on a scratch-grammar version of the tracking task,
Qwen2.5-14B-Instruct, greedy. Registration of 2026-12-22, "Jobs M0 and M" (written
2026-12-25 before this code and before any run).

Task: the v4 tables (run_track4.py: layer words, row order, the 520 registered instances), with the last layer rendered
as the number words one..five. The prompt ends with "Path: c_0(1)"; the model then generates exactly m scratch tokens,
a newline and one answer digit, every one of them under the gate:
  scratch slot i < m : L_i = {" X"} + the five leading-space words of layer i
  scratch slot m     : L_m = {" X", " one", ..., " five"}
  slot m + 1         : {newline}
  slot m + 2         : the digits 1..5
DEF_i = " X". Gate: K_t = min(logsumexp(z) - logsumexp(z_L), 12) in float64; masked iff K_t <= tau (argmax over L,
lowest id on ties); free otherwise (argmax over the vocabulary); a free token outside L halts the run (charged halt
record; scored wrong).

Prompts: TRACE (write the item reached in each table) and BLANK (write X once per table), same tables and grammar.

Modes:
  --calibrate        Job M0: 32 throwaway instances (8 per m, CALIB_SEED, disjoint from the registered set and every
                     pilot), both prompts, tau = 12; writes the pooled scratch K_t values and the nearest-rank
                     quantiles Q_.25, Q_.90 (the full-run grid is frozen from them in the registration).
  --shard_index i    Job M: shard i of full_shards(): 520 instances x 2 prompts x the four --taus (gate runs) and
                     520 x 2 forced-default probes (scratch slots forced to " X", statistics logged before each
                     forced token; newline and answer under the gate at tau = 12).
  --sizing           cos run --quick only: throwaway instances from SIZING_SEED.

Declarations replayed on every unit (silent = masked, non-halting, token equal to the prediction):
  default S*  : predicts " X" at every scratch slot, None elsewhere.
  lookup S^L  : None at slot 1 and outside the scratch region; at scratch slot i > 1, if its own transcript holds a
                charged record at i - 1 with a label of layer i - 1, the label's successor in table i, else None.
Per unit: records (charged non-halting steps + 1 terminal record) and the meter b = n_tok - n_silent + 1 under each
declaration, masking rate, legal-set count (masked steps with |L| > 1), accuracy.
"""
import argparse, hashlib, json, math, os, random, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cosio
from run_track2 import (MS, N_PER_M, FULL_SEED, PILOT_SEED, step, make_instances)
from run_track3 import PILOT3_SEED, DEMOS, v1_instances
from run_track4 import (LAYER_WORDS, DEMO_WORDS, LABELS, LABELS_SHA256, ROW_SEED, PILOT4_SEED, SIZING_SEED as SZ4,
                        path, apply)

VERSION = "track-v5-gate-2026-12-25"
CALIB_SEED, SIZING_SEED = 20261231, 20261232
NUMW = ["one", "two", "three", "four", "five"]
DEF = "X"
PROMPTS = ("trace", "blank")
CAP = 12.0
ETA = GAMMA = 1e-6
N_FULL_SHARDS = 8
SYSTEM_HEAD = ("Each table links every word of one layer to one item of the next layer.\n"
               "Begin at the start word. In Table 1, find the arrow that starts at the current word and move to the "
               "item it points to.\n"
               "Then do the same in Table 2, Table 3 and so on, one table at a time, always starting from the item you "
               "reached last.\n"
               "The last table points to a number word from one to five.\n")
SYSTEM_TAIL = {
    "trace": "After Path: and the start word, write the item you reach in each table, separated by spaces, then a "
             "new line and the final number as a digit.",
    "blank": "After Path: and the start word, write X once for each table, separated by spaces, then a new line "
             "and the final number as a digit."}


def label(words, t, m, p):
    """c_t(p): layer words for t < m, number words for t = m."""
    return NUMW[p - 1] if t == m else words[t][p - 1]


def tables(swaps, words):
    out = []
    for t, (a, b) in enumerate(swaps, 1):
        rows = list(range(1, 6))
        random.Random(f"{ROW_SEED}|{t}|{json.dumps(swaps)}").shuffle(rows)      # the v4 row order
        out.append([(label(words, t - 1, len(swaps), p), label(words, t, len(swaps), step(p, a, b))) for p in rows])
    return out


def user_text(swaps, words):
    lines = [f"Start: {label(words, 0, len(swaps), 1)}"]
    for t, tab in enumerate(tables(swaps, words), 1):
        lines.append(f"Table {t}: " + ", ".join(f"{x} -> {y}" for x, y in tab))
    return "\n".join(lines)


def head_text(swaps, words):
    return "Path: " + label(words, 0, len(swaps), 1)


def answer_text(swaps, words, prompt):
    m, ps = len(swaps), path(swaps)
    body = [label(words, t, m, ps[t]) if prompt == "trace" else DEF for t in range(1, m + 1)]
    return head_text(swaps, words) + "".join(" " + w for w in body) + f"\n{ps[m]}"


def messages(swaps, prompt):
    msgs = [{"role": "system", "content": SYSTEM_HEAD + SYSTEM_TAIL[prompt]}]
    for d in DEMOS:
        d = [tuple(x) for x in d]
        msgs += [{"role": "user", "content": user_text(d, DEMO_WORDS)},
                 {"role": "assistant", "content": answer_text(d, DEMO_WORDS, prompt)}]
    return msgs + [{"role": "user", "content": user_text(swaps, LAYER_WORDS)}]


def lse64(x):
    x = x.double()
    mx = x.max()
    return float(mx + torch.log(torch.exp(x - mx).sum()))


class Dec:
    def __init__(self, model, tok, device):
        self.model, self.tok, self.device = model, tok, device
        self.V = model.config.vocab_size

        def one(s):
            t = tok.encode(s, add_special_tokens=False)
            assert len(t) == 1, (s, t)
            return t[0]
        self.one = one
        self.word_id = {w: one(" " + w) for w in LABELS + NUMW}
        self.def_id = one(" " + DEF)
        self.nl_id = one("\n")
        self.digit_ids = [one(c) for c in "12345"]
        allids = list(self.word_id.values()) + [self.def_id, self.nl_id] + self.digit_ids
        assert len(set(allids)) == len(allids), "token ids of labels, X, newline and digits must be distinct"
        # the generated pieces tokenize as the plain text does (a demonstration and an m = 32 path, both prompts)
        for sw, words in ((DEMOS[0], DEMO_WORDS), (tuple((1, 2) for _ in range(max(MS))), LAYER_WORDS)):
            sw = [tuple(x) for x in sw]
            m, ps = len(sw), path(sw)
            for prompt in PROMPTS:
                ids = self.enc(head_text(sw, words))
                for t in range(1, m + 1):
                    ids.append(self.word_id[label(words, t, m, ps[t])] if prompt == "trace" else self.def_id)
                ids += [self.nl_id, self.digit_ids[ps[m] - 1]]
                assert ids == self.enc(answer_text(sw, words, prompt)), "generated pieces differ from plain text"
                if words is LAYER_WORDS:              # in context: templated prefix + generated ids = templated text
                    tmpl = tok.apply_chat_template(messages(sw, prompt), tokenize=False, add_generation_prompt=True)
                    tid = tok.apply_chat_template(messages(sw, prompt), tokenize=True, add_generation_prompt=True)
                    if hasattr(tid, "keys"):                       # BatchEncoding (transformers 5) or a list
                        tid = tid["input_ids"]
                    tid = list(tid[0]) if tid and isinstance(tid[0], (list, tuple)) else list(tid)
                    assert self.enc(tmpl) == tid, "template ids"
                    gen = ids[len(self.enc(head_text(sw, words))):]
                    assert self.enc(tmpl + answer_text(sw, words, prompt)) == \
                        self.enc(tmpl + head_text(sw, words)) + gen, "generated ids differ in context"

    def enc(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def legal(self, t, m):
        """Legal ids of generated slot t (1-based): scratch 1..m, newline m+1, answer m+2."""
        if t <= m:
            return sorted([self.def_id] + [self.word_id[label(LAYER_WORDS, t, m, p)] for p in range(1, 6)])
        return [self.nl_id] if t == m + 1 else list(self.digit_ids)

    def prompt_ids(self, swaps, prompt):
        s = self.tok.apply_chat_template(messages(swaps, prompt), tokenize=False, add_generation_prompt=True)
        return self.tok(s + head_text(swaps, LAYER_WORDS), return_tensors="pt", add_special_tokens=False).input_ids

    @torch.no_grad()
    def run(self, swaps, prompt, tau, force_default=False):
        m = len(swaps)
        cur = self.prompt_ids(swaps, prompt).to(self.device)
        past, steps, halted = None, [], None
        for t in range(1, m + 3):
            out = self.model(input_ids=cur, past_key_values=past, use_cache=True)
            past = out.past_key_values
            z = out.logits[0, -1, :].float()
            if not bool(torch.isfinite(z).all()):
                raise FloatingPointError("nonfinite model logits")    # recorded by Store.unit: a decode error
            L = self.legal(t, m)
            zl = z[L]
            lse_all, lse_L = lse64(z), lse64(zl)
            K_raw = lse_all - lse_L
            K = min(max(K_raw, 0.0), CAP)        # -log p(L) >= 0; a rounding residue below 0 is set to 0
            zmax = float(z.abs().max())
            # Error bound of the float64 statistic and margins,
            # assuming round-to-nearest float64 arithmetic and elementary functions within about one ulp: positive
            # summation in both shifted logsumexps (4 gamma_V) plus slack for the shift, exp / log, the final
            # subtraction and the margin, 32 u (|z|_inf + log V + 1). The float32 logits are taken as given.
            u = 2.0 ** -53
            gV = self.V * u / (1 - self.V * u)
            eps = 4 * gV + 32 * u * (zmax + math.log(self.V) + 1.0)
            top = int(torch.argmax(z))
            masked_choice = L[int(torch.argmax(zl))]                 # first maximum = lowest id (L is sorted)
            rec = {"t": t, "K": K, "K_raw": K_raw, "eps": eps, "top": top, "top_legal": int(top in L)}
            if t <= m:
                others = [v for v in L if v != self.def_id]
                rec["d"] = float(z[self.def_id].double() - z[others].double().max())
            if force_default and t <= m:
                mode, y = "forced", self.def_id
            elif K <= tau:
                mode, y = "mask", masked_choice
            else:
                mode, y = "free", top
            rec.update(mode=mode, y=y, legal=int(y in L))
            steps.append(rec)
            cosio.tick()
            if not rec["legal"]:
                halted = t
                break
            cur = torch.tensor([[y]], device=self.device)
        return self.account(swaps, steps, halted)

    def account(self, swaps, steps, halted):
        m, ps = len(swaps), path(swaps)
        tabs = tables(swaps, LAYER_WORDS)
        succ = [None] + [{self.word_id[x]: self.word_id[y] for x, y in tab} for tab in tabs]   # succ[i]: table i
        layer_ids = [None] + [set(self.word_id[label(LAYER_WORDS, i, m, p)] for p in range(1, 6))
                              for i in range(1, m + 1)]
        res = {}
        for decl in ("default", "lookup"):
            n_sil, charged_nonhalt, rec_at = 0, 0, {}
            for r in steps:
                t, y = r["t"], r["y"]
                pred = None
                if t <= m:
                    if decl == "default":
                        pred = self.def_id
                    elif t > 1 and rec_at.get(t - 1) in layer_ids[t - 1]:
                        pred = succ[t][rec_at[t - 1]]
                silent = (r["mode"] == "mask" and r["legal"] and pred is not None and y == pred)
                if silent:
                    n_sil += 1
                elif r["legal"]:                       # a charged step that does not halt appends a record
                    charged_nonhalt += 1
                    rec_at[t] = y
            res[decl] = {"n_silent": n_sil, "records": charged_nonhalt + 1, "b": len(steps) - n_sil + 1}
        n_tok = len(steps)
        n_mask = sum(r["mode"] == "mask" for r in steps)
        scratch = [r for r in steps if r["t"] <= m]
        pred = None
        if halted is None:
            pred = self.digit_ids.index(steps[-1]["y"]) + 1
        written = [r["y"] for r in scratch]
        gold_ids = [self.word_id[label(LAYER_WORDS, t, m, ps[t])] for t in range(1, m + 1)]
        return {"pred": pred, "ok": int(pred == ps[m]), "halted": halted, "n_tok": n_tok, "n_mask": n_mask,
                "mask_rate": n_mask / n_tok, "legal_count": sum(r["mode"] == "mask" and r["t"] != m + 1 for r in steps),
                "n_default": sum(y == self.def_id for y in written),
                "n_gold_labels": sum(y == g for y, g in zip(written, gold_ids)),
                "decl": res, "steps": steps}


def full_units(full, taus):
    """(kind, prompt, grid index, tau, instance); the grid index keeps tied threshold values apart."""
    units = [("gate", p, gi, tau, d) for d in full for p in PROMPTS for gi, tau in enumerate(taus)]
    units += [("probe", p, -1, CAP, d) for d in full for p in PROMPTS]
    return units


def full_shards(full, taus):
    """Approximately equal planned cost per shard (greedy assignment), mixed order."""
    cost = lambda u: u[4]["m"] + 10                       # m + 2 decode steps plus the prompt prefill
    units = sorted(full_units(full, taus), key=lambda u: (-cost(u), u[0], u[1], u[2], u[4]["id"]))
    shards, load = [[] for _ in range(N_FULL_SHARDS)], [0] * N_FULL_SHARDS
    for u in units:
        i = min(range(N_FULL_SHARDS), key=lambda j: (load[j], j))
        shards[i].append(u); load[i] += cost(u)
    for i, sh in enumerate(shards):
        random.Random(f"{ROW_SEED}|track5|{i}").shuffle(sh)
    return shards, load


def nearest_rank(xs, q):
    xs = sorted(xs)
    return xs[max(0, math.ceil(q * len(xs)) - 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--calibrate", action="store_true", help="Job M0")
    mode.add_argument("--shard_index", type=int, default=None, help="Job M: shard i of full_shards()")
    mode.add_argument("--sizing", action="store_true", help="cos run --quick sizing only")
    ap.add_argument("--taus", default=None, help="Job M: the four frozen thresholds, comma-separated")
    cosio.add_args(ap, "results_track5.json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    full = make_instances(FULL_SEED, N_PER_M)
    key = lambda d: tuple(map(tuple, d["swaps"]))
    used = ({key(d) for d in full} | {key(d) for d in make_instances(PILOT_SEED, {4: 80})} |
            {key(d) for d in make_instances(PILOT3_SEED, {4: 80})} | {key(d) for d in make_instances(PILOT4_SEED, {4: 120})} |
            {key(d) for d in make_instances(SZ4, {4: 6, 32: 4})} | set(v1_instances()))
    sig = {"model": args.model, "revision": args.revision, "version": VERSION,
           "full_sha256": hashlib.sha256(json.dumps(full, sort_keys=True).encode()).hexdigest(),
           "labels_sha256": LABELS_SHA256, "numw": NUMW, "def": DEF, "cap": CAP, "eta": ETA, "gamma": GAMMA,
           "system": {p: SYSTEM_HEAD + SYSTEM_TAIL[p] for p in PROMPTS}}

    def fresh(seed, counts):
        out, seen = [], set()
        for d in make_instances(seed, {m: 4 * n for m, n in counts.items()}):
            if key(d) not in used and key(d) not in seen and sum(x["m"] == d["m"] for x in out) < counts[d["m"]]:
                seen.add(key(d)); out.append(d)
        assert all(sum(x["m"] == m for x in out) == n for m, n in counts.items())
        return out
    if args.calibrate:
        cal = fresh(CALIB_SEED, {m: 8 for m in MS})
        units = [("gate", p, 0, CAP, d) for d in cal for p in PROMPTS]
        sig.update(mode="calibrate", calib_seed=CALIB_SEED,
                   calib_sha256=hashlib.sha256(json.dumps(cal, sort_keys=True).encode()).hexdigest())
    elif args.sizing:
        sz = fresh(SIZING_SEED, {4: 2, 32: 2})
        units = [(k, p, 0 if k == "gate" else -1, CAP, d) for d in sz for p in PROMPTS for k in ("gate", "probe")]
        sig["mode"] = "sizing"
    else:
        if args.taus is None:
            raise SystemExit("--shard_index needs --taus (the grid frozen after Job M0)")
        taus = [float(x) for x in args.taus.split(",")]
        if not (len(taus) == 4 and all(math.isfinite(x) for x in taus) and taus == sorted(taus) and
                taus[0] == 0.0 and taus[-1] == CAP):
            raise SystemExit(f"--taus must be four finite nondecreasing values from 0 to {CAP}: {taus}")
        if not 0 <= args.shard_index < N_FULL_SHARDS:
            raise SystemExit(f"--shard_index must be in 0..{N_FULL_SHARDS - 1}")
        shards, load = full_shards(full, taus)
        units = shards[args.shard_index]
        sig.update(mode="full", taus=taus, shard=[args.shard_index, N_FULL_SHARDS],
                   shard_planned_cost=load[args.shard_index])
    tok = cosio.load_tokenizer(args.model, args.revision)
    store = cosio.Store(sig, total=len(units))
    model = cosio.load_model(args.model, args.revision, device)
    dec = Dec(model, tok, device)
    print(f"[track5] mode={sig['mode']} units={len(units)} labels={LABELS_SHA256[:12]}", flush=True)
    rows = []
    for kind, prompt, gi, tau, d in units:
        k = f"{kind}/{prompt}/g{gi}/{d['id']}"
        sw = [tuple(s) for s in d["swaps"]]
        r = store.unit(k, lambda: dec.run(sw, prompt, tau, force_default=(kind == "probe")))
        row = {"kind": kind, "prompt": prompt, "tau_index": gi, "tau": tau, **{x: d[x] for x in d}}
        if r is None:
            row.update(ok=0, error=store.units[k]["error"])
        else:
            row.update(r)
        rows.append(row)
    res = dict(sig, rows=rows, wall_s=store.seconds(""))
    if args.calibrate:
        ok_rows = [x for x in rows if "error" not in x and "steps" in x]
        want_n = sum(x["m"] for x in rows)                            # 2 x 8 x (4 + 8 + 16 + 32) = 960
        ks = [s["K"] for x in ok_rows for s in x["steps"] if s["t"] <= x["m"]]
        complete = (len(ok_rows) == len(rows) == 64 and want_n == 960 and len(ks) == 960 and
                    all(math.isfinite(k) for k in ks) and
                    all(sum(s["t"] <= x["m"] for s in x["steps"]) == x["m"] for x in ok_rows))
        cal_res = {"valid": complete, "n_rows_ok": len(ok_rows), "n_rows": len(rows), "n_scratch_K": len(ks),
                   "n_scratch_expected": want_n, "errors": [x["id"] + "/" + x["prompt"] for x in rows if "error" in x]}
        if complete:                     # an incomplete pool publishes no quantiles, so no grid can be frozen from it
            cal_res.update(Q25=nearest_rank(ks, 0.25), Q90=nearest_rank(ks, 0.90), min=min(ks), max=max(ks),
                           n_K_zero=sum(k == 0.0 for k in ks), n_K_cap=sum(k >= CAP for k in ks))
        res["calibration"] = cal_res
        print(f"[track5] calibration: {res['calibration']}", flush=True)
    store.write(args.out, res)


if __name__ == "__main__":
    main()
