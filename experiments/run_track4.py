"""
run_track4.py -- A12 state tracking, fourth version (A12-alt1), Qwen2.5-14B-Instruct, greedy. Registration:
the registration of 2026-12-22, "Jobs J4 and K4" (written 2026-12-25 before this code and before any run),
after the failed v3 gate
(J-1343). Versions 1-3 (run_track.py, run_track2.py, run_track3.py) stay reported.

Change from version 3, and nothing else of the scientific design: the same S5 swap sequences are shown as layered
lookup tables (layered pointer chasing). Layer t (t = 0..m) has five labels c_t(1..5): for t < m the five words
LAYER_WORDS[t] (fresh single-token words, disjoint across layers, fixed by a seeded shuffle of CANDIDATES, sha256 in
LABELS_SHA256); for t = m the digits 1-5. Table t (t = 1..m) lists the five edges c_{t-1}(p) -> c_t(tau_t(p)),
p = 1..5, in a seeded row order, where tau_t is the t-th swap (a transposition of positions). The prompt gives all
tables and the start label c_0(1); the compiler handles each swap on its own and never writes a running state. The
correct path is c_0(pos_0), c_1(pos_1), ..., c_m(pos_m) with pos_0 = 1 and pos_t = tau_t(pos_{t-1}); the answer is
the digit pos_m, which is the gold label of versions 1-3.

Template (slots / filler / fixed), every scheduled piece silent:
    "Path:" " <c_0(1)>" then, for t = 1..m, " ->" (and " " before the digit layer t = m) + SLOT_t, then
    "\n#### " + ANSWER.
  slots  : SLOT_t masked to the five labels of layer t (model argmax; charged).
  filler : SLOT_t = '.' (silent).          fixed : SLOT_t = c_t(1), a predetermined label of layer t (silent).
  free   : free text until '####', EOS or FREE_CAP tokens (FREE_CAP from the longest m = 32 gold trace of the full
           run, + 64); "\n#### " scheduled if it stopped without the marker, " " if the text ends exactly with '####';
           then ANSWER.
  answer : "#### " scheduled at once, then ANSWER.
ANSWER: masked to the digits 1-5 (argmax; charged). Meter: b = n_tok - n_silent + 1. Expected budgets, checked on
every run: slots m + 2 minus the forced slots, filler = fixed = answer = 2, free = free steps + 2.

Pilot (--pilot, Job J4): the 50 teacher-forced transitions of versions 2-3 in the new encoding (m = 2: slot 1 forced to
c_1(p), slot 2 decoded under slots and scored against c_2(tau_2(p)); 20 moves, 30 stays), 50 distinct m = 4
instances from PILOT4_SEED disjoint from the full run, the v1 instances and the v2 and v3 pilots (checked: overlap 0)
under free and slots, and the counterfactual units: on each of the 50 pilot instances, slot 2 is forced in turn to each
of the five labels c_2(q) of layer 2 (slot 1 is decoded under slots before it), slots 3-4 and the answer are decoded
under slots, and the answer is scored against tau_4 tau_3 applied to q (250 units). Gate (fixed denominators, errors
count as failures): moves >= 19/20, stays >= 29/30, free m = 4 accuracy >= 25/50, answer equal to the last written slot
>= 45/50, counterfactual propagation >= 225/250, overlap 0.

Sizing (--sizing, cos run --quick only): throwaway instances from SIZING_SEED under free, slots, filler and cf1,
not used by any job, for the time and memory estimates.

Full run (--shard_index, Job K4, only if the gate passes): the 520 registered instances (seed 20261223) in the new
encoding under every policy, plus the counterfactual propagation units on all 520 instances (5,200 units). The units
are spread over N_FULL_SHARDS shards of about equal planned cost (planned decode steps: 2m + 8 for every policy but
answer, 4 for answer), by a greedy assignment of the costliest unit first to the least loaded shard, and each shard
decodes its units in a seeded mixed order, so that every shard has about the same length and its unit count tracks
its progress.
"""
import argparse, hashlib, json, os, random, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cosio
from run_track2 import (MS, N_PER_M, FULL_SEED, PILOT_SEED, step, make_instances, transition_items)
from run_track3 import PILOT3_SEED, DEMOS, v1_instances

VERSION = "track-v4-2026-12-25"
LABEL_SEED, PILOT4_SEED, ROW_SEED, SIZING_SEED = 20261227, 20261228, 20261229, 20261230
MAX_M = max(MS)
# The label 'arrow' (c_15(1)) also occurs in the system message ("find the arrow"); layers stay disjoint, and the
# pilot never reaches layer 15 (the registered list is kept).
# common English nouns that are one token with a leading space in the Qwen2.5 tokenizer (checked again at start-up)
CANDIDATES = (
    "oak pine elm ash fir maple cedar palm rose iris mint sage basil river lake pond sea ocean bay creek stream marsh "
    "cloud rain snow storm wind frost mist fog hail thunder sand stone rock clay dust salt iron gold silver copper tin "
    "lead glass wood paper silk wool cotton linen leather apple pear plum peach grape lemon lime berry cherry bread cake "
    "rice corn wheat bean pea nut seed honey milk cheese butter egg soup tea coffee wine beer juice horse cow pig sheep "
    "goat dog cat mouse rat rabbit wolf fox bear deer lion tiger camel monkey snake frog fish shark whale crab bird "
    "eagle owl hawk duck goose crow dove bee ant fly moth spider worm lamp chair desk bed door window wall roof floor "
    "stair cup bowl plate spoon fork knife pot pan box bag hat coat shoe sock shirt dress belt ring bell drum flute "
    "violin piano guitar horn ship boat car bus train plane bike cart wagon truck road bridge tower castle church farm "
    "barn garden field forest hill valley island cave beach desert mountain city town village market school bank shop "
    "hotel office king queen prince duke knight sailor farmer doctor nurse judge baker hunter pilot poet moon sun star "
    "planet comet sky dawn dusk noon night winter summer spring autumn rope chain nail hammer saw brush comb mirror "
    "candle clock key lock coin card map book letter flag tent sword shield bow arrow crown pearl ruby jade amber coral "
    "ivory velvet marble").split()
_shuffled = list(CANDIDATES)
random.Random(LABEL_SEED).shuffle(_shuffled)
LAYER_WORDS = [_shuffled[5 * t:5 * t + 5] for t in range(MAX_M)]          # layers 0..31 of the instances
DEMO_WORDS = [_shuffled[5 * (MAX_M + t):5 * (MAX_M + t) + 5] for t in range(5)]   # layers 0..4 of the demonstrations
LABELS = [w for layer in LAYER_WORDS + DEMO_WORDS for w in layer]
LABELS_SHA256 = hashlib.sha256(json.dumps(LABELS).encode()).hexdigest()
assert len(CANDIDATES) == len(set(CANDIDATES)) and len(LABELS) == len(set(LABELS)) == 5 * (MAX_M + 5)

POLICIES = ("free", "slots", "filler", "fixed", "answer")
N_FULL_SHARDS = 10
# Job N (B23, registered 2026-12-25 before this code): charged-slot density on the m in {16, 32} instances.
DENSITY_POLICIES = ("slots", "every2", "every4", "two", "filler")
N_DENSITY_SHARDS = 4


def charged_set(policy, m):
    """Layers t (1..m) whose slot is charged under a density policy; the other slots are the silent filler '.'."""
    return {"slots": set(range(1, m + 1)), "every2": {t for t in range(1, m + 1) if t % 2 == 0},
            "every4": {t for t in range(1, m + 1) if t % 4 == 0}, "two": {m // 2, m}, "filler": set()}[policy]


def density_shards(full):
    """The 2,100 units of Job N (420 instances x 5 policies) in N_DENSITY_SHARDS shards of equal planned cost."""
    units = [(k, d) for k in DENSITY_POLICIES for d in full if d["m"] in (16, 32)]
    units.sort(key=lambda u: (-planned_cost(*u), u[0], u[1]["id"]))
    shards, load = [[] for _ in range(N_DENSITY_SHARDS)], [0] * N_DENSITY_SHARDS
    for u in units:
        i = min(range(N_DENSITY_SHARDS), key=lambda j: (load[j], j))
        shards[i].append(u); load[i] += planned_cost(*u)
    for i, sh in enumerate(shards):
        random.Random(f"{ROW_SEED}|density|{i}").shuffle(sh)
    return shards, load


def planned_cost(kind, d):
    return 4 if kind == "answer" else 2 * d["m"] + 8


def full_shards(full):
    """The 5,200 units of the full run in N_FULL_SHARDS shards of about equal planned cost, each in mixed order."""
    units = [(k, d) for k in POLICIES for d in full] + [(f"cf{q}", d) for q in range(1, 6) for d in full]
    units.sort(key=lambda u: (-planned_cost(*u), u[0], u[1]["id"]))
    shards, load = [[] for _ in range(N_FULL_SHARDS)], [0] * N_FULL_SHARDS
    for u in units:
        i = min(range(N_FULL_SHARDS), key=lambda j: (load[j], j))
        shards[i].append(u); load[i] += planned_cost(*u)
    for i, sh in enumerate(shards):
        random.Random(f"{ROW_SEED}|shard|{i}").shuffle(sh)
    return shards, load
SYSTEM = ("Each table links every word of one layer to one item of the next layer.\n"
          "Begin at the start word. In Table 1, find the arrow that starts at the current word and move to the item "
          "it points to.\n"
          "Then do the same in Table 2, Table 3 and so on, one table at a time, always starting from the item you "
          "reached last.\n"
          "The last table points to a digit from 1 to 5.\n"
          "Write the whole path in the demonstrated format, then #### and the final digit.")


def label(words, t, m, p):
    """c_t(p) for an instance with m swaps and codebook `words` (one list of five per word layer)."""
    return str(p) if t == m else words[t][p - 1]


def tables(swaps, words):
    out = []
    for t, (a, b) in enumerate(swaps, 1):
        rows = list(range(1, 6))
        random.Random(f"{ROW_SEED}|{t}|{json.dumps(swaps)}").shuffle(rows)
        out.append([(label(words, t - 1, len(swaps), p), label(words, t, len(swaps), step(p, a, b))) for p in rows])
    return out


def path(swaps):
    pos, out = 1, [1]
    for a, b in swaps:
        pos = step(pos, a, b)
        out.append(pos)
    return out


def trace_text(swaps, words):
    m, ps = len(swaps), path(swaps)
    s = "Path: " + label(words, 0, m, 1)
    for t in range(1, m + 1):
        s += " -> " + label(words, t, m, ps[t])
    return s + f"\n#### {ps[m]}"


def user_text(swaps, words):
    lines = [f"Start: {label(words, 0, len(swaps), 1)}"]
    for t, tab in enumerate(tables(swaps, words), 1):
        lines.append(f"Table {t}: " + ", ".join(f"{x} -> {y}" for x, y in tab))
    return "\n".join(lines)


def messages(swaps):
    msgs = [{"role": "system", "content": SYSTEM}]
    for d in DEMOS:
        d = [tuple(x) for x in d]
        msgs += [{"role": "user", "content": user_text(d, DEMO_WORDS)},
                 {"role": "assistant", "content": trace_text(d, DEMO_WORDS)}]
    return msgs + [{"role": "user", "content": user_text(swaps, LAYER_WORDS)}]


def apply(q, swaps):
    for a, b in swaps:
        q = step(q, a, b)
    return q


class Dec:
    def __init__(self, model, tok, device):
        self.model, self.tok, self.device = model, tok, device
        V = model.config.vocab_size

        def one(s):
            t = tok.encode(s, add_special_tokens=False)
            assert len(t) == 1, (s, t)
            return t[0]
        self.word_id = {w: one(" " + w) for w in LABELS}
        self.digit_ids = [one(c) for c in "12345"]
        self.dot = one(".")
        allids = list(self.word_id.values()) + self.digit_ids
        assert len(set(allids)) == len(allids) and self.dot not in allids

        def mask(ids):
            mk = torch.zeros(V, dtype=torch.bool); mk[ids] = True
            return mk.to(device)
        self.layer_ids = [[self.word_id[w] for w in LAYER_WORDS[t]] for t in range(MAX_M)]
        self.layer_mask = [mask(ids) for ids in self.layer_ids]
        self.digit_mask = mask(self.digit_ids)
        # the scheduled pieces tokenize as the plain text does (checked on a demonstration and an m = 32 path)
        for sw, words in ((DEMOS[0], DEMO_WORDS), (tuple((1, 2) for _ in range(MAX_M)), LAYER_WORDS)):
            sw = [tuple(x) for x in sw]
            m, ps = len(sw), path(sw)
            pieces = self.enc("Path:") + [one(" " + label(words, 0, m, 1))]
            for t in range(1, m + 1):
                pieces += self.enc(" ->") + (self.enc(" ") + [self.digit_ids[ps[t] - 1]] if t == m
                                             else [one(" " + label(words, t, m, ps[t]))])
            pieces += self.enc("\n#### ") + [self.digit_ids[ps[m] - 1]]
            assert pieces == self.enc(trace_text(sw, words)), "scheduled pieces differ from the plain-text tokens"

    def enc(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def chat(self, swaps):
        return self.tok.apply_chat_template(messages(swaps), tokenize=False, add_generation_prompt=True)

    def slot_ids(self, t, m):
        return self.digit_ids if t == m else self.layer_ids[t]

    @torch.no_grad()
    def run(self, swaps, policy, force=None, free_cap=None):
        """force: {t: q} forces slot t (1-based layer) to c_t(q), silently, under the slots template."""
        m = len(swaps)
        force = force or {}
        ids = self.tok(self.chat(swaps), return_tensors="pt").input_ids.to(self.device)
        st = {"past": None, "cur": ids, "n_tok": 0, "n_silent": 0, "text": ""}

        def logits():
            out = self.model(input_ids=st["cur"], past_key_values=st["past"], use_cache=True)
            st["past"] = out.past_key_values
            st["n_tok"] += 1
            return out.logits[:, -1, :].float()

        def put(t, silent):
            st["n_silent"] += int(silent)
            st["text"] += self.tok.decode([t])
            st["cur"] = torch.tensor([[t]], device=self.device)
            cosio.tick()

        def sched(s):
            for t in self.enc(s):
                logits(); put(t, True)

        def choose(mk):
            lg = logits()
            lg[0, ~mk] = -1e30
            return int(torch.argmax(lg))

        slots, free_steps = [], 0
        if policy == "free":
            while True:
                t = int(torch.argmax(logits())); free_steps += 1
                put(t, False)
                if "####" in st["text"]:
                    if st["text"].endswith("####"):
                        sched(" ")
                    break
                if t == self.tok.eos_token_id or free_steps >= free_cap:
                    sched("\n#### ")
                    break
        elif policy in ("slots", "filler", "fixed", "every2", "every4", "two"):
            charged = charged_set(policy, m) if policy in DENSITY_POLICIES else None
            sched("Path:")
            logits(); put(self.word_id[LAYER_WORDS[0][0]], True)          # the start label c_0(1)
            for t in range(1, m + 1):
                sched(" ->")
                if t == m:
                    sched(" ")
                ids_t = self.slot_ids(t, m)
                if t in force:
                    logits(); put(ids_t[force[t] - 1], True)
                    slots.append(force[t])
                elif policy == "slots" or (charged is not None and t in charged):
                    x = choose(self.digit_mask if t == m else self.layer_mask[t]); put(x, False)
                    slots.append(ids_t.index(x) + 1)
                elif charged is not None:                                 # density policy, uncharged layer
                    logits(); put(self.dot, True)
                else:
                    logits(); put(self.dot if policy == "filler" else ids_t[0], True)
            sched("\n#### ")
        else:
            sched("#### ")
        t = choose(self.digit_mask)                                   # the answer step (charged)
        st["text"] += self.tok.decode([t])
        pred = self.digit_ids.index(t) + 1
        b = st["n_tok"] - st["n_silent"] + 1
        b_exp = {"slots": m + 2 - len(force), "free": free_steps + 2}.get(policy, 2)
        if policy in ("every2", "every4", "two"):
            b_exp = len(charged_set(policy, m)) + 2
        return {"pred": pred, "n_tok": st["n_tok"], "n_silent": st["n_silent"], "b": b, "b_expected": b_exp,
                "b_ok": int(b == b_exp), "free_steps": free_steps, "slots": slots, "text": st["text"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--shard_index", type=int, default=None, help="full run: shard i of full_shards()")
    mode.add_argument("--pilot", action="store_true", help="Job J4: the pilot gate (one shard)")
    mode.add_argument("--density_shard", type=int, default=None, help="Job N (B23): shard i of density_shards()")
    mode.add_argument("--sizing", action="store_true",
                    help="cos run --quick sizing only: throwaway instances from SIZING_SEED (m = 4 and 32, disjoint "
                         "from the pilot and the full run), so no pilot or full-run unit is decoded before its job")
    cosio.add_args(ap, "results_track4.json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    full = make_instances(FULL_SEED, N_PER_M)
    key = lambda d: tuple(map(tuple, d["swaps"]))
    used = ({key(d) for d in full} | {key(d) for d in make_instances(PILOT_SEED, {4: 80})} |
            {key(d) for d in make_instances(PILOT3_SEED, {4: 80})} | set(v1_instances()))
    pilot, seen = [], set()
    for d in make_instances(PILOT4_SEED, {4: 120}):     # distinct unused instances, the first 50 in seed order
        if key(d) not in used and key(d) not in seen:
            seen.add(key(d)); pilot.append(d)
    pilot = pilot[:50]
    assert len(pilot) == 50
    overlap = sum(key(d) in used for d in pilot)
    sig = {"model": args.model, "revision": args.revision, "version": VERSION,
           "full_sha256": hashlib.sha256(json.dumps(full, sort_keys=True).encode()).hexdigest(),
           "pilot_sha256": hashlib.sha256(json.dumps(pilot, sort_keys=True).encode()).hexdigest(),
           "labels_sha256": LABELS_SHA256, "labels": LABELS,
           "seeds": {"full": FULL_SEED, "pilot": PILOT4_SEED, "labels": LABEL_SEED, "rows": ROW_SEED},
           "n_per_m": {str(k): v for k, v in N_PER_M.items()}, "system": SYSTEM,
           "demos": [list(map(list, d)) for d in DEMOS]}
    if args.sizing:
        sz = [d for d in make_instances(SIZING_SEED, {4: 6, 32: 4}) if key(d) not in used | {key(x) for x in pilot}]
        units = [(k, d) for d in sz for k in ("free", "slots", "filler", "cf1")]
        sig["mode"] = "sizing"
    elif args.pilot:
        units = ([("tf", d) for d in transition_items()] + [(p, d) for p in ("free", "slots") for d in pilot] +
                 [(f"cf{q}", d) for d in pilot for q in range(1, 6)])
        sig["mode"] = "pilot"
    elif args.density_shard is not None:
        shards, load = density_shards(full)
        units = shards[args.density_shard]
        sig.update(mode="density", shard=[args.density_shard, N_DENSITY_SHARDS],
                   shard_planned_steps=load[args.density_shard], density_policies=list(DENSITY_POLICIES))
    else:
        shards, load = full_shards(full)
        units = shards[args.shard_index]
        sig.update(mode="full", shard=[args.shard_index, N_FULL_SHARDS], shard_planned_steps=load[args.shard_index])
    tok = cosio.load_tokenizer(args.model, args.revision)     # small; the model is loaded after the store starts
    free_cap = max(len(tok.encode(trace_text([tuple(s) for s in d["swaps"]], LAYER_WORDS), add_special_tokens=False))
                   for d in full if d["m"] == MAX_M) + 64
    sig["free_cap"] = free_cap
    store = cosio.Store(sig, total=len(units))
    model = cosio.load_model(args.model, args.revision, device)
    dec = Dec(model, tok, device)
    print(f"[track4] mode={sig['mode']} units={len(units)} pilot overlap={overlap} free_cap={free_cap} "
          f"labels={LABELS_SHA256[:12]}", flush=True)
    rows = []
    for kind, d in units:
        k = f"{kind}/{d['id']}"
        sw = [tuple(s) for s in d["swaps"]]
        if kind == "tf":
            r = store.unit(k, lambda: dec.run(sw, "slots", force={1: d["p"]}))
            gold = d["gold"]
        elif kind.startswith("cf"):
            q = int(kind[2:])
            r = store.unit(k, lambda: dec.run(sw, "slots", force={2: q}))
            gold = apply(q, sw[2:])
        else:
            r = store.unit(k, lambda: dec.run(sw, kind, free_cap=free_cap))
            gold = d["gold"]
        row = {"kind": kind, **{x: d[x] for x in d}, "gold_scored": gold}
        if r is None:
            row.update(ok=0, error=store.units[k]["error"])
        elif kind == "tf":
            row.update(r, probe=r["slots"][1], ok=int(r["slots"][1] == gold))
        else:
            row.update(r, ok=int(r["pred"] == gold))
        rows.append(row)
    res = dict(sig, pilot_overlap=overlap, rows=rows, wall_s=store.seconds(""),
               budget_mismatches=sum(x.get("b_ok", 1) == 0 for x in rows))
    if args.pilot:      # fixed denominators 20 / 30 / 50 / 50 / 250: a decode error is a failure
        tf = [x for x in rows if x["kind"] == "tf"]
        mv = [x for x in tf if x["move"]]; sy = [x for x in tf if not x["move"]]
        fr = [x for x in rows if x["kind"] == "free"]
        sl = [x for x in rows if x["kind"] == "slots"]
        cf = [x for x in rows if x["kind"].startswith("cf")]
        assert (len(mv), len(sy), len(fr), len(sl), len(cf)) == (20, 30, 50, 50, 250)
        agree = sum("error" not in x and len(x["slots"]) == 4 and x["pred"] == x["slots"][-1] for x in sl)
        own = [(p, s, a, b) for x in sl if "error" not in x
               for p, s, (a, b) in zip([1] + x["slots"][:-1], x["slots"], x["swaps"])]
        omv = [o for o in own if o[0] in (o[2], o[3])]; ost = [o for o in own if o[0] not in (o[2], o[3])]
        gate = {"moves_correct": sum(x["ok"] for x in mv), "moves": len(mv),
                "stays_correct": sum(x["ok"] for x in sy), "stays": len(sy),
                "free_m4_correct": sum(x["ok"] for x in fr), "free_m4": len(fr),
                "slots_answer_last_slot_agreement": agree, "slots_m4": len(sl),
                "slots_m4_correct": sum(x["ok"] for x in sl),
                "counterfactual_correct": sum(x["ok"] for x in cf), "counterfactual": len(cf),
                "slots_own_moves": [sum(step(o[0], o[2], o[3]) == o[1] for o in omv), len(omv)],
                "slots_own_stays": [sum(step(o[0], o[2], o[3]) == o[1] for o in ost), len(ost)],
                "budget_mismatches": res["budget_mismatches"],
                "errors": sum("error" in x for x in rows), "overlap": overlap}
        gate["pass"] = (gate["moves_correct"] >= 19 and gate["stays_correct"] >= 29 and
                        gate["free_m4_correct"] >= 25 and agree >= 45 and
                        gate["counterfactual_correct"] >= 225 and overlap == 0)
        res["gate"] = gate
        print(f"[track4] gate: {gate}", flush=True)
    store.write(args.out, res)


if __name__ == "__main__":
    main()
