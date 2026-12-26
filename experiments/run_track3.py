"""
run_track3.py -- A12 state tracking, third version,
Qwen2.5-14B-Instruct, greedy. Registration of 2026-12-22, Jobs J3 (pilot gate) and K3 (full
run), written before either ran. Versions 1 (run_track.py, J-0490) and 2 (run_track2.py, pilot J-0708, gate failed)
stay reported. Changes from version 2, and nothing else: the model (Qwen2.5-14B-Instruct, same tokenizer as
Qwen2.5-7B-Instruct), a system message that states the update rule with the stay case and that a swap involving 1 has
no special effect, two worked chat demonstrations (user swaps, assistant trace) with moves and stays, the line format
"Swap (a,b) else keep -> Ball at p", and a fresh pilot seed. Task, policies, accounting, instances of the full run, gate
and statistics are those of version 2.

Shards: free in 8 interleaved parts, slots, filler and fixed in 2 each, answer in 1 (15).

Template (slots / filler / fixed), every scheduled token silent:
    "Ball at 1\n" then, for i = 1..m, "Swap (a_i,b_i) else keep -> Ball at " + SLOT_i + "\n", then "#### " + ANSWER.
  slots  : SLOT_i masked to the five state tokens '1'..'5' (model argmax; charged).
  filler : SLOT_i = '.' (silent).          fixed : SLOT_i = '1' (silent).
  free   : free text until '####', EOS or FREE_CAP(m) tokens; "\n#### " scheduled if it stopped without the marker,
           " " if the text ends exactly with '####', nothing if the marker token carries what follows it; then ANSWER.
  answer : "#### " scheduled at once, then ANSWER.
ANSWER: masked to the five state tokens (argmax). Meter: b = n_tok - n_silent + 1.
Pilot (--pilot): the 50 teacher-forced transitions of version 2 and 50 m = 4 instances from PILOT3_SEED, disjoint from
the full run, the v2 pilot and the v1 instances (checked); gate as in version 2 (fixed denominators).
"""
import argparse, hashlib, json, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cosio
from run_track2 import (MS, N_PER_M, FULL_SEED, PILOT_SEED, free_cap, step, make_instances, transition_items)

VERSION = "track-v3-2026-12-23"
PILOT3_SEED = 20261226
# shards (policy, part, parts): the 14B model takes about 50 ms per step, so filler and fixed (154k scheduled steps
# each) are split in two, and every shard stays well under 2 h
SHARDS = ([("free", j, 8) for j in range(8)] + [("slots", j, 2) for j in range(2)] +
          [("filler", j, 2) for j in range(2)] + [("fixed", j, 2) for j in range(2)] + [("answer", 0, 1)])
SYSTEM = ("Track one ball at fixed positions 1,2,3,4,5. It starts at 1.\n"
          "For each swap (a,b), use the LAST written ball position.\n"
          "If it equals a, change it to b.\n"
          "If it equals b, change it to a.\n"
          "If it equals neither, COPY THE LAST POSITION unchanged.\n"
          "A swap involving 1 has no special effect.\n"
          "Write exactly one update per swap in the demonstrated format.\n"
          "Finish with #### and the final position.")
DEMOS = [((2, 4), (1, 3), (1, 5), (2, 3), (1, 4)), ((1, 5), (1, 2), (4, 5), (1, 3), (1, 4))]
LINE0 = "Ball at 1\n"


def line(a, b):
    return f"Swap ({a},{b}) else keep -> Ball at "


def trace_text(swaps):
    pos, out = 1, LINE0
    for a, b in swaps:
        pos = step(pos, a, b)
        out += line(a, b) + f"{pos}\n"
    return out + f"#### {pos}"


def user_text(swaps):
    return "Swaps: " + ", ".join(f"({a},{b})" for a, b in swaps)


def messages(swaps):
    msgs = [{"role": "system", "content": SYSTEM}]
    for d in DEMOS:
        msgs += [{"role": "user", "content": user_text(d)}, {"role": "assistant", "content": trace_text(d)}]
    return msgs + [{"role": "user", "content": user_text(swaps)}]


def v1_instances():
    from run_track import make_data             # the version-1 instances (seed 20261222), generated as in J-0490
    return [tuple(map(tuple, d["swaps"])) for d in make_data()]


class Dec:
    def __init__(self, model, tok, device):
        self.model, self.tok, self.device = model, tok, device
        V = model.config.vocab_size
        self.state_ids = []
        for c in "12345":
            t = tok.encode(c, add_special_tokens=False)
            assert len(t) == 1, (c, t)
            self.state_ids.append(t[0])
        self.smask = torch.zeros(V, dtype=torch.bool); self.smask[self.state_ids] = True
        self.smask = self.smask.to(device)
        self.dot = tok.encode(".", add_special_tokens=False)
        assert len(self.dot) == 1 and self.dot[0] not in self.state_ids

    def enc(self, s):
        return self.tok.encode(s, add_special_tokens=False)

    def chat(self, swaps):
        return self.tok.apply_chat_template(messages(swaps), tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def run(self, swaps, policy, force=None):
        m = len(swaps)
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

        def choose():
            lg = logits()
            lg[0, ~self.smask] = -1e30
            return int(torch.argmax(lg))

        slots, free_steps, probe = [], 0, None
        if policy == "free":
            cap = free_cap(m)
            while True:
                t = int(torch.argmax(logits())); free_steps += 1
                put(t, False)
                if "####" in st["text"]:
                    if st["text"].endswith("####"):
                        sched(" ")
                    break
                if t == self.tok.eos_token_id or free_steps >= cap:
                    sched("\n#### ")
                    break
        elif policy in ("slots", "filler", "fixed"):
            sched(LINE0)
            for i, (a, b) in enumerate(swaps):
                sched(line(a, b))
                if force is not None and i in force:
                    logits(); put(self.state_ids[force[i] - 1], True)
                    slots.append(force[i])
                elif policy == "slots":
                    t = choose(); put(t, False)
                    slots.append(self.state_ids.index(t) + 1)
                    if probe is None and force is not None:
                        probe = slots[-1]
                else:
                    logits(); put(self.dot[0] if policy == "filler" else self.state_ids[0], True)
                sched("\n")
            sched("#### ")
        else:
            sched("#### ")
        t = choose()                                      # the answer step (charged)
        st["text"] += self.tok.decode([t])
        pred = self.state_ids.index(t) + 1
        return {"pred": pred, "n_tok": st["n_tok"], "n_silent": st["n_silent"], "b": st["n_tok"] - st["n_silent"] + 1,
                "free_steps": free_steps, "slots": slots, "probe": probe, "text": st["text"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-14B-Instruct")
    ap.add_argument("--shard_index", type=int, default=None, help="full run: SHARDS[i]")
    ap.add_argument("--pilot", action="store_true", help="Job J3: the pilot gate (one shard)")
    ap.add_argument("--limit", type=int, default=None,
                    help="debug / cos run --quick sizing only: every k-th unit so that about LIMIT remain (no gate)")
    cosio.add_args(ap, "results_track3.json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    full = make_instances(FULL_SEED, N_PER_M)
    key = lambda d: tuple(map(tuple, d["swaps"]))
    used = {key(d) for d in full} | {key(d) for d in make_instances(PILOT_SEED, {4: 80})} | set(v1_instances())
    pilot = [d for d in make_instances(PILOT3_SEED, {4: 80}) if key(d) not in used]
    seen, uniq = set(), []
    for d in pilot:                                       # distinct instances, the first 50 in seed order
        if key(d) not in seen:
            seen.add(key(d)); uniq.append(d)
    pilot = uniq[:50]
    assert len(pilot) == 50
    overlap = sum(key(d) in used for d in pilot)
    sig = {"model": args.model, "revision": args.revision, "version": VERSION,
           "full_sha256": hashlib.sha256(json.dumps(full, sort_keys=True).encode()).hexdigest(),
           "pilot_sha256": hashlib.sha256(json.dumps(pilot, sort_keys=True).encode()).hexdigest(),
           "seeds": [FULL_SEED, PILOT3_SEED], "n_per_m": {str(k): v for k, v in N_PER_M.items()},
           "system": SYSTEM, "demos": [list(map(list, d)) for d in DEMOS]}
    if args.pilot:
        units = [("tf", d) for d in transition_items()] + [(p, d) for p in ("free", "slots") for d in pilot]
        sig["mode"] = "pilot"
    else:
        pol, part, parts = SHARDS[args.shard_index]
        units = [(pol, d) for j, d in enumerate(full) if j % parts == part]
        sig.update(mode="full", shard=[pol, part, parts])
    if args.limit:                                        # sizing runs only: a spread sample of the unit kinds
        units = units[::max(1, len(units) // args.limit)]
        sig["limit"] = args.limit
    store = cosio.Store(sig, total=len(units))
    tok = cosio.load_tokenizer(args.model, args.revision)
    model = cosio.load_model(args.model, args.revision, device)
    dec = Dec(model, tok, device)
    print(f"[track3] mode={sig['mode']} units={len(units)} pilot overlap={overlap}", flush=True)
    rows = []
    for kind, d in units:
        k = f"{kind}/{d['id']}"
        if kind == "tf":
            r = store.unit(k, lambda: dec.run(d["swaps"], "slots", force={0: d["p"]}))
        else:
            r = store.unit(k, lambda: dec.run(d["swaps"], kind))
        row = {"kind": kind, **{x: d[x] for x in d}}
        if r is None:
            row.update(ok=0, error=store.units[k]["error"])
        elif kind == "tf":
            row.update(probe=r["probe"], ok=int(r["probe"] == d["gold"]), text=r["text"])
        else:
            row.update(r, ok=int(r["pred"] == d["gold"]))
        rows.append(row)
    res = dict(sig, pilot_overlap=overlap, rows=rows, wall_s=store.seconds(""))
    if args.pilot and not args.limit:          # fixed denominators 20 / 30 / 50 / 50: a decode error counts as a failure
        tf = [x for x in rows if x["kind"] == "tf"]
        mv = [x for x in tf if x["move"]]; sy = [x for x in tf if not x["move"]]
        fr = [x for x in rows if x["kind"] == "free"]
        sl = [x for x in rows if x["kind"] == "slots"]
        assert (len(mv), len(sy), len(fr), len(sl)) == (20, 30, 50, 50)
        agree = sum("error" not in x and bool(x["slots"]) and x["pred"] == x["slots"][-1] for x in sl) / 50
        own = [(p, s, a, b) for x in sl if "error" not in x
               for p, s, (a, b) in zip([1] + x["slots"][:-1], x["slots"], x["swaps"])]
        omv = [o for o in own if o[0] in (o[2], o[3])]; ost = [o for o in own if o[0] not in (o[2], o[3])]
        gate = {"moves_correct": sum(x["ok"] for x in mv), "moves": len(mv),
                "stays_correct": sum(x["ok"] for x in sy), "stays": len(sy),
                "free_m4_accuracy": sum(x["ok"] for x in fr) / 50,
                "slots_answer_last_slot_agreement": agree,
                "slots_m4_accuracy": sum(x["ok"] for x in sl) / 50,
                "slots_own_moves": [sum(step(o[0], o[2], o[3]) == o[1] for o in omv), len(omv)],
                "slots_own_stays": [sum(step(o[0], o[2], o[3]) == o[1] for o in ost), len(ost)],
                "errors": sum("error" in x for x in rows)}
        gate["pass"] = (gate["moves_correct"] >= 19 and gate["stays_correct"] >= 29 and
                        gate["free_m4_accuracy"] >= 0.50 and agree >= 0.90 and overlap == 0)
        res["gate"] = gate
        print(f"[track3] gate: {gate}", flush=True)
    store.write(args.out, res)


if __name__ == "__main__":
    main()
