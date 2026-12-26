"""
run_track.py -- A12 (2026-12-22): state tracking with charged and silent steps, Qwen2.5-7B-Instruct, greedy.
Registration of 2026-12-22, Job F (written before any run).

Task. Five cups numbered 1-5; the ball starts under cup 1; m swaps (a, b) of two distinct cups follow; the target is
the cup that holds the ball after the last swap. States 1-5, letters = the ten transpositions; the transition monoid of
this automaton is the symmetric group S5 (transpositions generate it), the non-solvable case of the theory. Instances
are generated from a fixed seed (no download): m in {4, 8, 16, 32}, N_PER_M instances per m, swaps uniform over the
ten pairs.

Policies (same prompt for all; only the mask after the prompt differs):
  free    : free reasoning (model argmax) until the model writes '####' or EOS, or FREE_CAP(m) tokens; then the answer
            slot. Every free step is charged.
  slots   : the slot grammar: m state slots, slot i masked to the five state tokens '1'..'5' (residual choice: the
            model's argmax among them; charged), a singleton ',' separator between slots (certified silent: fixed by
            the schedule), then the answer slot. The state slots are where the running state can be written.
  filler  : m slots masked to the singleton filler ' .' and the same separators (all certified silent), then the
            answer slot. Same number of positions as slots, no charged step before the answer.
  answer  : always-constrain: the answer slot at once.
Answer slot (every policy): masked to the five state tokens (argmax), then the run stops (the halt is scheduled).
Budget meter (as in run_p1.py): b = n_tok - n_silent + 1; n_tok counts every decoder step incl. the answer step.
Output per item: pred, ok, n_tok, n_silent, b, the emitted text, and the true running states (trace).
Shards (--shard_index i): SHARDS[i] = (policy, part, parts); the free policy is split into four interleaved item parts
(item j belongs to part j % 4) so that every shard stays under 2 h; the other policies run whole.
Usage: python experiments/run_track.py --revision <sha> --shard_index 0 --out track_0.json
"""
import argparse, hashlib, json, os, random, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cosio

VERSION = "track-v1-2026-12-22"
MS = (4, 8, 16, 32)
N_PER_M = 50
SEED = 20261222
POLICIES = ("free", "slots", "filler", "answer")
SHARDS = [("free", 0, 4), ("free", 1, 4), ("free", 2, 4), ("free", 3, 4),
          ("slots", 0, 1), ("filler", 0, 1), ("answer", 0, 1)]
PAIRS = [(a, b) for a in range(1, 6) for b in range(a + 1, 6)]
INSTR = ("Five cups are numbered 1 to 5. A ball starts under cup 1. The cups are then swapped in pairs; a swap (a, b) "
         "exchanges cups a and b, and the ball moves with its cup. Swaps in order: {swaps}.\n"
         "Work through the swaps one at a time, writing the number of the cup that holds the ball after each swap, "
         "then end your answer with '#### <cup>'.")


def free_cap(m):
    return 20 * m + 64


def make_data():
    rng = random.Random(SEED)
    data = []
    for m in MS:
        for j in range(N_PER_M):
            swaps = [PAIRS[rng.randrange(len(PAIRS))] for _ in range(m)]
            pos, trace = 1, []
            for a, b in swaps:
                pos = b if pos == a else a if pos == b else pos
                trace.append(pos)
            data.append({"id": f"m{m}_{j}", "m": m, "swaps": swaps, "gold": pos, "trace": trace})
    return data


@torch.no_grad()
def decode(model, tok, prompt, policy, m, smask, sep_id, filler_id, device):
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    past, cur, eos = None, ids, tok.eos_token_id
    n_tok, n_silent, text = 0, 0, ""
    # schedule of the masked region for slots / filler: (kind, ...) per position
    if policy in ("slots", "filler"):
        sched = []
        for i in range(m):
            sched.append("state" if policy == "slots" else "fill")
            if i < m - 1:
                sched.append("sep")
    else:
        sched = []
    pos, free_steps, answer_mode = 0, 0, policy == "answer"
    cap = free_cap(m)
    while True:
        out = model(input_ids=cur, past_key_values=past, use_cache=True); past = out.past_key_values
        logits = out.logits[:, -1, :].float()
        n_tok += 1
        if answer_mode:
            masked = logits.clone(); masked[0, ~smask] = -1e30
            nxt = int(torch.argmax(masked))
            d = tok.decode([nxt]).strip()
            return {"pred": int(d) if d.isdigit() else None, "n_tok": n_tok, "n_silent": n_silent,
                    "b": n_tok - n_silent + 1, "free_steps": free_steps, "text": text}
        if policy == "free":
            nxt = int(torch.argmax(logits)); free_steps += 1
            text += tok.decode([nxt])
            if nxt == eos or "####" in text or free_steps >= cap:
                answer_mode = True
        else:
            kind = sched[pos]; pos += 1
            if kind == "state":
                masked = logits.clone(); masked[0, ~smask] = -1e30
                nxt = int(torch.argmax(masked))
            else:
                nxt = sep_id if kind == "sep" else filler_id
                n_silent += 1
            text += tok.decode([nxt])
            if pos >= len(sched):
                answer_mode = True
        cur = torch.tensor([[nxt]], device=device)
        cosio.tick()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--shard_index", type=int, default=None, help="run only SHARDS[i] (array shard)")
    ap.add_argument("--filler", default=" .")
    ap.add_argument("--sep", default=",")
    cosio.add_args(ap, "results_track.json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = make_data()
    data_sha = hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    if args.shard_index is None:
        plan = [(p, 0, 1) for p in POLICIES]
    else:
        if not 0 <= args.shard_index < len(SHARDS):
            raise SystemExit(f"--shard_index must be in 0..{len(SHARDS) - 1}")
        plan = [SHARDS[args.shard_index]]
    sig = {"model": args.model, "revision": args.revision, "version": VERSION, "seed": SEED, "ms": list(MS),
           "n_per_m": N_PER_M, "data_sha256": data_sha, "filler": args.filler, "sep": args.sep,
           "plan": [list(x) for x in plan]}
    store = cosio.Store(sig, total=sum(sum(1 for j in range(len(data)) if j % parts == part)
                                       for _, part, parts in plan))
    tok = cosio.load_tokenizer(args.model, args.revision)
    model = cosio.load_model(args.model, args.revision, device)
    V = model.config.vocab_size
    state_ids = []
    for c in "12345":
        t = tok.encode(c, add_special_tokens=False)
        assert len(t) == 1, (c, t)
        state_ids.append(t[0])
    smask = torch.zeros(V, dtype=torch.bool); smask[state_ids] = True; smask = smask.to(device)
    sep_ids, fill_ids = tok.encode(args.sep, add_special_tokens=False), tok.encode(args.filler, add_special_tokens=False)
    assert len(sep_ids) == 1 and len(fill_ids) == 1, (sep_ids, fill_ids)
    assert len({sep_ids[0], fill_ids[0], *state_ids}) == 7
    print(f"[track] state_ids={state_ids} sep={sep_ids[0]} filler={fill_ids[0]} plan={plan}", flush=True)

    def chat(d):
        sw = ", ".join(f"({a}, {b})" for a, b in d["swaps"])
        return tok.apply_chat_template([{"role": "user", "content": INSTR.format(swaps=sw)}],
                                       tokenize=False, add_generation_prompt=True)
    res = dict(sig, policies={})
    for pol, part, parts in plan:
        rows = []
        for j, d in enumerate(data):
            if j % parts != part:
                continue
            r = store.unit(f"{pol}/{d['id']}", lambda: decode(model, tok, chat(d), pol, d["m"], smask, sep_ids[0],
                                                                fill_ids[0], device))
            if r is None:
                rows.append({"id": d["id"], "m": d["m"], "gold": d["gold"], "trace": d["trace"], "ok": 0,
                             "error": store.units[f"{pol}/{d['id']}"]["error"]})
                continue
            rows.append({"id": d["id"], "m": d["m"], "gold": d["gold"], "trace": d["trace"], "pred": r["pred"],
                         "ok": int(r["pred"] == d["gold"]), "n_tok": r["n_tok"], "n_silent": r["n_silent"],
                         "b": r["b"], "free_steps": r["free_steps"], "text": r["text"]})
        by_m = {}
        for m in MS:
            rr = [x for x in rows if x["m"] == m]
            ok = [x for x in rr if "error" not in x]
            if not rr:
                continue
            by_m[str(m)] = {"n": len(rr), "accuracy": sum(x["ok"] for x in rr) / len(rr),
                            "errors": len(rr) - len(ok),
                            "mean_b": sum(x["b"] for x in ok) / max(len(ok), 1),
                            "mean_tokens": sum(x["n_tok"] for x in ok) / max(len(ok), 1)}
        res["policies"][pol] = {"part": [part, parts], "by_m": by_m, "wall_s": store.seconds(f"{pol}/"),
                                "examples": rows}
        print(f"  {pol} part {part}/{parts}: " + " ".join(
            f"m={m}:{v['accuracy']:.2f}/b={v['mean_b']:.0f}" for m, v in by_m.items()), flush=True)
    store.write(args.out, res)


if __name__ == "__main__":
    main()
