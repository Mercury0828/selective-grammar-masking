"""
run_p2_grid.py -- A15 budget-response study, Qwen3-8B, GSM8K
n=150 (the frozen training problems of run_p2.py), greedy. Registration of 2026-12-22, Job I.

Two modes, the configurations ON-hash and OFF-hash of run_p2.py:
  ON  : enable_thinking=True; the think block and the visible text are free until the model writes '####' after
        '</think>'; then the answer grammar.
  OFF : enable_thinking=False; free until the model writes '####'; then the answer grammar.
Free caps C = (160, 512, 1152, 2048, 4096, 8192). For every item and mode the free phase is decoded once, exactly as
run_p2.decode() does (same prompt, same argmax, same marker rules, same answer grammar and clipped-KL constants). When
the free phase is still running after c free steps, for a cap c in C, the run branches: a deep copy of the key-value
cache continues in answer mode exactly as run_p2.decode() with cap c would, while the main path continues freely. A
free phase that ends by the marker or by EOS before c steps gives the same result for every cap above that point.
Every (item, mode, cap) result is therefore the result of run_p2.decode() at that cap, computed along one greedy path;
the analysis checks this against the frozen runs at the caps that exist (ON-hash and OFF-hash at 1152: J-0330,
J-0488; OFF at 160: OFF-struct of J-0330).
Per (item, mode, cap): pred, ok, n_tok, n_free, n_ans, n_mask, b (= n_tok + 1; no step is silent), marker,
end ('marker' | 'eos' | 'cap'), mask_cost, pathwise; per (item, mode): the free-step positions at which '</think>'
and the triggering '####' first appear (None if never), and the free length of the uncapped path up to 8192.
Shards (--shard_index i): SHARDS[i] = (mode, first item, end item).
"""
import argparse, copy, hashlib, json, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cosio
from run_p2 import digit_mask, ASCII_DIGITS

VERSION = "p2grid-v1-2026-12-23"
CAPS = (160, 512, 1152, 2048, 4096, 8192)
ANS_MAX, CLIP = 8, 12.0
INSTR = "Solve the problem step by step. End your answer with '#### <integer>'.\nQ: {q}"    # = run_p2.py
SHARDS = [("ON", lo, lo + 10) for lo in range(0, 150, 10)] + [("OFF", 0, 75), ("OFF", 75, 150)]


def answer_phase(model, cur, past, dmask, eos, digits=""):
    """The answer-mode steps of run_p2.decode(), from the step that feeds `cur`; returns (digits, fid, n_ans)."""
    fid, n_ans = 0.0, 0
    for _ in range(ANS_MAX + 2):
        out = model(input_ids=cur, past_key_values=past, use_cache=True); past = out.past_key_values
        logits = out.logits[:, -1, :].float()
        p_model = torch.softmax(logits, dim=-1)[0]
        masked = logits.clone(); masked[0, ~dmask] = -1e30
        if len(digits) >= 1:
            masked[0, eos] = logits[0, eos]
        p_use = torch.softmax(masked, dim=-1)[0]
        kl = torch.where(p_use > 0, p_use * (torch.log(p_use + 1e-12) - torch.log(p_model + 1e-12)),
                         torch.zeros_like(p_use)).sum().item()
        fid += min(kl, CLIP); n_ans += 1
        nxt = int(torch.argmax(p_use))
        if nxt == eos or len(digits) >= ANS_MAX:
            return digits, fid, n_ans
        digits += "".join(c for c in tok_decode(nxt).strip() if c in ASCII_DIGITS)
        cur = torch.tensor([[nxt]], device=cur.device)
        cosio.tick()
    return digits, fid, n_ans


def tok_decode(t):
    return TOK.decode([t])


def record(digits, fid, n_ans, n_free, marker, end):
    pred = int(digits) if digits else None
    n_tok = n_free + n_ans
    return {"pred": pred, "valid": pred is not None, "n_tok": n_tok, "n_free": n_free, "n_ans": n_ans,
            "n_mask": n_ans, "b": n_tok + 1, "marker": int(marker), "end": end,
            "intervention": n_ans / max(n_tok, 1),
            "mask_cost": fid / max(n_ans, 1) if n_ans else 0.0, "pathwise": fid / max(n_tok, 1)}


def branch(res, cap, fn):
    """One cap's answer phase; an exception there is recorded for that cap only (scored wrong), the path goes on."""
    try:
        res[str(cap)] = fn()
    except Exception as ex:                      # noqa: BLE001 -- recorded, never hidden
        res[str(cap)] = {"error": f"{type(ex).__name__}: {ex}"}


@torch.no_grad()
def decode_grid(model, prompt, mode, dmask, device):
    ids = TOK(prompt, return_tensors="pt").input_ids.to(device)
    past, cur, eos = None, ids, TOK.eos_token_id
    text, n_free = "", 0
    res, pending = {}, list(CAPS)
    think_pos = hash_pos = None
    free_error = False
    try:
        while True:
            out = model(input_ids=cur, past_key_values=past, use_cache=True); past = out.past_key_values
            logits = out.logits[:, -1, :].float()
            p_model = torch.softmax(logits, dim=-1)[0]           # = run_p2.decode(): argmax after the softmax
            nxt = int(torch.argmax(p_model)); n_free += 1
            text += tok_decode(nxt)
            if think_pos is None and "</think>" in text:
                think_pos = n_free
            if mode == "ON":
                hit = "</think>" in text and "####" in text.split("</think>")[-1]
            else:
                hit = "####" in text
            cur = torch.tensor([[nxt]], device=device)
            cosio.tick()
            if hit or nxt == eos:
                if hit:
                    hash_pos = n_free
                end = "marker" if hit else "eos"
                last = {}
                branch(last, 0, lambda: record(*answer_phase(model, cur, past, dmask, eos), n_free, hit, end))
                for c in pending:
                    res[str(c)] = last["0"]
                pending = []
                break
            if n_free in pending:              # run_p2.decode() with cap n_free switches to the answer here
                nf = n_free
                branch(res, nf, lambda: record(*answer_phase(model, cur, copy.deepcopy(past), dmask, eos), nf, False,
                                               "cap"))
                pending.remove(nf)
                if not pending:
                    break
    except Exception as ex:                    # noqa: BLE001 -- the free path failed: caps already done are kept
        free_error = True                      # free_len is then the step reached, not a completed path
        for c in pending:
            res[str(c)] = {"error": f"free path at step {n_free}: {type(ex).__name__}: {ex}"}
    return {"caps": res, "think_pos": think_pos, "hash_pos": hash_pos, "free_len": n_free, "free_error": free_error}


def main():
    global TOK
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--num", type=int, default=150)
    ap.add_argument("--shard_index", type=int, default=None)
    cosio.add_args(ap, "results_p2grid.json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open("experiments/gsm8k_qa.json", encoding="utf-8") as f:
        qa = json.load(f)[:args.num]
    sig = {"model": args.model, "revision": args.revision, "n": len(qa), "version": VERSION, "caps": list(CAPS),
           "data_sha256": hashlib.sha256(json.dumps(qa, sort_keys=True).encode()).hexdigest()}
    plan = [list(SHARDS[args.shard_index])] if args.shard_index is not None else [["ON", 0, len(qa)],
                                                                                   ["OFF", 0, len(qa)]]
    store = cosio.Store(dict(sig, plan=plan), total=sum(hi - lo for _, lo, hi in plan))
    TOK = cosio.load_tokenizer(args.model, args.revision)
    model = cosio.load_model(args.model, args.revision, device)
    dmask = digit_mask(TOK, model.config.vocab_size, device)
    assert int(dmask.sum()) == 10
    print(f"[P2grid] model={args.model}@{args.revision} plan={plan} caps={CAPS}", flush=True)
    res = dict(sig, modes={})
    for mode, lo, hi in plan:
        think = mode == "ON"

        def chat(q):
            return TOK.apply_chat_template([{"role": "user", "content": INSTR.format(q=q)}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=think)
        rows, t0 = [], time.time()
        for i in range(lo, hi):
            d = qa[i]
            r = store.unit(f"{mode}/{i}", lambda: decode_grid(model, chat(d["q"]), mode, dmask, device))
            if r is None:
                rows.append({"id": i, "gold": d["a"], "error": store.units[f"{mode}/{i}"]["error"]})
                continue
            caps = {c: (dict(v, ok=0) if "error" in v else
                        dict(v, ok=int(v["pred"] == d["a"]),
                             **{k: round(x, 4) for k, x in v.items() if isinstance(x, float)}))
                    for c, v in r["caps"].items()}
            rows.append({"id": i, "gold": d["a"], "think_pos": r["think_pos"], "hash_pos": r["hash_pos"],
                         "free_len": r["free_len"], "free_error": r["free_error"], "caps": caps})
            print(f"    {mode} {i} free_len={r['free_len']} {time.time() - t0:.0f}s", flush=True)
        acc = {str(c): sum(x["caps"][str(c)]["ok"] for x in rows if "caps" in x) / (hi - lo) for c in CAPS}
        res["modes"][mode] = {"items": [lo, hi], "accuracy": acc, "wall_s": store.seconds(f"{mode}/"),
                              "examples": rows}
        print(f"  {mode} [{lo},{hi}): " + " ".join(f"{c}:{a:.3f}" for c, a in acc.items()), flush=True)
    store.write(args.out, res)


if __name__ == "__main__":
    main()
