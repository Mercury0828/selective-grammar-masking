"""
run_e2.py -- E2: the main GSM8K table. GSM8K free-reasoning + constrained-integer-answer.
Policies:
  b1 unconstrained : free greedy decode; parse '#### <int>'. May fail to produce a valid answer format.
  b2 always_gcd    : answer-only grammar (CRANE restrictive endpoint) -- emit the integer immediately, NO
                     reasoning. Valid by construction, but accuracy low (can't compute without CoT).
  gate (OURS)      : free reasoning, then the answer grammar masks the integer span. Valid by construction AND
                     reasons. (b4 = same generation without the conformal certificate; ours = + E3 certificate.)
Metrics per policy: accuracy (pred==gold), answer-span validity, intervention rate (frac tokens masked),
mean operational free-region fidelity score (clipped-KL vs unconstrained at each step), tokens/example.

Pre-flight: e2 probe (small N) reports VRAM + s/example. Prompts+gold via experiments/gsm8k_qa.json
(dump_gsm8k.py --qa; never import datasets in this torch process, D15).
Usage: python run_e2.py --n 150 --policies unconstrained,always_gcd,gate

compute-os (2026-12-21): one policy per array shard (--policy_index ${COS_ARRAY_INDEX}), model pinned by
--revision, per-item resumable store and heartbeats via cosio, output in out/. Decode loop unchanged. A failed item
is recorded and scored as wrong (accuracy/validity over all n; old local runs had 0 errors).

B01 (registration "Job L", 2026-12-25, before this code and before any run): --answer_end model widens the
end set. Default (--answer_end eos, every earlier run): free and masked steps end only on tok.eos_token_id. With
--answer_end model: a free step ends on tok.eos_token_id or any id in model.generation_config.eos_token_id (the
model's own end-of-turn tokens); a masked answer step, after at least one digit, may also emit and end on a
newline token (a vocabulary entry that decodes to whitespace containing a newline). The end sets are written to
the output. Nothing else changes.
"""
import argparse, json, math, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cosio

ASCII_DIGITS = set("0123456789")

def digit_token_mask(tok, V, device):
    m = torch.zeros(V, dtype=torch.bool)
    for tid in range(V):
        s = tok.decode([tid]).strip()
        if s and all(c in ASCII_DIGITS for c in s):   # ASCII 0-9 only (str.isdigit() accepts unicode subscripts!)
            m[tid] = True
    return m.to(device)

def parse_hash_int(text):
    if "####" not in text:
        return None
    tail = text.split("####")[-1].strip().replace(",", "")
    num = ""
    for c in tail:
        if c in ASCII_DIGITS:
            num += c
        elif num:
            break
    return int(num) if num else None

def end_sets(model, tok, mode):
    """(free-step end ids, extra masked-answer end ids). mode 'eos' reproduces every earlier run."""
    free_end = {tok.eos_token_id}
    if mode == "eos":
        return free_end, set()
    g = getattr(model.generation_config, "eos_token_id", None)
    free_end |= set(g if isinstance(g, (list, tuple)) else ([g] if g is not None else []))
    nl = set()
    for tid in range(len(tok)):
        s = tok.decode([tid])
        if s and "\n" in s and s.strip() == "":
            nl.add(tid)
    return free_end, nl

@torch.no_grad()
def decode(model, tok, prompt, policy, dmask, device, max_reason=160, ans_max=8, clip=12.0,
           free_end=None, ans_extra=frozenset()):
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    past, cur = None, ids
    eos = tok.eos_token_id
    free_end = free_end or {eos}
    ans_end = sorted(set(free_end) | set(ans_extra))
    text, n_tok, n_mask, fid = "", 0, 0, 0.0
    answer_mode = (policy == "always_gcd")     # b2 starts straight in the answer
    digits = ""; marker = 0; ended = 0                # ended: the masked answer stopped on an end token
    for step in range(max_reason + ans_max + 2):
        out = model(input_ids=cur, past_key_values=past, use_cache=True); past = out.past_key_values
        logits = out.logits[:, -1, :].float()
        p_model = torch.softmax(logits, dim=-1)[0]
        if answer_mode:
            masked = logits.clone(); masked[0, ~dmask] = -1e30
            if len(digits) >= 1:
                masked[0, ans_end] = logits[0, ans_end]    # allow stop after >=1 digit
            p_use = torch.softmax(masked, dim=-1)[0]
            # fidelity: clipped-KL(p_use || p_model) at this masked step
            kl = torch.where(p_use > 0, p_use * (torch.log(p_use + 1e-12) - torch.log(p_model + 1e-12)),
                             torch.zeros_like(p_use)).sum().item()
            fid += min(kl, clip); n_mask += 1
            nxt = int(torch.argmax(p_use))
            n_tok += 1
            if nxt in ans_end or len(digits) >= ans_max:
                ended = int(nxt in ans_end)
                break
            d = tok.decode([nxt]).strip()
            digits += "".join(c for c in d if c in ASCII_DIGITS)
        else:
            nxt = int(torch.argmax(p_model)); n_tok += 1
            piece = tok.decode([nxt]); text += piece
            if policy == "unconstrained":
                if nxt in free_end or step >= max_reason + ans_max:
                    break                                   # b1: free-run to its own EOS; parse #### from text
            else:                                           # gate: switch to the answer grammar
                if nxt in free_end or "####" in text or step >= max_reason - 1:
                    answer_mode = True; marker = int(nxt in free_end or "####" in text)
        cur = torch.tensor([[nxt]], device=device)
        cosio.tick()
    if policy == "unconstrained":
        pred = parse_hash_int(text); valid = pred is not None; marker = int(valid)
    else:
        pred = int(digits) if digits else None; valid = pred is not None
    return {"pred": pred, "valid": valid, "n_tok": n_tok, "n_mask": n_mask, "marker": marker,
            "n_digits": len(digits), "ended": ended,
            "intervention": n_mask / max(n_tok, 1),
            "fidelity": fid / max(n_mask, 1) if n_mask else 0.0,   # mask cost: mean over MASKED steps only
            "pathwise": fid / max(n_tok, 1)}                       # Definition-3 score: mean over the full span

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--num", type=int, default=150)
    ap.add_argument("--policies", default="unconstrained,always_gcd,gate")
    ap.add_argument("--max_reason", type=int, default=160)
    ap.add_argument("--gpu_direct_load", action="store_true")
    ap.add_argument("--answer_end", choices=["eos", "model"], default="eos",
                    help="end set (B01, Job L): eos = tok.eos_token_id only (every earlier run); model = also the "
                         "model's generation-config end tokens, and newline tokens in the masked answer")
    ap.add_argument("--policy_index", type=int, default=None,
                    help="run only policies[policy_index] (array shard); default: all of --policies")
    cosio.add_args(ap, "results_e2.json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open("experiments/gsm8k_qa.json", encoding="utf-8") as f:
        qa = json.load(f)[:args.num]
    policies = args.policies.split(",")
    if args.policy_index is not None:
        policies = [policies[args.policy_index]]
    sig = {"script": "run_e2", "model": args.model, "revision": args.revision, "n": len(qa),
           "max_reason": args.max_reason, "policies_run": policies}
    if args.answer_end != "eos":                           # keeps the signature (and resume) of earlier runs
        sig["answer_end"] = args.answer_end
    store = cosio.Store(sig, total=len(policies) * len(qa))
    print(f"[E2] model={args.model}@{args.revision} device={device} n={len(qa)} policies={policies}", flush=True)
    tok = cosio.load_tokenizer(args.model, args.revision)
    model = cosio.load_model(args.model, args.revision, device, gpu_direct=args.gpu_direct_load)
    dmask = digit_token_mask(tok, model.config.vocab_size, device)
    free_end, ans_extra = end_sets(model, tok, args.answer_end)
    INSTR = "Solve the problem step by step. End your answer with '#### <integer>'.\nQ: {q}"
    def chat(q):
        return tok.apply_chat_template([{"role": "user", "content": INSTR.format(q=q)}],
                                       tokenize=False, add_generation_prompt=True)
    res = {"model": args.model, "revision": args.revision, "n": len(qa), "max_reason": args.max_reason,
           "answer_end": args.answer_end,
           "end_sets": {"free_end": sorted(free_end), "answer_extra": sorted(ans_extra),
                        "free_end_strings": [tok.decode([i]) for i in sorted(free_end)],
                        "answer_extra_strings": [tok.decode([i]) for i in sorted(ans_extra)]},
           "policies": {}}
    t0 = time.time()
    for policy in policies:
        acc = val = inter = fidsum = ntok = 0; errs = 0
        pw = 0.0; examples = []; tp0 = time.time()
        for i, d in enumerate(qa):
            r = store.unit(f"{policy}/{i}", lambda: decode(model, tok, chat(d["q"]), policy, dmask, device,
                                                            max_reason=args.max_reason, free_end=free_end,
                                                            ans_extra=ans_extra))
            if r is None:                                   # decode raised: recorded, scored as wrong
                errs += 1
                examples.append({"id": i, "ok": 0, "valid": 0, "error": store.units[f"{policy}/{i}"]["error"]})
                continue
            acc += int(r["pred"] == d["a"]); val += int(r["valid"]); inter += r["intervention"]
            fidsum += r["fidelity"]; ntok += r["n_tok"]; pw += r["pathwise"]
            examples.append({"id": i, "ok": int(r["pred"] == d["a"]), "valid": int(r["valid"]),
                             "n_tok": r["n_tok"], "n_mask": r["n_mask"], "marker": r["marker"],
                             "n_free": r["n_tok"] - r["n_mask"], "pred": r["pred"],
                             "n_digits": r.get("n_digits"), "ended": r.get("ended"),
                             "mask_cost": round(r["fidelity"], 4), "pathwise": round(r["pathwise"], 4)})
            if (i + 1) % 50 == 0:
                print(f"    {policy} {i+1}/{len(qa)}", flush=True)
        N = max(len(qa), 1); Nm = (len(qa) - errs) or float("nan")   # accuracy/validity over all n; means over decoded items
        wall = store.seconds(f"{policy}/")                 # decode seconds over all attempts (survives resume)
        row = {"accuracy": acc / N, "validity": val / N, "intervention_rate": inter / Nm,
               "mean_fidelity": fidsum / Nm, "mean_tokens": ntok / Nm, "errors": errs,
               "mean_pathwise": pw / Nm, "wall_s": round(wall, 1),
               "tokens_per_s": round(ntok / max(wall, 1e-9), 2), "examples": examples}
        res["policies"][policy] = row
        print(f"  {policy:>13}: acc={row['accuracy']:.3f} valid={row['validity']:.3f} "
              f"interv={row['intervention_rate']:.3f} fid={row['mean_fidelity']:.3f} "
              f"toks={row['mean_tokens']:.0f}", flush=True)
    store.write(args.out, res)
    print(f"[E2] total {(time.time()-t0)/60:.1f} min", flush=True)

if __name__ == "__main__":
    main()
