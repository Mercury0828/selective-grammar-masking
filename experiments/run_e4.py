"""
run_e4.py -- E4 gate ablation: is the constraint-induced (grammar-alignment) gate signal better than a plain
entropy-threshold gate? Both decide WHEN to switch from free reasoning to the answer grammar (digit mask) on
GSM8K; we sweep each signal's threshold and compare accuracy at matched intervention.

Signals at each reasoning step (over p_model = unconstrained next-token dist):
  align   : mass on answer-grammar (digit) tokens; trigger answer-mode when align >= tau   (constraint-induced /
            operational-KL-consistent: constrain when the model is already grammar-aligned). Bounded [0,1].
  entropy : H(p_model); trigger when entropy <= tau (model confident).
(Exact KL(free||masked) is +inf during free reasoning -> degenerate; the bounded alignment mass is the
well-posed operational signal, per THEOREMS B2/H2.)

Claim: align triggers the boundary at the right moment (preserves reasoning -> accuracy) better than entropy at
matched intervention. Validity is 1.0 for both (answer grammar enforced). Free GPU; unbuffered; robust.
Usage: python run_e4.py --num 80

compute-os (2026-12-21): model pinned by --revision; per-item resumable store and heartbeats via cosio;
output in out/. Decode loop unchanged. A failed item is recorded and counted (no silent drop).
"""
import argparse, json, math, sys, time, os
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_e2 import digit_token_mask, ASCII_DIGITS
import cosio

@torch.no_grad()
def decode_e4(model, tok, prompt, signal, tau, dmask, device, max_reason=160, ans_max=8):
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    past, cur, eos = None, ids, tok.eos_token_id
    reason_len, digits, answer_mode = 0, "", False
    for step in range(max_reason + ans_max + 2):
        out = model(input_ids=cur, past_key_values=past, use_cache=True); past = out.past_key_values
        logits = out.logits[:, -1, :].float(); p = torch.softmax(logits, dim=-1)[0]
        cosio.tick()
        if not answer_mode:
            align = float(p[dmask].sum())
            ent = float(-(p * torch.log(p + 1e-12)).sum())
            trig = (align >= tau) if signal == "align" else (ent <= tau)
            if trig or step >= max_reason - 1 or int(torch.argmax(p)) == eos:
                answer_mode = True
            else:
                nxt = int(torch.argmax(p)); reason_len += 1
                cur = torch.tensor([[nxt]], device=device); continue
        # answer mode: digit mask + emit integer
        masked = logits.clone(); masked[0, ~dmask] = -1e30
        if len(digits) >= 1:
            masked[0, eos] = logits[0, eos]
        pa = torch.softmax(masked, dim=-1)[0]; nxt = int(torch.argmax(pa))
        if nxt == eos or len(digits) >= ans_max:
            break
        d = tok.decode([nxt]).strip(); digits += "".join(c for c in d if c in ASCII_DIGITS)
        cur = torch.tensor([[nxt]], device=device)
    pred = int(digits) if digits else None
    return {"pred": pred, "valid": pred is not None, "reason_len": reason_len,
            "intervention": len(digits) / max(reason_len + len(digits), 1)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--num", type=int, default=80)
    cosio.add_args(ap, "results_e4.json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open("experiments/gsm8k_qa.json", encoding="utf-8") as f:
        qa = json.load(f)[:args.num]
    print(f"[E4] model={args.model} n={len(qa)} device={device}", flush=True)
    configs = [("align", t) for t in (0.3, 0.5, 0.7, 0.9)] + [("entropy", t) for t in (2.0, 1.0, 0.5, 0.2)]
    store = cosio.Store({"script": "run_e4", "model": args.model, "revision": args.revision, "n": len(qa)},
                        total=len(configs) * len(qa))
    tok = cosio.load_tokenizer(args.model, args.revision)
    model = cosio.load_model(args.model, args.revision, device)
    dmask = digit_token_mask(tok, model.config.vocab_size, device)
    def chat(q):
        return tok.apply_chat_template(
            [{"role": "user", "content": f"Solve the problem step by step. End your answer with '#### <integer>'.\nQ: {q}"}],
            tokenize=False, add_generation_prompt=True)
    res = {"model": args.model, "revision": args.revision, "n": len(qa), "task": "gsm8k", "configs": []}
    t0 = time.time()
    for signal, tau in configs:
        acc = val = inter = rlen = errs = 0
        for i, d in enumerate(qa):
            r = store.unit(f"{signal}{tau}/{i}", lambda: decode_e4(model, tok, chat(d["q"]), signal, tau, dmask, device))
            if r is None:                                   # recorded, scored as wrong
                errs += 1; continue
            acc += int(r["pred"] == d["a"]); val += int(r["valid"]); inter += r["intervention"]; rlen += r["reason_len"]
        N = max(len(qa), 1); Nm = (len(qa) - errs) or float("nan")
        row = {"signal": signal, "tau": tau, "accuracy": acc / N, "validity": val / N,
               "intervention": inter / Nm, "reason_len": rlen / Nm, "errors": errs}
        res["configs"].append(row)
        print(f"  {signal:>7} tau={tau}: acc={row['accuracy']:.3f} valid={row['validity']:.3f} "
              f"interv={row['intervention']:.3f} reason_len={row['reason_len']:.0f}", flush=True)
    store.write(args.out, res)
    print(f"[E4] {(time.time()-t0)/60:.1f} min", flush=True)

if __name__ == "__main__":
    main()

