"""
run_e5.py -- E5: A_tau / per-position certifiability (distributional, B6 honesty layer). On GSM8K gated decode,
record per-position operational divergence clipped-KL(p_model || p_gate), split by region:
  - reasoning region: gate leaves FREE -> p_gate==p_model -> divergence == 0 (free-region left UNDISTORTED; H2).
  - answer region: gate masks to digits -> bounded divergence (the certified intervention).
Then a PER-POSITION split-conformal certificate on the answer-region scores: P(per-pos score <= tau_hat) >= 1-eps
(finer than E3's per-example cert). Reports the intervention fraction (A_tau "all-but-O(1)-fraction free").

HONEST SCOPE: on GSM the gate is STRUCTURAL (E4: naive KL/entropy signals degenerate), so A_tau's KL-collapse
mechanism is trivially satisfied here (reasoning divergence is 0 by construction); the non-trivial KL-driven A_tau
belongs on a fully-structured task. This E5 documents the per-position certificate + free-region preservation.
Usage: python run_e5.py --num 150

compute-os (2026-12-21): model pinned by --revision; per-item resumable store and heartbeats via cosio;
output in out/. Decode loop unchanged. A failed item is recorded and counted (no silent drop).
"""
import argparse, json, math, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_e2 import digit_token_mask, ASCII_DIGITS
import cosio

@torch.no_grad()
def gated_perpos(model, tok, prompt, dmask, device, max_reason=160, ans_max=8, clip=12.0):
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    past, cur, eos = None, ids, tok.eos_token_id
    answer_mode, digits = False, ""
    reason_div, ans_div = [], []
    text = ""
    for step in range(max_reason + ans_max + 2):
        out = model(input_ids=cur, past_key_values=past, use_cache=True); past = out.past_key_values
        logits = out.logits[:, -1, :].float(); p = torch.softmax(logits, dim=-1)[0]
        cosio.tick()
        if not answer_mode:
            reason_div.append(0.0)                          # gate FREE here => p_gate==p_model => divergence 0
            nxt = int(torch.argmax(p)); text += tok.decode([nxt])
            if nxt == eos or "####" in text or step >= max_reason - 1:
                answer_mode = True
            cur = torch.tensor([[nxt]], device=device); continue
        masked = logits.clone(); masked[0, ~dmask] = -1e30
        if len(digits) >= 1:
            masked[0, eos] = logits[0, eos]
        pg = torch.softmax(masked, dim=-1)[0]
        kl = torch.where(pg > 0, pg * (torch.log(pg + 1e-12) - torch.log(p + 1e-12)),
                         torch.zeros_like(pg)).sum().item()
        ans_div.append(min(kl, clip))
        nxt = int(torch.argmax(pg))
        if nxt == eos or len(digits) >= ans_max:
            break
        digits += "".join(c for c in tok.decode([nxt]).strip() if c in ASCII_DIGITS)
        cur = torch.tensor([[nxt]], device=device)
    return reason_div, ans_div

def split_conformal(scores, eps, n_cal):
    cal = sorted(scores[:n_cal]); test = scores[n_cal:]
    rank = min(math.ceil((len(cal) + 1) * (1 - eps)), len(cal))
    tau = cal[rank - 1]; cov = sum(1 for s in test if s <= tau) / max(len(test), 1)
    return tau, cov

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--num", type=int, default=150)
    cosio.add_args(ap, "results_e5.json")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    qa = json.load(open("experiments/gsm8k_qa.json", encoding="utf-8"))[:a.num]
    print(f"[E5] model={a.model} n={len(qa)} device={device}", flush=True)
    store = cosio.Store({"script": "run_e5", "model": a.model, "revision": a.revision, "n": len(qa)}, total=len(qa))
    tok = cosio.load_tokenizer(a.model, a.revision)
    model = cosio.load_model(a.model, a.revision, device)
    dmask = digit_token_mask(tok, model.config.vocab_size, device)
    def chat(q):
        return tok.apply_chat_template(
            [{"role": "user", "content": f"Solve the problem step by step. End your answer with '#### <integer>'.\nQ: {q}"}],
            tokenize=False, add_generation_prompt=True)
    all_reason, all_ans, frac_int = [], [], []
    t0 = time.time()
    for i, d in enumerate(qa):
        r = store.unit(f"i/{i}", lambda: gated_perpos(model, tok, chat(d["q"]), dmask, device))
        if r is None:                                       # recorded and counted in res["errors"]
            continue
        rd, ad = r
        all_reason += rd; all_ans += ad
        tot = len(rd) + len(ad); frac_int.append(len(ad) / max(tot, 1))
        if (i + 1) % 50 == 0:
            print(f"   {i+1}/{len(qa)}  peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
    mean_reason = sum(all_reason) / (len(all_reason) or float("nan"))
    mean_ans = sum(all_ans) / (len(all_ans) or float("nan"))
    interv = sum(frac_int) / (len(frac_int) or float("nan"))
    n_cal = len(all_ans) // 2
    errors = sum(1 for u in store.units.values() if isinstance(u, dict) and "error" in u)
    res = {"model": a.model, "revision": a.revision, "n": len(qa), "errors": errors, "mean_reasoning_divergence": mean_reason,
           "mean_answer_divergence": mean_ans, "intervention_fraction": interv,
           "n_answer_positions": len(all_ans), "perpos_coverage": {}}
    print(f"  free-region (reasoning) mean divergence = {mean_reason:.4f}  (==0 => left undistorted)", flush=True)
    print(f"  answer-region mean per-pos divergence  = {mean_ans:.4f}", flush=True)
    print(f"  intervention fraction (answer/total)   = {interv:.4f}", flush=True)
    for eps in (0.05, 0.10, 0.20):
        tau, cov = split_conformal(all_ans, eps, n_cal)
        res["perpos_coverage"][str(eps)] = {"tau_hat": tau, "coverage": cov, "target": 1 - eps}
        print(f"  per-pos conformal eps={eps:.2f}: tau_hat={tau:.3f} coverage={cov:.3f} (target {1-eps:.2f})", flush=True)
    store.write(a.out, res)
    print(f"[E5] {(time.time()-t0)/60:.1f} min", flush=True)

if __name__ == "__main__":
    main()
