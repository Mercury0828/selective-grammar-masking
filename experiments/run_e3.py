"""
run_e3.py -- E3: conformal free-region preservation certificate (THEOREMS (ii)), the deployable, non-confounded
LLM result. Operational surrogate score s = mean clipped-KL between the unconstrained model's and the gated
policy's next-token distributions over the realized span (nonzero where the answer grammar bites). Split-conformal
calibrate tau_hat_eps on n_cal exchangeable examples; check empirical coverage P(s <= tau_hat) ~ 1-eps on a
disjoint test split. Also a TV variant (bounded). Real prompts from GSM8K (arithmetic reasoning -> integer).

Pre-flight (e3_probe.py): peak ~15.25 GB / 24 GB, ~1.5 s/example -> ~600 ex ~ 15 min. Safe.

Usage: python run_e3.py --n_cal 300 --n_test 300

compute-os (2026-12-21): model pinned by --revision; per-prompt resumable store and heartbeats via cosio;
output in out/. Scores, splits and seeds unchanged.
"""
import argparse, json, math, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cosio

def digit_token_mask(tok, vocab_size, device):
    m = torch.zeros(vocab_size, dtype=torch.bool)
    for tid in range(vocab_size):
        s = tok.decode([tid]).strip()
        if s and all(c.isdigit() for c in s):
            m[tid] = True
    return m.to(device)

@torch.no_grad()
def gated_scores(model, tok, prompt, digit_mask, device, R=32, A=6, clip=12.0):
    """Return (kl_score, tv_score): mean over the realized span of bounded divergence between p_model and p_gate.
    Reasoning region (first R steps) is free (p_gate=p_model -> 0 contribution); answer region (next A) masked to
    digits."""
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    past, cur = None, ids
    kl_tot, tv_tot, n = 0.0, 0.0, 0
    eos = tok.eos_token_id
    for step in range(R + A):
        out = model(input_ids=cur, past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = out.logits[:, -1, :].float()
        p_model = torch.softmax(logits, dim=-1)[0]
        if step >= R:
            masked = logits.clone(); masked[0, ~digit_mask] = -1e30
            p_gate = torch.softmax(masked, dim=-1)[0]
        else:
            p_gate = p_model
        kl = torch.where(p_gate > 0, p_gate * (torch.log(p_gate + 1e-12) - torch.log(p_model + 1e-12)),
                         torch.zeros_like(p_gate)).sum().item()
        tv = 0.5 * torch.abs(p_gate - p_model).sum().item()
        kl_tot += min(kl, clip); tv_tot += tv; n += 1
        cur = torch.argmax(p_gate).view(1, 1)
        cosio.tick()
        if cur.item() == eos and step >= R:
            break
    return kl_tot / max(n, 1), tv_tot / max(n, 1)

def split_conformal(cal, test, eps):
    cal = sorted(cal)
    rank = min(math.ceil((len(cal) + 1) * (1 - eps)), len(cal))
    tau = cal[rank - 1]
    cov = sum(1 for s in test if s <= tau) / len(test)
    return tau, cov

def load_prompts(n, source="synthetic"):
    if source == "gsm8k":
        # read pre-dumped JSON (run experiments/dump_gsm8k.py first) — NEVER import `datasets` in this torch
        # process (segfaults on Windows alongside the CUDA model, D15).
        import json as _j
        with open("experiments/gsm8k_prompts.json", encoding="utf-8") as f:
            qs = _j.load(f)[:n]
        src = "gsm8k"
    else:
        import random; rng = random.Random(0)
        ops = [("+", lambda a, b: a + b), ("*", lambda a, b: a * b), ("-", lambda a, b: a - b)]
        qs = []
        for _ in range(n):
            a, b = rng.randint(10, 999), rng.randint(2, 99); op, _f = ops[rng.randrange(len(ops))]
            qs.append(f"{a} {op} {b} = ?")
        src = "synthetic"
    return [f"Solve step by step, then give the final integer after ####.\nQ: {q}\nReasoning:" for q in qs], src

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--n_cal", type=int, default=300)
    ap.add_argument("--n_test", type=int, default=300)
    ap.add_argument("--source", default="synthetic", choices=["synthetic", "gsm8k"])
    cosio.add_args(ap, "results_e3.json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    N = args.n_cal + args.n_test
    print(f"[E3] model={args.model} device={device} N={N} (cal {args.n_cal} / test {args.n_test})")
    # 🔴 load prompts (and import `datasets` if gsm8k) BEFORE the CUDA model — importing datasets AFTER the model
    # is loaded on GPU segfaults on Windows (datasets/torch DLL conflict). See DESIGN_DECISIONS D15.
    prompts, src = load_prompts(N, args.source)
    print(f"  prompts: {len(prompts)} from {src}")
    sig = {"script": "run_e3", "model": args.model, "revision": args.revision, "source": src,
           "n_cal": args.n_cal, "n_test": args.n_test}
    store = cosio.Store(sig, total=len(prompts))
    tok = cosio.load_tokenizer(args.model, args.revision)
    model = cosio.load_model(args.model, args.revision, device)
    dmask = digit_token_mask(tok, model.config.vocab_size, device)
    kl_s, tv_s = [], []
    t0 = time.time()
    for i, p in enumerate(prompts):
        r = store.unit(f"p/{i}", lambda: gated_scores(model, tok, p, dmask, device))
        if r is None:   # a score cannot be imputed; stop rather than drop a prompt (no exclusions)
            raise SystemExit(f"[E3] prompt {i} failed: {store.units[f'p/{i}']['error']}")
        kl, tv = r
        kl_s.append(kl); tv_s.append(tv)
        if (i + 1) % 50 == 0:
            print(f"   {i+1}/{len(prompts)}  ({(time.time()-t0)/(i+1):.2f}s/ex)  "
                  f"peak {torch.cuda.max_memory_allocated()/1e9:.1f}GB" if device=='cuda' else "")
    import random as _r
    out = {"model": args.model, "revision": args.revision, "source": src, "n_cal": args.n_cal, "n_test": args.n_test,
           "n_splits": 20, "coverage": {}}
    for name, scores in (("clipped_kl", kl_s), ("tv", tv_s)):
        out["coverage"][name] = {}
        for eps in (0.05, 0.10, 0.20):
            covs, taus = [], []
            for sp in range(20):                              # mean +/- std over 20 random cal/test splits
                idx = list(range(len(scores))); _r.Random(sp).shuffle(idx)
                cal = [scores[i] for i in idx[:args.n_cal]]; test = [scores[i] for i in idx[args.n_cal:]]
                tau, cov = split_conformal(cal, test, eps); covs.append(cov); taus.append(tau)
            mean = sum(covs)/len(covs); std = (sum((c-mean)**2 for c in covs)/len(covs))**0.5
            tmean = sum(taus)/len(taus)
            out["coverage"][name][str(eps)] = {"tau_hat_mean": tmean, "coverage_mean": mean,
                                               "coverage_std": std, "target": 1 - eps}
            print(f"  {name:>11} eps={eps:.2f}  tau_hat={tmean:.4f}  coverage={mean:.3f}+/-{std:.3f}  (target {1-eps:.2f})")
    out["scores"] = {"clipped_kl": kl_s, "tv": tv_s}
    store.write(args.out, out)
    print(f"[E3] total {(time.time()-t0)/60:.1f} min", flush=True)

if __name__ == "__main__":
    main()
