"""
e3_stress.py -- intervention stress test for the conformal certificate (review P1.5).
Question: if the gate WRONGLY intrudes into the free region (masks reasoning steps it promised to leave free),
does the certified pathwise score actually detect it?

Protocol: (1) compute CLEAN pathwise scores (same policy as run_e3.py: R free steps, A digit-masked answer
steps) on n_cal+n_test GSM8K prompts; calibrate tau_hat_eps on the calibration split. (2) For each corruption
rate rho, recompute scores on the SAME test prompts under a CORRUPTED policy that additionally applies the digit
mask at each free step with probability rho (per-example seeded RNG, deterministic; the corrupted distribution
also drives decoding, so the trajectory genuinely changes). (3) Report the exceedance rate P(s > tau_hat) on
clean test (should be <= eps up to noise) vs corrupted test (should blow past eps if the score sees the
intrusion).

Reuses run_e3's machinery (import is safe: run_e3 has a __main__ guard). Runtime ~30 min on the 4090.
Usage: python experiments/e3_stress.py --n_cal 300 --n_test 300 --eps 0.1 --rhos 0.05,0.1

compute-os (2026-12-21): model pinned by --revision; per-prompt resumable store and heartbeats via cosio;
output in out/. Protocol, seeds and scores unchanged.
"""
import argparse, json, math, os, random, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cosio
from run_e3 import digit_token_mask, split_conformal, load_prompts

@torch.no_grad()
def scores_with_corruption(model, tok, prompt, digit_mask, device, rho=0.0, seed=0, R=32, A=6, clip=12.0):
    """Pathwise (kl, tv) as in run_e3.gated_scores, but each FREE step is wrongly masked with prob rho.
    rho=0 reproduces the clean gated policy."""
    rng = random.Random(seed)
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    past, cur = None, ids
    kl_tot, tv_tot, n = 0.0, 0.0, 0
    eos = tok.eos_token_id
    for step in range(R + A):
        out = model(input_ids=cur, past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = out.logits[:, -1, :].float()
        p_model = torch.softmax(logits, dim=-1)[0]
        wrong = step < R and rho > 0.0 and rng.random() < rho
        if step >= R or wrong:
            masked = logits.clone(); masked[0, ~digit_mask] = -1e30
            p_gate = torch.softmax(masked, dim=-1)[0]
        else:
            p_gate = p_model
        kl = torch.where(p_gate > 0, p_gate * (torch.log(p_gate + 1e-12) - torch.log(p_model + 1e-12)),
                         torch.zeros_like(p_gate)).sum().item()
        tv = 0.5 * torch.abs(p_gate - p_model).sum().item()
        kl_tot += min(kl, clip); tv_tot += min(tv, 1.0); n += 1
        nxt = int(torch.argmax(p_gate))
        cosio.tick()
        if nxt == eos:
            break
        cur = torch.tensor([[nxt]], device=device)
    return kl_tot / max(n, 1), tv_tot / max(n, 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--n_cal", type=int, default=300)
    ap.add_argument("--n_test", type=int, default=300)
    ap.add_argument("--eps", type=float, default=0.1)
    ap.add_argument("--rhos", default="0.05,0.1")
    cosio.add_args(ap, "results_e3_stress.json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    N = args.n_cal + args.n_test
    prompts, src = load_prompts(N, "gsm8k")
    print(f"[E3-STRESS] model={args.model} N={N} eps={args.eps} rhos={args.rhos}", flush=True)
    rhos = [float(x) for x in args.rhos.split(",")]
    sig = {"script": "e3_stress", "model": args.model, "revision": args.revision, "n_cal": args.n_cal,
           "n_test": args.n_test, "eps": args.eps, "rhos": rhos}
    store = cosio.Store(sig, total=N + len(rhos) * args.n_test)
    tok = cosio.load_tokenizer(args.model, args.revision)
    model = cosio.load_model(args.model, args.revision, device)
    dmask = digit_token_mask(tok, model.config.vocab_size, device)
    t0 = time.time()
    clean_kl = []
    def score(key, prompt, rho, seed):
        r = store.unit(key, lambda: scores_with_corruption(model, tok, prompt, dmask, device, rho=rho, seed=seed))
        if r is None:   # no imputation, no dropping: stop and report
            raise SystemExit(f"[E3-STRESS] unit {key} failed: {store.units[key]['error']}")
        return r
    for i, p in enumerate(prompts):
        kl, _tv = score(f"clean/{i}", p, 0.0, i)
        clean_kl.append(kl)
        if (i + 1) % 100 == 0:
            print(f"   clean {i+1}/{N}  ({(time.time()-t0)/(i+1):.2f}s/ex)", flush=True)
    cal, test_idx = clean_kl[:args.n_cal], list(range(args.n_cal, N))
    tau, cov = split_conformal(cal, [clean_kl[i] for i in test_idx], args.eps)
    clean_exceed = 1.0 - cov
    print(f"  tau_hat({args.eps}) = {tau:.4f}   clean test exceedance = {clean_exceed:.3f}", flush=True)
    out = {"model": args.model, "revision": args.revision, "eps": args.eps, "tau_hat": tau, "n_cal": args.n_cal, "n_test": args.n_test,
           "clean_exceedance": clean_exceed, "corrupted": {}}
    for rho in rhos:
        exceed = 0; scores = []
        for j, i in enumerate(test_idx):
            kl, _tv = score(f"rho{rho}/{i}", prompts[i], rho, 10_000 + i)
            scores.append(kl); exceed += int(kl > tau)
            if (j + 1) % 100 == 0:
                print(f"   rho={rho} {j+1}/{len(test_idx)}", flush=True)
        rate = exceed / len(test_idx)
        mean_s = sum(scores) / len(scores)
        out["corrupted"][str(rho)] = {"exceedance": rate, "mean_score": mean_s}
        print(f"  rho={rho}: exceedance = {rate:.3f} (clean {clean_exceed:.3f}, eps {args.eps})  "
              f"mean score {mean_s:.3f}", flush=True)
    store.write(args.out, out)
    print(f"[E3-STRESS] {(time.time()-t0)/60:.1f} min", flush=True)

if __name__ == "__main__":
    main()
