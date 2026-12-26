"""
conformal_coverage.py -- crux-2 LIGHT sanity (secondary; not load-bearing for Phase-0 go/no-go).

Checks the mechanical claim of (ii): split-conformal calibration on an exchangeable hold-out, using a
BOUNDED operational surrogate score (TV / clipped-KL, to dodge barrier B2's +inf under support
mismatch), yields empirical coverage >= 1-eps for the surrogate. This validates plumbing only -- it
does NOT certify the exact answer-conditional distribution (B2), and it assumes exchangeability.

No third-party deps beyond Python stdlib (uses random with a fixed seed). Run: python sims/conformal_coverage.py
"""
import random, math

random.seed(20260627)

def tv(p, q):
    return 0.5 * sum(abs(a - b) for a, b in zip(p, q))

def clipped_kl(p, q, cap=10.0):
    s = 0.0
    for a, b in zip(p, q):
        if a > 0:
            s += a * math.log(a / max(b, 1e-12))
    return min(s, cap)               # clip -> bounded surrogate (avoids +inf, B2)

def rand_dist(k=8):
    v = [random.random() for _ in range(k)]
    Z = sum(v)
    return [x / Z for x in v]

def gated_perturb(p, strength):
    # gated policy's free-region next-token dist = unconstrained dist + bounded perturbation
    q = [max(1e-9, x + random.uniform(-strength, strength)) for x in p]
    Z = sum(q)
    return [x / Z for x in q]

def split_conformal_coverage(score_fn, n_cal=500, n_test=2000, eps=0.1, strength=0.15):
    # exchangeable (prompt, reasoning-region) pairs: same generative process for cal + test
    cal = [score_fn(p := rand_dist(), gated_perturb(p, strength)) for _ in range(n_cal)]
    cal.sort()
    # conformal quantile: ceil((n+1)(1-eps))/n -th order statistic
    rank = math.ceil((n_cal + 1) * (1 - eps))
    rank = min(rank, n_cal)
    tau = cal[rank - 1]
    covered = 0
    for _ in range(n_test):
        p = rand_dist()
        s = score_fn(p, gated_perturb(p, strength))
        if s <= tau:
            covered += 1
    return tau, covered / n_test

def main():
    print("=" * 70)
    print("CRUX-2 LIGHT SANITY: split-conformal coverage on bounded surrogate score")
    print("=" * 70)
    for eps in (0.05, 0.10, 0.20):
        for name, fn in (("TV", tv), ("clipped-KL", clipped_kl)):
            tau, cov = split_conformal_coverage(fn, eps=eps)
            ok = cov >= 1 - eps - 0.03   # small slack for finite test sample
            print(f"  score={name:>11}  eps={eps:.2f}  tau={tau:.4f}  "
                  f"empirical_coverage={cov:.3f}  (target>={1-eps:.2f})  {'OK' if ok else 'LOW'}")
    print("\n  NOTE: validates split-conformal plumbing on a BOUNDED surrogate only. Does NOT certify the")
    print("  exact answer-conditional distribution (barrier B2) and assumes exchangeability (R3).")

if __name__ == "__main__":
    main()
