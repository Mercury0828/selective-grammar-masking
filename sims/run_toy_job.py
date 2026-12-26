"""
run_toy_job.py -- compute-os wrapper for the CPU-only, deterministic simulations behind Tab-toy (T8) and the toy
conformal sanity check (2026-12-21). It runs the two frozen scripts unchanged, captures their printed
reports into out/, and additionally writes the per-step alignment KL values of the collapse side at full precision
(needed for correction E4: the collapse threshold is tau >= min_i K_i, approx. 0.013442). No third-party deps.
Run: python sims/run_toy_job.py
"""
import contextlib
import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
from cos_kit import job  # noqa: E402
import conformal_coverage  # noqa: E402
import toy_expressivity  # noqa: E402

STEPS = [("toy_expressivity", toy_expressivity.main), ("conformal_coverage", conformal_coverage.main)]


def main():
    job.heartbeat(0, len(STEPS) + 1, force=True, phase="start")
    for k, (name, fn) in enumerate(STEPS):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            fn()
        with open(os.path.join(job.out_dir, f"{name}.txt"), "w", encoding="utf-8") as f:
            f.write(buf.getvalue())
        job.heartbeat(k + 1, len(STEPS) + 1, force=True)
    exact = {}
    for m in (3, 5, 8):                       # same adversarial deltas as toy_expressivity.main()
        deltas = [0.02 + 0.01 * i for i in range(m)]
        kls, rows = toy_expressivity.collapse_side(m, deltas)
        exact[str(m)] = {"kls": [repr(float(v)) for v in kls], "min_kl": repr(float(min(kls))),
                         "rows": [{"tau": repr(float(r["tau"])), "b_correct": r["b_correct"],
                                   "b_naive": r["b_naive"], "success": bool(r["success"])} for r in rows]}
    with open(os.path.join(job.out_dir, "toy_collapse_exact.json"), "w", encoding="utf-8") as f:
        json.dump(exact, f, indent=2)
    job.heartbeat(len(STEPS) + 1, len(STEPS) + 1, force=True, phase="done")


if __name__ == "__main__":
    main()
