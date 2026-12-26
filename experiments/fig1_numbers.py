"""
fig1_numbers.py -- the numbers and texts shown in Figure 1 (figures/fig1_two_runs.tex), read from runs/.

Figure 1 shows GSM8K training problem 115 (zero-based id 114) under the filler variant (S128) and the repaired
expression variant (R128), both with a free prefix of 128 steps. The texts come from J-0486 shards 10 (S128) and 11
(R128), which saved the decoded text; the two greedy runs share the free prefix, which ends where the filler's dots
start, so the text the expression variant writes at the masked positions is the rest of its text. The accuracies
come from J-0325 (S128, F160, training problems), J-0326 (repaired R128, training problems) and J-0485 (test problems).

Usage: python experiments/fig1_numbers.py   (CPU only, reads runs/)
"""
import glob, json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def cfg(job, name):
    for p in sorted(glob.glob(os.path.join(ROOT, "runs", job, "*", "out", "*.json"))):
        d = json.load(open(p, encoding="utf8"))
        if name in d.get("configs", {}):
            return d["configs"][name]
    raise SystemExit(f"{name} not found in {job}")


s = cfg("J-0486", "S128")["examples"][114]
r = cfg("J-0486", "R128")["examples"][114]
prefix = re.sub(r"( \.)+$", "", s["text"])
assert r["text"].startswith(prefix)
print("shared free prefix ends with:", repr(prefix[-40:]))
print("expression variant at the masked positions and after:", repr(r["text"][len(prefix):]))
for name, e in (("filler S128", s), ("expression R128", r)):
    print(f"{name}: pred {e['pred']} gold {e['gold']} tokens {e['n_tok']} free {e['n_free']} "
          f"masked {e['n_mask']} silent {e['n_silent']} measured budget {e['b']}")
print("training accuracy (150): S128 %.3f  R128 repaired %.3f  F160 %.3f" % (
    cfg("J-0325", "S128")["accuracy"], cfg("J-0326", "R128")["accuracy"], cfg("J-0325", "F160")["accuracy"]))
print("test accuracy (150):     S128 %.3f  R128 repaired %.3f  F160 %.3f" % (
    cfg("J-0485", "S128")["accuracy"], cfg("J-0485", "R128")["accuracy"], cfg("J-0485", "F160")["accuracy"]))
