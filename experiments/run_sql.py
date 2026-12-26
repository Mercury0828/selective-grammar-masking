"""
run_sql.py -- structured text-to-SQL benchmark + the REAL per-position E4 gate ablation (fully-constrained output,
so the KL signal is non-degenerate, unlike GSM free reasoning / pure JSON).

Task: question -> SQL over a fixed schema employees(id,name,age,city,salary). Synthetic (question, gold_sql).
Grammar: a SQL subset (GBNF, xgrammar). bitmask applied in pure torch (D18, no Triton).

Policies / configs:
  unconstrained : free decode; grammar_valid = output parses under the SQL grammar (strict); exact = ==gold.
  always_gcd    : xgrammar SQL mask every step -> 100% grammar-valid by construction.
  gate(signal,tau): at each position decide MASK vs FREE by a signal; if FREE, accept the model's argmax (if it is
                    grammar-ILLEGAL the output becomes invalid -> the cost of a bad gate decision). Sweep tau.
        kl     : outside_mass = 1 - sum(p_model over grammar-legal tokens); MASK iff outside_mass >= tau (risky).
        entropy: H(p_model); MASK iff entropy >= tau (uncertain).
  Claim (E4): the KL/grammar-alignment signal predicts illegality -> keeps grammar-validity higher than entropy at
  matched intervention rate.

Pre-flight small. Usage: python run_sql.py --num 60

compute-os (2026-12-21): model pinned by --revision; per-item resumable store and heartbeats via cosio;
output in out/; --signals kl,entropy,argmax runs the v4 sweep and the P3b argmax gate in one job (the refs are the
same units). Decode loop unchanged. A failed item is recorded and scored as invalid and wrong.
"""
import argparse, json, math, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cosio

SQL_GBNF = r'''
root ::= "SELECT " sel " FROM employees" wh
sel ::= "*" | col
col ::= "id" | "name" | "age" | "city" | "salary"
wh ::= "" | " WHERE " col " " op " " num
op ::= "=" | ">" | "<"
num ::= [0-9] | [0-9][0-9]
'''

def make_data(n, seed=0):
    import random; rng = random.Random(seed)
    cols = ["id", "name", "age", "city", "salary"]; out = []
    for _ in range(n):
        k = rng.random()
        if k < 0.34:
            c = rng.choice(cols); q = f"Show the {c} of all employees."; sql = f"SELECT {c} FROM employees"
        elif k < 0.67:
            q = "List everything about all employees."; sql = "SELECT * FROM employees"
        else:
            c = rng.choice(cols); op = rng.choice(["=", ">", "<"]); v = rng.randint(1, 99)
            sc = rng.choice(cols)
            q = f"Show the {sc} of employees where {c} {op} {v}."; sql = f"SELECT {sc} FROM employees WHERE {c} {op} {v}"
        out.append({"q": q, "gold": sql})
    return out

def allowed_vec(bitmask, V, device):
    bm = bitmask.to("cpu").to(torch.int64)
    bits = (bm.unsqueeze(-1) >> torch.arange(32, dtype=torch.int64)) & 1
    return bits.reshape(1, -1)[:, :V].bool().to(device)[0]   # [V]

def grammar_valid(text, xgr, compiled, tok):
    """Does `text` parse under the grammar? Re-tokenize and accept_token each; valid iff all accepted + terminated."""
    m = xgr.GrammarMatcher(compiled)
    try:
        for tid in tok.encode(text, add_special_tokens=False):
            if not m.accept_token(tid):
                return False
        return bool(m.is_terminated())
    except Exception:
        return False

import re as _re
SQL_VALID_RE = _re.compile(
    r"^SELECT (\*|id|name|age|city|salary) FROM employees"
    r"( WHERE (id|name|age|city|salary) (=|>|<) [0-9]{1,2})?$")

def sql_valid(text):
    """Strict whole-output validity: the entire output matches the GBNF language (character-level regex mirror
    of SQL_GBNF; review fix — the old re-tokenization checker was broken and is not used)."""
    return bool(SQL_VALID_RE.match(text.strip()))

def extract_sql(text):
    """Post-processing baseline: pull the first SELECT statement out of prose/markdown (cheap heuristic, no
    guarantee). Strip fences/quotes/trailing punctuation, collapse whitespace."""
    import re
    m = re.search(r"SELECT\b[^;\n`]*", text, re.IGNORECASE)
    if not m:
        return ""
    s = m.group(0).strip().rstrip(".;`'\" ")
    return " ".join(s.split())

@torch.no_grad()
def decode(model, tok, prompt, policy, xgr, compiled, device, tau=0.0, signal="kl", max_new=48):
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    past, cur, eos = None, ids, tok.eos_token_id
    out_ids, n_mask, n_tok = [], 0, 0
    n_silent = 0                                                 # masked steps with a singleton legal set:
    first = None
    matcher = None; bm = None                                    # certified-replayable from the grammar alone
    if policy in ("always_gcd", "gate"):
        matcher = xgr.GrammarMatcher(compiled); bm = xgr.allocate_token_bitmask(1, model.config.vocab_size)
    for step in range(max_new):
        lg = model(input_ids=cur, past_key_values=past, use_cache=True)
        past = lg.past_key_values; logits = lg.logits[:, -1, :].float()   # every gate signal in float32
        if matcher is not None:
            matcher.fill_next_token_bitmask(bm); allowed = allowed_vec(bm, model.config.vocab_size, device)
            do_mask = True
            if policy == "gate":
                if not bool(torch.isfinite(logits).all()):
                    raise FloatingPointError("non-finite logits")
                top = int(torch.argmax(logits[0]))               # the greedy token of the free step
                lp = torch.log_softmax(logits, dim=-1)[0]; p = lp.exp()
                sig = None
                if signal == "argmax":                           # P3b: mask iff the top token is illegal
                    do_mask = not bool(allowed[top])
                elif signal == "kl":
                    sig = float(p[~allowed].sum())               # outside-grammar mass
                    do_mask = sig >= tau
                else:
                    sig = float(-(p * lp).sum())                 # entropy in nats, stable form (no 0*log 0)
                    do_mask = sig >= tau
                if sig is not None and not math.isfinite(sig):
                    raise FloatingPointError("non-finite gate signal")
                if step == 0:                                    # first-step diagnostics
                    first = {"signal": sig, "top_token_legal": bool(allowed[top]), "masked": bool(do_mask)}
            if do_mask:
                logits = logits.clone(); logits.masked_fill_(~allowed.unsqueeze(0), float("-inf")); n_mask += 1
                if int(allowed.sum()) == 1:
                    n_silent += 1
        nxt = int(torch.argmax(logits, dim=-1)); n_tok += 1
        if nxt == eos:
            break
        out_ids.append(nxt)
        if matcher is not None:
            if not matcher.accept_token(nxt):                    # illegal token (only possible if gate left it free)
                break
            if matcher.is_terminated():
                break
        cur = torch.tensor([[nxt]], device=device)
        cosio.tick()
    return tok.decode(out_ids), n_mask / max(n_tok, 1), n_tok, n_silent, first

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--num", type=int, default=60)
    ap.add_argument("--signals", default="kl,entropy")
    ap.add_argument("--gpu_direct_load", action="store_true")
    cosio.add_args(ap, "results_sql.json")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    import xgrammar as xgr
    data = make_data(a.num)
    print(f"[SQL] model={a.model} n={len(data)} device={device}", flush=True)
    sweep = {"kl": [0.05, 0.2, 0.5, 0.9], "entropy": [0.01, 0.05, 0.1, 0.3], "argmax": [0.0]}
    signals = a.signals.split(",")
    store = cosio.Store({"script": "run_sql", "decode_version": 2, "model": a.model, "revision": a.revision, "n": len(data),
                         "signals": signals}, total=len(data) * (2 + sum(len(sweep[s]) for s in signals)))
    tok = cosio.load_tokenizer(a.model, a.revision)
    model = cosio.load_model(a.model, a.revision, device, gpu_direct=a.gpu_direct_load)
    tinfo = xgr.TokenizerInfo.from_huggingface(tok, vocab_size=model.config.vocab_size)
    compiler = xgr.GrammarCompiler(tinfo); compiled = compiler.compile_grammar(xgr.Grammar.from_ebnf(SQL_GBNF))
    def chat(q):
        return tok.apply_chat_template(
            [{"role": "user", "content": f"Write a single SQL query (no explanation) over table employees(id,name,age,city,salary).\nQuestion: {q}"}],
            tokenize=False, add_generation_prompt=True)
    def evalp(policy, tau=0.0, signal="kl"):
        gv = ex = interv = 0; ex_extract = 0; toks = silent = 0; sv = 0
        per_ok = []; per_extract_ok = []; errs = 0; texts = []; firsts = []
        for i, d in enumerate(data):
            key = f"{policy}/{signal}/{tau}/{i}" if policy == "gate" else f"{policy}/{i}"
            r = store.unit(key, lambda: decode(model, tok, chat(d["q"]), policy, xgr, compiled, device, tau, signal))
            if r is None:                                   # recorded; scored as invalid and wrong
                errs += 1; per_ok.append(0); per_extract_ok.append(0); texts.append(None); firsts.append(None); continue
            text, mr, nt, ns, fst = r
            texts.append(text); firsts.append(fst)
            sql = text.strip()
            gv += int(grammar_valid(sql, xgr, compiled, tok)); ex += int(sql == d["gold"]); interv += mr
            ex_extract += int(extract_sql(text) == d["gold"]); toks += nt; silent += ns
            sv += int(sql_valid(text))
            per_ok.append(int(sql == d["gold"])); per_extract_ok.append(int(extract_sql(text) == d["gold"]))
        N = len(data); Nm = (N - errs) or float("nan")   # validity/exact over all items; token statistics over decoded ones
        return {"grammar_valid": gv/N, "exact": ex/N, "intervention": interv/Nm,
                "strict_valid": sv/N,
                "exact_extract": ex_extract/N, "mean_tokens": toks/Nm, "mean_silent": silent/Nm,
                "mean_charged_budget": (toks - silent)/Nm + 1,   # charged = span - certified-silent, +1 halt
                "errors": errs, "per_ok": per_ok, "per_extract_ok": per_extract_ok,
                "texts": texts, "first_step": firsts}
    res = {"model": a.model, "revision": a.revision, "n": len(data), "refs": {}, "e4": []}
    t0 = time.time()
    for pol in ("unconstrained", "always_gcd"):
        r = evalp(pol); res["refs"][pol] = r
        print(f"  {pol:>13}: grammar_valid={r['grammar_valid']:.3f} exact={r['exact']:.3f} interv={r['intervention']:.3f} "
              f"extract={r['exact_extract']:.3f} b={r['mean_charged_budget']:.1f} silent={r['mean_silent']:.1f}", flush=True)
    for signal, taus in ((s, sweep[s]) for s in signals):
        for tau in taus:
            r = evalp("gate", tau, signal); r.update({"signal": signal, "tau": tau}); res["e4"].append(r)
            print(f"  gate[{signal} tau={tau}]: grammar_valid={r['grammar_valid']:.3f} exact={r['exact']:.3f} interv={r['intervention']:.3f}", flush=True)
    store.write(a.out, res)
    print(f"[SQL] {(time.time()-t0)/60:.1f} min", flush=True)

if __name__ == "__main__":
    main()
