"""
run_json.py -- structured-output 2nd benchmark (JSON extraction) via xgrammar. Validates xgrammar-in-decode-loop
and gives the core comparison: unconstrained (often invalid JSON) vs always-GCD (100% valid by construction).
Gate (selective) + real E4 ablation come next (run_json_gate.py).

Task: extract {"name": str, "age": int, "city": str} from a one-line bio. Synthetic prompts (no datasets import).
Metrics: json_valid (parses + has the 3 keys), field_accuracy (all 3 fields correct), mean_tokens.

Pre-flight first (small N). Usage: python run_json.py --num 40
"""
import argparse, json, math, os, sys, time
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cosio
# compute-os (2026-12-21): model pinned by --revision; per-item resumable store and heartbeats via cosio;
# output in out/. Decode loop unchanged. A failed item is recorded and scored as invalid and wrong (over all n).

SCHEMA = {"type": "object",
          "properties": {"name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"}},
          "required": ["name", "age", "city"]}

def make_data(n, seed=0):
    import random; rng = random.Random(seed)
    names = ["John", "Maria", "Wei", "Aisha", "Carlos", "Yuki", "Omar", "Elena", "Sam", "Priya"]
    cities = ["Paris", "Tokyo", "Cairo", "Lima", "Oslo", "Delhi", "Boston", "Berlin", "Quito", "Seoul"]
    data = []
    for _ in range(n):
        nm = rng.choice(names); ag = rng.randint(18, 80); ct = rng.choice(cities)
        bio = f"{nm} is {ag} years old and lives in {ct}."
        data.append({"bio": bio, "gold": {"name": nm, "age": ag, "city": ct}})
    return data

def check(text, obj, gold):
    """strict_valid = the ENTIRE output is valid JSON with the 3 keys (the real JSON-mode requirement; unconstrained
    models often wrap JSON in prose/markdown and fail this). acc = extracted-object fields match gold (lenient)."""
    strict = False
    try:
        o = json.loads(text.strip()); strict = isinstance(o, dict) and all(k in o for k in ("name", "age", "city"))
    except Exception:
        strict = False
    acc = False
    if isinstance(obj, dict):
        try:
            acc = all(k in obj for k in ("name", "age", "city")) and str(obj["name"]) == gold["name"] \
                  and int(obj["age"]) == gold["age"] and str(obj["city"]) == gold["city"]
        except Exception:
            acc = False
    return bool(strict), bool(acc)

def apply_bitmask(logits, bitmask, V):
    """Apply xgrammar's packed int32 bitmask to logits IN PLACE, pure torch (no Triton kernel — unavailable on
    Windows). bitmask: [1, ceil(V/32)] int32; bit j of word w => token w*32+j allowed (1) / disallowed (0)."""
    bm = bitmask.to("cpu").to(torch.int64)                       # [1, nwords]
    bits = (bm.unsqueeze(-1) >> torch.arange(32, dtype=torch.int64)) & 1   # [1, nwords, 32]
    allowed = bits.reshape(1, -1)[:, :V].bool().to(logits.device)          # [1, V]
    logits.masked_fill_(~allowed, float("-inf"))
    return int(allowed.sum())                                    # legal-set size (1 => certified-silent step)

@torch.no_grad()
def decode(model, tok, prompt, policy, xgr, compiler, device, max_new=64):
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    past, cur, eos = None, ids, tok.eos_token_id
    out_ids = []
    matcher = None; bitmask = None
    if policy == "always_gcd":
        compiled = compiler.compile_json_schema(json.dumps(SCHEMA))
        matcher = xgr.GrammarMatcher(compiled)
        bitmask = xgr.allocate_token_bitmask(1, model.config.vocab_size)
    n_silent = 0
    for step in range(max_new):
        logits = model(input_ids=cur, past_key_values=past, use_cache=True)
        past = logits.past_key_values; lg = logits.logits[:, -1, :]
        if matcher is not None:
            matcher.fill_next_token_bitmask(bitmask)
            nlegal = apply_bitmask(lg, bitmask, model.config.vocab_size)
            if nlegal == 1:
                n_silent += 1
        nxt = int(torch.argmax(lg, dim=-1))
        if nxt == eos:
            break
        out_ids.append(nxt)
        if matcher is not None:
            matcher.accept_token(nxt)
            if matcher.is_terminated():
                break
        cur = torch.tensor([[nxt]], device=device)
        cosio.tick()
    text = tok.decode(out_ids)
    # lenient extraction of the first {...} (for field accuracy)
    obj = None
    if "{" in text:
        s = text[text.index("{"):]
        for end in range(len(s), 0, -1):
            try:
                obj = json.loads(s[:end]); break
            except Exception:
                continue
    return obj, text, len(out_ids), n_silent

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--num", type=int, default=40)
    ap.add_argument("--policies", default="unconstrained,always_gcd")
    cosio.add_args(ap, "results_json.json")
    a = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    import xgrammar as xgr
    data = make_data(a.num)
    print(f"[JSON] model={a.model} n={len(data)} device={device}", flush=True)
    policies = a.policies.split(",")
    store = cosio.Store({"script": "run_json", "model": a.model, "revision": a.revision, "n": len(data),
                         "policies": policies}, total=len(policies) * len(data))
    tok = cosio.load_tokenizer(a.model, a.revision)
    model = cosio.load_model(a.model, a.revision, device)
    tinfo = xgr.TokenizerInfo.from_huggingface(tok, vocab_size=model.config.vocab_size)
    compiler = xgr.GrammarCompiler(tinfo)
    def chat(bio):
        return tok.apply_chat_template(
            [{"role": "user", "content": f"Extract the person's name, age, and city from this sentence and output ONLY a JSON object with keys name, age, city.\nSentence: {bio}"}],
            tokenize=False, add_generation_prompt=True)
    res = {"model": a.model, "revision": a.revision, "n": len(data), "task": "json-extract", "policies": {}}
    t0 = time.time()
    for policy in policies:
        vj = fa = ntok = errs = 0; ev = sil = 0
        for i, d in enumerate(data):
            r = store.unit(f"{policy}/{i}", lambda: decode(model, tok, chat(d["bio"]), policy, xgr, compiler, device))
            if r is None:                                   # recorded; scored as invalid and wrong
                errs += 1
                continue
            obj, text, nt, ns = r
            v, acc = check(text, obj, d["gold"]); vj += int(v); fa += int(acc); ntok += nt
            ev += int(obj is not None and all(k in obj for k in ("name", "age", "city"))); sil += ns
            if (i+1) % 20 == 0: print(f"   {policy} {i+1}/{len(data)}", flush=True)
        N = max(len(data), 1); Nm = (len(data) - errs) or float("nan")
        row = {"json_valid": vj/N, "field_accuracy": fa/N, "mean_tokens": ntok/Nm, "errors": errs,
               "extract_valid": ev/N, "mean_silent": sil/Nm, "mean_charged_budget": (ntok - sil)/Nm + 1}
        res["policies"][policy] = row
        print(f"  {policy:>13}: json_valid={row['json_valid']:.3f} field_acc={row['field_accuracy']:.3f} "
              f"toks={row['mean_tokens']:.0f} extract={row['extract_valid']:.3f} b={row['mean_charged_budget']:.1f}", flush=True)
    store.write(a.out, res)
    print(f"[JSON] {(time.time()-t0)/60:.1f} min", flush=True)

if __name__ == "__main__":
    main()
