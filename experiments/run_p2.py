"""
run_p2.py -- P2: a reasoning model with and without thinking mode, GSM8K n=150, greedy.
Pre-registration (P2). Same 150 items, prompt text, answer grammar (ASCII digit
tokens, EOS after >=1 digit, <=8 digits), clipped-KL constants and budget meter as run_e2.py / run_p1.py.

Configs:
  ON-struct  : enable_thinking=True. The think block is free; the structural trigger fires when the model emits
               </think> (or at a cap of THINK_CAP free tokens), and the answer grammar then masks the answer span.
  OFF-struct : enable_thinking=False. Free chain of thought until the model emits '####' or reaches 160 free tokens,
               then the answer grammar (the T1 structural trigger on this model).
  OFF-all    : enable_thinking=False. Always-constrain: the answer grammar from the first generated token.
  OFF-hash   : (added 2026-12-22, A15; registration of 2026-12-22)
               enable_thinking=False, trigger '####', free cap THINK_CAP + 128 = the ON-hash cap, so ON-hash vs
               OFF-hash changes only the thinking mode (same trigger, same cap, same answer grammar).
Measured charged budget per example: b(x) = n_tok - n_silent + 1 (no step is silent here: every masked step keeps
>= 2 legal tokens), same convention as T10/P1. Results written atomically per config; resumable under a run signature.
Usage: python experiments/run_p2.py --num 150 [--configs OFF-all,OFF-struct,ON-struct]

compute-os (2026-12-21): --shard_index ${COS_ARRAY_INDEX} selects one (config, item range) from SHARDS
so that every shard stays under 2 h; items are decoded independently (batch 1, fresh KV cache), so sharding does not
change any per-item result. Model pinned by --revision; per-item resumable store and heartbeats via cosio; output in
out/. A failed item is recorded and scored as wrong. Shards are merged offline from runs/ (--merge).
"""
import argparse, glob, hashlib, json, os, sys, time
import torch
from transformers import AutoModelForCausalLM
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cosio

# (config, first item, end item) per array shard; ON-* split by the old per-item wall time (ON-struct 59 s/item,
# ON-hash 74 s/item on an RTX 4090) into shards of <= ~50 min there.
SHARDS = [("OFF-all", 0, 150), ("OFF-struct", 0, 150),
          ("ON-struct", 0, 50), ("ON-struct", 50, 100), ("ON-struct", 100, 150),
          ("ON-hash", 0, 38), ("ON-hash", 38, 76), ("ON-hash", 76, 114), ("ON-hash", 114, 150)]
# Added 2026-12-22 (A15): OFF-hash shards, selected with --extra_shard_index; SHARDS (and merge) unchanged.
EXTRA_SHARDS = [("OFF-hash", 0, 38), ("OFF-hash", 38, 76), ("OFF-hash", 76, 114), ("OFF-hash", 114, 150)]

ASCII_DIGITS = set("0123456789")
VERSION = "p2-v1-2026-10-10"
THINK_CAP = 1024
OFF_CAP = 160

def digit_mask(tok, V, device):
    m = torch.zeros(V, dtype=torch.bool)
    for tid in range(min(V, len(tok))):
        s = tok.decode([tid]).strip()
        if s and all(c in ASCII_DIGITS for c in s):
            m[tid] = True
    return m.to(device)

@torch.no_grad()
def decode(model, tok, prompt, cfg, dmask, end_think_id, device, ans_max=8, clip=12.0):
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    past, cur, eos = None, ids, tok.eos_token_id
    text, n_tok, n_mask, n_free, n_ans, fid = "", 0, 0, 0, 0, 0.0
    answer_mode = (cfg == "OFF-all")
    cap = {"ON-struct": THINK_CAP, "ON-hash": THINK_CAP + 128, "OFF-hash": THINK_CAP + 128}.get(cfg, OFF_CAP)
    digits, hit_marker = "", False
    for step in range(cap + ans_max + 2):
        out = model(input_ids=cur, past_key_values=past, use_cache=True); past = out.past_key_values
        logits = out.logits[:, -1, :].float()
        p_model = torch.softmax(logits, dim=-1)[0]
        if answer_mode:
            masked = logits.clone(); masked[0, ~dmask] = -1e30
            if len(digits) >= 1:
                masked[0, eos] = logits[0, eos]
            p_use = torch.softmax(masked, dim=-1)[0]
            kl = torch.where(p_use > 0, p_use * (torch.log(p_use + 1e-12) - torch.log(p_model + 1e-12)),
                             torch.zeros_like(p_use)).sum().item()
            fid += min(kl, clip); n_mask += 1
            nxt = int(torch.argmax(p_use)); n_tok += 1; n_ans += 1
            if nxt == eos or len(digits) >= ans_max:
                break
            digits += "".join(c for c in tok.decode([nxt]).strip() if c in ASCII_DIGITS)
        else:
            nxt = int(torch.argmax(p_model)); n_tok += 1; n_free += 1
            text += tok.decode([nxt])
            if cfg == "ON-struct":
                if nxt == end_think_id or "</think>" in text:
                    answer_mode = True; hit_marker = True
            elif cfg == "ON-hash":
                if "</think>" in text and "####" in text.split("</think>")[-1]:
                    answer_mode = True; hit_marker = True
            elif "####" in text:
                answer_mode = True; hit_marker = True
            if nxt == eos or n_free >= cap:
                answer_mode = True
        cur = torch.tensor([[nxt]], device=device)
        cosio.tick()
    pred = int(digits) if digits else None
    return {"pred": pred, "valid": pred is not None, "n_tok": n_tok, "n_free": n_free, "n_ans": n_ans,
            "n_mask": n_mask, "b": n_tok + 1, "marker": int(hit_marker),
            "intervention": n_mask / max(n_tok, 1), "mask_cost": fid / max(n_mask, 1) if n_mask else 0.0,
            "pathwise": fid / max(n_tok, 1)}

def gpu_direct_load(name):
    """Low-host-memory loader (added 2026-10-11 when host commit memory was exhausted by another job): build the
    model on the meta device and stream each safetensors shard straight to the GPU. Same weights, same dtype."""
    import glob
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoConfig
    path = snapshot_download(name, allow_patterns=["*.json", "*.safetensors"])
    config = AutoConfig.from_pretrained(path)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float16)
    for shard in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        sd = load_file(shard, device="cuda")
        model.load_state_dict({k: v.to(torch.float16) for k, v in sd.items()}, strict=False, assign=True)
        del sd
    if getattr(config, "tie_word_embeddings", False):
        model.tie_weights()
    rot = model.model.rotary_emb
    model.model.rotary_emb = type(rot)(config=config, device="cuda")      # rebuild non-persistent buffers
    leftover = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    assert not leftover, leftover[:5]
    return model.eval()

def summarize(examples, N):
    """Row of one config from its per-item examples (accuracy/validity/marker over all N; means over decoded)."""
    ok = [e for e in examples if "error" not in e]
    Nm = len(ok) or float("nan")             # NaN mean = no decoded item (never a fabricated 0)
    return {"accuracy": sum(e["ok"] for e in ok) / N, "validity": sum(e["valid"] for e in ok) / N,
            "marker_rate": sum(e["marker"] for e in ok) / N, "errors": len(examples) - len(ok),
            "mean_b": sum(e["b"] for e in ok) / Nm,
            "mean_tokens": sum(e["n_tok"] for e in ok) / Nm, "mean_free": sum(e["n_free"] for e in ok) / Nm,
            "intervention_rate": sum(e["intervention"] for e in ok) / Nm,
            "mean_mask_cost": sum(e["mask_cost"] for e in ok) / Nm,
            "mean_pathwise": sum(e["pathwise"] for e in ok) / Nm, "examples": examples}

def merge(paths, out, partial=False):
    """Offline: merge shard outputs (runs/<job>/out/p2_*.json) into one results file with the old schema.
    Without `partial`, every registered config (SHARDS) must be present with all n items."""
    shards = [json.load(open(p, encoding="utf-8")) for p in paths]
    base = {k: shards[0][k] for k in ("model", "revision", "n", "version", "think_cap", "off_cap", "data_sha256")}
    for sh in shards:
        if any(sh[k] != base[k] for k in base):
            raise ValueError("shards from different runs")
    ex, wall = {}, {}
    for sh in shards:
        for cfg, row in sh["configs"].items():
            wall[cfg] = wall.get(cfg, 0.0) + row.get("wall_s", 0.0)
            for e in row["examples"]:
                if e["id"] in ex.setdefault(cfg, {}):
                    raise ValueError(f"duplicate item {cfg}/{e['id']}")
                ex[cfg][e["id"]] = e
    expected = list(dict.fromkeys(c for c, _, _ in SHARDS))
    missing = [c for c in expected if c not in ex]
    if missing and not partial:
        raise ValueError(f"registered configs missing from the shards: {missing} (use --partial to allow)")
    res = dict(base, configs={})
    for cfg, d in ex.items():
        if sorted(d) != list(range(base["n"])):
            raise ValueError(f"{cfg}: items missing or out of range")
        res["configs"][cfg] = summarize([d[i] for i in range(base["n"])], base["n"])
        res["configs"][cfg]["wall_s"] = round(wall[cfg], 1)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"[P2] merged {len(paths)} shards -> {out}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    ap.add_argument("--num", type=int, default=150)
    ap.add_argument("--configs", default="OFF-all,OFF-struct,ON-struct")
    ap.add_argument("--gpu_direct_load", action="store_true")
    ap.add_argument("--shard_index", type=int, default=None, help="run only SHARDS[shard_index] (array shard)")
    ap.add_argument("--extra_shard_index", type=int, default=None, help="run only EXTRA_SHARDS[i] (array shard)")
    ap.add_argument("--merge", nargs="+", default=None, help="offline: merge these shard outputs into --out")
    ap.add_argument("--partial", action="store_true", help="with --merge: allow registered configs to be absent")
    cosio.add_args(ap, "results_p2.json")
    args = ap.parse_args()
    if args.merge:
        return merge(args.merge, args.out, partial=args.partial)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open("experiments/gsm8k_qa.json", encoding="utf-8") as f:      # D15: data before the CUDA model
        qa = json.load(f)[:args.num]
    sig = {"model": args.model, "revision": args.revision, "n": len(qa), "version": VERSION,
           "think_cap": THINK_CAP, "off_cap": OFF_CAP,
           "data_sha256": hashlib.sha256(json.dumps(qa, sort_keys=True).encode()).hexdigest()}
    if args.shard_index is not None:
        cfg0, lo, hi = SHARDS[args.shard_index]
        plan = [[cfg0, lo, hi]]
    elif args.extra_shard_index is not None:
        cfg0, lo, hi = EXTRA_SHARDS[args.extra_shard_index]
        plan = [[cfg0, lo, hi]]
    else:
        plan = [[c, 0, len(qa)] for c in args.configs.split(",")]
    res = dict(sig, configs={})
    store = cosio.Store(dict(sig, plan=plan), total=sum(hi - lo for _, lo, hi in plan))
    print(f"[P2] model={args.model}@{args.revision} n={len(qa)} plan={plan}", flush=True)
    tok = cosio.load_tokenizer(args.model, args.revision)
    model = cosio.load_model(args.model, args.revision, device, gpu_direct=args.gpu_direct_load)
    dmask = digit_mask(tok, model.config.vocab_size, device)
    end_think = tok.convert_tokens_to_ids("</think>")
    print(f"[P2] |digits|={int(dmask.sum())} </think> id={end_think}", flush=True)
    assert int(dmask.sum()) == 10
    INSTR = "Solve the problem step by step. End your answer with '#### <integer>'.\nQ: {q}"
    for cfg, lo, hi in plan:
        think = cfg.startswith("ON")
        def chat(q):
            return tok.apply_chat_template([{"role": "user", "content": INSTR.format(q=q)}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=think)
        examples, errs, t0 = [], 0, time.time()
        for i in range(lo, hi):
            d = qa[i]
            r = store.unit(f"{cfg}/{i}", lambda: decode(model, tok, chat(d["q"]), cfg, dmask, end_think, device))
            if r is None:                                   # decode raised: recorded, scored as wrong
                errs += 1
                examples.append({"id": i, "gold": d["a"], "ok": 0, "valid": 0,
                                 "error": store.units[f"{cfg}/{i}"]["error"]}); continue
            examples.append(dict(id=i, gold=d["a"], ok=int(r["pred"] == d["a"]),
                                 **{k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))
            if (i + 1) % 25 == 0:
                print(f"    {cfg} {i+1}/{len(qa)} {time.time()-t0:.0f}s", flush=True)
        if errs:
            print(f"  {cfg}: {errs} failures -> recorded, scored as wrong", flush=True)
        row = summarize(examples, hi - lo)               # shard-level row; the paper row comes from merge()
        row["items"] = [lo, hi]
        row["wall_s"] = store.seconds(f"{cfg}/")         # decode seconds over all attempts (survives resume)
        res["configs"][cfg] = row
        print(f"  {cfg}: acc={row['accuracy']:.3f} valid={row['validity']:.3f} marker={row['marker_rate']:.3f} "
              f"b={row['mean_b']:.1f} toks={row['mean_tokens']:.1f} wall={row['wall_s']:.0f}s", flush=True)
    store.write(args.out, res)

if __name__ == "__main__":
    main()
