"""
run_p1.py -- P1: budget-accuracy curve on GSM8K, Qwen2.5-7B-Instruct, n=150, greedy.

Pre-registration (2026-10-10). Same model, prompt, data slice, answer
grammar, dtype and decode loop as run_e2.py; only the reasoning-region policy changes.

Every config has the same skeleton: a reasoning region of R=160 positions, then the answer grammar (ASCII digit
tokens, EOS allowed after >=1 digit, <=8 digits). Positions 1..k of the reasoning region are FREE (model argmax).
Positions k+1..R are handled by the arm:
  F (free-prefix)      : region ends at k -> answer grammar starts immediately (truncated chain of thought).
  S (silent filler)    : positions k+1..R are masked to a SINGLETON legal set {filler}. Certified silent (the
                         token is a fixed function of the position schedule), so they are NOT charged.
  R (residual choice)  : positions k+1..R are masked to an arithmetic-expression token set (digits, operators,
                         '=', '.', ',', '$', '%', parentheses, whitespace). Multi-option, so they ARE charged.
In every arm, a '####' emitted by the model in the free part switches to the answer grammar at once (the
structural trigger of T1). k=R in arm F is the T1 structural trigger; k=0 in arm F is T1 always-constrain.

Config names: <arm><k>[L<R>][x]. L<R> overrides the reasoning-region length (default 160); suffix x uses the second
pre-declared filler token (--filler2). Example: S32L96 = 32 free positions, filler at 33..96, then the answer grammar.

Measured charged budget per example (Definition of the charged budget, same convention as the frozen T10 b(x)):
  b(x) = n_tok - n_silent + 1, where n_tok counts every decoder step including the terminal (EOS / digit-cap) step
  and n_silent counts masked steps whose legal set is a singleton (the filler; certified silent because the declared
  transducer returns the filler at positions k+1..R iff the charged free prefix contains neither '####' nor EOS).
  The +1 charges the halt/length record once more than strictly needed; the convention is uniform across configs.
  Reported separately: scratch charges (free + residual-choice reasoning steps) and answer charges (answer steps).

compute-os (2026-12-21): one config per array shard (--config_index ${COS_ARRAY_INDEX}), model pinned by
--revision, per-item resumable store and heartbeats via cosio, output in out/. Decode loop and scoring unchanged,
except that a failed item is now recorded and scored as wrong (rule fixed before any recomputed result; the old
local runs had 0 errors, so the old numbers are unaffected).
Usage: python experiments/run_p1.py --revision <sha> --num 150 --config_index 0 --out p1_00.json

Extensions (2026-12-22, A01, A04, A09, A10; registration of 2026-12-22). Every
extension is off by default, and with all of them off the decode loop, scoring and outputs are those of the frozen runs.
  --data gsm8k_test  : the GSM8K test split from the original release (openai/grade-school-math at a pinned commit,
                       verified by its git blob hash), first --num problems; default: experiments/gsm8k_qa.json.
  --log_steps        : per example and per phase (free / masked / answer): steps, steps with >1 legal token,
                       sum log|L|, sum of model entropy, sum of removed mass 1 - p(L), steps where the mask changed
                       the model's argmax (the competing resource measures of A10).
  --save_text        : keep the generated reasoning text of every example (finished / unfinished analysis of A09).
  Control arms (A01), positions k+1..R as in S and R:
  N (non-arithmetic, charged): masked to a fixed set of tokens with no letter, digit, arithmetic character, '#' or
                       control character, size-matched to the expression set by a seeded sample. Multi-option: charged.
  D (two fillers): masked to {filler, filler2}; the declaration predicts filler at every masked position, so a step
                       that emits filler is certified silent and a step that emits filler2 is charged.
  A (arithmetic-looking schedule): masked to a singleton that cycles through the tokens of ARITH_SEQ by position;
                       every token is in the expression set; certified silent (a fixed function of the schedule).
  Q (silent multi-token, A01 (b), declared 2026-12-22): masked to {filler} plus a fixed set of tokens made only
                       of letters of the scripts in Q_SCRIPTS, size-matched to the expression set by a seeded sample
                       (QSEED); the declaration predicts the filler, so a step that emits the filler is certified
                       silent with |L| = 1 + |expression set| legal tokens, and any other step is charged.
  Suffixes y / z use the third and fourth filler identities (--filler3, --filler4) in arm S.
  --split S          : with --config_index i, run configs[i // S] on part i % S of S contiguous item ranges (keeps
                       long-region shards under 2 h); rows then carry "items": [lo, hi] and are pooled per example.

Sampling (2026-12-25, B29; registration "Job O", written before this code and before any run). Off by
default; without --temperature every step is greedy exactly as in the frozen loop.
  --temperature T    : every free, multi-option masked and answer step samples its token from softmax(logits / T)
                       restricted to the legal set (singleton steps are unchanged).
  --sample_seeds s,..: with --config_index i, the shard runs seed s_(i % S) of the S listed seeds on the config
                       and item part of i // S. Each item's sampler is a torch.Generator seeded with
                       1000003 * seed + item index, so a run is reproducible and arms share the seed of each item.
"""
import argparse, hashlib, json, math, os, random, re, sys, time, unicodedata, urllib.request
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cosio

ASCII_DIGITS = set("0123456789")
EXPR_CHARS = set("0123456789+-*/=.,()$% \n")
R_REGION = 160
DEFAULT_CONFIGS = ("F0,F16,F32,F64,F96,F128,F160,"
                   "S0,S16,S32,S64,S96,S128,"
                   "R0,R32,R128,S32L96,S32x")
VERSION = "p1-v2-2026-10-10"
CFG_RE = re.compile(r"^([FSRNDAQ])(\d+)(?:L(\d+))?([xyz]?)$")
FILLER_SUFFIX = {"": 0, "x": 1, "y": 2, "z": 3}
ARITH_SEQ = " 3 + 4 = 7 ,"            # arm A schedule (declared 2026-12-22)
NSEED = 20261222                       # arm N sample seed (declared 2026-12-22)
QSEED = 20261223                       # arm Q sample seed (declared 2026-12-22, A01 (b))
# arm Q: scripts whose letters make up the low-relevance tokens added to the filler (declared 2026-12-22)
Q_SCRIPTS = ("ARMENIAN", "GEORGIAN", "ETHIOPIC", "TAMIL", "TELUGU", "KANNADA", "MALAYALAM", "SINHALA", "KHMER",
             "LAO", "TIBETAN", "MYANMAR", "GUJARATI", "GURMUKHI", "ORIYA", "BENGALI", "DEVANAGARI", "THAI")
# GSM8K test split, original release (declared 2026-12-22): pinned commit + git blob hash of the file
GSM8K_TEST = {"url": "https://raw.githubusercontent.com/openai/grade-school-math/"
                     "b0bb162abedc65e1fdd8e93ed090fd7598ee68bc/grade_school_math/data/test.jsonl",
              "source": "github:openai/grade-school-math@b0bb162abedc65e1fdd8e93ed090fd7598ee68bc:"
                        "grade_school_math/data/test.jsonl",
              "git_blob_sha1": "e4c2ff4942b9a78bd74f04141224c11e28d12dc9", "size": 749738}


def gold_int(answer_field):
    """Same rule as experiments/dump_gsm8k.py (which built gsm8k_qa.json): the integer after '####'."""
    tail = answer_field.split("####")[-1].strip().replace(",", "")
    try:
        return int(tail.split()[0])
    except Exception:
        return None


def load_data(spec, num):
    """Returns (qa, meta). Default: the frozen training slice file. gsm8k_test: download inside the job, verify."""
    if spec != "gsm8k_test":
        with open(spec, encoding="utf-8") as f:
            return json.load(f)[:num], None
    raw, last = None, None
    for attempt in range(3):
        cosio.tick()
        try:
            with urllib.request.urlopen(GSM8K_TEST["url"], timeout=30) as r:
                raw = r.read()
            break
        except Exception as e:          # transient network error: retry, then stop the run
            last = e
            time.sleep(10)
    if raw is None:
        raise SystemExit(f"[P1] GSM8K test download failed: {type(last).__name__}")
    blob = hashlib.sha1(b"blob %d\0" % len(raw) + raw).hexdigest()
    if blob != GSM8K_TEST["git_blob_sha1"] or len(raw) != GSM8K_TEST["size"]:
        raise SystemExit(f"[P1] GSM8K test file hash {blob} / size {len(raw)} differs from the pinned one")
    rows = [json.loads(ln) for ln in raw.decode("utf-8").splitlines() if ln.strip()]
    qa = [{"q": r["question"], "a": gold_int(r["answer"])} for r in rows]
    assert all(d["a"] is not None for d in qa), "a GSM8K test answer has no integer after ####"
    meta = {"source": GSM8K_TEST["source"], "git_blob_sha1": blob, "split_size": len(qa),
            "selection": f"first {num} problems in file order"}
    return qa[:num], meta


BAD_CATEGORIES = {"Cc", "Cf", "Co", "Cn", "Cs", "Zl", "Zp", "Sm", "Sc"}


def nonarith_char_ok(c):
    """A character allowed in an arm-N token: not alphanumeric in any script, not a control / format / private /
    unassigned / surrogate / line-or-paragraph-separator character, not a mathematical or currency symbol, not '#',
    not U+FFFD, not non-space whitespace, and (after NFKC normalization) none of these and no EXPR_CHARS character
    other than the space (so fullwidth or compatibility forms of digits and operators are excluded too)."""
    for x in {c} | set(unicodedata.normalize("NFKC", c)):
        if x == " ":
            continue
        if (x.isalnum() or x.isspace() or x in EXPR_CHARS or x in "#\ufffd" or ord(x) < 32
                or unicodedata.category(x) in BAD_CATEGORIES):
            return False
    return True


def qscript_char_ok(c):
    """A character allowed in an arm-Q token: a letter or combining mark whose Unicode name starts with one of
    Q_SCRIPTS, or the space."""
    if c == " ":
        return True
    if unicodedata.category(c)[0] not in "LM":
        return False
    name = unicodedata.name(c, "")
    return any(name.startswith(sc + " ") for sc in Q_SCRIPTS)


def qscript_pool(tok, V, eos, exclude=()):
    """Arm Q candidates: non-special, non-EOS tokens whose decoded string is non-blank, contains no space other than
    a leading one, has at least one letter, and whose every character passes qscript_char_ok; tokens in `exclude`
    (the arm-N pool) are left out, so the Q set is disjoint from every N sample."""
    exclude = set(exclude)
    special = set(tok.all_special_ids)
    pool = []
    for tid in range(min(V, len(tok))):
        if tid % 4096 == 0:
            cosio.tick()
        if tid == eos or tid in special or tid in exclude:
            continue
        s = tok.decode([tid])
        body = s[1:] if s.startswith(" ") else s
        if (body and " " not in body and any(unicodedata.category(c)[0] == "L" for c in body)
                and all(qscript_char_ok(c) for c in body)):
            pool.append(tid)
    return pool


def nonarith_pool(tok, V, eos):
    """Arm N candidates: non-special, non-EOS tokens whose decoded string is non-blank and whose every character
    passes nonarith_char_ok."""
    special = set(tok.all_special_ids)
    pool = []
    for tid in range(min(V, len(tok))):
        if tid % 4096 == 0:
            cosio.tick()
        if tid == eos or tid in special:
            continue
        s = tok.decode([tid])
        if s.strip() and all(nonarith_char_ok(c) for c in s):
            pool.append(tid)
    return pool


def _logp(x):
    return math.log(x) if x > 0 else float("-inf")

def token_mask(tok, V, device, allowed_chars):
    m = torch.zeros(V, dtype=torch.bool)
    for tid in range(min(V, len(tok))):
        s = tok.decode([tid])
        if allowed_chars is ASCII_DIGITS:
            s = s.strip()
        if s and all(c in allowed_chars for c in s):
            m[tid] = True
    return m.to(device)

@torch.no_grad()
def decode(model, tok, prompt, arm, k, dmask, emask, filler_id, device, R=R_REGION, ans_max=8, clip=12.0,
           ctl=None, log=False, save_text=False, temp=None, gen=None):
    """ctl: control-arm data {"nmask": bool mask (arm N), "dual": (predicted id, other id) (arm D),
    "seq": [token ids] (arm A)}. log: per-phase sums of the A10 measures. Defaults reproduce the frozen loop."""
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    V_all = None

    def pick(lg, p):
        """Greedy (temp None: argmax of p, exactly the frozen loop) or a sample from softmax(lg / temp); lg is the
        (1, V) logits row with illegal tokens already at -1e30, p the distribution the frozen loop took argmax of."""
        if temp is None:
            return int(torch.argmax(p))
        return int(torch.multinomial(torch.softmax(lg[0] / temp, dim=-1), 1, generator=gen))
    steps = {ph: {"n": 0, "n_multi": 0, "sum_logL": 0.0, "sum_H": 0.0, "sum_removed": 0.0, "n_changed": 0}
             for ph in ("free", "mask", "ans")} if log else None

    def rec(ph, p_model, legal, nL, nxt):
        """legal: bool mask over the vocabulary (None = every token legal)."""
        s = steps[ph]
        s["n"] += 1
        s["n_multi"] += int(nL > 1)
        s["sum_logL"] += math.log(nL)
        s["sum_H"] += float(-(p_model * torch.log(p_model.clamp_min(1e-30))).sum())
        pL = 1.0 if legal is None else float(p_model[legal].sum())
        s["sum_removed"] += max(0.0, 1.0 - pL)
        s["n_changed"] += int(int(torch.argmax(p_model)) != nxt)
    past, cur = None, ids
    eos = tok.eos_token_id
    text, n_tok, n_mask, n_silent, n_free, n_resid, n_ans, fid = "", 0, 0, 0, 0, 0, 0, 0.0
    answer_mode = (arm == "F" and k == 0)
    digits, pos = "", 0          # pos = index within the reasoning region (0-based)
    for step in range(R + ans_max + 2):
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
            nxt = pick(masked, p_use); n_tok += 1; n_ans += 1
            if log:
                legal = dmask.clone()
                if len(digits) >= 1:
                    legal[eos] = True
                rec("ans", p_model, legal, int(legal.sum()), nxt)
            if nxt == eos or len(digits) >= ans_max:
                break
            d = tok.decode([nxt]).strip()
            digits += "".join(c for c in d if c in ASCII_DIGITS)
        elif pos < k:                                   # free reasoning position
            nxt = pick(logits, p_model); n_tok += 1; n_free += 1; pos += 1
            if log:
                if V_all is None:
                    V_all = int(p_model.numel())
                rec("free", p_model, None, V_all, nxt)
            text += tok.decode([nxt])
            if nxt == eos or "####" in text or pos >= R or (arm == "F" and pos >= k):
                answer_mode = True
        else:                                           # masked reasoning position (arms S, R, N, D, A)
            legal, nL = None, 1
            if arm == "S" or arm == "A":                # singleton schedule: certified silent
                nxt = filler_id if arm == "S" else ctl["seq"][(pos - k) % len(ctl["seq"])]
                n_silent += 1
                p_use = torch.zeros_like(p_model); p_use[nxt] = 1.0
                if log:
                    legal = torch.zeros_like(p_model, dtype=torch.bool); legal[nxt] = True
            elif arm == "D" or arm == "Q":              # several legal tokens; the declaration predicts the filler
                if arm == "D":
                    legal = torch.zeros_like(p_model, dtype=torch.bool); legal[list(ctl["dual"])] = True
                    pred_id, nL = ctl["dual"][0], 2
                else:                                   # arm Q: filler plus the fixed low-relevance set
                    legal = ctl["qmask"].clone(); legal[filler_id] = True
                    pred_id, nL = filler_id, ctl["q_nL"]
                masked = logits.clone(); masked[0, ~legal] = -1e30
                p_use = torch.softmax(masked, dim=-1)[0]
                nxt = pick(masked, p_use)
                if nxt == pred_id:
                    n_silent += 1
                else:
                    n_resid += 1
            else:                                       # R (expression set) or N (non-arithmetic set): charged
                legal = emask if arm == "R" else ctl["nmask"]
                masked = logits.clone(); masked[0, ~legal] = -1e30
                p_use = torch.softmax(masked, dim=-1)[0]
                nxt = pick(masked, p_use); n_resid += 1
                if log:
                    nL = int(legal.sum())
            if log:
                rec("mask", p_model, legal, nL, nxt)
            kl = torch.where(p_use > 0, p_use * (torch.log(p_use + 1e-12) - torch.log(p_model + 1e-12)),
                             torch.zeros_like(p_use)).sum().item()
            fid += min(kl, clip); n_mask += 1; n_tok += 1; pos += 1
            text += tok.decode([nxt])
            if pos >= R:
                answer_mode = True
        cur = torch.tensor([[nxt]], device=device)
        cosio.tick()
    pred = int(digits) if digits else None
    out = {"pred": pred, "valid": pred is not None, "n_tok": n_tok, "n_mask": n_mask, "n_silent": n_silent,
           "n_free": n_free, "n_resid": n_resid, "n_ans": n_ans, "b": n_tok - n_silent + 1,
           "b_scratch": n_free + n_resid,
           "intervention": n_mask / max(n_tok, 1),
           "mask_cost": fid / max(n_mask, 1) if n_mask else 0.0,
           "pathwise": fid / max(n_tok, 1)}
    if log:
        out["steps"] = {ph: {kk: (round(v, 4) if isinstance(v, float) else v) for kk, v in s.items()}
                        for ph, s in steps.items()}
    if save_text:
        out["text"] = text
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--num", type=int, default=150)
    ap.add_argument("--configs", default=DEFAULT_CONFIGS)
    ap.add_argument("--filler", default=" .")
    ap.add_argument("--filler2", default=" -")
    ap.add_argument("--filler3", default=" ,")
    ap.add_argument("--filler4", default=" ;")
    ap.add_argument("--data", default="experiments/gsm8k_qa.json",
                    help="problem file, or gsm8k_test (pinned original release, downloaded inside the job)")
    ap.add_argument("--log_steps", action="store_true", help="per-phase A10 measures for every example")
    ap.add_argument("--save_text", action="store_true", help="keep the generated reasoning text of every example")
    ap.add_argument("--split", type=int, default=1, help="item parts per config (with --config_index)")
    ap.add_argument("--single_digit_answer", action="store_true",
                    help="answer grammar = the ten tokens that decode to exactly one ASCII digit (for tokenizers with "
                         "multi-digit tokens, e.g. Llama 3; on Qwen2.5 this is the same set as the default)")
    ap.add_argument("--expr_no_bold", action="store_true",
                    help="repair (declared 2026-10-10): drop tokens containing '**' from the expression set")
    ap.add_argument("--temperature", type=float, default=None, help="sampling temperature (Job O); default greedy")
    ap.add_argument("--sample_seeds", default=None, help="comma-separated sampler seeds (Job O), with --config_index")
    ap.add_argument("--config_index", type=int, default=None,
                    help="run only configs[config_index] (array shard); default: all of --configs")
    cosio.add_args(ap, "results_p1.json")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    qa, data_meta = load_data(args.data, args.num)       # D15: data before the CUDA model
    data_sha = hashlib.sha256(json.dumps(qa, sort_keys=True).encode()).hexdigest()
    sig = {"model": args.model, "revision": args.revision, "n": len(qa), "data_sha256": data_sha,
           "R_default": R_REGION, "filler": args.filler, "filler2": args.filler2, "version": VERSION}
    if args.expr_no_bold:
        sig["expr_no_bold"] = True
    todo = args.configs.split(",")
    lo, hi = 0, len(qa)
    seed = None
    if args.sample_seeds is not None:
        seeds = [int(x) for x in args.sample_seeds.split(",")]
        if args.temperature is None or args.config_index is None:
            raise SystemExit("--sample_seeds needs --temperature and --config_index")
        if not 0 <= args.config_index < len(todo) * args.split * len(seeds):
            raise SystemExit(f"--config_index must be in 0..{len(todo) * args.split * len(seeds) - 1}")
        seed = seeds[args.config_index % len(seeds)]
        args.config_index //= len(seeds)
    elif args.temperature is not None:
        raise SystemExit("--temperature needs --sample_seeds")
    if args.temperature is not None:
        if not args.temperature > 0:
            raise SystemExit("--temperature must be positive")
        sig["temperature"] = args.temperature
        sig["sample_seed"] = seed
    if not 1 <= args.split <= len(qa):
        raise SystemExit(f"--split {args.split} must be in 1..{len(qa)}")
    if args.config_index is not None and not 0 <= args.config_index < len(todo) * args.split:
        raise SystemExit(f"--config_index {args.config_index} must be in 0..{len(todo) * args.split - 1}")
    if args.config_index is not None:
        part = args.config_index % args.split
        todo = [todo[args.config_index // args.split]]
        lo, hi = part * len(qa) // args.split, (part + 1) * len(qa) // args.split
    elif args.split != 1:
        raise SystemExit("--split needs --config_index")
    if not 1 <= args.split <= len(qa) or hi <= lo:
        raise SystemExit(f"--split {args.split} must be in 1..{len(qa)} and give a non-empty item range")
    sig["configs_run"] = todo
    if args.split != 1:
        sig["items"] = [lo, hi]
    parsed = [CFG_RE.match(c) for c in todo]
    assert all(parsed), todo
    arms_used = {m.group(1) for m in parsed}
    suffixes_used = {m.group(4) for m in parsed}
    if data_meta is not None:
        sig["data"] = data_meta
    if args.single_digit_answer:
        sig["single_digit_answer"] = True
    if args.log_steps:
        sig["log_steps"] = True
    if args.save_text:
        sig["save_text"] = True
    if arms_used & {"N", "D", "A", "Q"} or suffixes_used & {"y", "z"}:
        sig["controls"] = {"arith_seq": ARITH_SEQ, "nseed": NSEED, "filler3": args.filler3,
                           "filler4": args.filler4}
    if "Q" in arms_used:
        sig["controls"]["qseed"] = QSEED
        sig["controls"]["q_scripts"] = list(Q_SCRIPTS)
    res = dict(sig, configs={})
    gen = torch.Generator(device=device) if seed is not None else None
    store = cosio.Store(sig, total=len(todo) * (hi - lo))
    print(f"[P1] model={args.model}@{args.revision} n={len(qa)} todo={todo}", flush=True)
    tok = cosio.load_tokenizer(args.model, args.revision)
    model = cosio.load_model(args.model, args.revision, device)
    V = model.config.vocab_size
    dmask = token_mask(tok, V, device, ASCII_DIGITS)
    if args.single_digit_answer:
        dmask = torch.zeros(V, dtype=torch.bool)
        for tid in range(min(V, len(tok))):
            if tok.decode([tid]) in ASCII_DIGITS:
                dmask[tid] = True
        dmask = dmask.to(device)
    emask = token_mask(tok, V, device, EXPR_CHARS)
    if args.expr_no_bold:
        for tid in range(min(V, len(tok))):
            if "**" in tok.decode([tid]):
                emask[tid] = False
    filler_ids = []
    fillers = [args.filler, args.filler2] + ([args.filler3, args.filler4] if "controls" in sig else [])
    for fs in fillers:
        fids = tok.encode(fs, add_special_tokens=False)
        assert len(fids) == 1, f"filler {fs!r} is not a single token: {fids}"
        filler_ids.append(fids[0])
    if "controls" in sig:                       # the control arms need distinct, structurally inert fillers
        assert len(set(filler_ids)) == len(filler_ids), f"filler identities must differ: {filler_ids}"
        bad = set(tok.all_special_ids) | {tok.eos_token_id}
        assert not any(f in bad for f in filler_ids) and not any("#" in fs for fs in fillers), fillers
    assert int(dmask.sum()) == 10, "digit mask must be exactly the ten single-digit tokens (no multi-digit overshoot)"
    print(f"[P1] |digits|={int(dmask.sum())} |expr|={int(emask.sum())} filler_ids={filler_ids}", flush=True)
    ctl, ctl_info = None, None
    if "controls" in sig:
        eos_id = tok.eos_token_id
        pool = nonarith_pool(tok, V, eos_id)
        n_target = int(emask.sum())
        assert len(pool) >= n_target, f"arm N pool {len(pool)} smaller than the expression set {n_target}"
        chosen = sorted(random.Random(NSEED).sample(pool, n_target))
        assert all(all(nonarith_char_ok(c) for c in tok.decode([t])) for t in chosen)
        nmask = torch.zeros(V, dtype=torch.bool); nmask[chosen] = True
        nmask = nmask.to(device)
        assert not bool((nmask & emask).any()) and not bool((nmask & dmask).any())
        seq = tok.encode(ARITH_SEQ, add_special_tokens=False)
        assert all(bool(emask[t]) for t in seq), "every ARITH_SEQ token must lie in the expression set"
        ctl = {"nmask": nmask, "dual": (filler_ids[0], filler_ids[1]), "seq": seq}
        if "Q" in arms_used:
            qpool = qscript_pool(tok, V, eos_id, exclude=pool)
            assert len(qpool) >= n_target, f"arm Q pool {len(qpool)} smaller than the expression set {n_target}"
            qchosen = sorted(random.Random(QSEED).sample(qpool, n_target))
            qmask = torch.zeros(V, dtype=torch.bool); qmask[qchosen] = True
            qmask = qmask.to(device)
            assert not bool((qmask & emask).any()) and not bool((qmask & dmask).any()) and not bool((qmask & nmask).any())
            assert not any(bool(qmask[f]) for f in filler_ids)
            ctl["qmask"] = qmask
            ctl["q_nL"] = len(qchosen) + 1
        ctl_info = {"expr_size": n_target, "nonarith_pool_size": len(pool), "nonarith_size": len(chosen),
                    "nonarith_ids_sha256": hashlib.sha256(json.dumps(chosen).encode()).hexdigest(),
                    "nonarith_examples": [tok.decode([t]) for t in chosen[:40]],
                    "arith_seq_ids": seq, "arith_seq_tokens": [tok.decode([t]) for t in seq],
                    "dual_ids": list(ctl["dual"]), "filler_ids": filler_ids}
        if "Q" in arms_used:
            ctl_info.update({"q_pool_size": len(qpool), "q_size": len(qchosen),
                             "q_ids_sha256": hashlib.sha256(json.dumps(qchosen).encode()).hexdigest(),
                             "q_examples": [tok.decode([t]) for t in qchosen[:40]]})
        print(f"[P1] controls: {json.dumps({k: v for k, v in ctl_info.items() if k not in ('nonarith_examples', 'q_examples')})}",
              flush=True)
    INSTR = "Solve the problem step by step. End your answer with '#### <integer>'.\nQ: {q}"
    def chat(q):
        return tok.apply_chat_template([{"role": "user", "content": INSTR.format(q=q)}],
                                       tokenize=False, add_generation_prompt=True)
    for cfg in todo:
        mt = CFG_RE.match(cfg); assert mt, cfg
        arm, k = mt.group(1), int(mt.group(2))
        R = int(mt.group(3)) if mt.group(3) else R_REGION
        filler_id = filler_ids[FILLER_SUFFIX[mt.group(4)]]
        assert 0 <= k <= R
        assert arm in ("F", "S", "R") or ctl is not None
        acc = val = 0; agg = {"intervention": 0.0, "n_tok": 0, "b": 0, "b_scratch": 0, "n_free": 0, "n_resid": 0,
                              "n_ans": 0, "n_silent": 0, "mask_cost": 0.0, "pathwise": 0.0}
        examples, errs, t0 = [], 0, time.time()
        for i, d in enumerate(qa):
            if not lo <= i < hi:
                continue
            if gen is not None:
                gen.manual_seed(1000003 * seed + i)          # per item, so resume and arms share the stream seed
            r = store.unit(f"{cfg}/{i}", lambda: decode(model, tok, chat(d["q"]), arm, k, dmask, emask,
                                                         filler_id, device, R=R, ctl=ctl, log=args.log_steps,
                                                         save_text=args.save_text, temp=args.temperature,
                                                         gen=gen))
            if r is None:                                   # decode raised: recorded, scored as wrong
                errs += 1
                examples.append({"id": i, "gold": d["a"], "ok": 0, "valid": 0,
                                 "error": store.units[f"{cfg}/{i}"]["error"]})
                continue
            ok = int(r["pred"] == d["a"]); acc += ok; val += int(r["valid"])
            for key in agg:
                agg[key] += r[key]
            examples.append({"id": i, "pred": r["pred"], "gold": d["a"], "ok": ok, "valid": int(r["valid"]),
                             "n_tok": r["n_tok"], "n_free": r["n_free"], "n_resid": r["n_resid"], "n_ans": r["n_ans"],
                             "n_silent": r["n_silent"], "b": r["b"], "b_scratch": r["b_scratch"], "n_mask": r["n_mask"],
                             "mask_cost": round(r["mask_cost"], 4), "pathwise": round(r["pathwise"], 4)})
            for extra in ("steps", "text"):
                if extra in r:
                    examples[-1][extra] = r[extra]
        if errs:
            print(f"  {cfg}: {errs} failures -> recorded, scored as wrong; means over the {hi - lo - errs} "
                  f"decoded items", flush=True)
        N = hi - lo; Nm = (N - errs) or float("nan")       # accuracy/validity over all items; means over decoded ones
        row = {"arm": arm, "k": k, "R": R, "filler_id": filler_id, "items": [lo, hi], "accuracy": acc / N, "validity": val / N,
               "errors": errs, "mean_b": agg["b"] / Nm, "mean_b_scratch": agg["b_scratch"] / Nm,
               "mean_answer_steps": agg["n_ans"] / Nm, "mean_resid": agg["n_resid"] / Nm,
               "mean_tokens": agg["n_tok"] / Nm, "mean_free": agg["n_free"] / Nm,
               "mean_silent": agg["n_silent"] / Nm, "intervention_rate": agg["intervention"] / Nm,
               "mean_mask_cost": agg["mask_cost"] / Nm, "mean_pathwise": agg["pathwise"] / Nm,
               "wall_s": store.seconds(f"{cfg}/"), "examples": examples}
        if args.log_steps:
            row["mean_steps"] = {ph: {kk: sum(e["steps"][ph][kk] for e in examples if "steps" in e) / Nm
                                      for kk in ("n", "n_multi", "sum_logL", "sum_H", "sum_removed", "n_changed")}
                                 for ph in ("free", "mask", "ans")}
        res["configs"][cfg] = row
        print(f"  {cfg:>5}: acc={row['accuracy']:.3f} valid={row['validity']:.3f} b={row['mean_b']:.1f} "
              f"toks={row['mean_tokens']:.1f} interv={row['intervention_rate']:.3f} "
              f"wall={row['wall_s']:.0f}s", flush=True)
    if ctl_info is not None:
        res["controls_info"] = ctl_info
    store.write(args.out, res)

if __name__ == "__main__":
    main()
