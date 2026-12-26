"""
cosio.py -- compute-os glue shared by the experiment scripts (Phase P, 2026-12-21).

What it adds to the unchanged decode code of each script:
  * pinned model loading: tokenizer and weights from `--revision` (no floating `main`);
  * a resumable per-unit result store on top of cos-kit: heartbeat after every unit and, through tick(), from inside
    the per-token decode loops; checkpoints when cos-kit says one is due; clean exit when compute-os asks to stop;
  * outputs under $COS_OUT (the job's out/) with model id + revision + library versions, and with no absolute path
    and no host name;
  * scoring rule fixed in CL_TRANSFER_PROGRESS.md before any recomputed result existed: a unit whose decode raises is
    recorded as an error and scored as wrong (never dropped, never retried on resume).

Outside compute-os (no COS_JOB_ID) everything still works: out/ -> ./out_local, ckpt -> ./ckpt_local (cos-kit default).
Local runs are only for seconds-long smoke tests of the code itself (COMPUTE-OS v1.2), never for numbers.
"""
import json
import os
import platform
import re
import sys
import time
import traceback

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)
from cos_kit import job  # noqa: E402

_ACTIVE = None   # the Store currently running, for tick()
RESOLVED = {}    # model id -> commit hash actually loaded (recorded in every output)

# Registered immutable revisions (CL_TRANSFER_PROGRESS.md, "Pinned model revisions"). Qwen: the revisions that
# produced the old numbers. Phi-3: the old revision is not recoverable; main resolved on 2026-12-21 and pinned here.
PINNED = {
    "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28",
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "microsoft/Phi-3-mini-4k-instruct": "f39ac1d28e925b323eae81227eaba4464caced4e",
    # A19 second model: ungated mirror of
    # meta-llama/Llama-3.1-8B-Instruct; the four safetensors shards (sha256), tokenizer.json, config.json and
    # generation_config.json are byte-identical to the official repository (HF metadata, 2026-12-22); only
    # tokenizer_config.json differs.
    "NousResearch/Meta-Llama-3.1-8B-Instruct": "d10aef7999a2b5ba950ab3974312feeedbfe0b77",
    # A12 v3; tokenizer.json, tokenizer_config.json, vocab.json and
    # merges.txt carry the same git blob ids as Qwen2.5-7B-Instruct @ a09a354 (HF metadata, 2026-12-23).
    "Qwen/Qwen2.5-14B-Instruct": "cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8",
}


def pinned_revision(name, revision):
    """The immutable revision to load: the registered one; a different or missing one stops the run."""
    reg = PINNED.get(name)
    if reg is None:
        raise SystemExit(f"[cosio] {name} has no registered revision in cosio.PINNED; refusing a floating load")
    if revision not in (None, reg):
        raise SystemExit(f"[cosio] --revision {revision} for {name} differs from the registered {reg}")
    return reg


_NAME_RE = re.compile(r"[^A-Za-z0-9_.]")


def error_label(e):
    """What a result file records for a failed unit: the exception class name (allowlisted characters) and, for an
    OSError, its numeric errno. No message text, so no path or host name can reach out/; the full message and
    traceback go to stderr (the job log) only."""
    label = _NAME_RE.sub("", type(e).__name__)[:64] or "Exception"
    code = getattr(e, "errno", None)
    return f"{label}[errno {code}]" if isinstance(code, int) else label


class HeartbeatError(BaseException):
    """Telemetry failure; deliberately not an Exception so a unit's error handler cannot score it as a decode error."""


def add_args(ap, out_default):
    """Common CLI flags. --out is a file name inside the job's out/ directory."""
    ap.add_argument("--revision", default=None,
                    help="model revision (commit hash); defaults to the registered one in cosio.PINNED, "
                         "any other value stops the run")
    ap.add_argument("--out", default=out_default, help="output file name, written inside $COS_OUT (out/)")
    return ap


def out_file(name):
    """Resolve an output file name inside the job's out/ directory (never next to old local results)."""
    return os.path.join(job.out_dir, os.path.basename(name))


def env_info():
    from importlib.metadata import PackageNotFoundError, version
    info = {"python": platform.python_version()}
    for dist in ("torch", "transformers", "xgrammar", "tokenizers", "accelerate", "safetensors", "huggingface_hub",
                 "numpy"):
        try:
            info[dist] = version(dist)
        except PackageNotFoundError:      # not installed for this script
            info[dist] = None
    try:
        import torch
        if torch.cuda.is_available():
            info["cuda"] = torch.version.cuda
            info["gpu"] = torch.cuda.get_device_name(0)     # device model only (hardware is also in RUN.json)
    except Exception:
        pass
    return info


def memory_peak():
    """Peak host RSS of this process and of its waited-for children (GB, Linux ru_maxrss) and the CUDA peaks (GB).
    Recorded for COMPUTE-RAMFIT sizing of ram_gb / gpu_mem_gb; not a result."""
    out = {}
    try:
        import resource
        out["host_rss_self_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
        out["host_rss_children_gb"] = round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20, 2)
    except Exception:
        pass
    try:
        import torch
        if torch.cuda.is_available():
            out["cuda_max_allocated_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
            out["cuda_max_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    except Exception:
        pass
    return out


def load_tokenizer(name, revision):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name, revision=pinned_revision(name, revision))


def load_model(name, revision, device, gpu_direct=False):
    """Same dtype rule as the old scripts: float16 on CUDA, float32 on CPU."""
    import torch
    from transformers import AutoModelForCausalLM
    revision = pinned_revision(name, revision)
    if gpu_direct and device == "cuda":
        return _gpu_direct_load(name, revision)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=torch.float16 if device == "cuda" else torch.float32,
        device_map=device).eval()
    RESOLVED[name] = getattr(model.config, "_commit_hash", None) or revision
    if RESOLVED[name] != revision:
        raise SystemExit(f"[cosio] loaded {name}@{RESOLVED[name]}, expected {revision}")
    return model


def _gpu_direct_load(name, revision):
    """run_p2.gpu_direct_load with the revision pinned (low host-memory loader; same weights, same dtype)."""
    import glob
    import torch
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import AutoConfig, AutoModelForCausalLM
    path = snapshot_download(name, revision=revision, allow_patterns=["*.json", "*.safetensors"])
    RESOLVED[name] = os.path.basename(os.path.normpath(path))      # snapshot dir name = commit hash
    if RESOLVED[name] != revision:
        raise SystemExit(f"[cosio] loaded {name}@{RESOLVED[name]}, expected {revision}")
    config = AutoConfig.from_pretrained(path)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float16)
    for shard in sorted(glob.glob(os.path.join(path, "*.safetensors"))):
        sd = load_file(shard, device="cuda")
        model.load_state_dict({k: v.to(torch.float16) for k, v in sd.items()}, strict=False, assign=True)
        del sd
        tick()
    if getattr(config, "tie_word_embeddings", False):
        model.tie_weights()
    rot = model.model.rotary_emb
    model.model.rotary_emb = type(rot)(config=config, device="cuda")
    leftover = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.device.type == "meta"]
    assert not leftover, leftover[:5]
    return model.eval()


def tick(**metrics):
    """Heartbeat from inside a long loop (per decode step). Throttled by cos-kit; cheap to call every token.
    A telemetry failure is raised as HeartbeatError (a BaseException): it ends the job (compute-os resumes it from the
    last checkpoint) and can never be recorded as a decode error of the unit being computed."""
    try:
        if _ACTIVE is not None:
            job.heartbeat(_ACTIVE.n_done, _ACTIVE.total, **metrics)
        else:
            job.heartbeat(0, None, phase="setup", **metrics)
    except Exception as e:
        raise HeartbeatError(f"heartbeat failed: {type(e).__name__}") from e


class Store:
    """Resumable map unit-key -> JSON result. `sig` must match on resume (refuses to mix runs)."""

    def __init__(self, sig, total):
        global _ACTIVE
        self.sig = json.loads(json.dumps(sig))     # canonical JSON form (tuples -> lists) so resume compares equal
        self.total = int(total)
        self.units = {}
        self.t_unit = {}                           # key -> decode seconds (persisted: timings survive a resume)
        start = job.resume_step()
        path = job.latest_ckpt()
        if start and path and os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                ck = json.load(f)
            if ck.get("sig") != self.sig:
                raise SystemExit("[cosio] checkpoint has a different run signature; refusing to mix results")
            self.units = ck["units"]
            self.t_unit = ck.get("t_unit", {})
            print(f"[cosio] resumed from checkpoint step {start} ({len(self.units)} units)", flush=True)
        self.n_done = len(self.units)
        self.n_saved = self.n_done
        _ACTIVE = self
        job.heartbeat(self.n_done, self.total, force=True, phase="start")

    def save(self):
        path = job.ckpt_path(self.n_done, ".json")
        tmp = path + ".part"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump({"sig": self.sig, "units": self.units, "t_unit": self.t_unit}, f)
        os.replace(tmp, path)
        job.checkpoint_done(self.n_done, path)
        self.n_saved = self.n_done

    def _stop_if_asked(self):
        """One stop check: if compute-os asked to stop, make sure every finished unit is checkpointed, then exit."""
        if job.should_stop():
            if self.n_saved != self.n_done:
                self.save()
            print("[cosio] stop requested by compute-os; all finished units checkpointed, exiting", flush=True)
            raise SystemExit(0)

    def seconds(self, prefix):
        """Decode seconds summed over the stored units whose key starts with `prefix` (all attempts)."""
        return round(sum(v for k, v in self.t_unit.items() if k.startswith(prefix)), 1)

    def unit(self, key, fn):
        """Return the stored result for `key`, or compute fn(), store it, heartbeat, checkpoint if due.
        A raised exception is stored as {"error": ...} and returned as None (scored as wrong by the caller)."""
        if key in self.units:
            self._stop_if_asked()
            u = self.units[key]
            return None if self.is_error(u) else u
        t0 = time.time()
        try:
            val = fn()
            if isinstance(val, tuple):
                val = list(val)
            res = val
        except Exception as e:  # one bad example must not kill the run; it is scored as wrong
            # full diagnostics to the job log (stderr); the result files get only the allowlisted label
            print(f"    [warn] unit {key}: {type(e).__name__}", file=sys.stderr, flush=True)
            traceback.print_exc(file=sys.stderr)
            val, res = {"error": error_label(e)}, None
        self.t_unit[key] = round(time.time() - t0, 3)
        self.units[key] = val
        self.n_done += 1
        job.heartbeat(self.n_done, self.total)
        stop = job.should_stop()
        if stop or job.checkpoint_due():
            self.save()
        if stop:
            print("[cosio] stop requested by compute-os; checkpoint written, exiting", flush=True)
            raise SystemExit(0)
        return res

    @staticmethod
    def is_error(u):
        return isinstance(u, dict) and set(u) == {"error"}

    def write(self, name, obj):
        """Final output: adds the run signature and environment, writes atomically into out/."""
        # R3 alternative design, worker side: every finished unit is checkpointed unconditionally before anything is
        # published, so the checkpoint always covers the published output. A stop that still lands in the
        # microseconds between the last check and os.replace() can only publish exactly the output a resume would
        # rewrite from that complete checkpoint (all units cached; deterministic aggregation).
        if self.n_saved != self.n_done:
            self.save()
        self._stop_if_asked()                      # never publish final output after a stop request
        obj = dict(obj)
        obj["run_sig"] = self.sig
        obj["env"] = env_info()
        obj["resolved_revisions"] = dict(RESOLVED)
        obj["unit_seconds_total"] = round(sum(self.t_unit.values()), 1)
        obj["memory_peak"] = memory_peak()
        obj["timing_note"] = ("wall_s / unit_seconds_total = decode seconds summed over units across all attempts "
                              "(model loading and setup excluded)")
        path = out_file(name)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2)
        if job.should_stop():                      # stop arrived while the output was being prepared
            os.remove(tmp)
            self._stop_if_asked()                  # checkpoints every finished unit, then exits; nothing published
        os.replace(tmp, path)
        job.heartbeat(self.n_done, self.total, force=True, phase="done")
        print(f"[cosio] wrote out/{os.path.basename(path)}", flush=True)
        return path


def array_index(default=None):
    """COS_ARRAY_INDEX as int (array jobs), or `default`."""
    v = os.environ.get("COS_ARRAY_INDEX")
    return int(v) if v not in (None, "") else default
