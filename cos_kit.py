"""cos-kit 1.2 — heartbeat, checkpoint and stop handling for jobs run by compute-os.

Copy this single file into your repository root (`cos register` does it; `cos kit-update` replaces an older
copy) and use it like this:

    from cos_kit import job

    start = job.resume_step()              # 0 on a fresh start; the saved step after a stop or a restart
    state = load(job.latest_ckpt()) if start else init()
    for step in range(start, total):
        ...one unit of work...
        job.heartbeat(step + 1, total, loss=loss)        # call as often as you like; it is throttled
        if job.checkpoint_due():
            path = job.ckpt_path(step + 1)
            save(state, path)                             # write the checkpoint completely first,
            job.checkpoint_done(step + 1, path)           # then tell cos-kit it exists
        if job.should_stop():                             # compute-os asked us to stop (yield, cap, admission test)
            break                                         # checkpoint_due() was already True this step

Outside compute-os (no COS_JOB_ID in the environment) everything still works: checkpoints go to ./ckpt_local,
heartbeats are not written, and should_stop() is always False.

What compute-os relies on: a heartbeat at least every `health.heartbeat_s` seconds with a growing step; a checkpoint
that resume_step() finds again after a restart; exiting soon after should_stop() turns True. During the admission
test (COS_ADMISSION=1) checkpoint_due() turns True after 3 minutes so the stop-and-resume check can run.
Sending SIGUSR1 prints the stack of every thread into stderr (compute-os does that when a job looks hung).
SIGTERM only sets the stop flag, in the job's main process. Worker processes (multiprocessing, ProcessPoolExecutor,
any start method) get the default SIGTERM back, so Pool.terminate() and `with Pool(...)` can end them: in cos-kit 1.1
they inherited the flag-only handler and a pool's exit could hang for good (T-597). Workers do not checkpoint; the
main process does.

Files of an earlier job (spec `inputs: - job: J-0347  files: [out/model.pt]`): `job.input_path("J-0347",
"out/model.pt")` gives the read-only copy where the job runs ($COS_INPUTS); outside compute-os, runs/J-0347/out/model.pt.
Open only the files you declared, by name. Never list or glob $COS_INPUTS: it can also hold other jobs' files of the
same project that happen to be cached on that machine, so a glob mixes them in and the result is not reproducible.
"""
import faulthandler
import json
import os
import signal
import sys
import threading
import time

__version__ = "1.2"

# heartbeat fields compute-os reads; a metric with one of these names is written as m_<name> (cos-kit 1.1)
_RESERVED = ("t", "step", "total", "run", "resumed_from", "kit")


class _Job:
    def __init__(self):
        e = os.environ
        self.enabled = "COS_JOB_ID" in e
        self.job_id = e.get("COS_JOB_ID")
        self.hb_path = e.get("COS_HEARTBEAT")
        self.stop_path = e.get("COS_STOP")
        self.ckpt_dir = e.get("COS_CKPT", os.path.abspath("ckpt_local"))
        self.out_dir = e.get("COS_OUT", os.path.abspath("out_local"))
        self.work_dir = e.get("COS_WORK", os.getcwd())
        self.run_no = int(e.get("COS_RUN_NO", "1"))
        self.admission = e.get("COS_ADMISSION") == "1"
        self.every_s = 60 * float(e.get("COS_CKPT_EVERY_MIN", "30"))
        self.keep_last = int(e.get("COS_CKPT_KEEP", "2"))
        self.hb_every_s = min(30.0, float(e.get("COS_HEARTBEAT_S", "60")) / 2)
        self._t0 = time.time()
        self._last_hb = 0.0
        self._last_ckpt = time.time()
        self._resumed_from = None
        self._stop = False
        self._step = None
        self._fork_masks = {}
        os.makedirs(self.ckpt_dir, exist_ok=True)
        os.makedirs(self.out_dir, exist_ok=True)
        if self.enabled:
            try:
                faulthandler.register(signal.SIGUSR1, file=sys.stderr, all_threads=True)
                if not _mp_worker():
                    signal.signal(signal.SIGTERM, self._on_term)
                    os.register_at_fork(before=self._fork_before, after_in_parent=self._fork_parent,
                                        after_in_child=self._fork_child)
            except (ValueError, AttributeError, OSError):  # not in the main thread / not on POSIX
                pass

    def _on_term(self, *_):
        self._stop = True

    # A forked child gets the default SIGTERM back, so a pool's terminate() ends it, unless the job's own code put
    # another handler in place. SIGTERM stays blocked from just before the fork until the child has reset it: a
    # pool that finishes at once terminates workers that may not have run yet, and a SIGTERM caught by the inherited
    # handler in that gap would be lost (the worker then waits for good).
    def _fork_before(self):
        try:
            self._fork_masks[threading.get_ident()] = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGTERM})
        except (ValueError, OSError, AttributeError):
            pass

    def _fork_parent(self):
        old = self._fork_masks.pop(threading.get_ident(), None)
        if old is not None:
            signal.pthread_sigmask(signal.SIG_SETMASK, old)

    def _fork_child(self):
        old = self._fork_masks.pop(threading.get_ident(), None)
        self._fork_masks.clear()
        try:
            if signal.getsignal(signal.SIGTERM) == self._on_term:
                signal.signal(signal.SIGTERM, signal.SIG_DFL)
        except (ValueError, OSError):
            pass
        finally:
            if old is not None:
                signal.pthread_sigmask(signal.SIG_SETMASK, old)   # a SIGTERM that came meanwhile ends it now

    # ---- resume ------------------------------------------------------------------------
    def _latest(self):
        p = os.path.join(self.ckpt_dir, "latest.json")
        try:
            with open(p) as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    def input_path(self, job_id: str, rel: str) -> str:
        """Path of file `rel` (as listed in runs/<job_id>/RUN.json) of an earlier job named in the spec's inputs."""
        base = os.environ.get("COS_INPUTS")
        p = os.path.join(base, job_id, *rel.split("/")) if base else os.path.join("runs", job_id, *rel.split("/"))
        if not os.path.exists(p):
            raise FileNotFoundError(f"{p}: list it in the spec as `- job: {job_id}` with `files: [{rel}]`")
        return p

    def resume_step(self, default: int = 0) -> int:
        """The step to start from: the last completed checkpoint's step, or `default`."""
        lat = self._latest()
        step = int(lat["step"]) if lat else default
        self._resumed_from = step
        self._step = step
        return step

    def latest_ckpt(self):
        """Path passed to checkpoint_done() for the newest checkpoint, or None."""
        lat = self._latest()
        return lat.get("path") if lat else None

    # ---- checkpoints ---------------------------------------------------------------------
    def ckpt_path(self, step: int, suffix: str = "") -> str:
        return os.path.join(self.ckpt_dir, f"ckpt-{int(step):09d}{suffix}")

    def checkpoint_due(self) -> bool:
        if self.should_stop():
            return True
        every = 180.0 if (self.admission and self._latest() is None) else self.every_s
        return time.time() - self._last_ckpt >= every

    def checkpoint_done(self, step: int, path: str | None = None) -> None:
        """Record that a complete checkpoint for `step` exists at `path`; prune older ones (keep_last)."""
        rec = {"step": int(step), "path": path, "t": time.time(), "run": self.run_no}
        tmp = os.path.join(self.ckpt_dir, "latest.json.part")
        with open(tmp, "w") as f:
            json.dump(rec, f)
        os.replace(tmp, os.path.join(self.ckpt_dir, "latest.json"))
        self._last_ckpt = time.time()
        self._prune(path)
        self.heartbeat(step, force=True, event="checkpoint")

    def _prune(self, keep_path):
        names = sorted(n for n in os.listdir(self.ckpt_dir) if n.startswith("ckpt-"))
        keep = set(names[-self.keep_last:]) if self.keep_last > 0 else set(names)
        if keep_path:
            keep.add(os.path.basename(keep_path))
        for n in names:
            if n not in keep:
                p = os.path.join(self.ckpt_dir, n)
                try:
                    if os.path.isdir(p) and not os.path.islink(p):
                        import shutil  # noqa: PLC0415
                        shutil.rmtree(p)
                    else:
                        os.remove(p)
                except OSError:
                    pass

    # ---- heartbeat & stop --------------------------------------------------------------
    def heartbeat(self, step: int, total: int | None = None, force: bool = False, **metrics) -> None:
        self._step = step
        if total is not None:
            self._total = total
        else:
            total = getattr(self, "_total", None)   # e.g. checkpoint lines: keep the last known total
        now = time.time()
        if not self.enabled or not self.hb_path or (not force and now - self._last_hb < self.hb_every_s):
            return
        self._last_hb = now
        clash = [k for k in metrics if k in _RESERVED]
        if clash:
            if not getattr(self, "_warned_clash", False):
                self._warned_clash = True
                print(f"cos-kit: heartbeat metric name(s) {clash} are fields compute-os reads; written as "
                      + ", ".join("m_" + k for k in clash), file=sys.stderr, flush=True)
            metrics = {("m_" + k if k in _RESERVED else k): v for k, v in metrics.items()}
        rec = {**metrics, "t": now, "step": step, "total": total, "run": self.run_no,
               "resumed_from": self._resumed_from, "kit": "cos-kit " + __version__}
        with open(self.hb_path, "a") as f:
            f.write(json.dumps(rec, default=str) + "\n")

    def should_stop(self) -> bool:
        return self._stop or bool(self.stop_path and os.path.exists(self.stop_path))


def _mp_worker() -> bool:
    """This process is a multiprocessing worker, not the job's main process: a spawn or forkserver child importing
    the main module (and with it this kit) before it runs, or a child that imports the kit later."""
    mp = sys.modules.get("multiprocessing.process")
    if mp is None:
        return False
    if getattr(mp.current_process(), "_inheriting", False):
        return True
    parent = getattr(mp, "parent_process", None)
    return bool(parent and parent() is not None)


job = _Job()
