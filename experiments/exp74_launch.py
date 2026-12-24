#!/usr/bin/env python3
"""Experiment 74 launcher: run experiments/exp74_part1_reruns.py unchanged, with one task per pool worker process.

Plan: update_2026-12-02/PLAN.md (frozen; its SHA-256 is in update_2026-12-02/PLAN.sha256).

Why it exists
  gabaswitch/neuron.py run_bout calls gabaswitch.utils.seed_numba at every bout. seed_numba compiles a new numba
  function at every call, and each call maps memory that is never released (about 2 memory maps per bout). A worker
  process that runs bouts for about 28 minutes passes the kernel limit vm.max_map_count (65530 on this machine) and
  dies with "LLVM ERROR: Unable to allocate section memory!". This was observed previously
  (update_2026-12-02/runs/NOTE_numba_map_limit.md). exp74_part1_reruns.py keeps one multiprocessing pool per block.
  Blocks 8 to 12 need about 43 to 60 minutes each with 3 workers, so their workers would die; a pool loses the job of
  a dead worker and then waits for it forever. (The D20 run was stopped at the start of block 8
  for this reason, at 16:40 UTC on 2 December 2026; update_2026-12-02/runs/exp74/RUNLOG_exp74.md.)

What it changes
  Only the default of multiprocessing.pool.Pool's maxtasksperchild: None becomes 1. Each task then runs in a new
  process forked from the driver's main process, and that process ends after the one task. The longest exp74 job is
  about 5 minutes, far below the limit.
  Nothing else changes. The driver, the model package and every job function are unchanged, and each job depends only
  on its specification and seed. The launcher runs the driver with runpy.run_path(..., run_name="__main__"), so the
  driver runs exactly as from the command line: its gates, claims, reuse rules, block order, summaries, single rerun of
  a failed job and verification pass. While the driver runs, the launcher is not in sys.modules, so the code stamps
  the driver writes into every job file (the SHA-256 of every project .py file in sys.modules, PLAN.md 4.4) are those
  of the driver run directly. The launcher's own SHA-256 is printed at the start and written to a record file in
  update_2026-12-02/runs/exp74/.

Usage: the driver's own arguments, for example
  python3 experiments/exp74_launch.py --run --set D20 --workers 3
  python3 experiments/exp74_launch.py --smoke --out DIR
"""
import hashlib
import json
import multiprocessing.pool as mpp
import os
import runpy
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DRIVER = os.path.join(HERE, "exp74_part1_reruns.py")
RECORD_DIR = os.path.join(ROOT, "update_2026-12-02", "runs", "exp74")

_POOL_INIT = mpp.Pool.__init__


def _pool_init_one_task(self, processes=None, initializer=None, initargs=(), maxtasksperchild=None, context=None):
    """multiprocessing.pool.Pool.__init__ with maxtasksperchild = 1 when the caller gives none."""
    _POOL_INIT(self, processes, initializer, initargs, 1 if maxtasksperchild is None else maxtasksperchild, context)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_record(rec):
    """A record file that is never overwritten (O_EXCL; a new name on a clash)."""
    os.makedirs(RECORD_DIR, exist_ok=True)
    stem = os.path.join(RECORD_DIR, f"launcher_{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{os.getpid()}")
    for i in range(100):
        path = f"{stem}.json" if i == 0 else f"{stem}_{i}.json"
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o664)
        except FileExistsError:
            continue
        with os.fdopen(fd, "w") as fh:
            json.dump(rec, fh, indent=1)
        return path
    raise RuntimeError("no free record name")


def main():
    mpp.Pool.__init__ = _pool_init_one_task
    rec = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "pid": os.getpid(),
           "launcher": "experiments/exp74_launch.py", "launcher_sha256": sha256_file(os.path.abspath(__file__)),
           "driver": "experiments/exp74_part1_reruns.py", "driver_sha256": sha256_file(DRIVER),
           "driver_arguments": sys.argv[1:],
           "change": "multiprocessing.pool.Pool: maxtasksperchild None -> 1 (one task per worker process); "
                     "nothing else",
           "why": "update_2026-12-02/runs/NOTE_numba_map_limit.md (memory maps of seed_numba are never released)",
           "written_by": "experiments/exp74_launch.py"}
    path = write_record(rec)
    print(f"[exp74 launch {rec['utc']}] driver {rec['driver_sha256'][:12]}... run through the launcher "
          f"{rec['launcher_sha256'][:12]}... with one task per worker process; record "
          f"{os.path.relpath(path, ROOT)}", flush=True)
    sys.argv = [DRIVER] + sys.argv[1:]
    # multiprocessing/__init__.py, imported above, made sys.modules['__mp_main__'] an alias of this launcher module.
    # The alias is removed, so that while the driver runs no project module other than those of a direct run is in
    # sys.modules (runpy installs the driver itself as '__main__'). The fork start method does not use the alias.
    if sys.modules.get("__mp_main__") is sys.modules.get("__main__"):
        del sys.modules["__mp_main__"]
    runpy.run_path(DRIVER, run_name="__main__")


if __name__ == "__main__":
    main()
