#!/usr/bin/env python3
"""Runner for experiment 75: the result jobs of experiments/exp75_new_runs.py, each in its own fresh process.


Why this file exists. gabaswitch.neuron.run_bout calls gabaswitch.utils.seed_numba at every bout, and seed_numba defines
and compiles a new Numba function at every call. Each one maps new executable memory that is never released, so a
long-lived worker process passes the kernel's limit of memory maps (vm.max_map_count, 65,530 here) after about 28
minutes of bouts and dies with "LLVM ERROR: Unable to allocate section memory". A multiprocessing pool then loses the
job in progress and waits for it forever. The model package may not be changed (BRIEF rule 3), and the harness
experiments/exp75_new_runs.py is frozen (its SHA-256 is in update_2026-12-02/runs/exp75/hashes.log). This runner calls
the harness's own job function, exp75_new_runs.run_job, unchanged, but starts every job in a new forked process (at
most 3 at a time), so no process lives long enough to reach the limit. A job's result depends only on its spec and seed
(each development builds its own generators), so where a job runs does not change any value. A job whose process dies
without writing its file is rerun once from identical inputs and reported (declaration section 11).

Usage (same environment prefix as exp75_new_runs.py):
  exp75_runner.py --set D20|F20 [--blocks 3,4,5,6,7] [--workers 3]
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__))]

import argparse, datetime as dt, multiprocessing as mp, time  # noqa: E401

import exp75_new_runs as E75


def _child(args):
    try:
        E75.run_job(args)
        os._exit(0)
    except BaseException:
        os._exit(3)


def main(set_name: str, blocks: list, n_workers: int):
    E75.start_asserts()
    os.makedirs(E75.RUNLOG, exist_ok=True)
    logf = os.path.join(E75.RUNLOG, f"run_{set_name}.log")
    jobs = E75.jobs_for(set_name, blocks)
    sets_used = sorted({j[3] for j in jobs})
    stamps = {s: E75.base_stamps(s, E75.seed_set(s), sorted({j[1] for j in jobs if j[3] == s}), n_workers)
              for s in sets_used}
    chk = os.path.join(E75.RES, f"exp75_checks_{set_name}.json")
    import json
    if not os.path.exists(chk) or not json.load(open(chk)).get("all_gates_pass"):
        sys.exit(f"REFUSED: block 1 checks for {set_name} have not passed ({chk})")
    if 7 in blocks and not os.path.exists(E75.FIT_JSON):
        sys.exit("REFUSED: FIT1 needs FIT0 (results/exp75_transcript_fits.json)")
    if any(j[1] == "A4c" for j in jobs):
        E75.log(logf, f"runner: A4c input copy: {E75.ensure_a4c_copy()}")
    for b in blocks:
        for s in sets_used:
            if any(j[0] == b and j[3] == s for j in jobs):
                E75.log(logf, f"runner: claim exp75.b{b}.{s}: {E75.claim(f'exp75.b{b}', s)}")
    guard0 = E75.results_guard()
    todo = []
    for b, spec, seed, s in jobs:
        ok = E75.existing_ok(E75.RES, s, spec, seed, stamps[s])
        if not ok:
            todo.append((b, spec, seed, s))
    E75.log(logf, f"runner (one fresh process per job; harness {E75.sha256_file(E75.__file__)[:12]}, runner "
                  f"{E75.sha256_file(os.path.abspath(__file__))[:12]}): {len(todo)} jobs to run "
                  f"({sum(E75.units(j[1]) for j in todo):.0f} u) in blocks {blocks} on {n_workers} workers; "
                  f"{len(jobs) - len(todo)} valid job files reused")
    ctx = mp.get_context("fork")
    t_start = time.time()
    block_left = {b: sum(1 for j in todo if j[0] == b) for b in blocks}
    done_u, first_logged = 0.0, False

    def run_all(items, label):
        nonlocal done_u, first_logged
        queue = list(items)
        running = {}
        lost = []
        while queue or running:
            while queue and len(running) < n_workers:
                b, spec, seed, s = queue.pop(0)
                args = (s, spec, seed, E75.RES, E75.GRID.tolist(), E75.E50.N_REPAIR_EPOCHS, stamps[s])
                p = ctx.Process(target=_child, args=(args,))
                p.start()
                running[p.pid] = (p, (b, spec, seed, s), time.time())
            time.sleep(0.5)
            for pid in list(running):
                p, job, t0 = running[pid]
                if p.is_alive():
                    continue
                p.join()
                del running[pid]
                b, spec, seed, s = job
                found = E75.existing_ok(E75.RES, s, spec, seed, stamps[s])
                d = os.path.join(E75.RES, f"exp75_raw_{s}", spec)
                cands = sorted(f for f in os.listdir(d) if f.startswith(f"seed{seed}.") and f.endswith(".json")) \
                    if os.path.isdir(d) else []
                if found:
                    status = "ok"
                elif cands:
                    status = "failed (job file written with status failed)"
                else:
                    status = f"lost (process exit code {p.exitcode}; no job file)"
                    lost.append(job)
                done_u += E75.units(spec)
                if label == "main":
                    block_left[b] -= 1
                E75.log(logf, f"{label}: done b{b} {s} {spec} seed {seed}: {status} in {time.time() - t0:.0f} s")
                if status != "ok" and not status.startswith("lost") and label == "main":
                    lost.append(job)
                if label == "main" and block_left[b] == 0:
                    g = E75.results_guard()
                    E75.log(logf, f"runner: block {b} finished; results guard {'unchanged' if g == guard0 else 'CHANGED'}")
                    if g != guard0:
                        for q, _, _ in running.values():
                            q.join()
                        sys.exit("STOPPED: an existing results/exp70*-exp73* JSON file changed during the run")
                    if not first_logged:
                        el = time.time() - t_start
                        spu = el * n_workers / max(done_u, 1e-9)
                        rem = sum(E75.units(j[1]) for j in todo) - done_u
                        end = dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=rem * spu / n_workers)
                        E75.log(logf, f"runner: timing after block {b}: {spu:.2f} s per unit per worker; projected end "
                                      f"{end.strftime('%Y-%m-%dT%H:%M:%SZ')}")
                        first_logged = True
        return lost

    redo = run_all(todo, "main")
    if redo:
        E75.log(logf, f"runner: {len(redo)} jobs crashed, were lost or failed; each is rerun once from identical inputs "
                      f"(declaration section 11): {[(j[1], j[2]) for j in redo]}")
        still = run_all(redo, "rerun")
        if still:
            E75.log(logf, f"runner: still not done after one rerun: {[(j[1], j[2]) for j in still]}")
    g = E75.results_guard()
    E75.log(logf, f"end of run (runner); results guard {'unchanged' if g == guard0 else 'CHANGED'}; wall "
                  f"{time.time() - t_start:.0f} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=("D20", "F20"), required=True)
    ap.add_argument("--blocks", default="3,4,5,6,7")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    if a.workers > 3:
        ap.error("at most 3 worker processes per run")
    bl = [int(x) for x in a.blocks.split(",") if x.strip()]
    if set(bl) - {3, 4, 5, 6, 7}:
        ap.error("result blocks are 3 to 7")
    main(a.set, bl, a.workers)
