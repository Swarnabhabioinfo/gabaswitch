#!/usr/bin/env python3
"""Experiment 74 -- derive the 20 fresh seeds (F20) from a beacon value, by the declaration's seed rule.

Plan: update_2026-12-02/PLAN.md, section 3.3 (frozen; its SHA-256 is in update_2026-12-02/PLAN.sha256).

The rule (DECLARATION_exp70.md section 3; seeds_from_beacon in experiments/exp70_declared_tests.py) with one extra
exclusion:
    s_i = int(SHA-256(P + ":" + i)[first 8 hexadecimal digits], 16), for i = 1, 2, ...,
    P = the beacon value in lower-case hexadecimal;
    a value is skipped if it was already taken, lies in 1 to 10, or is one of the 40 declared seeds
    (results/exp70_declared_tests.json -> seeds); the first 20 values kept are F20, in that order.

This script reads no network and fetches nothing. It only computes from a value given to it.

Usage
  python3 experiments/exp74_fresh_seeds.py --self-test
        the checks of PLAN.md section 3.3 that need no beacon value: (a) on a fixed test value, two calls return the
        same 20 distinct values, none excluded, all in [0, 2**32); (b) with the extra exclusion empty and n = 40,
        the rule applied to the stored beacon_value of results/exp70_declared_tests.json returns
        seeds_from_beacon(that value, 40), which equals the 40 declared seeds. Prints PASS or FAIL only.
  python3 experiments/exp74_fresh_seeds.py --beacon HEX
        prints the 20 fresh seeds for the beacon value HEX (one per line), after the self-test.
  python3 experiments/exp74_fresh_seeds.py --check-record results/exp75_fresh_seeds.json
        recomputes F20 from the beacon value stored in that record and checks that the record's seeds equal it.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DECLARED_JSON = os.path.join(ROOT, "results", "exp70_declared_tests.json")
TEST_VALUE = hashlib.sha256(b"exp74 fresh-seed code test, not a beacon value").hexdigest() * 2   # 128 hex digits


def _norm(P: str) -> str:
    P = str(P).strip().lower()
    if len(P) < 64 or any(c not in "0123456789abcdef" for c in P):
        raise ValueError("the beacon value must be at least 64 hexadecimal digits")
    return P


def fresh_seeds(P: str, n: int = 20, exclude=()) -> list:
    """The declared rule plus the extra exclusion (PLAN.md section 3.3)."""
    P = _norm(P)
    excl = set(int(x) for x in exclude)
    out, i = [], 0
    while len(out) < n:
        i += 1
        s = int(hashlib.sha256((P + ":" + str(i)).encode("ascii")).hexdigest()[:8], 16)
        if s in out or 1 <= s <= 10 or s in excl:
            continue
        out.append(s)
    return out


def declared_seeds_and_beacon():
    d = json.load(open(DECLARED_JSON))
    return [int(s) for s in d["seeds"]], str(d["beacon_value"])


def self_test(verbose: bool = True) -> bool:
    sys.path[:0] = [ROOT, os.path.join(ROOT, "experiments")]
    declared, beacon = declared_seeds_and_beacon()
    a = fresh_seeds(TEST_VALUE, 20, declared)
    b = fresh_seeds(TEST_VALUE, 20, declared)
    ok_a = (a == b and len(set(a)) == 20 and not (set(a) & set(declared)) and not any(1 <= s <= 10 for s in a)
            and all(0 <= s < 2 ** 32 for s in a))
    # (b) the rule with the extra exclusion empty equals the declared rule and gives the 40 declared seeds.
    # The declared function is re-implemented in experiments/exp70_declared_tests.py; it is imported lazily so that
    # this script can run without the model's dependencies only for (a).
    import exp70_declared_tests as H     # noqa: E402  (imports numpy, scipy and the model package)
    ok_b = fresh_seeds(beacon, 40, ()) == H.seeds_from_beacon(beacon, 40) == declared
    if verbose:
        print(f"(a) deterministic, 20 distinct, none excluded, all in [0, 2**32): {'PASS' if ok_a else 'FAIL'}")
        print(f"(b) empty extra exclusion, n = 40, stored beacon value -> the 40 declared seeds: {'PASS' if ok_b else 'FAIL'}")
    return bool(ok_a and ok_b)


def beacon_from_record(rec: dict) -> str:
    """The beacon value P in a seed record; the record's own key names are tried in a fixed order."""
    for k in ("P", "beacon_value", "outputValue", "output_value", "beacon_output_value"):
        if k in rec and isinstance(rec[k], str):
            return rec[k]
    for k in ("pulse", "beacon", "source_record"):
        if isinstance(rec.get(k), dict):
            try:
                return beacon_from_record(rec[k])
            except KeyError:
                pass
    raise KeyError("no beacon value (P) found in the seed record")


def seeds_from_record(rec: dict) -> list:
    for k in ("seeds", "F20", "fresh_seeds", "seeds_F20"):
        if k in rec and isinstance(rec[k], list):
            return [int(s) for s in rec[k]]
    raise KeyError("no seed list found in the seed record")


def check_record(path: str) -> tuple[bool, list, str]:
    rec = json.load(open(path))
    P = beacon_from_record(rec)
    declared, _ = declared_seeds_and_beacon()
    mine = fresh_seeds(P, 20, declared)
    theirs = seeds_from_record(rec)
    return mine == theirs, mine, _norm(P)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--self-test", action="store_true")
    g.add_argument("--beacon", metavar="HEX")
    g.add_argument("--check-record", metavar="JSON")
    a = ap.parse_args()
    if a.self_test:
        sys.exit(0 if self_test() else 1)
    if not self_test(verbose=False):
        sys.exit("STOPPED: the self-test of the seed rule failed")
    if a.beacon:
        declared, _ = declared_seeds_and_beacon()
        for s in fresh_seeds(a.beacon, 20, declared):
            print(s)
        sys.exit(0)
    ok, mine, P = check_record(a.check_record)
    print(f"seed record {a.check_record}: recomputed from its beacon value: {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)
