#!/usr/bin/env python3
"""Export S3 Data (nine public columns) and full companion CSV.

Strips the 3 internal
pipeline-provenance columns (reading_key, source_file, source_field)" and to "rename arm -> condition", leaving
"experiment, set, spec_id, spec_name, seed_position, seed, condition, adult_epochs_gain, adult_sharpness".
Input: CU/staging/start/data/S3_Data.csv, the byte copy of the supporting-information review round's S3 Data (SHA-256
fixed below). Outputs:
  CU/staging/data/S3_Data.csv                 the uploaded file: the nine columns, every value as in the input
                                              (strings copied, not re-read as numbers), "arm" renamed "condition",
                                              and the one spec_name that pointed to part a of S9 Table without that pointer (SPEC_NAME_FIX)
  CU/deposit_data/S3_Data_with_sources.csv    byte copy of the input (all 12 columns), for the project deposit
  CU/staging/data/S3_Data_check.json          what was checked
usage: python3 -B -I make_s3_data_si_cuts.py
"""
import csv
import datetime
import hashlib
import io
import json
import os
import shutil
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
CU = os.path.join(ROOT, "update_2026-12-02", "plos", "si_cuts_2026-12-19")
SRC = os.path.join(CU, "staging", "start", "data", "S3_Data.csv")
SRC_SHA = "0476c78af86a60b26726cca41413e6572aaca52f268cc3e78f7ea46d6aecb24d"
OUT = os.path.join(CU, "staging", "data", "S3_Data.csv")
DEP = os.path.join(CU, "deposit_data", "S3_Data_with_sources.csv")
CHECK = os.path.join(CU, "staging", "data", "S3_Data_check.json")
KEEP = ["experiment", "set", "spec_id", "spec_name", "seed_position", "seed", "arm", "adult_epochs_gain",
        "adult_sharpness"]
RENAME = {"arm": "condition"}
DROP = ["reading_key", "source_file", "source_field"]
SPEC_NAME_FIX = {
    "Declared arms (core) on this set; their quantities are the D20 and F20 rows of part a of S9 Table":
    "Declared arms (core) on this set"}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def stop(m):
    sys.exit("STOP: " + m)


def main():
    raw = open(SRC, "rb").read()
    if sha(raw) != SRC_SHA:
        stop("the input is not the review round's S3 Data")
    text = raw.decode("utf-8")
    if "\r" in text:
        stop("unexpected carriage returns")
    rows = list(csv.reader(io.StringIO(text, newline="")))
    head, body = rows[0], rows[1:]
    if head != KEEP[:6] + ["arm"] + KEEP[7:] + DROP:
        stop("unexpected header: %s" % head)
    idx = [head.index(c) for c in KEEP]
    out_head = [RENAME.get(c, c) for c in KEEP]
    fixed = 0
    out_rows = []
    for r in body:
        if len(r) != len(head):
            stop("a row has %d fields" % len(r))
        o = [r[i] for i in idx]
        if o[3] in SPEC_NAME_FIX:
            o[3] = SPEC_NAME_FIX[o[3]]
            fixed += 1
        out_rows.append(o)
    buf = io.StringIO(newline="")
    w = csv.writer(buf, lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
    w.writerow(out_head)
    w.writerows(out_rows)
    new = buf.getvalue().encode("utf-8")
    # checks: re-read; the same rows in the same order; every kept value equal to the input's
    back = list(csv.reader(io.StringIO(new.decode("utf-8"), newline="")))
    if back[0] != ["experiment", "set", "spec_id", "spec_name", "seed_position", "seed", "condition",
                   "adult_epochs_gain", "adult_sharpness"]:
        stop("header written wrong")
    if len(back) - 1 != len(body):
        stop("row count changed")
    changed_cells = 0
    for r_in, r_out in zip(body, back[1:]):
        for j, i in enumerate(idx):
            if r_out[j] != r_in[i]:
                if j == 3 and r_in[i] in SPEC_NAME_FIX and r_out[j] == SPEC_NAME_FIX[r_in[i]]:
                    changed_cells += 1
                    continue
                stop("a value changed: %s -> %s" % (r_in[i], r_out[j]))
    if any("S9 Table" in r[3] or "part a of" in r[3] for r in back[1:]):
        stop("a spec_name still points to part a of S9 Table")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    os.makedirs(os.path.dirname(DEP), exist_ok=True)
    open(OUT, "wb").write(new)
    shutil.copyfile(SRC, DEP)
    if sha(open(DEP, "rb").read()) != SRC_SHA:
        stop("the deposit copy differs from the input")
    rec = {"what": "S3 Data export: nine public columns ('arm' renamed 'condition'); the full "
                   "file with its three source columns goes to the project deposit",
           "made_by": "update_2026-12-02/plos/si_cuts_2026-12-19/tools/make_s3_data_si_cuts.py",
           "script_sha256": sha(open(os.path.abspath(__file__), "rb").read()),
           "written_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "input": os.path.relpath(SRC, ROOT), "input_sha256": SRC_SHA, "rows": len(body),
           "columns_kept": KEEP, "renamed": RENAME, "columns_dropped": DROP,
           "spec_name_changed": {"from_to": SPEC_NAME_FIX, "rows": fixed,
                                 "why": "aligned with final supporting-table numbering"},
           "cells_compared": len(body) * len(KEEP), "cells_changed": changed_cells,
           "output": os.path.relpath(OUT, ROOT), "output_sha256": sha(new), "output_bytes": len(new),
           "input_bytes": len(raw), "deposit_copy": os.path.relpath(DEP, ROOT), "deposit_copy_sha256": SRC_SHA}
    json.dump(rec, open(CHECK, "w", encoding="utf-8"), indent=1)
    print("S3 Data: %d rows, %d -> %d bytes, %d spec_name cells changed; sha256 %s" % (len(body), len(raw), len(new),
                                                                                   changed_cells, sha(new)))


if __name__ == "__main__":
    main()
