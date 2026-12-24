#!/usr/bin/env python3
"""Make the figure set for PLOS Computational Biology: Fig 1 to Fig 5 relabelled, Fig 5 laid out again.

Adapted from update_2026-12-02/plos/rewrite_2026-12-13/figures/make_figures_rewrite.py (R/, not changed); the
measurements (render, trim, TIFF export and its checks, text census, font checks, layout report) are the functions of
update_2026-12-02/plos/inspection_2026-12-10/make_figures_inspection.py (N/), imported read-only after their SHA-256
is checked against the 13 December manifest.

The set (P = update_2026-12-02/plos/panel_2026-12-13):
  Fig1.tif .. Fig5.tif   drawn again by updated copies of the 10 December drawing code, which differ from
                         it only in labels and layout (P/figures/figs_exp70_panel.py and figs_f20_panel.py, made by
                         P/figures/make_panel_copies.py; diffs in P/figures/DIFFS.md):
                           Fig 1  figs_exp70_panel.fig1   (13 December Fig 1)
                           Fig 2  figs_exp70_panel.fig2   (13 December Fig 2)
                           Fig 3  figs_exp70_panel.fig7   (13 December Fig 3 = 10 December Fig 6)
                           Fig 4  figs_f20_panel.fig8     (13 December Fig 4 = 10 December Fig 7)
                           Fig 5  figs_exp70_panel.fig4   (13 December Fig 5 = 10 December Fig 4), panels a to d
                         Each is saved as a vector PDF (P/staging/figures_src/), rendered by Ghostscript at 600 dpi,
                         trimmed to its content, given a 2-pt white border and saved as one-page RGB TIFF with LZW
                         (N's export_tiff, unchanged), with the PLOS checks.
  S1_Fig.pdf .. S10_Fig.pdf   byte copies of R/staging/figures (13 December), unchanged.
  FIGURES_PLOS_MANIFEST.json  in the format of the 13 December manifest; a record, not an upload item.

Per-seed identity values (Fig 5a) are read from a cache made from N/staging/per_seed_values/identity_seeds.npz (the
10 December values) and checked against the reading's means, as N's install_cache does. Nothing in N/, R/, results/,
figures/, analysis/ or submission_ploscb/ is written.

Usage:
  env MPLBACKEND=Agg OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 nice -n 10 \
      python3 -B make_figures_panel.py --work DIR [--out DIR] [--preview DIR] [--replace]
  --out      the staging folder (default P/staging); figures/ and figures_src/ are made inside it.
  --work     a work folder (renders; under P/work/).
  --preview  write a PNG of every redrawn figure at 200 dpi, rendered from its vector source.
"""
import argparse
import copy
import datetime
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys

sys.dont_write_bytecode = True
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
os.environ.setdefault("MPLBACKEND", "Agg")

HERE = os.path.dirname(os.path.abspath(__file__))
ROUND = os.path.dirname(HERE)
R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
PLOS = os.path.join(R, "update_2026-12-02", "plos")
N = os.path.join(PLOS, "inspection_2026-12-10")
RW = os.path.join(PLOS, "rewrite_2026-12-13")
R_SET = os.path.join(RW, "staging", "figures")
CACHE = os.path.join(ROUND, "work", "figures", "cache")
N_CACHE = os.path.join(N, "staging", "per_seed_values")


def rel(p):
    p = os.path.abspath(p)
    return os.path.relpath(p, R) if p.startswith(R + os.sep) else p


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


R_MAN = json.load(open(os.path.join(R_SET, "FIGURES_PLOS_MANIFEST.json"), encoding="utf-8"))
# gate 1: the N modules are those that made the 10 December drawings (hashes kept in the 13 December manifest)
for _name in ("make_figures_inspection.py", "figs_exp70_inspection.py", "figs_f20_inspection.py"):
    _k = rel(os.path.join(N, _name))
    if sha256_file(os.path.join(N, _name)) != R_MAN["code_sha256"][_k]:
        raise SystemExit(f"{_k} differs from the module recorded in the 13 December manifest")
# gate 2: the panel copies are those written by make_panel_copies.py
COPIES = json.load(open(os.path.join(HERE, "panel_copies_record.json"), encoding="utf-8"))
for _name, _r in COPIES.items():
    if sha256_file(os.path.join(HERE, _name)) != _r["sha256"]:
        raise SystemExit(f"P/figures/{_name} is not the file that make_panel_copies.py wrote; run it again")
sys.path.insert(0, N)
sys.path.insert(0, HERE)
import numpy as np                      # noqa: E402
import matplotlib                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt         # noqa: E402
import make_figures_inspection as M     # noqa: E402  (N, read-only: measurements only)
import figs_exp70_panel as X2           # noqa: E402
import figs_f20_panel as F2             # noqa: E402
LIMITS = M.LIMITS
PREVIEW_DPI = 200

# new stem, label, module, function key, panels, 13 December stem, 10 December stem, reads
MAIN = (
    ("Fig1", "Fig 1", "X", "1", "abcde", "Fig1", "Fig1",
     ["results/exp45_multiseed_bank.json", "experiments/exp70_declared_tests.py (the schedule code, panel b)"]),
    ("Fig2", "Fig 2", "X", "2", "abcde", "Fig2", "Fig2",
     ["results/exp70_reading.json (test1)", "results/exp70s_secondary_reading.json (A1, A2)",
      "results/exp70_declared_tests.json (adult sharpness by seed)"]),
    ("Fig3", "Fig 3", "X", "7", "abcd", "Fig3", "Fig6",
     ["results/exp70_reading.json (test1, verdicts.test1)", "results/exp70s_secondary_reading.json (A4, A6, N5, "
      "robustness)"]),
    ("Fig4", "Fig 4", "F", "8", "abcdef", "Fig4", "Fig7",
     ["results/exp75_tables_D20_F20.json (one_table.rows)", "results/exp75_transcript_fits.json (the pre-specified "
      "half-rise, panel e)"]),
    ("Fig5", "Fig 5", "X", "4", "abcd", "Fig5", "Fig4",
     ["results/exp70_reading.json (test3, verdicts.test3)",
      "results/exp70_raw/seed*.npz (identity by seed, panel a; the 10 December per-seed values, cached)"]),
)
SUPP = tuple(f"S{n}_Fig.pdf" for n in range(1, 11))
# an overlap of text boxes that the 10 December drawing already had (the subscript of E_GABA in a bold heading
# reaches 1.0 pt into the box of the row below; the glyphs do not touch), accepted as before
KNOWN_OVERLAPS = {("Caps on immature GABA ($\\mathbf{E_{GABA}}$)", "Cap at −60 mV before 46 pcw")}


class Stop(Exception):
    pass


def install_identity_cache(record):
    """N's install_cache for identity_seeds, applied to the panel module: the cached per-seed values must average to
    the reading's values, or the run stops."""
    os.makedirs(CACHE, exist_ok=True)
    p = os.path.join(CACHE, "identity_seeds.npz")
    if not os.path.exists(p):
        shutil.copyfile(os.path.join(N_CACHE, "identity_seeds.npz"), p)
    if sha256_file(p) != sha256_file(os.path.join(N_CACHE, "identity_seeds.npz")):
        raise Stop("the identity cache differs from the 10 December per-seed values")

    def identity_seeds(c):
        with np.load(p) as z:
            out = {k: z[k] for k in z.files}
        for k, v in out.items():
            if not X2.close(float(np.mean(v)), X2.get(c.R, f"test3.identity.{k}.point")):
                raise Stop(f"cached identity {k} does not average to the reading's value")
        record["identity_seeds"] = (f"read from {rel(p)} (a copy of {rel(os.path.join(N_CACHE, 'identity_seeds.npz'))}"
                                    ", the 10 December values); means checked against the reading")
        return out
    X2.identity_seeds = identity_seeds


def load_context():
    a = argparse.Namespace(results=X2.RESULTS, synthetic=False)
    c = X2.load_inputs(a, ["1", "2", "4", "7"])
    d, tinfo = F2.transcripts()
    T = json.load(open(F2.TABLES_DEFAULT))
    T["figure_inputs"] = {"baseline_kcc2_midpoint_pcw": tinfo["baseline_params"]["kcc2_midpoint_pcw"]}
    return {"c": c, "T": T}


def draw(entry, ctx):
    stem, label, mod, key = entry[:4]
    if mod == "X":
        return X2.FIGS[key](ctx["c"]), None
    T = ctx["T"]
    return F2.fig8(T, T.get("sets") or ["D20"])


def preview(pdf, png):
    r = subprocess.run(["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=png16m", f"-r{PREVIEW_DPI}",
                        "-dTextAlphaBits=4", "-dGraphicsAlphaBits=4", f"-sOutputFile={png}", pdf],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise Stop(f"preview failed for {pdf}: {r.stderr[:300]}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(ROUND, "staging"))
    ap.add_argument("--work", required=True)
    ap.add_argument("--preview", default=None)
    ap.add_argument("--replace", action="store_true")
    ap.add_argument("--role", default="make_figures")
    a = ap.parse_args(argv)
    t0 = utc()
    out_root = os.path.abspath(a.out)
    for bad in ("figures", "tools", "results", "submission_ploscb", "experiments", "gabaswitch", "analysis", "data"):
        if out_root == os.path.join(R, bad) or out_root.startswith(os.path.join(R, bad) + os.sep):
            raise SystemExit(f"--out may not lie in {bad}/")
    for ro in (N, RW):
        if out_root == ro or out_root.startswith(ro + os.sep):
            raise SystemExit("--out may not lie in a read-only round folder")
    work = os.path.abspath(a.work)
    stage = os.path.join(work, "stage")
    if os.path.isdir(stage):
        shutil.rmtree(stage)
    os.makedirs(os.path.join(stage, "figures"))
    os.makedirs(os.path.join(stage, "figures_src"))
    if a.preview:
        os.makedirs(a.preview, exist_ok=True)
    # gate 3: the 13 December set equals its manifest
    for name, sha in R_MAN["outputs_sha256"].items():
        if sha256_file(os.path.join(R_SET, name)) != sha:
            raise SystemExit(f"{rel(os.path.join(R_SET, name))} differs from the 13 December manifest")
    r_main = {r_["file"]: r_ for r_ in R_MAN["main_figures"]}
    r_supp = {r_["file"]: r_ for r_ in R_MAN["supporting_figures"]}
    cache_record = {}
    install_identity_cache(cache_record)
    ctx = load_context()
    main_recs, supp_recs, outputs, all_ok, log = [], [], {}, True, []

    # ---- Fig 1 to Fig 5: drawn by the panel copies
    for e in MAIN:
        stem, label, mod, key, panels, stem13, stem10, reads = e
        fig, info = draw(e, ctx)
        layout = M.text_layout_report(fig)
        size_mm = [round(float(v) * 25.4, 1) for v in fig.get_size_inches()]
        pdf = os.path.join(stage, "figures_src", f"{stem}.pdf")
        X2.save_pdf(fig, pdf, label)
        plt.close(fig)
        facts, census = M.pdf_facts(pdf), M.text_census(pdf)
        fchecks, ok = M.font_checks(census, facts, "main")
        letters = layout["bold_letters"]
        letters_ok = letters == sorted(panels) and all(x in census["panel_letters"] for x in letters)
        overlaps = [p_ for p_ in layout["overlapping_upright_pairs_pt"] if (p_[0], p_[2]) not in KNOWN_OVERLAPS]
        known = [p_ for p_ in layout["overlapping_upright_pairs_pt"] if (p_[0], p_[2]) in KNOWN_OVERLAPS]
        trec, tok = M.export_tiff(pdf, stem, os.path.join(stage, "figures"), work)
        drawn_by = (f"{rel(os.path.join(HERE, 'figs_exp70_panel.py' if mod == 'X' else 'figs_f20_panel.py'))} "
                    f"{X2.FIGS[key].__name__ if mod == 'X' else 'fig8'}")
        rec = {"label": label, "file": f"{stem}.tif", "drawn_by": drawn_by,
               "earlier_drawing": (f"the 13 December {stem13}.tif, a byte copy of the 10 December {stem10}.tif, drawn "
                                   f"by {rel(os.path.join(N, 'figs_exp70_inspection.py' if mod == 'X' else 'figs_f20_inspection.py'))} "
                                   f"{X2.FIGS[key].__name__ if mod == 'X' else 'fig8'}"),
               "reads": reads, "page_mm": size_mm,
               "fonts": {"font_used": X2.FONT, "fonts_in_file": census["fonts"], "sizes_pt": census["sizes_pt"],
                         "glyphs_by_font_and_size": census["glyphs_by_font_and_size"],
                         "smallest_text_pt": min(census["sizes_pt"]) if census["sizes_pt"] else None},
               "panel_letters": {"printed": letters, "expected": sorted(panels),
                                 "read_from": "the drawing's bold one-letter text objects; each is also found as a "
                                              "bold one-letter span in the written file",
                                 "result": "pass" if letters_ok else "fail"},
               "layout_aid": {"text_off_page": layout["off_page"],
                              "overlapping_upright_text_boxes": overlaps,
                              "overlap_kept_from_10_december": known}}
        rec["source"] = {"path": None, "sha256": sha256_file(pdf), "type": "pdf",
                         **{k: facts[k] for k in ("bytes", "pages", "width_pt", "height_pt", "pdf_title_metadata",
                                                  "fonts_all_embedded")}}
        rec.update(trec)
        rec["checks"] = trec["checks"] + fchecks
        rec["made_by"] = (f"{rel(__file__)}: drawn by {drawn_by} as a vector PDF, rendered by Ghostscript at "
                          f"{M.DPI} dpi, trimmed and given a 2-pt white border (export_tiff of "
                          f"{rel(os.path.join(N, 'make_figures_inspection.py'))})")
        rec["replaces"] = {"file": rel(os.path.join(R_SET, f"{stem13}.tif")),
                           "sha256": R_MAN["outputs_sha256"][f"{stem13}.tif"],
                           "what_changed": "labels and layout only (P/figures/labels_final.json, P/figures/DIFFS.md)"
                                           + ("; panel e, which held no data, removed and the panels laid out again "
                                              "as a to d" if stem == "Fig5" else "")}
        if info is not None:
            rec["drawing_record"] = {k: v for k, v in info.items() if k != "cells"}
        ok = ok and tok and letters_ok and not layout["off_page"] and not overlaps
        ok = ok and facts["pdf_title_metadata"] == label and not census["printed_figure_labels"]
        rec["status"] = "pass" if ok else "fail"
        all_ok = all_ok and ok
        outputs[f"{stem}.tif"] = trec["output"]["sha256"]
        main_recs.append(rec)
        if a.preview:
            preview(pdf, os.path.join(a.preview, f"{stem}.png"))
        bad = [c["check"] for c in rec["checks"] if c["result"] != "pass"]
        log.append(f"{stem}: {rec['status']}; page {size_mm} mm; content {trec['output']['content_cm']} cm; file "
                   f"{trec['output']['file_cm']} cm; {trec['output']['bytes']} bytes; sizes {census['sizes_pt']}; "
                   f"fonts {census['fonts']}; letters {''.join(letters)}; off page {layout['off_page']}; new overlaps "
                   f"{overlaps}" + (f"; FAILED {bad}" if bad else ""))

    # ---- S1 to S10 Fig: byte copies of the 13 December files
    for name in SUPP:
        src = os.path.join(R_SET, name)
        dst = os.path.join(stage, "figures", name)
        shutil.copyfile(src, dst)
        orec = copy.deepcopy(r_supp[name])
        facts, census = M.pdf_facts(dst), M.text_census(dst)
        fchecks, ok = M.font_checks(census, facts, "supporting")
        ok = ok and sha256_file(dst) == R_MAN["outputs_sha256"][name]
        orec["copied_from_13_december"] = {"file": rel(src), "sha256": R_MAN["outputs_sha256"][name],
                                           "how": "byte for byte"}
        orec["remeasured_panel_round"] = {"checks": fchecks, "fonts": census["fonts"], "sizes_pt": census["sizes_pt"]}
        orec["made_by"] = f"{rel(__file__)}: byte copy of the 13 December file {name} ({orec['made_by']})"
        orec["status"] = "pass" if ok else "fail"
        all_ok = all_ok and ok
        outputs[name] = sha256_file(dst)
        supp_recs.append(orec)
        log.append(f"{name}: copied; {orec['status']}; {facts['bytes']} bytes; fonts {census['fonts']} "
                   f"{census['sizes_pt']} pt")
    for line in log:
        print(line)
    if not all_ok:
        bad = [(r_["label"], [c["check"] for c in r_["checks"] if c["result"] != "pass"]) for r_ in
               main_recs + supp_recs if r_.get("status") != "pass"]
        print("a check failed; nothing written to --out:", bad)
        return 1

    # ---- the staging folders and the manifest
    fig_dir, src_dir = os.path.join(out_root, "figures"), os.path.join(out_root, "figures_src")
    for d in (fig_dir, src_dir):
        if os.path.isdir(d):
            if not a.replace:
                raise SystemExit(f"{d} exists; pass --replace")
            shutil.rmtree(d)
        os.makedirs(d)
    for sub, d in (("figures", fig_dir), ("figures_src", src_dir)):
        for n in sorted(os.listdir(os.path.join(stage, sub))):
            shutil.copyfile(os.path.join(stage, sub, n), os.path.join(d, n))
    for rec in main_recs:
        rec["source"]["path"] = rel(os.path.join(src_dir, rec["file"].replace(".tif", ".pdf")))
    inputs = dict(R_MAN["inputs_sha256"])
    for k in list(inputs):
        p = os.path.join(R, k)
        if os.path.isfile(p) and sha256_file(p) != inputs[k]:
            raise SystemExit(f"an input of the 13 December set changed: {k}")
    inputs[rel(os.path.join(CACHE, "identity_seeds.npz"))] = sha256_file(os.path.join(CACHE, "identity_seeds.npz"))
    code = {rel(p): sha256_file(p) for p in (
        os.path.abspath(__file__), os.path.join(HERE, "make_panel_copies.py"), os.path.join(HERE, "figs_exp70_panel.py"),
        os.path.join(HERE, "figs_f20_panel.py"), os.path.join(HERE, "compare_figure_values_panel.py"))
        if os.path.exists(p)}
    code.update(R_MAN["code_sha256"])
    cmp_path = os.path.join(out_root, "VALUE_COMPARISON.json")
    comparison = "not found when this manifest was written"
    if os.path.exists(cmp_path):
        cj = json.load(open(cmp_path, encoding="utf-8"))
        same = cj.get("staged_sha256") == outputs
        comparison = {"file": rel(cmp_path), "sha256": sha256_file(cmp_path), "summary": cj.get("summary"),
                      "compared_the_files_of_this_manifest": same}
        if not same:
            comparison["note"] = "the comparison was made on other files; run compare_figure_values_panel.py again"
    r_man_path = os.path.join(R_SET, "FIGURES_PLOS_MANIFEST.json")
    order = [f"Fig{k}.tif" for k in range(1, 6)] + list(SUPP)
    manifest = {
        "what": "PLOS Computational Biology figure files for PLOS Computational Biology: Fig1.tif to "
                "Fig5.tif and S1_Fig.pdf to S10_Fig.pdf. Fig 1 to Fig 5 are the 13 December figures drawn again with "
                "new labels and layout (Fig 5 without its panel e, which held no data); S1 to S10 Fig are the 13 "
                "December files, byte for byte. No plotted value changed (see value_comparison).",
        "made_by": f"{rel(__file__)}, run by the step named in 'role'; the checks below are measurements written by "
                   "the script",
        "role": a.role, "utc_start": t0, "utc_end": utc(),
        "script": rel(__file__), "script_sha256": sha256_file(os.path.abspath(__file__)),
        "tools": M.tool_versions(),
        "rules": "update_2026-12-02/plos/PLOS_REQUIREMENTS.md, R8.6 to R8.13, R10.1, R10.2; "
                 "update_2026-12-02/plos/panel_2026-12-13/BRIEF_PANEL.md section 6, rule 3; "
                 "update_2026-12-02/plos/panel_2026-12-13/DECISIONS.md section 5 and D2",
        "limits": LIMITS,
        "font": dict(R_MAN["font"]),
        "upload_items": order,
        "not_an_upload_item": "FIGURES_PLOS_MANIFEST.json",
        "checks_passed": True,
        "per_seed_values": cache_record or "not used",
        "renumbering": {"Fig1.tif .. Fig5.tif": "the numbers of 13 December, unchanged",
                        "S1_Fig.pdf .. S10_Fig.pdf": "the same files (13 December)"},
        "labels": "P/figures/labels_final.json (every changed label, old and new as drawn; every listed label not "
                  "changed, with its reason)",
        "inputs_sha256": inputs, "code_sha256": code, "outputs_sha256": outputs,
        "main_figures": main_recs, "supporting_figures": supp_recs,
        "value_comparison": comparison,
        "supporting_figures_note": "S1 to S10 Fig are the vector PDFs of the 13 December set, byte for byte (see that "
                                   "manifest's note for how each was made)",
        "history": [{"replaced_set": "earlier figure set",
                     "manifest": rel(r_man_path), "manifest_sha256": sha256_file(r_man_path),
                     "made_by": R_MAN.get("made_by"), "utc_end": R_MAN.get("utc_end"),
                     "outputs_sha256": R_MAN.get("outputs_sha256")}] + R_MAN.get("history", []),
    }
    with open(os.path.join(fig_dir, "FIGURES_PLOS_MANIFEST.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1, ensure_ascii=False, default=float)
    print(f"wrote {len(outputs)} figure files and FIGURES_PLOS_MANIFEST.json to {fig_dir}; sources in {src_dir}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Stop as e:
        print("STOP:", e)
        sys.exit(2)
