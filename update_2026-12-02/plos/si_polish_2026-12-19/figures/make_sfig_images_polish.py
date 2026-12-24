"""Draw the images of S1 to S7 Fig for PLOS Computational Biology, with the printed labels in the main text's terms, and
prove that every plotted value is unchanged.


For each supporting figure:
  1. the 13 December image is drawn again by its unchanged code (inspection_2026-12-10/figs_exp70_inspection.py,
     figs_f20_inspection.py, rewrite_2026-12-13/figures/figs_exp76_rewrite.py; their hashes are checked against the
     13 December figure manifest) and saved with its old label; the file must equal the 13 December file
     (rewrite_2026-12-13/staging/figures/S<old>_Fig.pdf) byte for byte, or the script stops;
  2. the image is drawn by the round's copy of that code (PL/figures/figs_*_polish.py, made by make_polish_copies.py;
     hashes checked against its record) and saved as PL/staging/sfig_images/S<n>_Fig_image.pdf;
  3. every value-carrying object of the two drawings (lines, markers, error bars, bands, bars, spans; functions
     copied unchanged from panel_2026-12-13/figures/compare_figure_values_panel.py) is compared: the multisets must be
     equal. For S5 Fig, panel a must equal the old panel a, and panel b must equal the old panel d's columns 1-3, 7
     and 8 moved to positions 1-5 (the three clamp-on columns are not drawn), with nothing else;
  4. the printed text of the new drawing is searched for condition codes and old words, and its layout is checked
     (text off the page, overlapping upright text) with the inspection round's own report.
Per-seed decoding values for S2 Fig are read from a copy of inspection_2026-12-10/staging/per_seed_values/ (the
inspection driver's cache; means checked against the reading by the driver's own function); step 1 shows that they
are the values drawn before. Writes only inside PL: the images, PL/work/figures/ and PL/figures/previews/, and the
record PL/figures/sfig_images_record.json.
usage: OMP_NUM_THREADS=1 python3 -B -I make_sfig_images_polish.py
"""
import collections
import datetime
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", ".."))
PLOS = os.path.join(ROOT, "update_2026-12-02", "plos")
N = os.path.join(PLOS, "inspection_2026-12-10")
RW = os.path.join(PLOS, "rewrite_2026-12-13")
PL = os.path.join(PLOS, "si_polish_2026-12-19")
HERE = os.path.join(PL, "figures")
R_STAGE = os.path.join(RW, "staging", "figures")
MAN13 = os.path.join(R_STAGE, "FIGURES_PLOS_MANIFEST.json")
COPIES = os.path.join(HERE, "polish_copies_record.json")
IMAGES = os.path.join(PL, "staging", "sfig_images")
WORK = os.path.join(PL, "work", "figures")
PREVIEWS = os.path.join(HERE, "previews")
RECORD = os.path.join(HERE, "sfig_images_record.json")
READING76 = os.path.join(ROOT, "results", "exp76_reading.json")

if datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d") != "2026-12-19":
    sys.exit("date guard: this script belongs to 19 December 2026 (UTC)")
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")


def sha(b):
    return hashlib.sha256(b).hexdigest()


def sha_file(p):
    return sha(open(p, "rb").read())


def rel(p):
    p = os.path.abspath(p)
    return os.path.relpath(p, ROOT) if p.startswith(ROOT + os.sep) else p


MAN = json.load(open(MAN13, encoding="utf-8"))
for _p in (os.path.join(N, "make_figures_inspection.py"), os.path.join(N, "figs_exp70_inspection.py"),
           os.path.join(N, "figs_f20_inspection.py"), os.path.join(RW, "figures", "figs_exp76_rewrite.py")):
    if sha_file(_p) != MAN["code_sha256"][rel(_p)]:
        sys.exit("%s differs from the module named in the 13 December manifest" % rel(_p))
CREC = json.load(open(COPIES, encoding="utf-8"))
for _c in CREC["copies"]:
    if sha_file(os.path.join(ROOT, _c["copy"])) != _c["copy_sha256"]:
        sys.exit("%s differs from the copy that make_polish_copies.py wrote" % _c["copy"])

sys.path.insert(0, N)
sys.path.insert(0, os.path.join(RW, "figures"))
import numpy as np                      # noqa: E402
import matplotlib                       # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt         # noqa: E402
from matplotlib.collections import LineCollection, PathCollection, PolyCollection   # noqa: E402
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle                    # noqa: E402
import make_figures_inspection as M     # noqa: E402  (imports figs_exp70_inspection as X, figs_f20_inspection as F)
import figs_exp76_rewrite as S0         # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


X1 = load("figs_exp70_polish", os.path.join(HERE, "figs_exp70_polish.py"))
F1 = load("figs_f20_polish", os.path.join(HERE, "figs_f20_polish.py"))
S1M = load("figs_exp76_polish", os.path.join(HERE, "figs_exp76_polish.py"))
X0, F0 = M.X, M.F


# ---------------------------------------------------------------------------------------------------------------- #
# copied unchanged from panel_2026-12-13/figures/compare_figure_values_panel.py (itself copied from the rewrite and
# inspection rounds' compare_figure_values scripts)
# ---------------------------------------------------------------------------------------------------------------- #
def coord_system(artist, ax):
    t = artist.get_data_transform() if hasattr(artist, "get_data_transform") else artist.get_transform()
    if t is ax.transData:
        return "xy"
    if t is ax.get_xaxis_transform(which="grid") or t is ax.get_xaxis_transform():
        return "x"
    if t is ax.get_yaxis_transform(which="grid") or t is ax.get_yaxis_transform():
        return "y"
    return None


def arr(a):
    return np.ascontiguousarray(np.asarray(a, dtype=float))


def objects(fig):
    """Every value-carrying object of a drawing: (kind, coordinates that are data, float64 array, axes index)."""
    out = []
    for i, ax in enumerate(fig.axes):
        for ln in ax.lines:
            cs = coord_system(ln, ax)
            x, y = arr(ln.get_xdata(orig=True)), arr(ln.get_ydata(orig=True))
            if cs is None or x.size == 0:
                continue
            has_line = ln.get_linestyle() not in ("None", "none", " ", "")
            has_marker = ln.get_marker() not in ("None", "none", None, "", " ")
            kind = "line" if has_line and not has_marker else "markers" if has_marker and not has_line else \
                "line+markers"
            data = np.stack([x, y], 1) if cs == "xy" else (x[:, None] if cs == "x" else y[:, None])
            if cs != "xy":
                data = np.unique(data, axis=0)
            out.append((kind, cs, data, i))
        for col in ax.collections:
            if col.get_transform() is not ax.transData and not isinstance(col, PathCollection):
                continue
            if isinstance(col, LineCollection):
                for seg in col.get_segments():
                    out.append(("errorbar", "xy", arr(seg), i))
            elif isinstance(col, PathCollection):
                if col.get_offset_transform() is ax.transData:
                    out.append(("scatter", "xy", arr(col.get_offsets()), i))
            elif isinstance(col, PolyCollection):
                for p in col.get_paths():
                    out.append(("band", "xy", arr(p.vertices), i))
        for p in ax.patches:
            if isinstance(p, FancyBboxPatch):
                continue
            cs = coord_system(p, ax)
            if cs is None:
                continue
            if isinstance(p, Rectangle):
                x0, y0, w, h = p.get_x(), p.get_y(), p.get_width(), p.get_height()
                if cs == "xy":
                    out.append(("bar", "xy", arr([x0, y0, w, h]), i))
                elif cs == "x":
                    out.append(("span", "x", arr([x0, x0 + w]), i))
                else:
                    out.append(("span", "y", arr([y0, y0 + h]), i))
            elif isinstance(p, Polygon):
                v = arr(p.get_xy())
                if cs == "xy":
                    out.append(("polygon", "xy", v, i))
                else:
                    col_ = 0 if cs == "x" else 1
                    out.append(("span", cs, arr([v[:, col_].min(), v[:, col_].max()]), i))
    return out


def key(o):
    return (o[0], o[1], o[2].shape, o[2].tobytes())


def texts(fig):
    out = []
    for t in fig.texts:
        out.append(t.get_text())
    for lg in fig.legends:
        out += [t.get_text() for t in lg.get_texts()]
    for ax in fig.axes:
        out += [t.get_text() for t in ax.texts]
        out += [t.get_text() for t in (ax.title, ax._left_title, ax._right_title)]
        if ax.get_legend() is not None:
            out += [t.get_text() for t in ax.get_legend().get_texts()]
        if ax.axison:
            out += [ax.xaxis.label.get_text(), ax.yaxis.label.get_text()]
            for axis in (ax.xaxis, ax.yaxis):
                for lab in axis.get_ticklabels():
                    s = lab.get_text()
                    if s and not re.fullmatch(r"[−\-+]?[\d.]+", s.strip()):
                        out.append(s)
    return [s for s in out if s.strip()]


# ---------------------------------------------------------------------------------------------------------------- #
# the round's checks
# ---------------------------------------------------------------------------------------------------------------- #
# words and codes that the printed text of a new image may not carry (mathtext symbols such as D$_{clock}$ excepted)
_CODES = (r"\b(clock|lag|mix|split|declared|Declared|re-dev|Seed|seeds?|arms?|prenatal|A[1-6]|V1a|V1b|V[2-4]|"
          r"N[1-5]|D20|F20|D40|G25|U60|coded|K4)\b")
FORBIDDEN = re.compile(_CODES + r"|(?<!total\s)\bdose\b(?!-matched)")   # "total dose" (an account, S6 Fig) and
#                                                              "dose-matched" (the main text's term) are allowed
FORBIDDEN_PDF = re.compile(_CODES)                                 # the extracted text: "dose" is checked above
SYMBOLS = re.compile(r"[A-Z]\$_\{[^}]*\}\$")


def forbidden_in(strings):
    hits = []
    for s in strings:
        for m in FORBIDDEN.finditer(SYMBOLS.sub("", s)):
            hits.append((s, m.group(0)))
    return hits


def compare_same(old, new):
    co, cn = collections.Counter(key(o) for o in old), collections.Counter(key(o) for o in new)
    return {"objects_old": len(old), "objects_new": len(new), "equal_multisets": co == cn,
            "only_old": sum((co - cn).values()), "only_new": sum((cn - co).values())}


def compare_s5(old, new):
    """S5 Fig: new panel a (axes 0, 1) = old panel a (axes 0, 1); new panel b (axes 2) = old panel d (axes 4) with
    columns 0, 1, 2, 6, 7 moved to 0 to 4 and columns 3, 4, 5 (clamp on) left out."""
    out = {}
    out["panel_a"] = compare_same([o for o in old if o[3] in (0, 1)], [o for o in new if o[3] in (0, 1)])
    move = {0.0: 0.0, 1.0: 1.0, 2.0: 2.0, 6.0: 3.0, 7.0: 4.0}
    kept, dropped, other = [], [], []
    for o in old:
        if o[3] != 4:
            continue
        kind, cs, data, i = o
        if cs != "xy":
            kept.append(o)
            continue
        xs = set(np.unique(data[:, 0]).tolist())
        if len(xs) != 1:
            other.append(o)
            continue
        x = xs.pop()
        if x in move:
            d = data.copy()
            d[:, 0] = move[x]
            kept.append((kind, cs, np.ascontiguousarray(d), i))
        elif x in (3.0, 4.0, 5.0):
            dropped.append({"kind": kind, "x": x, "data": data.tolist()})
        else:
            other.append(o)
    out["panel_b"] = compare_same(kept, [o for o in new if o[3] == 2])
    out["panel_b"]["old_objects_left_out_clamp_on"] = dropped
    out["panel_b"]["old_objects_unaccounted"] = len(other)
    out["new_axes"] = sorted({o[3] for o in new})
    out["equal_multisets"] = (out["panel_a"]["equal_multisets"] and out["panel_b"]["equal_multisets"]
                              and not other and out["new_axes"] == [0, 1, 2])
    return out


def preview(pdf, png):
    subprocess.run(["pdftoppm", "-png", "-r", "150", "-singlefile", pdf, png[:-4]], check=True)


def main():
    started = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for d in (IMAGES, WORK, PREVIEWS, os.path.join(WORK, "repro"), os.path.join(WORK, "cache")):
        os.makedirs(d, exist_ok=True)
    # per-seed decoding values: a copy of the inspection driver's cache, read by the driver's own function
    cache_src = os.path.join(N, "staging", "per_seed_values")
    cache = os.path.join(WORK, "cache")
    cache_files = {}
    for f in ("decoding_seeds.npz", "identity_seeds.npz"):
        shutil.copyfile(os.path.join(cache_src, f), os.path.join(cache, f))
        if sha_file(os.path.join(cache, f)) != sha_file(os.path.join(cache_src, f)):
            sys.exit("the cache copy of %s differs" % f)
        cache_files[f] = {"copied_from": rel(os.path.join(cache_src, f)), "sha256": sha_file(os.path.join(cache, f))}
    cache_record = {}
    M.install_cache(cache, cache_record)
    X1.identity_seeds, X1.decoding_seeds = X0.identity_seeds, X0.decoding_seeds
    ctx = M.load_context(["S1", "S2", "S3", "3", "6"], True)
    c, d = ctx["c"], ctx["d"]
    J = json.load(open(READING76, encoding="utf-8"))
    figs = [
        ("S1 Fig", "S1 Fig", lambda: X0.figS1(c), lambda: X1.figS1(c), X0, "same"),
        ("S2 Fig", "S2 Fig", lambda: X0.figS2(c, 2), lambda: X1.figS2(c, 2), X0, "same"),
        ("S3 Fig", "S3 Fig", lambda: X0.figS3(c), lambda: X1.figS3(c), X0, "same"),
        ("S4 Fig", "S5 Fig", lambda: F0.figS5(d)[0], lambda: F1.figS5(d)[0], F0, "same"),
        ("S5 Fig", "S8 Fig", lambda: X0.fig3(c), lambda: X1.figS5_polish(c), X0, "s5"),
        ("S6 Fig", "S9 Fig", lambda: X0.fig6(c), lambda: X1.fig6(c), X0, "same"),
        ("S7 Fig", "S10 Fig", lambda: S0.figS10(J)[0], lambda: S1M.figS10(J)[0], X0, "same"),
    ]
    only = sys.argv[1:] and sys.argv[1].split(",")
    rec = {"_about": "Written by update_2026-12-02/plos/si_polish_2026-12-19/figures/make_sfig_images_polish.py .",
           "script_sha256": sha_file(os.path.abspath(__file__)), "started_utc": started,
           "copies_record": rel(COPIES), "copies_record_sha256": sha_file(COPIES),
           "per_seed_cache": {"files": cache_files, "use": cache_record},
           "tools": M.tool_versions(), "figures": []}
    all_ok = True
    for new_label, old_label, draw_old, draw_new, saver, mode in figs:
        n = int(new_label.split()[0][1:])
        if only and new_label.split()[0] not in only:
            continue
        old_stem = old_label.replace(" ", "_")
        # 1. the 13 December drawing, again
        fig = draw_old()
        M.text_layout_report(fig)
        obj_old, tx_old = objects(fig), texts(fig)
        rp = os.path.join(WORK, "repro", old_stem + ".pdf")
        saver.save_pdf(fig, rp, old_label)
        plt.close(fig)
        target = os.path.join(R_STAGE, old_stem + ".pdf")
        same = open(rp, "rb").read() == open(target, "rb").read()
        if sha_file(target) != MAN["outputs_sha256"][old_stem + ".pdf"]:
            sys.exit("%s differs from the 13 December manifest" % rel(target))
        # 2. the new drawing
        fig = draw_new()
        layout = M.text_layout_report(fig)
        obj_new, tx_new = objects(fig), texts(fig)
        size_mm = [round(float(v) * 25.4, 1) for v in fig.get_size_inches()]
        dst = os.path.join(IMAGES, "S%d_Fig_image.pdf" % n)
        saver.save_pdf(fig, dst, new_label)
        plt.close(fig)
        # 3. values
        cmp_ = compare_same(obj_old, obj_new) if mode == "same" else compare_s5(obj_old, obj_new)
        # 4. text
        co, cn = collections.Counter(tx_old), collections.Counter(tx_new)
        census, facts = M.text_census(dst), M.pdf_facts(dst)
        fchecks, fok = M.font_checks(census, facts, "supporting")
        pdf_text = subprocess.run(["pdftotext", "-layout", dst, "-"], capture_output=True, text=True).stdout
        bad = forbidden_in(tx_new) + [(ln.strip(), m) for ln in pdf_text.splitlines()
                                      for m in [mm.group(0) for mm in FORBIDDEN_PDF.finditer(ln)]
                                      if m and "clock}" not in ln and not re.search(r"D\s*clock", ln)]
        png = os.path.join(PREVIEWS, "S%d_Fig_image.png" % n)
        preview(dst, png)
        ok = (same and cmp_["equal_multisets"] and fok and not bad and not layout["off_page"])
        all_ok = all_ok and ok
        rec["figures"].append({
            "label": new_label, "image": rel(dst), "image_sha256": sha_file(dst), "page_mm": size_mm,
            "image_of_13_december": {"label": old_label, "file": rel(target), "sha256": sha_file(target)},
            "reproduction_of_the_13_december_image": {"file": rel(rp), "sha256": sha_file(rp), "byte_identical": same},
            "value_comparison": cmp_,
            "text_only_in_old": sorted((co - cn).elements()), "text_only_in_new": sorted((cn - co).elements()),
            "forbidden_words_or_codes_printed": bad, "layout": layout, "font_checks": fchecks,
            "fonts": census["fonts"], "sizes_pt": census["sizes_pt"], "preview": rel(png),
            "status": "pass" if ok else "FAIL"})
        print(new_label, "<-", old_label, "| repro byte-identical:", same, "| values equal:", cmp_["equal_multisets"],
              "| objects", (cmp_.get("objects_old"), cmp_.get("objects_new")) if mode == "same" else
              (cmp_["panel_a"]["objects_new"], cmp_["panel_b"]["objects_new"],
               len(cmp_["panel_b"]["old_objects_left_out_clamp_on"])),
              "| fonts ok:", fok, "| forbidden:", bad[:4], "| off page:", layout["off_page"][:3],
              "| overlaps:", layout["overlapping_upright_pairs_pt"][:4], "| size mm", size_mm)
    rec["finished_utc"] = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rec["all_pass"] = all_ok
    if not only:
        json.dump(rec, open(RECORD, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    else:
        json.dump(rec, open(os.path.join(WORK, "trial_record.json"), "w", encoding="utf-8"), indent=1,
                  ensure_ascii=False, default=str)
    print("all pass:", all_ok)


if __name__ == "__main__":
    main()
