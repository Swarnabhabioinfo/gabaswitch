#!/usr/bin/env python3
"""Draw and export the figure set for the PLOS Computational Biology manuscript.


What it writes (default: N/staging/, where N is this script's folder; never figures/, tools/ or submission_ploscb/):
  staging/figures/Fig1.tif .. Fig7.tif   main figures: the vector drawing rendered by Ghostscript at 600 dpi, trimmed
                                         to its content (only pure white removed), given a white border of 2 points,
                                         saved as one-page RGB TIFF, 8 bits per channel, LZW, no alpha channel.
  staging/figures/S1_Fig.pdf .. S7_Fig.pdf   supporting figures: vector PDF, fonts embedded, written in one pass with
                                         the figure's label as the only document information.
  staging/figures/FIGURES_PLOS_MANIFEST.json   hashes of every input and output, the checks, the font and the text
                                         sizes measured in each file. A record, not an upload item.
  staging/figures_src/Fig1.pdf .. Fig7.pdf   the vector drawings of the main figures (the sources of the TIFF files).

Which code draws which figure (function names keep the numbers of the earlier scripts):
  Fig 1 to Fig 4   figs_exp70_inspection.py  fig1, fig2, fig3, fig4 (Fig 4 has panels a to e)
  Fig 5, Fig 6     figs_exp70_inspection.py  fig6, fig7
  Fig 7            figs_f20_inspection.py    fig8
  S1 to S4 Fig     figs_exp70_inspection.py  figS1 .. figS4
  S5 Fig           figs_f20_inspection.py    figS5
  S6 Fig           figs_exp70_inspection.py  fig5
  S7 Fig           figs_exp70_inspection.py  figS7 (the earlier panel f of Fig 4, drawn from the stored values)
Both modules are edited copies of tools/make_figures_exp70.py and tools/make_figures_srep_v2.py; no plotted value
changes (compare_figure_values.py). Nothing here simulates a network or writes into results/.

Usage (from anywhere; about 3 processes at most with --workers 2):
  env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 nice -n 10 \
      python3 -B make_figures_inspection.py [--out DIR] [--work DIR] [--only Fig3,S1_Fig] [--preview DIR]
      [--workers 2] [--cache DIR] [--role NAME] [--replace]
  --out DIR      the staging folder (default N/staging); figures/ and figures_src/ are made inside it.
  --only LIST    draw only these (for layout work); no manifest is written and --out is not touched: the drawings go
                 to --work.
  --preview DIR  also write a PNG of each drawing at 200 dpi, for viewing.
  --cache DIR    keep the per-seed values that the earlier script recomputes from the raw arrays (identity for
                 Fig 4a; decoding accuracy and d' for S2 Fig) in DIR and read them back on a later run; each use is
                 checked against the reading's means, as the earlier script does. A run without --cache recomputes.
"""
import argparse
import datetime
import hashlib
import html
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("SOURCE_DATE_EPOCH", "0")

HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
sys.path.insert(0, HERE)

import numpy as np            # noqa: E402
from PIL import Image         # noqa: E402
import tifffile               # noqa: E402
import matplotlib             # noqa: E402
import matplotlib.pyplot as plt   # noqa: E402
import matplotlib.text            # noqa: E402
import figs_exp70_inspection as X   # noqa: E402
import figs_f20_inspection as F     # noqa: E402

N_REL = os.path.relpath(HERE, R)
SCRIPT_REL = os.path.join(N_REL, os.path.basename(__file__))
OLD_SET = os.path.join(R, "submission_ploscb", "figures")
LIMITS = {"width_min_cm": 6.68, "width_max_cm": 19.05, "height_max_cm": 22.23, "dpi_min": 300, "dpi_max": 600,
          "max_bytes": 10_000_000, "si_max_bytes": 20_000_000, "si_recommended_bytes": 10_000_000,
          "font_pt_min": 8.0, "font_pt_max": 12.0, "fonts": ["Arial", "Times", "Symbol"], "border_pt": 2.0}
DPI = 600

# file stem, label, kind, module, function key, panels, earlier drawing, results files read
SET = [
    ("Fig1", "Fig 1", "main", "X", "1", "abcde", "tools/make_figures_exp70.py fig1",
     ["results/exp45_multiseed_bank.json", "experiments/exp70_declared_tests.py (the schedule code, panel b)"]),
    ("Fig2", "Fig 2", "main", "X", "2", "abcde", "tools/make_figures_exp70.py fig2",
     ["results/exp70_reading.json (test1)", "results/exp70s_secondary_reading.json (A1, A2)",
      "results/exp70_declared_tests.json (adult sharpness by seed)"]),
    ("Fig3", "Fig 3", "main", "X", "3", "abcde", "tools/make_figures_exp70.py fig3",
     ["results/exp70_reading.json (test2)", "results/exp70s_secondary_reading.json (N3, N4)",
      "results/exp70_declared_tests.json (rates by age and seed)", "results/exp70x_additions.json (K_star)"]),
    ("Fig4", "Fig 4", "main", "X", "4", "abcde", "tools/make_figures_exp70.py fig4, panels a to e",
     ["results/exp70_reading.json (test3, verdicts.test3)", "results/exp70_raw/seed*.npz (identity by seed, panel a)"]),
    ("Fig5", "Fig 5", "main", "X", "6", "abc", "tools/make_figures_exp70.py fig6",
     ["results/exp70s_secondary_reading.json (N1)", "results/exp70_ledger_forecast.json",
      "results/exp70_reading.json (test1, test2)", "results/exp70x_additions.json (run-4 arms by seed)"]),
    ("Fig6", "Fig 6", "main", "X", "7", "abcd", "tools/make_figures_exp70.py fig7",
     ["results/exp70_reading.json (test1, verdicts.test1)", "results/exp70s_secondary_reading.json (A4, A6, N5, "
      "robustness)"]),
    ("Fig7", "Fig 7", "main", "F", "8", "abcdef", "tools/make_figures_srep_v2.py fig8",
     ["results/exp75_tables_D20_F20.json (one_table.rows)", "results/exp75_transcript_fits.json (the declared "
      "half-rise, panel e)"]),
    ("S1_Fig", "S1 Fig", "supporting", "X", "S1", "abcdefgh", "tools/make_figures_exp70.py figS1",
     ["results/exp70_declared_tests.json (traj)", "results/exp70x_additions.json (traj)"]),
    ("S2_Fig", "S2 Fig", "supporting", "X", "S2", "abcd", "tools/make_figures_exp70.py figS2",
     ["results/exp70_reading.json (test3)", "results/exp70_input_ceiling.json",
      "results/exp70_raw/seed*.npz (decoding by seed)"]),
    ("S3_Fig", "S3 Fig", "supporting", "X", "S3", "abc", "tools/make_figures_exp70.py figS3",
     ["results/exp70_reading.json (test3.secondary_fisher_deg2)"]),
    ("S4_Fig", "S4 Fig", "supporting", "X", "S4", "", "tools/make_figures_exp70.py figS4",
     ["results/exp70_clamp_pilot.json"]),
    ("S5_Fig", "S5 Fig", "supporting", "F", "S5", "abcde", "tools/make_figures_srep_v2.py figS5",
     ["data/brainspan_chloride/brainspan_chloride_genes.csv", "data/brainspan_chloride/brainspan_genes_matrix.zip",
      "results/exp75_transcript_fits.json", "data/chloride_switch_pooled_timing.json",
      "results/exp75_inputs/pooled_timing_de2d6d1a.json"]),
    ("S6_Fig", "S6 Fig", "supporting", "X", "5", "ab", "tools/make_figures_exp70.py fig5",
     ["results/exp70_reading.json (test3.controllers)"]),
    ("S7_Fig", "S7 Fig", "supporting", "X", "S7", "", "tools/make_figures_exp70.py fig4, panel f",
     ["results/exp70f_foreign_ceilings.json", "results/exp70_reading.json (test3.bono_clopath)"]),
]


class Stop(Exception):
    pass


def utc():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def rel(p):
    p = os.path.abspath(p)
    return os.path.relpath(p, R) if p.startswith(R + os.sep) else p


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


# --------------------------------------------------------------------------------------------------------------- #
# per-seed values recomputed from the raw arrays by the earlier script's own functions (unchanged): optional cache
# --------------------------------------------------------------------------------------------------------------- #
def install_cache(cache_dir, record):
    os.makedirs(cache_dir, exist_ok=True)
    ident0, dec0 = X.identity_seeds, X.decoding_seeds

    def identity_seeds(c):
        p = os.path.join(cache_dir, "identity_seeds.npz")
        if os.path.exists(p):
            with np.load(p) as z:
                out = {k: z[k] for k in z.files}
            for k, v in out.items():      # the earlier script's check, repeated on the cached values
                if not X.close(float(np.mean(v)), X.get(c.R, f"test3.identity.{k}.point")):
                    raise Stop(f"cached identity {k} does not average to the reading's value")
            record["identity_seeds"] = "read from the cache; means checked against the reading"
            return out
        out = ident0(c)
        np.savez(p, **out)
        record["identity_seeds"] = "recomputed (the earlier script's function, unchanged) and cached"
        return out

    def decoding_seeds(c, workers):
        p = os.path.join(cache_dir, "decoding_seeds.npz")
        arms = list(c.D["decode_arms"])
        if os.path.exists(p):
            with np.load(p) as z:
                acc = {a: z["acc__" + a] for a in arms}
                dpr = {a: z["dpr__" + a] for a in arms}
            for a in arms:
                for name, v in (("accuracy", acc[a]), ("dprime", dpr[a])):
                    if not X.close(float(np.mean(v)), X.get(c.R, f"test3.{name}.{a}.point")):
                        raise Stop(f"cached {name} of {a} does not average to the reading's value")
            record["decoding_seeds"] = "read from the cache; means checked against the reading"
            return acc, dpr
        acc, dpr = dec0(c, workers)
        np.savez(p, **{"acc__" + a: acc[a] for a in arms}, **{"dpr__" + a: dpr[a] for a in arms})
        record["decoding_seeds"] = "recomputed (the earlier script's function, unchanged) and cached"
        return acc, dpr

    X.identity_seeds, X.decoding_seeds = identity_seeds, decoding_seeds


# --------------------------------------------------------------------------------------------------------------- #
# drawing
# --------------------------------------------------------------------------------------------------------------- #
def load_context(wanted_x, need_f):
    ctx = {}
    if wanted_x:
        a = argparse.Namespace(results=X.RESULTS, synthetic=False)
        ctx["c"] = X.load_inputs(a, wanted_x)
    if need_f:
        d, tinfo = F.transcripts()
        T = json.load(open(F.TABLES_DEFAULT))
        T["figure_inputs"] = {"baseline_kcc2_midpoint_pcw": tinfo["baseline_params"]["kcc2_midpoint_pcw"]}
        ctx.update(d=d, tinfo=tinfo, T=T)
    return ctx


def draw(entry, ctx, workers):
    stem, label, kind, mod, key = entry[:5]
    if mod == "X":
        fn = X.FIGS[key]
        return (fn(ctx["c"], workers) if key == "S2" else fn(ctx["c"])), None
    if key == "8":
        T = ctx["T"]
        return F.fig8(T, T.get("sets") or ["D20"])
    return F.figS5(ctx["d"])


def text_layout_report(fig):
    """Text that leaves the page, and pairs of upright text boxes that overlap (a drawing aid; boxes of rotated text
    are too loose to compare and are only tested against the page)."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.bbox.width, fig.bbox.height
    items = []

    def add(t, where):
        s = t.get_text()
        if not s.strip() or not t.get_visible():
            return
        bb = t.get_window_extent(r)
        items.append((s.replace("\n", " / "), bb, t.get_rotation() % 180 != 0, where))

    for t in fig.texts:
        add(t, "figure")
    for lg in fig.legends:
        for t in lg.get_texts():
            add(t, "figure key")
    for i, ax in enumerate(fig.axes):
        for t in ax.texts:
            add(t, f"axes {i}")
        for t in (ax.title, ax._left_title, ax._right_title):
            add(t, f"axes {i} title")
        lg = ax.get_legend()
        if lg is not None:
            for t in lg.get_texts():
                add(t, f"axes {i} key")
        if ax.axison:
            add(ax.xaxis.label, f"axes {i} x label")
            add(ax.yaxis.label, f"axes {i} y label")
            for axis, lim in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
                lo, hi = min(lim), max(lim)
                for tick in axis.get_major_ticks():
                    if lo <= tick.get_loc() <= hi and tick.label1.get_visible():
                        add(tick.label1, f"axes {i} tick")
    off = [(s, w) for s, bb, rot, w in items if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > W + 0.5 or bb.y1 > H + 0.5]
    pairs = []
    up = [(s, bb, w) for s, bb, rot, w in items if not rot]
    for i in range(len(up)):
        for j in range(i + 1, len(up)):
            a, b = up[i][1], up[j][1]
            dx = min(a.x1, b.x1) - max(a.x0, b.x0)
            dy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if dx > 1.0 and dy > 1.0:
                pairs.append((up[i][0], up[i][2], up[j][0], up[j][2], round(dx * 72 / fig.dpi, 1),
                              round(dy * 72 / fig.dpi, 1)))
    bold = sorted(t.get_text().strip() for t in fig.findobj(matplotlib.text.Text)
                  if t.get_visible() and len(t.get_text().strip()) == 1 and t.get_text().strip().isalpha()
                  and str(t.get_fontweight()) in ("bold", "700"))
    return {"n_text": len(items), "off_page": off, "overlapping_upright_pairs_pt": pairs, "bold_letters": bold}


# --------------------------------------------------------------------------------------------------------------- #
# measurements on the written files
# --------------------------------------------------------------------------------------------------------------- #
SPAN_RE = re.compile(r'<span bbox="([^"]*)" font="([^"]*)" size="([^"]*)">(.*?)</span>', re.S)
CHAR_RE = re.compile(r'<char bbox="([^"]*)" c="([^"]*)"/>')
LABEL_RE = re.compile(r"\b(?:Supplementary\s+)?Fig(?:ure)?s?\.?\s*S?\d", re.I)


def text_census(path):
    """Every text span of a PDF with its font and size in points (Ghostscript txtwrite), as the earlier export did."""
    r = run(["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=txtwrite", "-dTextFormat=0", "-sOutputFile=-",
             path])
    if r.returncode != 0:
        raise Stop(f"text extraction failed on {path}: {r.stderr.strip()[:300]}")
    spans = []
    for m in SPAN_RE.finditer(r.stdout):
        bbox, font, size, body = m.groups()
        chars = [html.unescape(c) for _, c in CHAR_RE.findall(body)]
        spans.append({"font": font.split("+")[-1], "size_pt": round(float(size), 2), "text": "".join(chars),
                      "n_glyphs": sum(1 for ch in chars if ch.strip())})
    hist = {}
    for s in spans:
        k = f"{s['font']} {s['size_pt']:g} pt"
        hist[k] = hist.get(k, 0) + s["n_glyphs"]
    letters = [s["text"].strip() for s in spans
               if "bold" in s["font"].lower() and re.fullmatch(r"[A-Za-z]", s["text"].strip())]
    sizes = sorted({s["size_pt"] for s in spans if s["n_glyphs"]})
    fonts = sorted({s["font"] for s in spans if s["n_glyphs"]})
    words = " ".join(s["text"] for s in spans)
    return {"glyphs_by_font_and_size": hist, "fonts": fonts, "sizes_pt": sizes, "panel_letters": letters,
            "printed_figure_labels": sorted({m.group(0) for m in LABEL_RE.finditer(words)}),
            "underscores_in_text": sorted({s["text"].strip() for s in spans if "_" in s["text"]}),
            "n_glyphs": sum(s["n_glyphs"] for s in spans)}


def pdf_facts(path):
    info = {}
    for line in run(["pdfinfo", path]).stdout.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            info[k.strip()] = v.strip()
    fonts = run(["pdffonts", path]).stdout.splitlines()[2:]
    rows = [{"name": ln.split()[0], "embedded": ln.split()[-5]} for ln in fonts if len(ln.split()) >= 6]
    q = run(["qpdf", "--check", path])
    size = re.match(r"([\d.]+) x ([\d.]+) pts", info.get("Page size", ""))
    raw = open(path, "rb").read()
    return {"pages": int(info.get("Pages", "0")), "width_pt": float(size.group(1)) if size else None,
            "height_pt": float(size.group(2)) if size else None, "pdf_title_metadata": info.get("Title"),
            "other_document_information": {k: info[k] for k in ("Author", "Subject", "Keywords", "Creator",
                                                                "Producer", "CreationDate") if info.get(k)},
            "title_strings_in_file": len(re.findall(rb"/Title", raw)),
            "fonts": rows, "fonts_all_embedded": bool(rows) and all(f["embedded"] == "yes" for f in rows),
            "qpdf_check": "passed" if q.returncode == 0 else ("warnings" if q.returncode == 3 else "failed"),
            "classic_xref_table": bool(re.search(rb"\nxref\r?\n", raw)), "bytes": len(raw)}


def render(pdf, dpi, work):
    out = os.path.join(work, "render.png")
    if os.path.exists(out):
        os.remove(out)
    cmd = ["gs", "-q", "-dSAFER", "-dBATCH", "-dNOPAUSE", "-sDEVICE=png16m", f"-r{dpi}", "-dTextAlphaBits=4",
           "-dGraphicsAlphaBits=4", "-dFirstPage=1", "-dLastPage=1", f"-sOutputFile={out}", pdf]
    r = run(cmd)
    if r.returncode != 0 or not os.path.exists(out):
        raise Stop(f"Ghostscript failed on {pdf}: {r.stderr.strip()[:300]}")
    with Image.open(out) as im:
        im.load()
        had_alpha = im.mode in ("RGBA", "LA", "PA")
        arr = np.array(im.convert("RGB"), dtype=np.uint8)
    os.remove(out)
    return arr, {"renderer": "gs", "command": " ".join("<source>" if x == pdf else "-sOutputFile=<render.png>"
                                                      if x.startswith("-sOutputFile=") else x for x in cmd),
                 "render_had_alpha": had_alpha}


def content_bbox(arr):
    nonwhite = (arr != 255).any(axis=2)
    rows, cols = np.flatnonzero(nonwhite.any(axis=1)), np.flatnonzero(nonwhite.any(axis=0))
    if rows.size == 0:
        raise Stop("the render is blank")
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


def blank_bands(arr, dpi):
    """The widest band of white rows across the full width, and the empty cells of a 6 x 6 grid (content box)."""
    y0, y1, x0, x1 = content_bbox(arr)
    ink = (arr[y0:y1, x0:x1] != 255).any(axis=2)
    rows = ink.any(axis=1)
    best = run_ = 0
    for v in rows:
        run_ = 0 if v else run_ + 1
        best = max(best, run_)
    H, W = ink.shape
    empty = sum(1 for i in range(6) for j in range(6)
                if not ink[i * H // 6:(i + 1) * H // 6, j * W // 6:(j + 1) * W // 6].any())
    return {"widest_blank_band_cm": round(best * 2.54 / dpi, 2), "empty_cells_of_6x6": empty}


def export_tiff(pdf, stem, out_dir, work):
    arr, rinfo = render(pdf, DPI, work)
    y0, y1, x0, x1 = content_bbox(arr)
    H, W = arr.shape[:2]
    b = int(round(LIMITS["border_pt"] / 72.0 * DPI))
    h, w = y1 - y0, x1 - x0
    out = np.full((h + 2 * b, w + 2 * b, 3), 255, np.uint8)
    out[b:b + h, b:b + w] = arr[y0:y1, x0:x1]
    tif = os.path.join(out_dir, f"{stem}.tif")
    Image.fromarray(out, "RGB").save(tif, format="TIFF", compression="tiff_lzw", dpi=(DPI, DPI))
    nbytes = os.path.getsize(tif)
    with Image.open(tif) as im:
        t = {"format": im.format, "mode": im.mode, "frames": getattr(im, "n_frames", 1),
             "pil_compression": im.info.get("compression"),
             "pil_dpi": [float(v) for v in im.info.get("dpi", (0, 0))]}
        im.load()
        back = np.array(im, dtype=np.uint8)
    with tifffile.TiffFile(tif) as tf:
        tags = {tag.name: tag.value for tag in tf.pages[0].tags.values()}
        t.update(pages=len(tf.pages), compression_code=int(tags.get("Compression", 0)),
                 photometric_code=int(tags.get("PhotometricInterpretation", -1)),
                 bits_per_sample=list(tags.get("BitsPerSample", ())), samples_per_pixel=int(tags.get("SamplesPerPixel", 1)),
                 extra_samples=list(tags["ExtraSamples"]) if "ExtraSamples" in tags else [],
                 resolution_unit=int(tags.get("ResolutionUnit", 2)), subifds="SubIFDs" in tags,
                 layer_data=any(n in tags for n in ("ImageSourceData", "Photoshop")), tag_names=sorted(tags))
    cm = 2.54 / DPI
    cw, ch, fw, fh = w * cm, h * cm, back.shape[1] * cm, back.shape[0] * cm
    margins = {"top": y0, "bottom": H - y1, "left": x0, "right": W - x1}
    inner = back[b:b + h, b:b + w]
    border = np.concatenate([back[:b].reshape(-1, 3), back[-b:].reshape(-1, 3), back[:, :b].reshape(-1, 3),
                             back[:, -b:].reshape(-1, 3)])
    checks = [
        ("file name", f"{stem}.tif", bool(re.fullmatch(r"Fig\d+\.tif", f"{stem}.tif")), "Fig1.tif, Fig2.tif ... (R8.13)"),
        ("format", t["format"], t["format"] == "TIFF", "TIFF or EPS (R8.6)"),
        ("pages", t["pages"], t["frames"] == 1 and t["pages"] == 1, "one page (R8.10)"),
        ("colour mode", t["mode"], t["mode"] == "RGB" and t["photometric_code"] == 2, "RGB or greyscale (R8.11)"),
        ("bits per sample", t["bits_per_sample"], t["bits_per_sample"] == [8, 8, 8], "8 bits per channel (R8.11)"),
        ("samples per pixel", t["samples_per_pixel"], t["samples_per_pixel"] == 3, "3, no alpha sample (R8.12)"),
        ("alpha channel", t["extra_samples"] or "none", not t["extra_samples"], "no alpha channel (R8.12)"),
        ("layers", "one image" if not t["subifds"] and not t["layer_data"] else "sub-images or layer data",
         not t["subifds"] and not t["layer_data"], "flattened, no layers (R8.12)"),
        ("compression", t["pil_compression"], t["pil_compression"] == "tiff_lzw" and t["compression_code"] == 5,
         "LZW (R8.12)"),
        ("resolution (ppi)", t["pil_dpi"], t["pil_dpi"] == [float(DPI)] * 2 and t["resolution_unit"] == 2
         and LIMITS["dpi_min"] <= DPI <= LIMITS["dpi_max"], "300 to 600, stored in pixels per inch (R8.8)"),
        ("content width (cm)", round(cw, 3), LIMITS["width_min_cm"] <= cw <= LIMITS["width_max_cm"],
         "6.68 to 19.05 cm, white space excluded (R8.7)"),
        ("content height (cm)", round(ch, 3), ch <= LIMITS["height_max_cm"], "at most 22.23 cm (R8.7)"),
        ("file width and height with the border (cm)", [round(fw, 3), round(fh, 3)],
         fw <= LIMITS["width_max_cm"] and fh <= LIMITS["height_max_cm"], "within 19.05 x 22.23 cm (R8.7)"),
        ("file size (bytes)", nbytes, nbytes <= LIMITS["max_bytes"], "10 MB or less (R8.8)"),
        ("white border", f"{b} px ({LIMITS['border_pt']} pt) on every side", bool((border == 255).all()),
         "a 2-point white border (R8.11)"),
        ("content equals the render of the source", "identical", bool(np.array_equal(inner, arr[y0:y1, x0:x1])),
         "the TIFF holds the rendered pixels, unchanged"),
        ("content clear of the source page edge", margins, min(margins.values()) > 0,
         "nothing was clipped by the page"),
    ]
    rec = {"render": dict(rinfo, dpi=DPI, page_px=[W, H]),
           "trim": {"content_box_px": {"x0": x0, "y0": y0, "x1": x1, "y1": y1}, "margins_removed_px": margins,
                    "border_px": b, "border_pt": LIMITS["border_pt"]},
           "output": {"file": f"{stem}.tif", "sha256": sha256_file(tif), "bytes": nbytes,
                      "px": [int(back.shape[1]), int(back.shape[0])], "dpi": [float(DPI), float(DPI)],
                      "content_cm": [round(cw, 3), round(ch, 3)], "file_cm": [round(fw, 3), round(fh, 3)]},
           "white_space": blank_bands(arr, DPI),
           "checks": [{"check": c, "value": v, "result": "pass" if ok else "fail", "rule": rule}
                      for c, v, ok, rule in checks]}
    return rec, all(ok for _, _, ok, _ in checks)


def font_checks(census, facts, kind):
    sizes_ok = all(LIMITS["font_pt_min"] <= s <= LIMITS["font_pt_max"] for s in census["sizes_pt"])
    fonts_ok = all(f.startswith("LiberationSans") for f in census["fonts"])
    out = [
        ("text sizes (pt)", census["sizes_pt"], sizes_ok, "8 to 12 pt (R8.9)"),
        ("text fonts", census["fonts"], fonts_ok,
         "one sans-serif typeface, Liberation Sans, which has the metrics of Arial (R8.9 asks for Arial, Times or "
         "Symbol; Arial is not installed on this machine)"),
        ("figure label, title or caption printed in the drawing", census["printed_figure_labels"] or "none",
         not census["printed_figure_labels"], "none inside the file (R8.9)"),
        ("underscores in printed text", census["underscores_in_text"] or "none", not census["underscores_in_text"],
         "symbols as the text prints them (FIX_PLAN.md section 5)"),
        ("fonts embedded in the vector file", facts["fonts_all_embedded"], facts["fonts_all_embedded"],
         "fonts embedded (R8.9; R10 for supporting files)"),
        ("pages of the vector file", facts["pages"], facts["pages"] == 1, "one page"),
    ]
    if kind == "supporting":
        out += [("qpdf --check", facts["qpdf_check"], facts["qpdf_check"] == "passed", "a sound PDF"),
                ("file size (bytes)", facts["bytes"], facts["bytes"] < LIMITS["si_recommended_bytes"],
                 "under 20 MB; under 10 MB recommended (R10.2)"),
                ("document information", {"Title": facts["pdf_title_metadata"],
                                          "other": facts["other_document_information"] or "none"},
                 facts["title_strings_in_file"] == 1 and not facts["other_document_information"],
                 "the label as the title, written once; nothing else"),
                ("cross-reference table", "classic" if facts["classic_xref_table"] else "stream",
                 facts["classic_xref_table"], "the build's title-and-author update needs a classic table")]
    return [{"check": c, "value": v, "result": "pass" if ok else "fail", "rule": rule} for c, v, ok, rule in out], \
        all(ok for _, _, ok, _ in out)


def tool_versions():
    v = {"python": sys.version.split()[0], "numpy": np.__version__, "matplotlib": matplotlib.__version__,
         "Pillow": Image.__version__ if hasattr(Image, "__version__") else __import__("PIL").__version__,
         "tifffile": tifffile.__version__}
    for name, cmd in (("ghostscript", ["gs", "--version"]), ("qpdf", ["qpdf", "--version"]),
                      ("pdffonts", ["pdffonts", "-v"])):
        r = run(cmd)
        v[name] = ((r.stdout or r.stderr).strip().splitlines() or [""])[0]
    return v


# --------------------------------------------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=os.path.join(HERE, "staging"))
    ap.add_argument("--work", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--preview", default=None)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--role", default="make_figures")
    ap.add_argument("--replace", action="store_true")
    a = ap.parse_args(argv)
    t0 = utc()
    out_root = os.path.abspath(a.out)
    for bad in ("figures", "tools", "results", "submission_ploscb", "experiments", "gabaswitch", "analysis"):
        if out_root == os.path.join(R, bad) or out_root.startswith(os.path.join(R, bad) + os.sep):
            raise SystemExit(f"--out may not lie in {bad}/")
    work = os.path.abspath(a.work) if a.work else tempfile.mkdtemp(prefix="figs_insp_")
    os.makedirs(work, exist_ok=True)
    wanted = [w.strip() for w in a.only.split(",")] if a.only else [e[0] for e in SET]
    entries = [e for e in SET if e[0] in wanted]
    if len(entries) != len(wanted):
        raise SystemExit("unknown figure in --only; names are " + ", ".join(e[0] for e in SET))
    partial = bool(a.only)
    cache_record = {}
    if a.cache:
        install_cache(os.path.abspath(a.cache), cache_record)
    ctx = load_context([e[4] for e in entries if e[3] == "X"], any(e[3] == "F" for e in entries))
    stage = os.path.join(work, "stage")
    if os.path.isdir(stage):
        shutil.rmtree(stage)
    os.makedirs(os.path.join(stage, "figures"))
    os.makedirs(os.path.join(stage, "figures_src"))
    if a.preview:
        os.makedirs(a.preview, exist_ok=True)
    main_recs, supp_recs, outputs, all_ok = [], [], {}, True
    for e in entries:
        stem, label, kind, mod, key, panels, earlier, reads = e
        fig, info = draw(e, ctx, a.workers)
        layout = text_layout_report(fig)
        pdf = os.path.join(stage, "figures_src" if kind == "main" else "figures", f"{stem}.pdf")
        (X if mod == "X" else F).save_pdf(fig, pdf, label)
        if a.preview:
            fig.savefig(os.path.join(a.preview, f"{stem}.png"), dpi=200)
        size_mm = [round(float(v) * 25.4, 1) for v in fig.get_size_inches()]
        plt.close(fig)
        facts, census = pdf_facts(pdf), text_census(pdf)
        fchecks, ok = font_checks(census, facts, kind)
        letters = layout["bold_letters"]      # the bold one-letter text objects of the drawing
        letters_ok = letters == sorted(panels) and all(x in census["panel_letters"] for x in letters)
        rec = {"label": label, "file": f"{stem}.tif" if kind == "main" else f"{stem}.pdf",
               "drawn_by": f"{N_REL}/{'figs_exp70_inspection.py' if mod == 'X' else 'figs_f20_inspection.py'} "
                           f"{(X.FIGS[key].__name__ if mod == 'X' else ('fig8' if key == '8' else 'figS5'))}",
               "earlier_drawing": earlier, "reads": reads, "page_mm": size_mm,
               "fonts": {"font_used": X.FONT, "fonts_in_file": census["fonts"], "sizes_pt": census["sizes_pt"],
                         "glyphs_by_font_and_size": census["glyphs_by_font_and_size"],
                         "smallest_text_pt": min(census["sizes_pt"]) if census["sizes_pt"] else None},
               "panel_letters": {"printed": letters, "expected": sorted(panels),
                                 "read_from": "the drawing's bold one-letter text objects; each is also found as a "
                                              "bold one-letter span in the written file",
                                 "result": "pass" if letters_ok else "fail"},
               "layout_aid": {"text_off_page": layout["off_page"],
                              "overlapping_upright_text_boxes": layout["overlapping_upright_pairs_pt"]}}
        ok = ok and letters_ok and not layout["off_page"]
        if kind == "main":
            trec, tok = export_tiff(pdf, stem, os.path.join(stage, "figures"), work)
            rec["source"] = {"path": None, "sha256": sha256_file(pdf), "type": "pdf",
                             **{k: facts[k] for k in ("bytes", "pages", "width_pt", "height_pt",
                                                      "pdf_title_metadata", "fonts_all_embedded")}}
            rec.update(trec)
            rec["checks"] = trec["checks"] + fchecks
            rec["made_by"] = (f"{SCRIPT_REL}: drawn by {rec['drawn_by']} as a vector PDF, rendered by Ghostscript at "
                              f"{DPI} dpi, trimmed and given a 2-pt white border")
            ok = ok and tok
            outputs[f"{stem}.tif"] = trec["output"]["sha256"]
            main_recs.append(rec)
        else:
            rec["source"] = {"path": "drawn directly as this file", "type": "pdf"}
            rec["output"] = {"file": f"{stem}.pdf", "sha256": sha256_file(pdf), "bytes": facts["bytes"],
                             "page_size_pt": [facts["width_pt"], facts["height_pt"]],
                             "page_cm": [round(facts["width_pt"] / 72 * 2.54, 2), round(facts["height_pt"] / 72 * 2.54, 2)],
                             "pdf_title_metadata": facts["pdf_title_metadata"]}
            rec["checks"] = fchecks
            rec["made_by"] = (f"{SCRIPT_REL}: drawn by {rec['drawn_by']} as a vector PDF in one pass, with the label "
                              "as its only document information")
            outputs[f"{stem}.pdf"] = rec["output"]["sha256"]
            supp_recs.append(rec)
        if info is not None:
            rec["drawing_record"] = {k: v for k, v in info.items() if k != "cells"}
        rec["status"] = "pass" if ok else "fail"
        all_ok = all_ok and ok
        bad = [c["check"] for c in rec["checks"] if c["result"] != "pass"]
        print(f"{stem}: {rec['status']}; page {size_mm} mm; sizes {census['sizes_pt']}; fonts {census['fonts']}; "
              f"letters {''.join(letters)}"
              + (f"; content {rec['output'].get('content_cm')} cm; blank {rec['white_space']}" if kind == "main" else "")
              + (f"; FAILED: {bad}" if bad else ""))
        for s, w in layout["off_page"]:
            print(f"   off page: {s!r} ({w})")
        for p in layout["overlapping_upright_pairs_pt"]:
            print(f"   overlap: {p[0]!r} ({p[1]}) x {p[2]!r} ({p[3]}): {p[4]} x {p[5]} pt")
    if partial:
        print(f"partial run (--only): drawings are in {stage}; no manifest written, --out not touched")
        return 0
    if not all_ok:
        print("a check failed: nothing written to --out; the stage folder is", stage)
        return 1
    # the staging folder and the manifest
    fig_dir, src_dir = os.path.join(out_root, "figures"), os.path.join(out_root, "figures_src")
    for d in (fig_dir, src_dir):
        if os.path.isdir(d):
            if not a.replace:
                raise SystemExit(f"{d} exists; pass --replace")
            shutil.rmtree(d)
        os.makedirs(d)
    for n in sorted(os.listdir(os.path.join(stage, "figures"))):
        shutil.copyfile(os.path.join(stage, "figures", n), os.path.join(fig_dir, n))
    for n in sorted(os.listdir(os.path.join(stage, "figures_src"))):
        shutil.copyfile(os.path.join(stage, "figures_src", n), os.path.join(src_dir, n))
    for rec in main_recs:
        rec["source"]["path"] = rel(os.path.join(src_dir, rec["file"].replace(".tif", ".pdf")))
    inputs = {}
    for p in ("results/exp45_multiseed_bank.json", "results/exp70_reading.json",
              "results/exp70s_secondary_reading.json", "results/exp70_declared_tests.json",
              "results/exp70x_additions.json", "results/exp70f_foreign_ceilings.json",
              "results/exp70_input_ceiling.json", "results/exp70_ledger_forecast.json",
              "results/exp70_clamp_pilot.json", "results/exp75_tables_D20_F20.json",
              "results/exp75_transcript_fits.json", "results/exp75_inputs/pooled_timing_de2d6d1a.json",
              "data/chloride_switch_pooled_timing.json", "data/brainspan_chloride/brainspan_chloride_genes.csv",
              "data/brainspan_chloride/brainspan_genes_matrix.zip"):
        inputs[p] = sha256_file(os.path.join(R, p))
    raw_dir = os.path.join(R, "results", "exp70_raw")
    h = hashlib.sha256()
    raw_names = sorted(n for n in os.listdir(raw_dir) if re.fullmatch(r"seed\d+\.npz", n))
    for n in raw_names:
        h.update(f"{n} {sha256_file(os.path.join(raw_dir, n))}\n".encode())
    inputs[f"results/exp70_raw/seed*.npz ({len(raw_names)} files; SHA-256 of the list 'name sha256' per line)"] = \
        h.hexdigest()
    code = {rel(p): sha256_file(p) for p in (
        os.path.abspath(__file__), os.path.join(HERE, "figs_exp70_inspection.py"),
        os.path.join(HERE, "figs_f20_inspection.py"), os.path.join(R, "analysis", "exp70_reading.py"),
        os.path.join(R, "analysis", "exp70s_secondary_reading.py"),
        os.path.join(R, "experiments", "exp70_declared_tests.py"), os.path.join(R, "gabaswitch", "developmental.py"),
        os.path.join(R, "gabaswitch", "brainspan.py"), os.path.join(R, "tools", "make_figures_exp70.py"),
        os.path.join(R, "tools", "make_figures_srep_v2.py"))}
    old_man_path = os.path.join(OLD_SET, "FIGURES_PLOS_MANIFEST.json")
    old_man = json.load(open(old_man_path, encoding="utf-8"))
    cmp_path = os.path.join(HERE, "staging", "VALUE_COMPARISON.json")
    comparison = None
    if os.path.exists(cmp_path):
        cj = json.load(open(cmp_path, encoding="utf-8"))
        comparison = {"file": rel(cmp_path), "sha256": sha256_file(cmp_path), "summary": cj.get("summary")}
    manifest = {
        "what": "PLOS Computational Biology figure files, redrawn in the inspection round of 10 December 2026: "
                "Fig1.tif to Fig7.tif and S1_Fig.pdf to S7_Fig.pdf. Layout, text and style changed; no plotted "
                "value changed (see value_comparison). Numbering as in the set before it.",
        "made_by": f"{SCRIPT_REL}, run by the step named in 'role'; the checks below are measurements written by "
                   "the script",
        "role": a.role, "utc_start": t0, "utc_end": utc(),
        "script": SCRIPT_REL, "script_sha256": sha256_file(os.path.abspath(__file__)),
        "tools": tool_versions(),
        "rules": "update_2026-12-02/plos/PLOS_REQUIREMENTS.md, R8.6 to R8.13, R10.1, R10.2; "
                 f"{N_REL}/FIX_PLAN.md section 5",
        "limits": LIMITS,
        "font": {"used": X.FONT, "size_pt": X.FS,
                 "note": "Liberation Sans has the metrics of Arial, which is not installed on this machine; "
                         "subscripts and superscripts are set at the body size, so no glyph is below 8 pt"},
        "upload_items": sorted(outputs, key=lambda n: (not n.startswith("Fig"), n)),
        "not_an_upload_item": "FIGURES_PLOS_MANIFEST.json",
        "checks_passed": True,
        "per_seed_values": cache_record or "recomputed in this run by the earlier script's functions (unchanged)",
        "inputs_sha256": inputs, "code_sha256": code, "outputs_sha256": outputs,
        "main_figures": main_recs, "supporting_figures": supp_recs,
        "value_comparison": comparison or "not found when this manifest was written",
        "supporting_figures_note": "S1 to S7 Fig are vector PDFs drawn by the scripts named in each record; S6 Fig "
                                   "is the earlier Fig 5 of the declared set, and S7 Fig is the earlier panel f of "
                                   "Fig 4, now drawn from the stored values as its own figure",
        "history": [{"replaced_set": "the figure set of the assessment round (7 December 2026)",
                     "manifest": rel(old_man_path), "manifest_sha256": sha256_file(old_man_path),
                     "made_by": old_man.get("made_by"), "utc_end": old_man.get("utc_end"),
                     "outputs_sha256": old_man.get("outputs_sha256")}],
    }
    with open(os.path.join(fig_dir, "FIGURES_PLOS_MANIFEST.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1, ensure_ascii=False, default=float)
    print(f"wrote {len(outputs)} figure files and FIGURES_PLOS_MANIFEST.json to {fig_dir}; sources in {src_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
