"""Assemble the manuscript display items from the per-experiment panels.

Each manuscript figure is one file in ``figures/manuscript/``. Composite figures
stack their re-lettered component panels (continuous lettering A..J); single-source
figures are copied. All output is RGB (opaque white) at 300 dpi.

Run:  python experiments/make_composites.py
"""

from __future__ import annotations

import os

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(HERE, "figures")
OUT = os.path.join(FIG, "manuscript")
GUTTER = 40            # white pixels between stacked components
TOP_MARGIN = 22        # white pixels kept above the first panel after stripping the title

# Journal full-page content box (Communications Biology / Nature-portfolio): 180 x 240 mm.
# We save each figure declaring the physical size at which it fills this box (aspect
# preserved), so the production editor sees a page-fitting full-page figure at its true
# high DPI -- not a 12-17 inch native canvas. Pixels are unchanged; only the pHYs/DPI
# metadata is set. All manuscript figures clear 300 dpi comfortably at this size.
PAGE_W_IN, PAGE_H_IN = 180 / 25.4, 240 / 25.4        # 7.087 x 9.449 in
DPI_FLOOR = 300


def _page_dpi(w_px, h_px):
    """DPI that makes a (w_px x h_px) image fill the full-page box, aspect preserved."""
    if (w_px / h_px) > (PAGE_W_IN / PAGE_H_IN):        # width binds
        dpi = w_px / PAGE_W_IN
    else:                                              # height binds
        dpi = h_px / PAGE_H_IN
    return max(dpi, DPI_FLOOR)

# Composite figures: component letters already shifted so lettering is continuous.
COMPOSITES = {
    "fig3": ["exp3_permanence", "exp12_permanence_analytic"],          # A-D + E-H
    "fig5": ["exp4_neuromodulation_timing", "exp5_bumetanide_heterogeneity"],  # A-B + C-E
    "fig6": ["exp6_connectome_bridge", "exp11_analytic_reduction"],    # A-F + G-J
    "fig7": ["exp8_abide_validation", "exp9_abide2_replication"],      # A-D + E-F
}
SINGLES = {
    "fig1": "exp1_gaba_switch",
    "fig2": "exp2_critical_period_map",
    "fig4": "exp13_permanence_principle",
    # extensions (this revision)
    "fig8": "exp23_pv_sst_gamma",        # PV/SST cell types + gamma biomarker
    "fig9": "exp24_closed_loop",         # closed-loop adaptive rescue
    "fig10": "exp25_task_evoked",        # task-evoked sensory dynamics
    "fig11": "exp26_cross_species",      # mouse<->human translation
    "figS1": "exp14_leak_falsification",
    "figS2": "exp7_regional_topography",
    "figS3": "exp10_real_connectome",
    "figS4": "exp15_controllability",
    "figS5": "exp22_sensory_biotype",    # sensory/RRB biotype null (held-out)
}


def _rgb(path):
    im = Image.open(path)
    if im.mode != "RGB":
        rgba = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        im = bg
    return im


def _strip_suptitle(im):
    """Remove the baked-in suptitle band so each manuscript figure is title-free
    (the description lives in the legend). The title sits at the very top (one or
    two centred lines) and is separated from the panels by the LARGEST white gap in
    the top region; we crop at the end of that gap. Handles multi-line titles
    (inter-line gaps are smaller than the title->panel gap). Guards keep the crop in
    the top ~20% and abort if no clean gap is found -- never clip a panel."""
    g = np.asarray(im.convert("L"))
    H, W = g.shape
    ink = (g < 245).any(axis=1)                # rows with any non-white pixel
    top = int(0.22 * H)
    i = 0
    while i < top and not ink[i]:              # skip the top white margin
        i += 1
    if i >= top:
        return im
    # collect white-row runs within the top region, above the first tall (panel) block
    runs, y = [], i
    while y < top:
        if ink[y]:                             # ink block; stop if it is panel-tall
            s = y
            while y < H and ink[y]:
                y += 1
            if (y - s) > 0.13 * H:             # a panel, not a title line
                break
        else:                                  # white run
            s = y
            while y < top and not ink[y]:
                y += 1
            runs.append((s, y))
    if not runs:
        return im
    gs, ge = max(runs, key=lambda r: r[1] - r[0])   # the largest white gap = title/panel boundary
    if (ge - gs) < 6:                          # no real gap -> abort
        return im
    crop = max(0, ge - TOP_MARGIN)
    if crop > 0.20 * H:                        # safety: never crop more than 20%
        crop = int(0.20 * H)
    return im.crop((0, crop, W, H))


def _load(path):
    return _strip_suptitle(_rgb(path))


def _pad_to_width(im, width):
    if im.width == width:
        return im
    canvas = Image.new("RGB", (width, im.height), (255, 255, 255))
    canvas.paste(im, ((width - im.width) // 2, 0))
    return canvas


def stack(components):
    ims = [_load(os.path.join(FIG, c + ".png")) for c in components]
    w = max(im.width for im in ims)
    ims = [_pad_to_width(im, w) for im in ims]
    h = sum(im.height for im in ims) + GUTTER * (len(ims) - 1)
    canvas = Image.new("RGB", (w, h), (255, 255, 255))
    y = 0
    for im in ims:
        canvas.paste(im, (0, y))
        y += im.height + GUTTER
    return canvas


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, comps in COMPOSITES.items():
        img = stack(comps)
        dpi = _page_dpi(img.width, img.height)
        img.save(os.path.join(OUT, name + ".png"), dpi=(dpi, dpi))
        print(f"[composite] {name}.png  <- {' + '.join(comps)}  ({img.width}x{img.height}px, "
              f"{img.width/dpi:.2f}x{img.height/dpi:.2f}in @ {dpi:.0f}dpi)")
    for name, src in SINGLES.items():
        img = _load(os.path.join(FIG, src + ".png"))
        dpi = _page_dpi(img.width, img.height)
        img.save(os.path.join(OUT, name + ".png"), dpi=(dpi, dpi))
        print(f"[single]    {name}.png  <- {src}  ({img.width}x{img.height}px, "
              f"{img.width/dpi:.2f}x{img.height/dpi:.2f}in @ {dpi:.0f}dpi)")


if __name__ == "__main__":
    main()
