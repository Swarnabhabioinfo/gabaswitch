"""Figure typography that satisfies this project's own on-page-type standard.

`experiments/make_composites.py` records the arithmetic the project already uses: a panel
rendered at RENDER_DPI = 300 and then declared at the DPI that makes it fill the 180 x 240 mm
journal content box prints a label drawn at P points at

    P_on_page = P * RENDER_DPI / declared_dpi = P * PAGE_W_IN / figure_width_in

for a width-bound figure.  A figure authored 11 inches wide therefore prints its 5.5 pt tick
labels at 3.5 pt, which is below the project's 5 pt absolute floor and far below the 7 pt
practical minimum.  Every figure here is authored at the page width instead, so P_on_page = P and
the authored point size IS the printed point size.  `typography_record` writes that arithmetic
into the results JSON so the claim is checkable rather than asserted.
"""

from __future__ import annotations

import matplotlib.pyplot as plt

PAGE_W_IN = 180 / 25.4           # 7.087 in, as in experiments/make_composites.py
RENDER_DPI = 300.0
MIN_ON_PAGE_PT = 7.0
ABSOLUTE_FLOOR_PT = 5.0

TICK_PT = 7.0
LABEL_PT = 8.0
TITLE_PT = 8.5
LEGEND_PT = 7.5
SMALLEST_PT = min(TICK_PT, LABEL_PT, TITLE_PT, LEGEND_PT)


def use():
    """Apply the style.  Call before creating any figure."""
    plt.rcParams.update({
        "figure.dpi": 120,
        "savefig.dpi": RENDER_DPI,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "font.size": LABEL_PT,
        "axes.titlesize": TITLE_PT,
        "axes.labelsize": LABEL_PT,
        "xtick.labelsize": TICK_PT,
        "ytick.labelsize": TICK_PT,
        "legend.fontsize": LEGEND_PT,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "lines.linewidth": 1.3,
        "axes.titleweight": "bold",
    })


def typography_record(width_in, smallest_pt=SMALLEST_PT):
    """The on-page arithmetic for one figure, for the results JSON."""
    on_page = smallest_pt * PAGE_W_IN / width_in
    return {"figure_width_in": float(width_in),
            "render_dpi": RENDER_DPI,
            "page_content_width_in": PAGE_W_IN,
            "smallest_authored_pt": float(smallest_pt),
            "smallest_on_page_pt": float(on_page),
            "practical_minimum_pt": MIN_ON_PAGE_PT,
            "absolute_floor_pt": ABSOLUTE_FLOOR_PT,
            "clears_practical_minimum": bool(on_page >= MIN_ON_PAGE_PT),
            "clears_absolute_floor": bool(on_page >= ABSOLUTE_FLOOR_PT),
            "formula": "on_page_pt = authored_pt * page_content_width_in / figure_width_in, "
                       "the same arithmetic experiments/make_composites.py applies"}
