"""Plot the target selection experiment: error and effective sample against
the number of attributes given an IPF target. Writes docs/target_selection.png.

Run with:  uv run python -m experiments.plot_selection, after select_targets."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

DOCS = Path(__file__).parent.parent / "docs"
CHOSEN = 4  # the first four targets, the default in config.yaml
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE = "#257de0", "#f47230"


def main(region: str = "E12000001") -> int:
    d = pd.read_csv(DOCS / f"selection_{region}_worst.csv", keep_default_na=False)
    err = d.groupby(["n_targets", "kind"])["error"].mean().unstack()
    ess = d.groupby(["n_targets", "la_code"])["effective_n"].first().groupby("n_targets").agg(["mean", "min"])
    added = d.drop_duplicates("n_targets").set_index("n_targets")["added"]
    labels = ["none"] + [f"+ {a}" for a in added[1:]]

    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "font.family": "DejaVu Sans"})
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 7.6), sharex=True, height_ratios=[3, 2], dpi=160)
    a1.plot(err.index, err["held out"], color=ORANGE, lw=2, marker="o", ms=6, clip_on=False, label="Held-out combinations (5 tables)")
    a1.plot(err.index, err["attribute"], color=BLUE, lw=2, marker="o", ms=6, clip_on=False, label="Household attributes (9)")
    for k, dy in (("held out", 9), ("attribute", 9)):
        for n in (0, CHOSEN, err.index[-1]):
            a1.annotate(f"{err.loc[n, k]:.1f}", (n, err.loc[n, k]), xytext=(0, dy), textcoords="offset points", ha="center",
                        bbox=dict(fc="white", ec="none", pad=1))
    a1.set_ylabel("% of households in the\nwrong category (LA average)")
    a1.set_ylim(0, 7.4)
    a1.legend(frameon=False, loc="upper right")
    a1.set_title("Four targets remove most of the local error", loc="left", fontsize=13, fontweight="bold", pad=12)

    a2.plot(ess.index, ess["mean"], color=INK, lw=2, marker="o", ms=6, clip_on=False, label="Average LA")
    a2.plot(ess.index, ess["min"], color=MUTED, lw=2, ls="--", marker="o", ms=6, clip_on=False, label="Lowest LA")
    for k, dy in (("mean", 9), ("min", -17)):
        for n in (0, CHOSEN, ess.index[-1]):
            a2.annotate(f"{ess.loc[n, k]:,.0f}", (n, ess.loc[n, k]), xytext=(0, dy), textcoords="offset points", ha="center",
                        bbox=dict(fc="white", ec="none", pad=1))
    a2.set_ylabel("Effective sample\n(households)")
    a2.set_ylim(0, 13500)
    a2.yaxis.set_major_formatter(lambda v, _: f"{v:,.0f}")
    a2.legend(frameon=False, loc="lower left", ncols=2)
    a2.set_xticks(range(len(labels)), labels, rotation=35, ha="right")
    a2.set_xlabel("Attributes sampled with target, added one at a time")
    for a in (a1, a2):
        a.axvline(CHOSEN, color=MUTED, lw=1, ls=":")
        a.grid(axis="y", color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.spines[["top", "right", "left"]].set_visible(False)
        a.spines["bottom"].set_color(GRID)
        a.tick_params(length=0)
    a1.annotate("chosen", (CHOSEN, 5.2), xytext=(5, 0), textcoords="offset points", color=MUTED)
    fig.tight_layout()
    fig.savefig(DOCS / "target_selection.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
