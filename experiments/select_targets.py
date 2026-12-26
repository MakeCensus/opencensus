"""Experiment: which sampled household attributes need their own IPF target?

Start from weights fitted to the projections only (age, sex, household type).
Measure the error of every attribute in ATTRIBUTES against Census 2021 by LA,
give one more attribute a target, refit, and repeat until all have one.

  worst  give the attribute with the largest error a target next
  best   try every remaining attribute, keep the one that leaves least error

Error is the % of households that would have to change category to match the
census (half the sum of absolute differences in shares), averaged over LAs.
Tables in HELD_OUT are never targets. Writes docs/selection_<region>_<order>.csv.

Run with:  uv run python -m experiments.select_targets [--region E12000001] [--order best]
"""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse
from threadpoolctl import threadpool_limits

from opencensus.ages import assign_ages
from opencensus.census import ATTRIBUTES, HELD_OUT, census_shares, held_out, indicators
from opencensus.config import BASE_YEAR, find_areas, load_config
from opencensus.download import download_inputs, download_two_way
from opencensus.fit import METHODS, effective_sample
from opencensus.sample import HH_TYPES, load_households, load_individuals, load_survey
from opencensus.targets import household_matrix, load_targets, target_vector

OUT = Path(__file__).parent.parent / "docs"
G = {}


def setup(cfg, region, las, seed):
    folder = cfg.paths["census_tables"]
    p = load_households(cfg.paths["household_sample"], region)
    hh = p.drop_duplicates("hh").reset_index(drop=True)
    q = assign_ages(p, load_individuals(cfg.paths["person_sample"], region),
                    load_survey(cfg.paths["household_survey"]), 1, np.random.default_rng(seed))
    a = household_matrix(q, hh["hh_type"].map(HH_TYPES.index).to_numpy())
    t = load_targets(cfg.paths["projections"], cfg.paths["outputs"] / "targets.parquet")
    t = t[t["year"] == BASE_YEAR]
    totals = t[t["table"] == "household"].groupby("la_code")["value"].sum()
    G.update(las=las, a=a, fit=METHODS[cfg.fit], totals=totals,
             t={la: target_vector(t[t["la_code"] == la]) for la in las},
             ind={n: indicators(n, hh) for n in ATTRIBUTES},
             cen={n: census_shares(n, folder, las).to_numpy() for n in ATTRIBUTES},
             held={n: held_out(n, folder, region, las, hh) for n in HELD_OUT})
    threadpool_limits(1)


def shares(w, ind):
    s = w @ ind
    return s / s.sum()


def solve(job):
    """Fit one LA with the given attribute targets; return weights and errors."""
    i, names, base = job
    t = G["t"][G["las"][i]]
    n = G["a"].shape[0]
    total = G["totals"][G["las"][i]]
    base = np.full(n, total / n) if base is None else base
    a = sparse.hstack([G["a"]] + [G["ind"][m] for m in names], format="csr")
    w = G["fit"](a, np.concatenate([t] + [G["cen"][m][i] * total for m in names]), base)
    err = {m: 50 * np.abs(shares(w, G["ind"][m]) - G["cen"][m][i]).sum() for m in ATTRIBUTES}
    held = {m: 50 * np.abs(shares(w, ind) - c[i]).sum() for m, (c, ind) in G["held"].items()}
    demo = np.abs(w @ G["a"] - t).sum() / t.sum() * 100
    return w, err, held, effective_sample(w), demo


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--region", default="E12000001", help="region code")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--order", choices=["worst", "best"], default="worst")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    cfg = load_config(args.config)
    las = find_areas([args.region])[args.region]
    download_inputs(cfg.paths["projections"], cfg.paths["census_tables"])
    download_two_way(cfg.paths["census_tables"], args.region, las)
    setup(cfg, args.region, las, args.seed)  # shared with the workers
    chosen, w, rows = [], [None] * len(las), []
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as ex:
        def run(names):
            return list(ex.map(solve, [(i, names, w[i]) for i in range(len(las))]))

        res = run([])
        while True:
            w = [r[0] for r in res]
            for la, (_, err, held, ess, demo) in zip(las, res):
                for kind, e in (("attribute", err), ("held out", held)):
                    rows += [{"n_targets": len(chosen), "added": chosen[-1] if chosen else "", "la_code": la,
                              "kind": kind, "name": m, "error": v, "effective_n": ess, "demographic_error": demo}
                             for m, v in e.items()]
            mean = {m: np.mean([r[1][m] for r in res]) for m in ATTRIBUTES}
            print(f"{len(chosen)} {chosen[-1] if chosen else '-':20s} mean {np.mean(list(mean.values())):.2f} "
                  f"held out {np.mean([list(r[2].values()) for r in res]):.2f} "
                  f"effective n min {min(r[3] for r in res):,.0f} mean {np.mean([r[3] for r in res]):,.0f} "
                  f"demographic {np.mean([r[4] for r in res]):.3f} | "
                  + " ".join(f"{m}={v:.1f}" for m, v in mean.items()), flush=True)
            left = [m for m in ATTRIBUTES if m not in chosen]
            if not left:
                break
            if args.order == "worst":
                chosen.append(max(left, key=mean.get))
                res = run(chosen)
            else:
                trials = {m: run(chosen + [m]) for m in left}
                score = {m: np.mean([list(r[1].values()) for r in tr]) for m, tr in trials.items()}
                chosen.append(min(score, key=score.get))
                res = trials[chosen[-1]]
    pd.DataFrame(rows).to_csv(OUT / f"selection_{args.region}_{args.order}.csv", index=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
