"""Build the synthetic population of one region: ages, weights, whole households, output files."""

import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy import sparse
from threadpoolctl import threadpool_limits

from .ages import assign_ages
from .census import census_shares, indicators
from .config import BASE_YEAR, Config
from .fit import METHODS, effective_sample, whole_households
from .model import generate
from .sample import AGE_LO, HH_TYPES, load_households, load_individuals, variable
from .targets import SEXES, household_matrix, target_names, target_vector

COPIES = 5  # copies of each sampled household, with different ages drawn
SEED = 1
WORKERS = min(4, os.cpu_count() or 1)  # LAs fitted at the same time
R = {}  # the region being built, shared with the worker processes


def split_open_ages(age: np.ndarray, sex: np.ndarray, t: pd.DataFrame, rng) -> np.ndarray:
    """Single years for ages 70-74 to 85+ (90 = 90 and over), in proportion to the targets."""
    out = AGE_LO[age].copy()
    t = t[t["table"] == "person"]
    for code in range(70, 74):
        oldest = AGE_LO[code + 1] - 1 if code < 73 else 90
        for s, name in enumerate(SEXES, start=1):
            m = (age == code) & (sex == s)
            years = t[(t["sex"] == name) & t["age"].between(AGE_LO[code], oldest)]
            p = years["value"].to_numpy(dtype=float)
            if m.any():
                p = p if p.sum() > 0 else np.ones(len(p))
                out[m] = rng.choice(years["age"].to_numpy(dtype=int), size=m.sum(), p=p / p.sum())
    return out


def build_la(i: int) -> list[tuple]:
    """Fit and sample one LA, for every year."""
    cfg, q, la = R["cfg"], R["q"], R["las"][i]
    fit = METHODS[cfg.fit]
    n = len(R["size"])
    results = []
    with threadpool_limits(1):
        # base year: the projections plus census shares of the chosen attributes
        t = R["targets"][la, BASE_YEAR]
        goal = target_vector(t)
        total = t.loc[t["table"] == "household", "value"].sum()
        base_goal = np.concatenate([goal, R["shares"][i] * total])
        base = fit(R["a_base"], base_goal, np.full(n, total / n))
        for year in cfg.years:
            rng = np.random.default_rng([SEED, year, int(la[1:])])
            t = R["targets"][la, year]
            if year == BASE_YEAR:
                a, goal, names, w = R["a_base"], base_goal, R["names"], base
            else:
                # later years: start from the base year's weights, match the projections only
                a, goal, names = R["a"], target_vector(t), target_names()
                w = fit(a, goal, base * t.loc[t["table"] == "household", "value"].sum() / total)
            pick = whole_households(w, R["order"], rng)
            size = R["size"][pick]
            rows = np.repeat(R["start"][pick] - np.r_[0, np.cumsum(size)[:-1]], size) + np.arange(size.sum())
            s = q.iloc[rows]
            people = R["people"].iloc[s["src"].to_numpy()].reset_index(drop=True)
            people.insert(0, "la_code", la)
            people.insert(1, "household_id", np.repeat(np.arange(len(pick)), size))
            people.insert(2, "age", split_open_ages(s["age"].to_numpy(), s["sex"].to_numpy(), t, rng).astype("int8"))
            people = generate(people, [variable(v) for v in cfg.attributes["modelled"]], cfg.model)
            report = pd.DataFrame({"year": year, "la_code": la, "target": names, "value": goal,
                                   "weights": a.T @ w, "output": a.T @ np.bincount(pick, minlength=n)})
            # effective sample over original households, adding up their copies
            ess = effective_sample(np.bincount(np.arange(n) % R["n_source"], weights=w))
            results.append((year, len(pick), ess, people, report))
    return results


def output_columns(p: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """The columns of SN 9156 that go to the output."""
    chosen = [variable(v) for names in cfg.attributes.values() for v in names]
    if missing := [v for v in chosen if v not in p]:
        raise ValueError(f"attributes: {missing} not in the household sample (SN 9156)")
    out = p[["household_id_m", "role", "sex", "hh_type"] + [v for v in dict.fromkeys(chosen) if v not in ("sex",)]]
    out = out.rename(columns={"household_id_m": "source_household_id"})
    return out.astype({c: "category" for c in ("source_household_id", "role", "hh_type")})


def build_region(cfg: Config, region: str, las: list[str], targets: pd.DataFrame, survey: pd.DataFrame) -> pd.DataFrame:
    """Write people_<region>_<year>.parquet for every year; return the fit of every target."""
    p = load_households(cfg.paths["household_sample"], region)
    people = output_columns(p, cfg)  # checks the attribute names before the long steps
    q = assign_ages(p, load_individuals(cfg.paths["person_sample"], region), survey, COPIES, np.random.default_rng(SEED))
    q = q.sort_values("hh", kind="stable").reset_index(drop=True)

    hh = p.drop_duplicates("hh")
    hh_type = np.tile(hh["hh_type"].map(HH_TYPES.index).to_numpy(), COPIES)
    size = np.bincount(q["hh"])
    a = household_matrix(q, hh_type)
    chosen = cfg.attributes["sampled_with_target"]
    shares = [census_shares(v, cfg.paths["census_tables"], las) for v in chosen]
    hrp_age = q[q["role"] == "hrp"].set_index("hh")["age"].sort_index().to_numpy()
    t = targets[targets["la_code"].isin(las) & targets["year"].isin({BASE_YEAR, *cfg.years})]
    R.update(
        cfg=cfg, las=las, q=q, people=people, n_source=len(hh), size=size, a=a,
        a_base=sparse.hstack([a] + [np.tile(indicators(v, hh), (COPIES, 1)) for v in chosen], format="csr"),
        shares=np.hstack([np.zeros((len(las), 0))] + [s.to_numpy() for s in shares]),
        names=target_names() + [f"{v}|{c}" for v, s in zip(chosen, shares) for c in s.columns],
        start=np.concatenate([[0], np.cumsum(size)[:-1]]),
        order=np.lexsort((size, hrp_age, hh_type)),  # similar households next to each other
        targets=dict(tuple(t.groupby(["la_code", "year"]))))

    out = cfg.paths["outputs"]
    files = {y: out / f"people_{region}_{y}.parquet" for y in cfg.years}
    writers, next_id, reports = {}, dict.fromkeys(cfg.years, 0), []
    try:
        # forked workers share the region's data without copying it
        with ProcessPoolExecutor(WORKERS, mp_context=get_context("fork")) as pool:
            for la, results in zip(las, pool.map(build_la, range(len(las)))):
                for year, n_households, ess, df, report in results:
                    df["household_id"] += next_id[year]
                    next_id[year] += n_households
                    table = pa.Table.from_pandas(df, preserve_index=False)
                    if year not in writers:
                        writers[year] = pq.ParquetWriter(files[year].with_suffix(".part"), table.schema)
                    writers[year].write_table(table.cast(writers[year].schema))
                    reports.append(report)
                    print(f"  {year} {la}: {n_households:9,} households {len(df):9,} people; "
                          f"effective sample {ess:6,.0f} of {len(hh):,}", flush=True)
    finally:
        for w in writers.values():
            w.close()
        R.clear()
    for f in files.values():  # only complete files get their final name
        f.with_suffix(".part").rename(f)
    return pd.concat(reports)
