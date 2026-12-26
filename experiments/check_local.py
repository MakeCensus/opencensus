"""Compare cars, tenure and economic activity by LA with Census 2021.

Cars and tenure are matched to the census by default, so only economic activity
is a real test here (select_targets.py has the held-out tables). The yardstick
is giving every LA the region's census share: a population that does no better
captures no local variation. Needs the outputs of a run with these attributes.

Run with:  uv run python -m experiments.check_local [--region E12000001] [--year 2022]
"""

import argparse
import sys

import numpy as np
import pandas as pd

from opencensus.census import read_table
from opencensus.config import AREAS, find_areas, load_config

CARS, TEN = "Number of cars or vans: ", "Tenure of household: "
ECON = "Economic activity status: "
ACTIVE, STUDENT = ECON + "Economically active (excluding full-time students)", ECON + "Economically active and a full-time student"
# table: (census table, SN 9156 variable, households or people, {code: (label, census columns)})
TABLES = {
    "cars": ("ts045", "number_of_cars_5a", "households", {
        0: ("no car", [CARS + "No cars or vans in household"]),
        1: ("1 car", [CARS + "1 car or van in household"]),
        2: ("2 cars", [CARS + "2 cars or vans in household"]),
        3: ("3+ cars", [CARS + "3 or more cars or vans in household"])}),
    "tenure": ("ts054", "hh_tenure_4a", "households", {
        0: ("owned/shared", [TEN + "Owned", TEN + "Shared ownership"]),
        1: ("social rented", [TEN + "Social rented"]),
        2: ("private/rent free", [TEN + "Private rented", TEN + "Lives rent free"])}),
    "activity": ("ts066", "economic_activity_status_4a", "people", {
        1: ("employed", [ACTIVE + ":In employment", STUDENT + ":In employment"]),
        2: ("unemployed", [ACTIVE + ": Unemployed", STUDENT + ": Unemployed"]),
        3: ("inactive", [ECON + "Economically inactive"])}),
}


def census_counts(folder, table: str, codes: dict, las: list[str]) -> pd.DataFrame:
    df = read_table(folder, table, las)
    out = pd.DataFrame({label: df[cols].sum(axis=1) for label, cols in codes.values()})
    (total,) = [c for c in df.columns if ": Total: " in c]
    # categories must cover the whole table (published cells are perturbed slightly)
    assert ((out.sum(axis=1) - df[total]).abs() <= 100).all()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--region", default="E12000001", help="region code")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--year", type=int, default=2022)
    args = ap.parse_args()
    cfg = load_config(args.config)
    las = [la for la in find_areas([args.region])[args.region] if la in cfg.regions.get(args.region, [])]

    people = pd.read_parquet(
        cfg.paths["outputs"] / f"people_{args.region}_{args.year}.parquet",
        columns=["la_code", "age", "role"] + [v for _, v, _, _ in TABLES.values()])
    names = AREAS.set_index("la_code")["la_name"]

    frames = []
    for name, (table, var, unit, codes) in TABLES.items():
        census = census_counts(cfg.paths["census_tables"], table, codes, las)
        rows = people[people["role"] == "hrp"] if unit == "households" else people[people["age"] >= 16]
        ours = pd.crosstab(rows["la_code"], rows[var]).loc[las]
        extra = ours.drop(columns=list(codes), errors="ignore").to_numpy().sum()
        if extra:
            print(f"{name}: {extra:,} {unit} without a valid code ({extra / len(rows):.2%}) left out")
        ours = ours[list(codes)].set_axis(census.columns, axis=1)
        region = 100 * census.sum() / census.to_numpy().sum()
        ours_region = 100 * ours.sum() / ours.to_numpy().sum()
        c = 100 * census.div(census.sum(axis=1), axis=0)
        o = 100 * ours.div(ours.sum(axis=1), axis=0)
        for label in census.columns:
            frames.append(pd.DataFrame({
                "table": name, "category": label, "la_code": las, "la_name": names.loc[las].to_numpy(),
                "census": c[label].to_numpy(), "baseline": o[label].to_numpy(),
                "census_region": region[label], "baseline_region": ours_region[label]}))
    df = pd.concat(frames, ignore_index=True)
    df["error"] = df["baseline"] - df["census"]

    def summary(g):
        dc, do = g["census"] - g["census_region"], g["baseline"] - g["baseline_region"]
        return pd.Series({
            "census region": g["census_region"].iloc[0], "baseline region": g["baseline_region"].iloc[0],
            "census min": g["census"].min(), "census max": g["census"].max(),
            "baseline min": g["baseline"].min(), "baseline max": g["baseline"].max(),
            "mean abs err": g["error"].abs().mean(), "yardstick err": dc.abs().mean(),
            "max abs err": g["error"].abs().max(), "corr": np.corrcoef(dc, do)[0, 1],
            # share of between-LA variance explained, ignoring any region-wide offset
            "explained": 1 - ((do - dc) ** 2).sum() / (dc ** 2).sum()})

    s = df.groupby(["table", "category"], sort=False)[list(df.columns[2:])].apply(summary)
    print(s.round(2).to_string())
    for label in ("no car", "social rented", "private/rent free", "employed"):
        d = df[df["category"] == label].sort_values("census")
        print(f"\n{label} (%)\n" + d[["la_name", "census", "baseline", "error"]].round(1).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
