"""One tidy table of targets for every English LA and year, from the ONS 2022-based projections.

One row per target:

  table          "person" or "household"
  la_code, la_name, year
  sex            "female" / "male" (person rows only)
  age            single year 0..90, 90 meaning 90 and over (person rows only)
  hrp_age_group  ONS group, e.g. "16-18", "90+" (household rows only)
  hh_type        household type (household rows only)
  value          projected count (unrounded)

Person targets cover private households only. Within each age group of the
projected household population, the group total is spread across single years
of age in proportion to the population projections.
"""

import io
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .sample import AGE_LO, HH_TYPES

HRP_LO = np.array([16, 19] + list(range(25, 90, 5)))  # youngest age in each HRP target group; the last is 85+
LA = r"E0[6789]"  # LA codes; the files also have England and its regions
SEXES = ["female", "male"]  # SN 9156 codes 1, 2
LABELS = {
    "One person households: Male": "one_person_male",
    "One person households: Female": "one_person_female",
    "Households with one dependent child": "one_dependent_child",
    "Households with two dependent children": "two_dependent_children",
    "Households with three or more dependent children": "three_plus_dependent_children",
    "Other households with two or more adults": "other_two_plus_adults",
}


def age_group_bounds(label: str) -> tuple[int, int]:
    """'Age 16 to 18' -> (16, 18); 'Age 90 and over' -> (90, 90)."""
    if m := re.fullmatch(r"Age (\d+) to (\d+)", label):
        return int(m[1]), int(m[2])
    if m := re.fullmatch(r"Age (\d+) and over", label):
        return int(m[1]), 90
    raise ValueError(label)


def group_name(label: str) -> str:
    lo, hi = age_group_bounds(label)
    return f"{lo}+" if label.endswith("and over") else f"{lo}-{hi}"


def read_xlsx(zip_path: Path, member_prefix: str, sheets) -> dict[str, pd.DataFrame]:
    with zipfile.ZipFile(zip_path) as z:
        (name,) = [n for n in z.namelist() if n.startswith(member_prefix)]
        return pd.read_excel(io.BytesIO(z.read(name)), sheet_name=sheets)


def years_long(df: pd.DataFrame, id_cols: list[str]) -> pd.DataFrame:
    year_cols = [c for c in df.columns if re.fullmatch(r"\d{4}", str(c))]
    df = df.rename(columns={c: int(c) for c in year_cols})
    out = df.melt(id_vars=id_cols, value_vars=[int(c) for c in year_cols],
                  var_name="year", value_name="value")
    out["year"] = out["year"].astype(int)
    return out


def snpp_syoa(folder: Path) -> pd.DataFrame:
    frames = []
    with zipfile.ZipFile(folder / "snpp_population_syoa.zip") as z:
        for sex in ("females", "males"):
            df = pd.read_csv(z.open(f"2022 SNPP Population {sex}.csv"))
            df = df[(df["AGE_GROUP"] != "All ages")]
            df["age"] = df["AGE_GROUP"].replace({"90 and over": "90"}).astype(int)
            df["sex"] = sex[:-1]
            frames.append(years_long(df, ["AREA_CODE", "AREA_NAME", "sex", "age"]))
    return pd.concat(frames).rename(columns={"AREA_CODE": "la_code", "AREA_NAME": "la_name"})


def household_population(folder: Path) -> pd.DataFrame:
    sheets = read_xlsx(folder / "hhp_detailed.zip", "Projected household population", ["Female", "Male"])
    frames = []
    for sheet, sex in (("Female", "female"), ("Male", "male")):
        df = sheets[sheet]
        df = df[df["CODE"].str.match(LA) & (df["AGE GROUP"] != "All Ages")].copy()
        df["sex"] = sex
        frames.append(years_long(df, ["CODE", "sex", "AGE GROUP"]))
    out = pd.concat(frames).rename(columns={"CODE": "la_code", "AGE GROUP": "group", "value": "hh_pop"})
    bounds = out["group"].map(age_group_bounds)
    out["lo"], out["hi"] = bounds.str[0], bounds.str[1]
    return out


def person_targets(folder: Path) -> pd.DataFrame:
    syoa = snpp_syoa(folder)
    hhpop = household_population(folder)

    # attach each single year of age to its household-population age group
    groups = hhpop[["lo", "hi", "group"]].drop_duplicates()
    age_to_group = {a: g for lo, hi, g in groups.itertuples(index=False) for a in range(lo, hi + 1)}
    syoa["group"] = syoa["age"].map(age_to_group)
    assert syoa["group"].notna().all()

    keys = ["la_code", "sex", "year", "group"]
    syoa["group_total"] = syoa.groupby(keys)["value"].transform("sum")
    syoa = syoa.merge(hhpop[keys + ["hh_pop"]], on=keys, how="left", validate="many_to_one")
    assert syoa["hh_pop"].notna().all()
    # The household projections' population differs slightly (up to ~1%) from
    # the published SNPP, so the household population is taken as the group
    # total and the SNPP only spreads it across single years of age.
    share = (syoa["hh_pop"] / syoa["group_total"]).where(syoa["group_total"] > 0, 0.0)
    syoa["value"] = syoa["value"] * share

    syoa["table"] = "person"
    return syoa[["table", "la_code", "la_name", "year", "sex", "age", "value"]]


def household_targets(folder: Path) -> pd.DataFrame:
    df = read_xlsx(folder / "hhp_detailed.zip", "Stage 2 projected households", ["Households by type"])["Households by type"]
    df = df[df["AREA CODE"].str.match(LA, na=False)
            & (df["AGE GROUP"] != "All Ages")
            & (df["HOUSEHOLD TYPE"] != "Total")].copy()
    unknown = set(df["HOUSEHOLD TYPE"]) - set(LABELS)
    if unknown:
        raise ValueError(f"unexpected household types: {unknown}")
    df["hh_type"] = df["HOUSEHOLD TYPE"].map(LABELS)
    df["hrp_age_group"] = df["AGE GROUP"].map(group_name)
    out = years_long(df, ["AREA CODE", "AREA NAME", "hrp_age_group", "hh_type"])
    out = out.rename(columns={"AREA CODE": "la_code", "AREA NAME": "la_name"})
    out["table"] = "household"
    return out[["table", "la_code", "la_name", "year", "hrp_age_group", "hh_type", "value"]]


def load_targets(folder: Path, cache: Path) -> pd.DataFrame:
    """All targets. Reading the spreadsheets is slow, so the result is kept in cache."""
    sources = [folder / "snpp_population_syoa.zip", folder / "hhp_detailed.zip"]
    if cache.exists() and cache.stat().st_mtime > max(s.stat().st_mtime for s in sources):
        return pd.read_parquet(cache)
    print("building targets from the projections (first run only)", flush=True)
    people, households = person_targets(folder), household_targets(folder)
    if set(people["la_code"]) != set(households["la_code"]):
        raise ValueError("the population and household projections cover different LAs")
    targets = pd.concat([people, households], ignore_index=True)
    targets["age"] = targets["age"].astype("Int64")
    cache.parent.mkdir(parents=True, exist_ok=True)
    targets.to_parquet(cache, index=False)
    return targets


def target_vector(t: pd.DataFrame) -> np.ndarray:
    """Targets of one LA and year: household type x HRP age group, then sex x age code."""
    h, p = t[t["table"] == "household"], t[t["table"] == "person"]
    out = np.zeros(len(HH_TYPES) * len(HRP_LO) + 2 * len(AGE_LO))
    group = np.digitize(h["hrp_age_group"].str.extract(r"(\d+)")[0].astype(int), HRP_LO) - 1
    np.add.at(out, h["hh_type"].map(HH_TYPES.index).to_numpy(dtype=int) * len(HRP_LO) + group, h["value"])
    code = np.digitize(p["age"].astype(int), AGE_LO) - 1
    np.add.at(out, len(HH_TYPES) * len(HRP_LO) + p["sex"].map(SEXES.index).to_numpy(dtype=int) * len(AGE_LO) + code, p["value"])
    return out


def target_names() -> list[str]:
    """Labels in the order of target_vector, e.g. "one_person_male|85+", "female|42"."""
    def groups(lo):
        return [str(a) if b == a + 1 else f"{a}-{b - 1}" for a, b in zip(lo[:-1], lo[1:])] + [f"{lo[-1]}+"]
    return [f"{t}|{g}" for t in HH_TYPES for g in groups(HRP_LO)] + [f"{s}|{g}" for s in SEXES for g in groups(AGE_LO)]


def household_matrix(q: pd.DataFrame, hh_type: np.ndarray) -> sparse.csr_array:
    """Households x targets, in the order of target_vector: what one household adds to each target."""
    n, first = len(hh_type), len(HH_TYPES) * len(HRP_LO)
    hrp = q[q["role"] == "hrp"]
    hh, age = hrp["hh"].to_numpy(), AGE_LO[hrp["age"]]
    rows = np.concatenate([hh, q["hh"]])
    cols = np.concatenate([hh_type[hh] * len(HRP_LO) + np.digitize(age, HRP_LO) - 1,
                           first + (q["sex"].to_numpy(dtype=int) - 1) * len(AGE_LO) + q["age"].to_numpy()])
    # repeated entries add up: two girls of 7 count as 2
    return sparse.csr_array((np.ones(len(rows)), (rows, cols)), shape=(n, first + 2 * len(AGE_LO)))
