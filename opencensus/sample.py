"""Read the two samples: census households (SN 9156) and survey households (SN 6614).

The census sample only has six age bands (0-15, 16-24, 25-34, 35-49, 50-64, 65+).
"""

import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from pyarrow import csv

from .census import ATTRIBUTES

OLDEST = 90  # stands for 90 and over, as in the projections
HH_TYPES = ["one_person_male", "one_person_female", "one_dependent_child", "two_dependent_children",
            "three_plus_dependent_children", "other_two_plus_adults"]
WAVES = "jklmnop"  # Understanding Society waves 10 to 16, 2018 to 2025


def age_band(age) -> np.ndarray:
    """SN 9156 age band, 1..6."""
    return np.digitize(age, [16, 25, 35, 50, 65]) + 1


@lru_cache(maxsize=2)
def read_tab(path: Path, member: str, columns: tuple | None = None) -> pd.DataFrame:
    """One .tab file of a UK Data Service study, from its unzipped folder or its zip."""
    pattern = f"tab/{member}.tab"
    if path.is_dir():
        found = list(path.glob(pattern)) or list(path.glob(f"UKDA-*/{pattern}"))
        source = found[0] if found else None
    elif path.is_file():
        z = zipfile.ZipFile(path)
        found = [n for n in z.namelist() if Path(n).match(f"UKDA-*/{pattern}")]
        source = z.open(found[0]) if found else None
    else:
        raise FileNotFoundError(f"{path} does not exist; see 'paths' in the config")
    if source is None:
        raise FileNotFoundError(f"no {pattern} in {path}")
    # pyarrow reads these wide files on all cores, several times faster than pandas.
    # It takes column types from the first block, so the blocks are large
    df = csv.read_csv(source, read_options=csv.ReadOptions(block_size=16 << 20),
                      parse_options=csv.ParseOptions(delimiter="\t"),
                      convert_options=csv.ConvertOptions(include_columns=columns, strings_can_be_null=True)).to_pandas()
    codes = df.select_dtypes("int64").columns
    return df.astype({c: "int8" for c in codes if df[c].between(-128, 127).all()})


def variable(attribute: str) -> str:
    """SN 9156 variable for an attribute name used in the config."""
    return ATTRIBUTES[attribute][1] if attribute in ATTRIBUTES else attribute


def load_households(path: Path, region: str) -> pd.DataFrame:
    """SN 9156 person rows of one region, with hh (index), hh_type and role."""
    p = read_tab(path, "*")
    p = p[p["region"] == region]
    # drop vacant homes, short-term residents and students living elsewhere in term time
    p = p[(p["hh_size_9a"] > 0) & (p["usual_short_student"] == 1)]
    # the projections have no reference persons (HRPs) under 16
    p = p[p["hrp_age_6m"] > 0]
    p = p.sort_values(["household_id_m", "hh_reference_person_ind"], ascending=[True, False])
    p["hh"] = p.groupby("household_id_m", sort=True).ngroup()
    n = p.groupby("hh")["sex"].transform("size")
    is_hrp = p["hh_reference_person_ind"] == 1
    # a few households have lost their HRP or other members; they can't be typed
    good = (is_hrp.groupby(p["hh"]).transform("sum") == 1) & (n.clip(upper=8) == p["hh_size_9a"])
    if not good.all():
        print(f"  dropped {p.loc[~good, 'hh'].nunique()} incomplete households")
        p, n, is_hrp = p[good].copy(), n[good], is_hrp[good]
        p["hh"] = p.groupby("hh").ngroup()

    kids = (p["dependent_child_ind"] == 1).groupby(p["hh"]).transform("sum")
    p["hh_type"] = np.select([(n == 1) & (p["hrp_sex"] == 2), n == 1, kids == 1, kids == 2, kids >= 3],
                             HH_TYPES[:5], default=HH_TYPES[5])

    # SN 9156 has no relationship variable. In couple households the partner is
    # taken to be the non-dependent adult closest in age band to the HRP, with a
    # matching marital status.
    married = p["hh_families_type_6a"] == 2
    couple = married | (p["hh_families_type_6a"] == 3)
    candidate = (couple & ~is_hrp & (p["dependent_child_ind"] != 1) & (p["resident_age_6a"] > 1)
                 & ((p["legal_partnership_status_6a"] == 2) == married))
    distance = (p["resident_age_6a"] - p["hrp_age_6m"] - 1).abs() + 0.5 * (p["sex"] == p["hrp_sex"])
    partner = distance[candidate].groupby(p.loc[candidate, "hh"]).idxmin()
    p["role"] = np.where(is_hrp, "hrp", np.where(p["dependent_child_ind"] == 1, "child", "other"))
    p.loc[partner, "role"] = "partner"
    return p.reset_index(drop=True)


def load_survey(path: Path) -> pd.DataFrame:
    """Understanding Society: every member of every responding household, with exact ages.

    One row per person and wave. A household returns in several waves, a year
    older each time. hh is unique to a household and wave; weight is the
    cross-sectional household weight.
    """
    waves = []
    for w in WAVES:
        names = {f"{w}_{v}": v for v in ("hidp", "age_dv", "sex_dv", "hrpid", "ppid", "depchl_dv")}
        p = read_tab(path, f"ukhls/{w}_indall", ("pidp", *names)).rename(columns=names)
        weight = f"{w}_hhdenui_xw" if w < "n" else f"{w}_hhdeng2_xw"
        h = read_tab(path, f"ukhls/{w}_hhresp", (f"{w}_hidp", weight))
        s = read_tab(path, f"ukhls/{w}_indresp", ("pidp", f"{w}_jbstat"))
        p = p.merge(h.set_axis(["hidp", "weight"], axis=1), on="hidp").merge(
            s.set_axis(["pidp", "status"], axis=1), on="pidp", how="left")
        waves.append(p.assign(wave=w))
    p = pd.concat(waves, ignore_index=True)
    p["hh"] = p.groupby(["wave", "hidp"]).ngroup()
    p["role"] = np.select(
        [p["pidp"] == p["hrpid"], p["ppid"] == p["hrpid"], (p["depchl_dv"] == 1) & (p["age_dv"] <= 18)],
        ["hrp", "partner", "child"], default="other")
    known = (p["age_dv"] >= 0) & p["sex_dv"].isin([1, 2])
    good = known.groupby(p["hh"]).transform("all") & (p["weight"] > 0)
    good &= (p["role"] == "hrp").groupby(p["hh"]).transform("sum") == 1
    p = p[good].copy()
    p["sex"] = p["sex_dv"].map({1: 2, 2: 1})  # to the census codes: 1 female, 2 male
    p["age"] = p["age_dv"].clip(upper=OLDEST)
    p["band"] = age_band(p["age"])
    # -1: not interviewed, so not known. Counting them as non-students would mix students in
    p["student"] = np.where(p["status"].isna() | (p["status"] < 0), -1, p["status"] == 7)
    # as in the census, students of 16-18 living with family are dependent children
    p.loc[(p["role"] == "other") & p["age"].between(16, 18) & (p["student"] == 1), "role"] = "child"
    return p[["hh", "hrpid", "wave", "weight", "role", "sex", "age", "band", "student"]]
