"""Build the person model's training table from SN 9155 (see docs/person_model_spec.md).

One row per person aged 16 or over in a private household in England: 12 inputs,
then 9 outputs with the names and codes of SN 9156.

Run with:  uv run python -m opencensus.training [--sample <SN 9155 folder or zip>] [--out <file>]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .sample import read_tab


def groups(*sources) -> dict[int, int]:
    """{source code: new code}: new codes 1, 2, ... from lists of source codes. -8 stays -8."""
    return {-8: -8} | {code: new for new, codes in enumerate(sources, 1) for code in codes}


# output (SN 9156 name): (SN 9155 variable, {SN 9155 code: output code})
OUTPUTS = {
    "economic_activity_status_4a": ("economic_activity_status_15m", groups([1, 2, 3, 4, 5, 6, 8], [7, 9], range(10, 15))),
    "occupation_10a": ("occupation_27a", groups(
        [1, 2], range(3, 7), range(7, 12), [12, 13], range(14, 18), [18, 19, 20], [21, 22], [23, 24], [25, 26])),
    "industry_9a": ("industry_16a", groups([1], [2], [3], [4, 6], [5, 7], range(8, 12), [12, 13, 14], [15])),
    "ns_sec_10a": ("ns_sec", groups([1, 2, 3], [4, 5, 6], [7], [8, 9], [10, 11], [12], [13], [14, 15], [16])),
    "highest_qualification_7a": ("highest_qualification", {-8: -8, 0: 0, 1: 1, 2: 2, 4: 3, 5: 4, 3: 5, 6: 5}),
    "in_full_time_education": ("in_full_time_education", groups([1], [2])),
    "health_in_general": ("health_in_general", groups([1], [2], [3], [4], [5])),
    "workplace_travel_6m": ("workplace_travel", groups([1, 2, 3], [4, 5], [6, 7, 8], [9], [10])),
    "legal_partnership_status_6a": ("legal_partnership_status_7a", groups([1], [2, 3], [4], [5], [6])),
}
TENURE = {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 2, 6: 2, 7: 2, 8: 2, 9: 2}
ROOMS = {1: 1, 2: 1, 3: 1, 4: 2, 5: 2}
AGE_16_18 = 4  # the first age group modelled
SOURCE = ["residence_type", "usual_short_student", "gltla22cd", "resident_age_18m", "sex", "relat_to_hrp",
          "family_dependent_children_8m", "hh_adults_and_children_8m", "hh_size_7a", "hh_tenure", "number_of_cars_6a",
          "accommodation_type_5a", "occupancy_rating_rooms_6a", "hrp_age_16m", "hrp_ns_sec"]


def household_role(d: pd.DataFrame) -> np.ndarray:
    """hrp, partner, (dependent) child or other; "drop" where it can't be told. For ages 16 and over."""
    rel = d["relat_to_hrp"]
    # HRPs aren't flagged: they have no relationship, and their own values equal the HRP's
    hrp = (rel == -8) & (d["hrp_age_16m"] == d["resident_age_18m"] - 3) & (d["hrp_ns_sec"] == d["ns_sec"])
    child = (rel.between(4, 13) & (d["resident_age_18m"] == AGE_16_18) & (d["in_full_time_education"] == 1)
             & (d["family_dependent_children_8m"] >= 2))
    return np.select([hrp, rel.isin([1, 2, 3]), child, rel.between(4, 13)],
                     ["hrp", "partner", "child", "other"], default="drop")


def training_table(path: Path) -> pd.DataFrame:
    d = read_tab(path, "*", tuple(dict.fromkeys(SOURCE + [source for source, _ in OUTPUTS.values()])))
    d = d[(d["residence_type"] == 1) & (d["usual_short_student"] == 1) & d["gltla22cd"].str.startswith("E")
          & (d["hrp_age_16m"] > 0) & (d["resident_age_18m"] >= AGE_16_18)]
    role = household_role(d)
    print(f"{len(d):,} people aged 16 or over in private households in England; "
          f"{(role == 'drop').sum():,} dropped because their role is unclear")
    d, role = d[role != "drop"], role[role != "drop"]
    member = role != "hrp"  # an HRP's own NS-SEC is an output, so it must not be an input too
    table = pd.DataFrame({
        "la_group": d["gltla22cd"],
        "age_group": d["resident_age_18m"],
        "sex": d["sex"],
        "role": role,
        "hh_adults_and_children_8m": d["hh_adults_and_children_8m"],
        "hh_size": d["hh_size_7a"],
        "hh_tenure_4a": d["hh_tenure"].map(TENURE),
        "number_of_cars_5a": d["number_of_cars_6a"].clip(upper=3),
        "accommodation_type_5a": d["accommodation_type_5a"],
        "occupancy_rating_rooms_3a": d["occupancy_rating_rooms_6a"].map(ROOMS),
        "hrp_age_group": d["hrp_age_16m"].where(member, 0),
        "hrp_ns_sec_10a": d["hrp_ns_sec"].map(OUTPUTS["ns_sec_10a"][1]).where(member, 0),
    } | {name: d[source].map(codes) for name, (source, codes) in OUTPUTS.items()})
    codes = table.columns.difference(["la_group", "role"])
    if table.isna().any(axis=None):
        raise ValueError(f"codes missing from the recodes: {list(table.columns[table.isna().any()])}")
    return table.astype({c: "int8" for c in codes}).reset_index(drop=True)


def broken_rules(p: pd.DataFrame) -> dict[str, int]:
    """How many people aged 16 or over break each rule of the spec. Also for checking generated people."""
    employed, no_job = p["economic_activity_status_4a"] == 1, p["occupation_10a"] == -8
    student = p["in_full_time_education"] == 1
    return {name: int(broken.sum()) for name, broken in {
        "travel only if employed": (p["workplace_travel_6m"] != -8) != employed,
        "occupation and industry together": no_job != (p["industry_9a"] == -8),
        "employed have an occupation": employed & no_job,
        "no occupation: never worked or student": no_job & ~p["ns_sec_10a"].isin([8, 9]),
        "student NS-SEC only for students": (p["ns_sec_10a"] == 9) != student,
        "dependent children study": (p["role"] == "child") & ~student,
    }.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sample", type=Path, default=Path("data/raw/ukds/UKDA-9155-tab"))
    parser.add_argument("--out", type=Path, default=Path("data/model/person_train.parquet"))
    args = parser.parse_args()
    table = training_table(args.sample)
    if any((broken := broken_rules(table)).values()):
        raise ValueError(f"the training data breaks its own rules: {broken}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(args.out, index=False)
    print(f"{args.out}: {len(table):,} rows, {table.shape[1]} columns, {table['la_group'].nunique()} LA groups")
    print("roles:", table["role"].value_counts().to_dict())


if __name__ == "__main__":
    main()
