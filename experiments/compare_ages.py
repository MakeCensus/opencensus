"""Do members of the same household have ages that fit together?

1. Families: gaps between brothers and sisters, and between parents and children,
   against Understanding Society. The survey is split in two by family, so the
   households used as a benchmark are never the ones copied from.
2. Couples, students and marital status in the output of a run, against SN 9154
   (Census 2021 individuals, 5%, by region). It gives each person's age and their
   HRP's age, and is not used to build the population. Ages 16 to 69 only.

Run with:  uv run python -m experiments.compare_ages [--region E12000001] [--year 2022] [--census <SN 9154>]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from opencensus.ages import assign_ages
from opencensus.config import load_config
from opencensus.sample import load_households, load_survey, read_tab

LEGAL = {1: 1, 2: 2, 3: 2, 4: 3, 5: 4, 6: 5}  # SN 9154 marital status -> SN 9156


def gaps(q: pd.DataFrame, weight: pd.Series) -> dict[str, float]:
    """Statistics on households with dependent children, and between other adults."""
    q = q.assign(years=q["age"], w=q["hh"].map(weight))
    hrp = q[q["role"] == "hrp"].set_index("hh")["years"]
    women = q[q["role"].isin(["hrp", "partner"]) & (q["sex"] == 1)].groupby("hh")["years"].min()

    # brothers and sisters: age gaps between neighbours in households with two or more children of 0-15
    kids = q[(q["role"] == "child") & (q["band"] == 1)].sort_values(["hh", "years"])
    gap = kids.groupby("hh")["years"].diff()
    s, sw = gap.dropna(), kids["w"][gap.notna()]
    share = lambda mask, w: 100 * np.average(mask, weights=w)
    out = {"siblings under 16: same age %": share(s == 0, sw)}
    out |= {f"  gap {n} year{'s' if n > 1 else ''} %": share(s == n, sw) for n in (1, 2, 3, 4)}
    out |= {"  gap 5-9 years %": share(s.between(5, 9), sw), "  gap 10+ years %": share(s >= 10, sw),
            "  mean sibling gap": np.average(s, weights=sw)}

    all_kids = q[q["role"] == "child"]
    d = all_kids["hh"].map(hrp) - all_kids["years"]
    out["child to HRP: under 16 years %"] = share(d < 16, all_kids["w"])
    d = (all_kids["hh"].map(women) - all_kids["years"]).dropna()
    w = all_kids["w"].loc[d.index]
    mean = np.average(d, weights=w)
    out |= {"child to woman (HRP or partner): under 16 years %": share(d < 16, w), "  over 45 years %": share(d > 45, w),
            "  mean gap to woman": mean, "  sd": np.sqrt(np.average((d - mean) ** 2, weights=w))}

    others = q[q["role"] == "other"]
    d = (others["hh"].map(hrp) - others["years"])
    out["other adult to HRP: within 15 years %"] = share(d.abs() < 15, others["w"])
    pair = others.sort_values(["hh", "years"]).groupby("hh")["years"].diff().dropna()
    out["other adults in the same household: mean gap"] = np.average(pair, weights=others["w"].loc[pair.index])
    return out


def census_people(path: Path, region: str) -> pd.DataFrame:
    """SN 9154 residents of private households, with the columns of the output. Ages 70 and over are dropped."""
    d = read_tab(path, "*", ("region", "resident_age_74m", "hrp_age_59m", "relat_to_hrp", "usual_short_student",
                             "residence_type", "in_full_time_education", "legal_partnership_status_7a"))
    d = d[(d["region"] == region) & (d["residence_type"] == 1) & (d["usual_short_student"] == 1)
          & (d["hrp_age_59m"] > 0) & (d["resident_age_74m"] < 70)]
    rel, age = d["relat_to_hrp"], d["resident_age_74m"]
    role = np.select([rel.isin([1, 2, 3]), (rel > 0) & (age < 16)], ["partner", "child"], default="")
    return pd.DataFrame({"age": age, "hrp_age": d["hrp_age_59m"] + 15, "role": role,
                         "student": d["in_full_time_education"] == 1, "legal": d["legal_partnership_status_7a"].map(LEGAL)})


def census_figures(d: pd.DataFrame) -> tuple[dict, pd.Series, pd.DataFrame]:
    known = d[(d["age"] < 70) & (d["hrp_age"] < 70)]
    couples, children = known[known["role"] == "partner"], known[(known["role"] == "child") & (known["age"] < 16)]
    gap = couples["hrp_age"].astype(int) - couples["age"]
    child = children["hrp_age"].astype(int) - children["age"]
    figures = {"partners: sd of age gap": gap.std(), "  same age %": 100 * (gap == 0).mean(),
               "  gap 10+ years %": 100 * (gap.abs() >= 10).mean(),
               "HRP to child under 16: mean gap": child.mean(), "  sd": child.std()}
    young, adult = d[d["age"].between(16, 24)], d[d["age"].between(16, 69)]
    return (figures, 100 * young.groupby("age")["student"].mean(),
            100 * pd.crosstab(adult["age"], adult["legal"], normalize="index"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--region", default="E12000001")
    parser.add_argument("--year", type=int, default=2022)
    parser.add_argument("--census", type=Path, default=Path("data/raw/ukds/UKDA-9154-tab"))
    args = parser.parse_args()
    cfg = load_config("config.yaml")

    p = load_households(cfg.paths["household_sample"], args.region)
    survey = load_survey(cfg.paths["household_survey"])
    # one family can appear in several waves: split by the HRP's identifier
    half = survey["hh"].map(survey[survey["role"] == "hrp"].set_index("hh")["hrpid"] // 4 % 2)
    donors, test = survey[half == 0], survey[half == 1]
    q = assign_ages(p, donors, 5, np.random.default_rng(1))
    q["band"] = p["resident_age_6a"].to_numpy()[q["src"]]
    out = {"household sample": gaps(q, pd.Series(1.0, index=q["hh"].unique())),
           "survey (held out)": gaps(test, test.groupby("hh")["weight"].first())}
    print(pd.DataFrame(out).round(2).to_string())

    d = pd.read_parquet(cfg.paths["outputs"] / f"people_{args.region}_{args.year}.parquet", columns=[
        "household_id", "age", "role", "in_full_time_education", "legal_partnership_status_6a"])
    d["hrp_age"] = d["household_id"].map(d[d["role"] == "hrp"].set_index("household_id")["age"])
    d["student"], d["legal"] = d["in_full_time_education"] == 1, d["legal_partnership_status_6a"]
    mine, real = census_figures(d), census_figures(census_people(args.census, args.region))
    print("\n" + pd.DataFrame({f"output {args.year}": mine[0], "census (SN 9154)": real[0]}).round(2).to_string())
    print("\nstudents by age, %\n" + pd.DataFrame({"output": mine[1], "census": real[1]}).round(0).T.to_string())
    print(f"average error: students by age {(mine[1] - real[1]).abs().mean():.1f} points, "
          f"marital status by age {(mine[2] - real[2]).abs().stack().mean():.1f} points")


if __name__ == "__main__":
    main()
