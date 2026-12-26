"""Do members of the same household have ages that fit together?

Compares gaps between family members in the household sample, with ages drawn
  one at a time   from SN 9154, given only the HRP's age (the first version)
  jointly         copied from similar Understanding Society households
against Understanding Society itself. The survey is split in two by family, so
the households used as a benchmark are never the ones copied from.

Run with:  uv run python -m experiments.compare_ages [config.yaml] [region code]
"""

import sys

import numpy as np
import pandas as pd

from opencensus.ages import assign_ages
from opencensus.config import load_config
from opencensus.sample import AGE_LO, load_households, load_individuals, load_survey


def gaps(q: pd.DataFrame, weight: pd.Series) -> dict[str, float]:
    """Statistics on households with dependent children, and between other adults."""
    q = q.assign(years=AGE_LO[q["age"]], w=q["hh"].map(weight))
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


def main() -> None:
    cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "config.yaml")
    region = sys.argv[2] if len(sys.argv) > 2 else "E12000001"
    p = load_households(cfg.paths["household_sample"], region)
    individuals = load_individuals(cfg.paths["person_sample"], region)
    survey = load_survey(cfg.paths["household_survey"])
    # one family can appear in several waves: split by the HRP's identifier
    half = survey["hh"].map(survey[survey["role"] == "hrp"].set_index("hh")["hrpid"] // 4 % 2)
    donors, test = survey[half == 0], survey[half == 1]

    out = {}
    for name, s in (("one at a time", None), ("jointly", donors)):
        q = assign_ages(p, individuals, s, 5, np.random.default_rng(1))
        q["band"] = p["resident_age_6a"].to_numpy()[q["src"]]
        out[name] = gaps(q, pd.Series(1.0, index=q["hh"].unique()))
    out["survey (held out)"] = gaps(test, test.groupby("hh")["weight"].first())
    print(pd.DataFrame(out).round(2).to_string())


if __name__ == "__main__":
    main()
