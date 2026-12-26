"""Give everyone in the household sample a precise age that fits the rest of the household.

1. Reference persons (HRPs) and couples come from the 5% census sample of
   individuals (SN 9154). It records each person's age and their HRP's age, so a
   couple gets both ages from one real couple.
2. Everyone else comes from Understanding Society, which has exact ages for whole
   households. Find survey households with the same members (number of children
   and other adults in each age band) whose HRP and partner are closest in age,
   pick one (by survey weight), and copy the ages of its children and other adults together. Gaps
   between brothers and sisters are therefore real ones.
3. Members of unusual households with too few matches are drawn one at a time
   from SN 9154, given the HRP's age.

Ages always stay within the band recorded in SN 9156. Codes: see sample.py.
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .sample import AGE_LO, BAND

NEAREST = 20  # survey households to choose between
MIN_DONORS = 20  # below this, look for a less exact kind of match
MIN_GAP = 16  # avoid children less than this much younger than the woman (or lone father)


def draw(need: pd.DataFrame, donors: pd.DataFrame, levels: list[list[str]], rng, min_n=20, value="age") -> np.ndarray:
    """Draw a donor value for each row of need, using the first (most detailed)
    list of matching variables that gives at least min_n donors."""
    out = np.full(len(need), -1)
    for keys in levels:
        floor = 1 if keys is levels[-1] else min_n
        pools = {k: v.to_numpy() for k, v in donors.groupby(keys)[value] if len(v) >= floor}
        left = np.flatnonzero(out < 0)
        for k, group in need.iloc[left].reset_index(drop=True).groupby(keys):
            if k in pools:
                out[left[group.index]] = rng.choice(pools[k], size=len(group))
    if (out < 0).any():
        raise ValueError(f"no donor for {(out < 0).sum()} people")
    return out


def draw_couples(q: pd.DataFrame, donors: pd.DataFrame, rng) -> None:
    """Ages of HRPs and partners, from SN 9154."""
    hrp = q["role"] == "hrp"
    q.loc[hrp, "age"] = draw(q[hrp], donors[donors["role"] == "hrp"], [
        ["band", "sex", "comp", "legal", "fte"], ["band", "sex", "comp", "legal"],
        ["band", "sex", "comp"], ["band"]], rng)
    # both ages from one partner row, replacing the HRP's age drawn above
    q["hrp_band"] = q["hh"].map(q[hrp].set_index("hh")["band"])
    partners = donors[donors["role"] == "partner"].copy()
    partners["pair"] = partners["hrp_age"].astype(int) * 100 + partners["age"]
    m = q["role"] == "partner"
    pair = draw(q[m], partners, [["band", "sex", "hrp_band", "comp"], ["band", "sex", "hrp_band"],
                                 ["band", "hrp_band"], ["hrp_band"]], rng, value="pair")
    seen = BAND[pair % 100] == q.loc[m, "band"]  # false for pairs of bands not in SN 9154
    q.loc[m, "age"] = np.where(seen, pair % 100, -1)
    if not seen.all():
        rest = q.index[m][~seen]
        q.loc[rest, "age"] = draw(q.loc[rest], partners, [["band"]], rng)
    new = pd.Series(pair // 100, index=q.loc[m, "hh"])[seen.to_numpy()]
    q.loc[hrp, "age"] = q.loc[hrp, "hh"].map(new).fillna(q.loc[hrp, "age"]).astype(int)


def describe(q: pd.DataFrame) -> pd.DataFrame:
    """One row per household with children or other adults: who heads it, their ages, and who else is there."""
    hrp, partner = (q[q["role"] == r].set_index("hh")[["sex", "age"]] for r in ("hrp", "partner"))
    h = hrp.join(partner, rsuffix="_2")
    couple = h["age_2"].notna()
    h["heads"] = np.where(couple, "couple", np.where(h["sex"] == 1, "woman", "man"))
    # for couples compare the woman's age with the woman's, whichever is the HRP
    swap = couple & (h["sex"] > h["sex_2"])
    a, b = AGE_LO[h["age"]].astype(float), AGE_LO[h["age_2"].fillna(0).astype(int)] * couple.astype(float)
    h["x"], h["y"] = np.where(swap, b, a), np.where(swap, a, b)
    rest = q[q["role"].isin(["child", "other"])]
    student = (rest["band"] == 2) & (rest["role"] == "other") & (rest["fte"] == 1)
    unknown = (rest["band"] == 2) & (rest["role"] == "other") & (rest["fte"] == -1)
    # e.g. children "11", others "2s5": bands, with s for 16-24s who are students
    code = rest["band"].astype(str) + np.where(student, "s", np.where(unknown, "?", ""))
    for role, name in (("child", "children"), ("other", "others")):
        m = rest["role"] == role
        h[name] = code[m].sort_values().groupby(rest.loc[m, "hh"]).agg("".join)
    h["oldest"] = q[q["role"] == "child"].groupby("hh")["age"].max()
    h["oldest"] = h["oldest"].fillna(-MIN_GAP)  # no children: no limit
    h[["children", "others"]] = h[["children", "others"]].fillna("")
    return h.loc[(h["children"] != "") | (h["others"] != ""), ["heads", "x", "y", "oldest", "children", "others"]]


def slots(q: pd.DataFrame, roles: list[str], rng) -> pd.Series:
    """Rows of q for these roles by household, in a fixed order of role, band and student status."""
    m = q[q["role"].isin(roles)]
    student = (m["band"] == 2) & (m["role"] == "other") & (m["fte"] == 1)
    order = np.lexsort((rng.random(len(m)), student, m["band"], m["role"], m["hh"]))
    m = m.iloc[order]
    return pd.Series(m.index, index=m["hh"]).groupby(level=0).agg(list)


def copy_from_survey(q: pd.DataFrame, survey: pd.DataFrame, rng) -> dict[str, int]:
    """Fill the ages of children and other adults from similar survey households."""
    need, have = describe(q), describe(survey)
    weight = survey.groupby("hh")["weight"].first()
    ages = survey["age"]
    counts = {}
    for name, roles, keys in (
        ("whole household", ["child", "other"], ["heads", "children", "others"]),
        ("children together", ["child"], ["heads", "children"]),
        ("other adults together", ["other"], ["heads", "others"]),
    ):
        mine, theirs = slots(q, roles, rng), slots(survey, roles, rng)
        waiting = q["role"].isin(roles) & (q["age"] < 0)
        todo = need[need.index.isin(q.loc[waiting, "hh"])]
        donors = have[have.index.isin(theirs.index)]
        pools = donors.groupby(keys).indices
        filled = 0
        for key, rows in todo.groupby(keys).indices.items():
            pool = pools.get(key, [])
            if len(pool) < MIN_DONORS:
                continue
            ids, d = todo.index[rows], donors.iloc[pool]
            # a little noise so that ties are not always broken the same way
            near = cKDTree(d[["x", "y"]].to_numpy() + rng.uniform(-0.5, 0.5, (len(d), 2)))
            _, options = near.query(todo.iloc[rows][["x", "y"]].to_numpy() + rng.uniform(-0.5, 0.5, (len(rows), 2)),
                                    k=min(NEAREST, len(d)))
            p = weight.loc[d.index].to_numpy()[options]
            if "child" in roles:
                ok = todo.iloc[rows]["x"].to_numpy()[:, None] - d["oldest"].to_numpy()[options] >= MIN_GAP
                p = np.where(ok | ~ok.any(axis=1, keepdims=True), p, 0)
            pick = (np.cumsum(p, axis=1) < rng.random((len(p), 1)) * p.sum(axis=1, keepdims=True)).sum(axis=1)
            chosen = d.index[options[np.arange(len(p)), np.minimum(pick, options.shape[1] - 1)]]
            to = np.concatenate(mine.loc[ids].to_list())
            q.loc[to, "age"] = ages.loc[np.concatenate(theirs.loc[chosen].to_list())].to_numpy()
            filled += len(to)
        counts[name] = filled
    return counts


def assign_ages(p: pd.DataFrame, individuals: pd.DataFrame, survey: pd.DataFrame | None, copies: int, rng) -> pd.DataFrame:
    """Copies of the household sample, each with different ages drawn.

    Returns person rows: src (row in p), hh (one number per household and copy),
    role, sex and age (code). Without a survey, step 2 is skipped.
    """
    n = p["hh"].max() + 1
    src = np.tile(np.arange(len(p)), copies)
    q = pd.DataFrame({"src": src, "hh": p["hh"].to_numpy()[src] + np.repeat(np.arange(copies), len(p)) * n})
    for new, old in (("role", "role"), ("sex", "sex"), ("band", "resident_age_6a"),
                     ("comp", "hh_adults_and_children_8m"), ("legal", "legal_partnership_status_6a"),
                     ("fte", "in_full_time_education")):
        q[new] = p[old].to_numpy()[src]
    q["age"] = -1

    draw_couples(q, individuals, rng)
    counts = copy_from_survey(q, survey, rng) if survey is not None else {}

    # one at a time, given the HRP's age in 3-year groups
    q["hrp_age"] = q["hh"].map(q[q["role"] == "hrp"].set_index("hh")["age"])
    individuals = individuals.copy()
    for df in (q, individuals):
        df["hrp_3"] = np.where(df["hrp_age"] < 70, df["hrp_age"] // 3, df["hrp_age"])
    for role, levels in {
        "child": [["band", "hrp_3", "comp"], ["band", "hrp_3"], ["band", "hrp_band"], ["band"]],
        "other": [["band", "hrp_3", "fte", "legal"], ["band", "hrp_3", "fte"], ["band", "hrp_band", "fte"], ["band"]],
    }.items():
        m = (q["role"] == role) & (q["age"] < 0)
        if m.any():
            q.loc[m, "age"] = draw(q[m], individuals[individuals["role"] == role], levels, rng, min_n=5)
            counts["one at a time"] = counts.get("one at a time", 0) + int(m.sum())
    total = sum(counts.values())
    print("  ages of children and other adults: " + ", ".join(f"{k} {v / total:.1%}" for k, v in counts.items()))
    if (BAND[q["age"]] != q["band"]).any():
        raise AssertionError("an age fell outside its SN 9156 band")
    return q
