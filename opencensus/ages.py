"""Give everyone in the household sample an exact age that fits the rest of the household.

The household sample (SN 9156) only has six age bands. Understanding Society has
exact ages for whole households, so ages are copied from similar survey
households, picked by survey weight:

1. Whole household: the same members in the same age bands, with the same people
   aged 16-24 being students. Everyone's ages are copied together.
2. The same, ignoring who is a student.
3. In parts, for unusual households: first the couple or lone adult at the head;
   then children, and then other adults, from survey households whose heads are
   closest in age; then anyone left, one at a time, given the HRP's age.

A step is used only where at least MIN_DONORS survey households match. Ages
always stay within the band recorded in SN 9156.
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .sample import age_band

MIN_DONORS = 20  # with fewer matching survey households, go to the next step
NEAREST = 20  # step 3: survey households to choose between
MIN_GAP = 16  # step 3: avoid children less than this much younger than the woman (or lone father)
HEADS, ALL = ["hrp", "partner"], ["hrp", "partner", "child", "other"]


class Households:
    """The members with given roles, in a fixed order, and a key for each household saying who they are.

    A member's code is their role (a HRP, b partner, c child, d other adult) and age band,
    with sex for a and b and, for 16-24s, whether they are a student. For example
    "a41 b42 c1 c1" is a couple of 35-49 with two children under 16. Households with
    the same key have the same members in the same order.
    """

    def __init__(self, d: pd.DataFrame, roles: list[str], rng, students: bool = True):
        rows = np.flatnonzero(d["role"].isin(roles))
        m = d.iloc[rows]
        head = m["role"].isin(HEADS)
        code = m["role"].map({"hrp": "a", "partner": "b", "child": "c", "other": "d"}).astype(str) + m["band"].astype(str)
        code += np.where(head, m["sex"].astype(str), "")
        if students:  # "?" (not known, survey only) never matches
            asked = (m["band"] == 2) & (m["role"] != "child")
            code += np.where(asked, m["student"].map({1: "s", 0: "", -1: "?"}), "")
        order = np.lexsort((rng.random(len(m)), pd.factorize(code, sort=True)[0], m["hh"]))
        self.rows, code = rows[order], code.to_numpy()[order].tolist()
        self.hh, self.start, self.size = np.unique(m["hh"].to_numpy()[order], return_index=True, return_counts=True)
        self.key = np.array([" ".join(code[i:i + n]) + " " for i, n in zip(self.start, self.size)], dtype=object)

    def members(self, i: np.ndarray) -> np.ndarray:
        """Row numbers of the members of households i, which must share a key: households x members."""
        return self.rows[self.start[i][:, None] + np.arange(self.size[i[0]])]


def heads_ages(d: pd.DataFrame, age: np.ndarray) -> pd.DataFrame:
    """By household: the ages of the woman (or lone man) and of the partner (0 if none), and the oldest child's."""
    head = d["role"].isin(HEADS).to_numpy()
    h = pd.DataFrame({"hh": d["hh"].to_numpy(), "sex": d["sex"].to_numpy(), "age": age})[head].sort_values(["hh", "sex"])
    by = h.groupby("hh")["age"]
    child = (d["role"] == "child").to_numpy()
    out = pd.DataFrame({"x": by.first(), "y": by.last().where(by.size() == 2, 0)})
    out["oldest"] = pd.Series(age[child]).groupby(d["hh"].to_numpy()[child]).max()
    return out.astype(float).fillna({"oldest": -MIN_GAP})  # no children: no limit


def copy_ages(p, survey, weight, age, roles, rng, students=True, given=None) -> None:
    """Fill the ages of these roles, together, where enough survey households match.

    p, survey: one row per person. weight: survey weight by household. age: copies x
    people, changed in place. given: which households a survey household may be
    matched to ("kids": both or neither have children; "heads": same kind of head,
    and among the nearest in the heads' ages).
    """
    mine, theirs = Households(p, roles, rng, students), Households(survey, roles, rng, students)
    keys = []
    for h, d in ((mine, p), (theirs, survey)):
        extra = ""
        if given == "kids":
            extra = np.where(np.isin(h.hh, d.loc[d["role"] == "child", "hh"]), "with children", "")
        if given == "heads":
            sexes = d[d["role"].isin(HEADS)].sort_values(["hh", "sex"]).groupby("hh")["sex"].agg(["size", "first"])
            extra = np.where(sexes["size"] == 2, "couple", np.where(sexes["first"] == 1, "woman", "man"))
            extra = pd.Series(extra, index=sexes.index).loc[h.hh].to_numpy()
        keys.append(pd.Series(h.key + extra))
    donors = keys[1].groupby(keys[1]).indices
    w = weight.loc[theirs.hh].to_numpy()
    survey_age = survey["age"].to_numpy()
    if given == "heads":
        their_heads = heads_ages(survey, survey_age).loc[theirs.hh].to_numpy()
        my_heads = [heads_ages(p, a).loc[mine.hh].to_numpy() for a in age]
    for key, group in keys[0].groupby(keys[0]).indices.items():
        pool = donors.get(key, [])
        if len(pool) < MIN_DONORS:
            continue
        rows, theirs_rows = mine.members(group), theirs.members(pool)
        for c in range(len(age)):
            todo = age[c, rows[:, 0]] < 0
            if not todo.any():
                continue
            if given == "heads":
                pick = nearest(my_heads[c][group[todo]], their_heads[pool], w[pool], "child" in roles, rng)
            else:
                pick = rng.choice(len(pool), size=todo.sum(), p=w[pool] / w[pool].sum())
            age[c, rows[todo]] = survey_age[theirs_rows[pick]]


def nearest(mine: np.ndarray, theirs: np.ndarray, w: np.ndarray, children: bool, rng) -> np.ndarray:
    """For each household, one of the NEAREST survey households in the heads' ages, picked by weight."""
    def jitter(x):  # so that ties are not always broken the same way
        return x[:, :2] + rng.uniform(-0.5, 0.5, (len(x), 2))
    _, options = cKDTree(jitter(theirs)).query(jitter(mine), k=min(NEAREST, len(theirs)))
    p = w[options]
    if children:
        ok = mine[:, :1] - theirs[options, 2] >= MIN_GAP
        p = np.where(ok | ~ok.any(axis=1, keepdims=True), p, 0)
    pick = (np.cumsum(p, axis=1) < rng.random((len(p), 1)) * p.sum(axis=1, keepdims=True)).sum(axis=1)
    return options[np.arange(len(p)), np.minimum(pick, options.shape[1] - 1)]


def one_at_a_time(p: pd.DataFrame, survey: pd.DataFrame, age: np.ndarray, rng, min_n: int = 5) -> None:
    """Fill the ages still missing from single survey members, given the HRP's age where possible."""
    def hrp_age(d, a):
        hrp = (d["role"] == "hrp").to_numpy()
        return d["hh"].map(pd.Series(a[hrp], index=d["hh"].to_numpy()[hrp])).to_numpy()

    levels = [["role", "band", "hrp_3", "student"], ["role", "band", "hrp_3"], ["role", "band", "hrp_band"], ["band"]]
    donors = survey[["role", "band", "student", "age"]].assign(hrp=hrp_age(survey, survey["age"].to_numpy()))
    for a in age:
        for roles in (["hrp"], ["partner", "child", "other"]):  # the HRP first: the others depend on them
            need = p.loc[(a < 0) & p["role"].isin(roles).to_numpy(), ["role", "band", "student"]].copy()
            need["hrp"] = hrp_age(p, a)[need.index]
            for d in (need, donors):
                d["hrp_3"], d["hrp_band"] = d["hrp"] // 3, age_band(d["hrp"])
            for keys in levels if roles != ["hrp"] else [["role", "band", "student"], ["band"]]:
                pools = donors.groupby(keys).indices
                left = need[a[need.index] < 0]
                for key, rows in left.groupby(keys).indices.items():
                    pool = pools.get(key, [])
                    if len(pool) >= min_n:
                        a[left.index[rows]] = donors["age"].to_numpy()[rng.choice(pool, size=len(rows))]


def assign_ages(p: pd.DataFrame, survey: pd.DataFrame, copies: int, rng) -> pd.DataFrame:
    """Copies of the household sample, each with different ages drawn.

    Returns person rows: src (row in p), hh (one number per household and copy),
    role, sex and age (90 = 90 and over).
    """
    p = p.reset_index(drop=True)
    d = pd.DataFrame({"hh": p["hh"], "role": p["role"], "sex": p["sex"], "band": p["resident_age_6a"],
                      "student": (p["in_full_time_education"] == 1).astype(int)})
    survey = survey.reset_index(drop=True)
    weight = survey.groupby("hh")["weight"].first()
    age = np.full((copies, len(d)), -1)

    done = []
    for step in (dict(roles=ALL), dict(roles=ALL, students=False),
                 dict(roles=HEADS, given="kids"), dict(roles=HEADS, students=False)):
        copy_ages(d, survey, weight, age, rng=rng, **step)
        done.append((age[0] >= 0).mean())
    whole = done[1]
    hrp = (d["role"] == "hrp").to_numpy()
    if (age[:, hrp] < 0).any() or (age[:, (d["role"] == "partner").to_numpy()] < 0).any():
        heads = d["role"].isin(HEADS).to_numpy()  # pairs of ages too rare to match
        rare = age[:, heads]
        some = d[heads].reset_index(drop=True)
        one_at_a_time(some, survey, rare, rng)
        age[:, heads] = rare
    copy_ages(d, survey, weight, age, ["child"], rng, given="heads")
    copy_ages(d, survey, weight, age, ["other"], rng, given="heads")
    parts = (age[0] >= 0).mean()
    one_at_a_time(d, survey, age, rng)
    print(f"  people whose age was copied with their whole household {whole:.1%} (same students {done[0]:.1%}), "
          f"in parts {parts - whole:.1%}, one at a time {1 - parts:.1%}")
    if (age < 0).any() or (age_band(age) != d["band"].to_numpy()).any():
        raise AssertionError("an age is missing or outside its SN 9156 band")

    n = d["hh"].max() + 1
    src = np.tile(np.arange(len(d)), copies)
    return pd.DataFrame({"src": src, "hh": d["hh"].to_numpy()[src] + np.repeat(np.arange(copies), len(d)) * n,
                         "role": d["role"].to_numpy()[src], "sex": d["sex"].to_numpy()[src], "age": age.ravel()})
