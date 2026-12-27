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
ROLES = sorted(ALL)


class People:
    """The columns of a sample as arrays, one row per person, with role as a position in ROLES.

    Pandas is slow at comparing and grouping text, and these are used many times.
    """

    def __init__(self, d: pd.DataFrame):
        self.role = pd.Categorical(d["role"], categories=ROLES).codes.astype(np.int64)
        self.hh, self.sex, self.band, self.student = (d[c].to_numpy(dtype=np.int64) for c in ("hh", "sex", "band", "student"))
        self.n_hh = self.hh.max() + 1
        self.hrp = np.full(self.n_hh, -1)  # row of each household's HRP
        hrp = np.flatnonzero(self.has(["hrp"]))
        self.hrp[self.hh[hrp]] = hrp
        # the woman (or lone man) and the partner, and whether there are two
        heads = np.flatnonzero(self.has(HEADS))
        heads = heads[np.lexsort((self.sex[heads], self.hh[heads]))]
        self.head = np.full((self.n_hh, 2), -1)
        self.head[self.hh[heads[::-1]], 0] = heads[::-1]  # the first of each household is written last
        self.head[self.hh[heads], 1] = heads
        self.couple = self.head[:, 0] != self.head[:, 1]
        self.children = np.flatnonzero(self.has(["child"]))
        self.with_children = np.bincount(self.hh[self.children], minlength=self.n_hh) > 0

    def has(self, roles: list[str]) -> np.ndarray:
        return np.isin(self.role, [ROLES.index(r) for r in roles])

    def heads_ages(self, age: np.ndarray) -> np.ndarray:
        """By household: the ages of the woman (or lone man) and of the partner (0 if none), and the oldest child's."""
        oldest = np.full(self.n_hh, -MIN_GAP)  # no children: no limit
        np.maximum.at(oldest, self.hh[self.children], age[self.children])
        # children without an age yet count as -1
        return np.column_stack([age[self.head[:, 0]], np.where(self.couple, age[self.head[:, 1]], 0), oldest]).astype(float)


class Households:
    """The members with given roles, in a fixed order, and a key for each household saying who they are.

    A member's code is their role (a HRP, b partner, c child, d other adult) and age band,
    with sex for a and b and, for 16-24s, whether they are a student. For example
    "a41 b42 c1 c1" is a couple of 35-49 with two children under 16. Households with
    the same key have the same members in the same order.

    group is the position of each household's key in keys, which is sorted.
    """

    def __init__(self, d: People, roles: list[str], rng, students: bool = True, given: str | None = None):
        m = np.flatnonzero(d.has(roles))
        role, band, sex, student = d.role[m], d.band[m], d.sex[m], d.student[m]
        # there are few different members, so write out the code of each kind once
        sex = np.where(np.isin(role, [ROLES.index(r) for r in HEADS]), sex, 0)
        student = np.where(students & (band == 2) & (role != ROLES.index("child")), student, 0)
        kinds, kind = np.unique(((role * 100 + band) * 10 + sex) * 10 + student + 1, return_inverse=True)
        letter = {"hrp": "a", "partner": "b", "child": "c", "other": "d"}
        names = np.array([f"{letter[ROLES[x // 10000]]}{x // 100 % 100}{x // 10 % 10 or ''}{['?', '', 's'][x % 10]}"
                          for x in kinds.tolist()])  # "?" (not known, survey only) never matches
        names, rank = np.unique(names, return_inverse=True)
        code = rank[kind]
        order = np.lexsort((rng.random(len(m)), code, d.hh[m]))
        self.rows, code = m[order], code[order]
        self.hh, self.start, self.size = np.unique(d.hh[self.rows], return_index=True, return_counts=True)

        if given == "kids":
            extras, extra = ["", "with children"], d.with_children[self.hh].astype(np.int64)
        elif given == "heads":
            extras = ["couple", "woman", "man"]
            extra = np.where(d.couple[self.hh], 0, np.where(d.sex[d.head[self.hh, 0]] == 1, 1, 2))
        else:
            extras, extra = [""], np.zeros(len(self.hh), dtype=np.int64)
        # group households by a 64-bit hash of their members, and write out the key of each group once
        place = np.arange(len(code)) - np.repeat(self.start, self.size)
        random = np.random.default_rng(0).integers(1, 2**63, (self.size.max(), len(names)), dtype=np.uint64)
        mark = np.random.default_rng(1).integers(1, 2**63, len(extras), dtype=np.uint64)
        _, first, group = np.unique(np.add.reduceat(random[place, code], self.start) + mark[extra],
                                    return_index=True, return_inverse=True)
        keys = [" ".join(names[code[self.start[i]:self.start[i] + self.size[i]]]) + " " + extras[extra[i]] for i in first]
        self.keys, position = np.unique(np.array(keys, dtype=object), return_inverse=True)
        self.group = position[group]
        self.by_group = np.argsort(self.group, kind="stable")
        self.group_end = np.cumsum(np.bincount(self.group, minlength=len(self.keys)))

    def groups(self) -> dict[str, np.ndarray]:
        """The households with each key."""
        return dict(zip(self.keys, np.split(self.by_group, self.group_end[:-1])))

    def members(self, i: np.ndarray) -> np.ndarray:
        """Row numbers of the members of households i, which must share a key: households x members."""
        return self.rows[self.start[i][:, None] + np.arange(self.size[i[0]])]


def copy_ages(p: People, survey: People, survey_age, weight, age, roles, rng, students=True, given=None) -> None:
    """Fill the ages of these roles, together, where enough survey households match.

    p, survey: the people. survey_age: their ages. weight: survey weight by household.
    age: copies x people, changed in place. given: which households a survey household
    may be matched to ("kids": both or neither have children; "heads": same kind of
    head, and among the nearest in the heads' ages).
    """
    mine, theirs = Households(p, roles, rng, students, given), Households(survey, roles, rng, students, given)
    donors = theirs.groups()
    w = weight[theirs.hh]
    if given == "heads":
        their_heads = survey.heads_ages(survey_age)[theirs.hh]
        my_heads = [p.heads_ages(a)[mine.hh] for a in age]
    for key, group in mine.groups().items():
        pool = donors.get(key, [])
        if len(pool) < MIN_DONORS:
            continue
        rows = mine.members(group)
        missing = age[:, rows[:, 0]] < 0
        if not missing.any():
            continue
        theirs_rows = theirs.members(pool)
        chance = np.cumsum(w[pool] / w[pool].sum())
        chance /= chance[-1]
        for c, todo in enumerate(missing):
            if not todo.any():
                continue
            if given == "heads":
                pick = nearest(my_heads[c][group[todo]], their_heads[pool], w[pool], "child" in roles, rng)
            else:
                pick = np.searchsorted(chance, rng.random(todo.sum()), side="right")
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


def split_by(key: np.ndarray) -> dict[int, np.ndarray]:
    """The positions of each value of key, in order."""
    order = np.argsort(key, kind="stable")
    values, start = np.unique(key[order], return_index=True)
    return dict(zip(values.tolist(), np.split(order, start[1:])))


class Singles:
    """Survey members to copy a single age from, grouped by what they must have in common."""

    HRP = ["role band student", "band"]
    REST = ["role band hrp_3 student", "role band hrp_3", "role band hrp_band", "band"]

    def __init__(self, survey: People, age: np.ndarray):
        self.age = age
        every = np.arange(len(age))
        self.pools = {level: split_by(self.key(level, survey, every, age)) for level in {*self.HRP, *self.REST}}

    @staticmethod
    def key(level: str, d: People, rows: np.ndarray, age: np.ndarray) -> np.ndarray:
        """One number for the values of the columns in level, which sorts in their order."""
        hrp = age[d.hrp[d.hh[rows]]]
        columns = {"role": d.role[rows], "band": d.band[rows], "student": d.student[rows] + 1,
                   "hrp_3": hrp // 3 + 1, "hrp_band": age_band(hrp)}
        out = np.zeros(len(rows), dtype=np.int64)
        for name in level.split():
            out = out * 100 + columns[name]
        return out


def one_at_a_time(p: People, who: np.ndarray, singles: Singles, age: np.ndarray, rng, min_n: int = 5) -> None:
    """Fill the missing ages of who from single survey members, given the HRP's age where possible."""
    is_hrp = p.has(["hrp"])
    for a in age:
        # the HRP first: the others depend on them
        for people, levels in ((who & is_hrp, Singles.HRP), (who & ~is_hrp, Singles.REST)):
            for level in levels:
                left = np.flatnonzero((a < 0) & people)
                if not len(left):
                    break
                for key, rows in split_by(singles.key(level, p, left, a)).items():
                    pool = singles.pools[level].get(key, [])
                    if len(pool) >= min_n:
                        a[left[rows]] = singles.age[rng.choice(pool, size=len(rows))]


def assign_ages(p: pd.DataFrame, survey: pd.DataFrame, copies: int, rng) -> pd.DataFrame:
    """Copies of the household sample, each with different ages drawn.

    Returns person rows: src (row in p), hh (one number per household and copy),
    role, sex and age (90 = 90 and over).
    """
    p = p.reset_index(drop=True)
    d = pd.DataFrame({"hh": p["hh"], "role": p["role"], "sex": p["sex"], "band": p["resident_age_6a"],
                      "student": (p["in_full_time_education"] == 1).astype(int)})
    people, donors = People(d), People(survey)
    survey_age = survey["age"].to_numpy()
    weight = np.zeros(donors.n_hh)
    weight[donors.hh] = survey["weight"]
    singles = Singles(donors, survey_age)
    age = np.full((copies, len(d)), -1)

    done = []
    for step in (dict(roles=ALL), dict(roles=ALL, students=False),
                 dict(roles=HEADS, given="kids"), dict(roles=HEADS, students=False)):
        copy_ages(people, donors, survey_age, weight, age, rng=rng, **step)
        done.append((age[0] >= 0).mean())
    whole = done[1]
    one_at_a_time(people, people.has(HEADS), singles, age, rng)  # pairs of ages too rare to match
    for role in ("child", "other"):
        copy_ages(people, donors, survey_age, weight, age, [role], rng, given="heads")
    parts = (age[0] >= 0).mean()
    one_at_a_time(people, np.ones(len(d), dtype=bool), singles, age, rng)
    print(f"  people whose age was copied with their whole household {whole:.1%} (same students {done[0]:.1%}), "
          f"in parts {parts - whole:.1%}, one at a time {1 - parts:.1%}")
    if (age < 0).any() or (age_band(age) != d["band"].to_numpy()).any():
        raise AssertionError("an age is missing or outside its SN 9156 band")

    n = d["hh"].max() + 1
    src = np.tile(np.arange(len(d)), copies)
    return pd.DataFrame({"src": src, "hh": d["hh"].to_numpy()[src] + np.repeat(np.arange(copies), len(d)) * n,
                         "role": d["role"].to_numpy()[src], "sex": d["sex"].to_numpy()[src], "age": age.ravel()})
