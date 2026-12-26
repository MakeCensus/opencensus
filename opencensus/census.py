"""Household attributes shared by SN 9156 and Census 2021, by LA.

ATTRIBUTES lists the sampled attributes that could be given an IPF target.
HELD_OUT lists two-way tables that are never used as targets.
"""

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# LAs merged in April 2023 -> the Census 2021 LAs they replaced
MERGED = {
    "E06000063": ["E07000026", "E07000028", "E07000029"],  # Cumberland
    "E06000064": ["E07000027", "E07000030", "E07000031"],  # Westmorland and Furness
    "E06000065": [f"E070001{n}" for n in range(63, 70)],  # North Yorkshire
    "E06000066": ["E07000187", "E07000188", "E07000189", "E07000246"],  # Somerset
}

# name: (census table, SN 9156 variable, [(label, 9156 codes, census column endings)])
ATTRIBUTES = {
    "tenure": ("ts054", "hh_tenure_4a", [
        ("owned or shared", [0], ["household: Owned", "household: Shared ownership"]),
        ("social rented", [1], ["household: Social rented"]),
        ("private or rent free", [2], ["household: Private rented", "household: Lives rent free"])]),
    "cars": ("ts045", "number_of_cars_5a", [
        ("none", [0], ["No cars or vans in household"]), ("1", [1], ["1 car or van in household"]),
        ("2", [2], ["2 cars or vans in household"]), ("3+", [3], ["3 or more cars or vans in household"])]),
    "accommodation type": ("ts044", "accommodation_type_5a", [
        ("detached", [1], ["type: Detached"]), ("semi-detached", [2], ["type: Semi-detached"]),
        ("terraced", [3], ["type: Terraced"]),
        ("flat", [4], ["block of flats or tenement", "including bedsits", "church or warehouse", "over a shop"]),
        ("caravan", [5], ["mobile or temporary structure"])]),
    "bedrooms": ("ts050", "number_bedrooms_6a", [
        ("1", [1], ["1 bedroom"]), ("2", [2], ["2 bedrooms"]), ("3", [3], ["3 bedrooms"]),
        ("4+", [4, 5], ["4 or more bedrooms"])]),
    "rooms": ("ts051", "voa_number_of_rooms_microdata_8m", [
        ("1", [1], [": 1 room"]), ("2", [2], [": 2 rooms"]), ("3", [3], [": 3 rooms"]),
        ("4", [4], [": 4 rooms"]), ("5", [5], [": 5 rooms"]),
        ("6+", [6], [": 6 rooms", ": 7 rooms", ": 8 rooms", ": 9 or more rooms"])]),
    "household size": ("ts017", "hh_size_9a", [
        ("1", [1], [": 1 person in household"])] + [
        (str(n), [n], [f": {n} people in household"]) for n in range(2, 6)] + [
        ("6+", [6, 7, 8], [": 6 people in household", ": 7 people in household", ": 8 or more people in household"])]),
    "bedroom occupancy": ("ts052", "occupancy_rating_bedrooms_3a", [
        ("0 or more", [1], ["bedrooms: +2 or more", "bedrooms: +1", "bedrooms: 0"]),
        ("-1 or less", [2], ["bedrooms: -1", "bedrooms: -2 or less"])]),
    "room occupancy": ("ts053", "occupancy_rating_rooms_3a", [
        ("0 or more", [1], ["rooms: +2 or more", "rooms: +1", "rooms: 0"]),
        ("-1 or less", [2], ["rooms: -1", "rooms: -2 or less"])]),
    "central heating": ("ts046", "heating_type_3a", [
        ("no", [1], ["No central heating"]), ("yes", [2], None)]),
}

_TEN = ("C2021_HHTENURE_5", "hh_tenure_4a", {1: 0, 2: 0, 3: 1, 4: 2})
# name: (census table, fixed totals, [(census dim, 9156 variable, {census code: group})],
#        {9156 variable: {code: group}} where the 9156 codes also need grouping)
HELD_OUT = {
    "tenure x cars": ("rm131", {"C2021_17_PLUS_4": 0},
                      [_TEN, ("C2021_CARS_4", "number_of_cars_5a", {1: 0, 2: 1, 3: 2})],
                      {"number_of_cars_5a": {0: 0, 1: 1, 2: 2, 3: 2}}),
    "tenure x HRP age": ("rm201", {}, [_TEN, ("C2021_AGE_4B", "hrp_age_6m", {2: 0, 3: 1})],
                         {"hrp_age_6m": {1: 0, 2: 0, 3: 0, 4: 0, 5: 1}}),
    "tenure x size x bedrooms": ("rm136", {}, [
        _TEN, ("C2021_HHSIZE_6", "hh_size_9a", {2: 1, 3: 2, 4: 3, 5: 4}),
        ("C2021_BEDROOMS_5", "number_bedrooms_6a", {1: 1, 2: 2, 3: 3, 4: 4})],
        {"hh_size_9a": {1: 1, 2: 2, 3: 3, 4: 4, 5: 4, 6: 4, 7: 4, 8: 4},
         "number_bedrooms_6a": {1: 1, 2: 2, 3: 3, 4: 4, 5: 4}}),
    "tenure x accommodation": ("rm003", {"C2021_CHEAT_3": 0}, [
        _TEN, ("C2021_ACCTYPE_6", "accommodation_type_5a", {c: c for c in range(1, 6)})], {}),
    "cars x one-person": ("rm008", {}, [
        ("C2021_CARS_3", "number_of_cars_5a", {1: 0, 2: 1}),
        ("C2021_HHFAMCOMP_8", "hh_size_9a", {1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 1, 7: 1})],
        {"number_of_cars_5a": {0: 0, 1: 1, 2: 1, 3: 1},
         "hh_size_9a": {1: 0} | {c: 1 for c in range(2, 9)}}),
}


def read_table(folder: Path, table: str, las: list[str]) -> pd.DataFrame:
    """One Census 2021 single-attribute table: counts by 2023 LA."""
    with zipfile.ZipFile(folder / f"census2021-{table}.zip") as z:
        df = pd.read_csv(z.open(f"census2021-{table}-ltla.csv")).set_index("geography code").iloc[:, 2:]
    df = df.rename(columns=lambda c: c.removesuffix("; measures: Value"))
    return pd.DataFrame({la: df.loc[MERGED.get(la, [la])].sum() for la in las}).T


def census_shares(name: str, folder: Path, las: list[str]) -> pd.DataFrame:
    """Census share of households in each category, LAs x categories."""
    table, _, cats = ATTRIBUTES[name]
    df = read_table(folder, table, las)
    total = df.iloc[:, 0]
    out = {}
    for label, _, ends in cats:
        if ends is None:  # everything else
            out[label] = total - sum(out.values())
            continue
        cols = []
        for e in ends:
            hit = [c for c in df.columns[1:] if c.endswith(e)]
            assert len(hit) == 1, (name, e, hit)
            cols += hit
        out[label] = df[cols].sum(axis=1)
    out = pd.DataFrame(out)
    # the categories must cover the table (cells are perturbed slightly by ONS)
    assert ((out.sum(axis=1) - total).abs() <= 30 * len(cats)).all(), name
    return out.div(out.sum(axis=1), axis=0)


def indicators(name: str, hh: pd.DataFrame) -> np.ndarray:
    """Households x categories, 1 where the household is in the category."""
    _, var, cats = ATTRIBUTES[name]
    return np.column_stack([hh[var].isin(codes).to_numpy() for _, codes, _ in cats]).astype(float)


def held_out(name: str, folder: Path, region: str, las: list[str], hh: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Census shares (LAs x cells) and household indicators (households x cells)."""
    table, fixed, dims, regroup = HELD_OUT[name]
    df = pd.read_csv(folder / f"census2021-{table}-{region}.csv")
    for d, code in fixed.items():
        df = df[df[d] == code]
    keys, hkeys = [], []
    for dim, var, codes in dims:
        df = df[df[dim].isin(codes)]
        keys.append(df[dim].map(codes))
        hkeys.append(hh[var].map(regroup.get(var, {c: c for c in set(codes.values())})))
    keys = [k.loc[df.index].rename(str(i)) for i, k in enumerate(keys)]
    now = {old: la for la, olds in MERGED.items() for old in olds}
    counts = df.groupby([df["GEOGRAPHY_CODE"].replace(now)] + keys)["OBS_VALUE"].sum().unstack(0)[las]
    cells = pd.MultiIndex.from_frame(pd.concat(hkeys, axis=1).fillna(-1).astype(int))
    pos = counts.index.get_indexer(cells)
    ind = np.zeros((len(hh), len(counts)))
    ok = pos >= 0
    ind[np.flatnonzero(ok), pos[ok]] = 1
    return (counts / counts.sum()).T.to_numpy(), ind
