"""Read and check the YAML configuration."""

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml

from .census import ATTRIBUTES
from .fit import METHODS

AREAS = pd.read_csv(Path(__file__).parent / "areas.csv")  # 2023 LAs and regions of England
YEARS = range(2022, 2048)
BASE_YEAR = 2022
SECTIONS = {"area", "years", "paths", "fit", "attributes", "model"}
PATHS = {"household_sample", "person_sample", "household_survey", "projections", "census_tables", "outputs"}
KINDS = {"sampled_with_target", "sampled", "modelled"}


@dataclass
class Config:
    area: list[str]
    regions: dict[str, list[str]]  # region code -> LA codes to build
    years: list[int]
    paths: dict[str, Path]
    fit: str
    attributes: dict[str, list[str]]
    model: dict


def check_keys(where: str, given, allowed: set, required: bool = False) -> None:
    if not isinstance(given, dict):
        raise ValueError(f"{where}: expected a section with {sorted(allowed)}")
    if unknown := set(given) - allowed:
        raise ValueError(f"{where}: unknown {sorted(unknown)}; expected {sorted(allowed)}")
    if required and (missing := allowed - set(given)):
        raise ValueError(f"{where}: missing {sorted(missing)}")


def find_areas(names: list[str]) -> dict[str, list[str]]:
    """Region code -> LA codes, for any mix of UK, England, regions and LAs."""
    keep = pd.Series(False, index=AREAS.index)
    for name in names:
        if name.lower() in ("uk", "england"):
            hit = pd.Series(True, index=AREAS.index)
        else:
            hit = AREAS.apply(lambda col: col.str.lower() == name.lower()).any(axis=1)
        if not hit.any():
            raise ValueError(f"area: '{name}' is not UK, England, or an English region or 2023 local authority")
        keep |= hit
    return AREAS[keep].groupby("region_code")["la_code"].apply(list).to_dict()


def load_config(path: str | Path) -> Config:
    path = Path(path)
    raw = yaml.safe_load(path.read_text())
    check_keys("config", raw, SECTIONS, required=True)
    check_keys("paths", raw["paths"], PATHS, required=True)
    check_keys("attributes", raw["attributes"], KINDS)
    check_keys("model", raw["model"], {"type", "bundle"})

    area = raw["area"] if isinstance(raw["area"], list) else [raw["area"]]
    years = raw["years"] if isinstance(raw["years"], list) else [raw["years"]]
    if not years or (bad := [y for y in years if y not in YEARS]):
        raise ValueError(f"years: give years from {YEARS[0]} to {YEARS[-1]}, not {bad if years else 'none'}")
    if raw["fit"] not in METHODS:
        raise ValueError(f"fit: '{raw['fit']}' is not one of {sorted(METHODS)}")
    attributes = {k: raw["attributes"].get(k) or [] for k in sorted(KINDS, reverse=True)}
    if bad := set(attributes["sampled_with_target"]) - set(ATTRIBUTES):
        raise ValueError(f"sampled_with_target: no census table for {sorted(bad)}; choose from {sorted(ATTRIBUTES)}")
    listed = [a for names in attributes.values() for a in names]
    if twice := {a for a in listed if listed.count(a) > 1}:
        raise ValueError(f"attributes: {sorted(twice)} listed more than once")
    model = {"type": None, "bundle": None} | raw["model"]
    model["type"] = str(model["type"] or "none").lower()

    # relative paths are relative to the config file
    paths = {k: path.parent / Path(v).expanduser() for k, v in raw["paths"].items()}
    return Config(area, find_areas(area), sorted(set(years)), paths, raw["fit"], attributes, model)
