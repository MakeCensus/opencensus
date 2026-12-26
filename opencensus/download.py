"""Download the open ONS data: 2022-based projections and Census 2021 tables.

Files that are already there are kept. Each folder gets a MANIFEST.tsv with
sizes, SHA-256 and sources.

Projections: migration category variant on 2023 LA boundaries. Census: single-
attribute tables (TS) as Nomis bulk zips for England and Wales. The two-way
tables (RM), only needed by experiments/select_targets.py, come from the Nomis
API one region at a time.
"""

import hashlib
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from .census import MERGED

ONS = "https://www.ons.gov.uk/file?uri=/peoplepopulationandcommunity/populationandmigration/populationprojections/datasets"
VARIANT = "2022basedmigrationcategoryvarianton2023localauthoritygeographies"
PROJECTIONS = {
    "snpp_population_syoa.zip": f"{ONS}/localauthoritiesinenglandz1/{VARIANT}/2022snpppopulationsyoamigcat23.zip",
    "hhp_detailed.zip": f"{ONS}/householdprojectionsforenglanddetaileddataformodellingandanalysis/{VARIANT}/2022hhpsmigrationcategoryvariant2023geog.zip",
}
NOMIS = "https://www.nomisweb.co.uk/output/census/2021/census2021-{}.zip"
TABLES = {
    "ts017": "household size", "ts044": "accommodation type", "ts045": "car or van availability",
    "ts046": "central heating", "ts050": "number of bedrooms", "ts051": "number of rooms",
    "ts052": "occupancy rating for bedrooms", "ts053": "occupancy rating for rooms", "ts054": "tenure",
    "ts066": "economic activity status",
}
API = "https://www.nomisweb.co.uk/api/v01/dataset/{}.data.csv?{}"
TWO_WAY = {  # table: (Nomis dataset, dimensions)
    "rm003": ("NM_2103_1", ["C2021_ACCTYPE_6", "C2021_HHTENURE_5", "C2021_CHEAT_3"]),
    "rm008": ("NM_2108_1", ["C2021_CARS_3", "C2021_HHFAMCOMP_8"]),
    "rm131": ("NM_2231_1", ["C2021_HHTENURE_5", "C2021_CARS_4", "C2021_17_PLUS_4"]),
    "rm136": ("NM_2236_1", ["C2021_HHTENURE_5", "C2021_HHSIZE_6", "C2021_BEDROOMS_5"]),
    "rm201": ("NM_2301_1", ["C2021_HHTENURE_5", "C2021_AGE_4B"]),
}


def fetch(url: str, dest: Path) -> None:
    """Download to a temporary name, check the content, then rename."""
    print(f"downloading {dest.name}", flush=True)
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "census-data-downloader"})
    with urllib.request.urlopen(request, timeout=300) as response, part.open("wb") as f:
        while chunk := response.read(1 << 20):
            f.write(chunk)
    # both sites can answer an unknown file with a web page instead of an error
    good = zipfile.is_zipfile(part) if dest.suffix == ".zip" else part.open().read(20).lstrip('"').startswith("GEOGRAPHY_CODE")
    if not good:
        part.unlink()
        raise ValueError(f"unexpected content from {url}")
    part.rename(dest)


def download(folder: Path, files: dict[str, str]) -> None:
    """Fetch the missing files and add them to the folder's manifest."""
    folder.mkdir(parents=True, exist_ok=True)
    manifest = folder / "MANIFEST.tsv"
    for name, url in files.items():
        dest = folder / name
        if dest.exists():
            continue
        fetch(url, dest)
        if not manifest.exists():
            manifest.write_text("file\tbytes\tsha256\turl\n")
        with manifest.open("a") as f:
            f.write(f"{name}\t{dest.stat().st_size}\t{hashlib.sha256(dest.read_bytes()).hexdigest()}\t{url}\n")


def download_inputs(projections: Path, census_tables: Path) -> None:
    download(projections, PROJECTIONS)
    download(census_tables, {f"census2021-{t}.zip": NOMIS.format(t) for t in TABLES})


def download_two_way(census_tables: Path, region: str, las: list[str]) -> None:
    las = [old for la in las for old in MERGED.get(la, [la])]
    files = {}
    for table, (dataset, dims) in TWO_WAY.items():
        select = ["GEOGRAPHY_CODE"] + [f"{d}{s}" for d in dims for s in ("", "_NAME")] + ["OBS_VALUE"]
        query = {"date": "latest", "geography": ",".join(las), "measures": "20100", "select": ",".join(select)}
        files[f"census2021-{table}-{region}.csv"] = API.format(dataset, urllib.parse.urlencode(query, safe=","))
    download(census_tables, files)
