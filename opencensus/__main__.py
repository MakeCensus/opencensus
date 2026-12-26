"""Build synthetic populations:  uv run python -m opencensus [config.yaml]"""

import shutil
import sys

from .build import build_region
from .config import AREAS, load_config
from .download import download_inputs
from .model import check_model
from .sample import HH_TYPES, load_survey
from .targets import load_targets


def main() -> None:
    config = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    cfg = load_config(config)
    check_model(cfg.model)
    out = cfg.paths["outputs"]
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy(config, out / "config_used.yaml")  # a record of how the outputs were made

    n = sum(map(len, cfg.regions.values()))
    print(f"area {', '.join(cfg.area)}: {n} local authorities in {len(cfg.regions)} regions; years {cfg.years}; fit {cfg.fit}")
    if "uk" in [a.lower() for a in cfg.area]:
        print("NOTE: this covers England only. We have no projections for Wales, Scotland or Northern Ireland yet.")
    if cfg.attributes["modelled"] and cfg.model["type"] == "none":
        print("NOTE: no person model, so modelled attributes keep the values of the sampled people.")

    download_inputs(cfg.paths["projections"], cfg.paths["census_tables"])
    targets = load_targets(cfg.paths["projections"], out / "targets.parquet")
    survey = load_survey(cfg.paths["household_survey"])
    names = AREAS.drop_duplicates("region_code").set_index("region_code")["region_name"]
    for region, las in cfg.regions.items():
        print(f"{names[region]} ({region})", flush=True)
        fit = build_region(cfg, region, las, targets, survey)
        fit.to_csv(out / f"fit_{region}.csv", index=False)
        group = fit["target"].str.split("|").str[0]
        fit["targets"] = group.where(~group.isin(HH_TYPES), "households").replace({"female": "people", "male": "people"})
        error = fit[["weights", "output"]].sub(fit["value"], axis=0).abs().groupby([fit["year"], fit["targets"]]).sum()
        error = 100 * error.div(fit.groupby(["year", "targets"])["value"].sum(), axis=0)
        print("  difference from targets, % of total, for the weights and the output of whole households:")
        print(error.round(3).to_string(), flush=True)
    print(f"done: {out}")


if __name__ == "__main__":
    main()
