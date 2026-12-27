# OpenCensus: future synthetic populations

OpenCensus builds household synthetic populations for every local authority (LA) in England, for any year from 2022 to 2047.

It currently covers people in private households, not communal establishments such as care homes and student halls.

## Required data sources

| Purpose | Dataset | UKDS number |
|---|---|---|
| 2021 household samples | Census 2021 safeguarded household sample, 1% | SN 9156 |
| Household ages samples | Understanding Society | SN 6614 |
| 2022+ Local Authority marginals (age, sex and hh type) | ONS person and household projections | None (open data) |
| 2021 Local Authority marginals (type, rooms, cars and tenure) | Census 2021 tables | None (open data) |
| Personal attributes | Census 2021 safeguarded individual sample, grouped LA, 5% | SN 9155 |

## How it works

1. **Household samples.** The Census 2021 safeguarded household sample (**SN 9156**, 1% of households) shows who lives together, and in what kind of home. Everyone in a household stays together throughout.
2. **Household ages.** The household sample only has broad age bands. We sample precise joint ages from the Understanding Society survey (**SN 6614**). This way, the gaps between partners, parents and children are realistic.
3. **Sample base year households.** We give more weight to some households and less to others until the totals match the **ONS 2022-based projections** of the LA's population (by age and sex) and households (by type and age of the main householder). For 2022 we also match four things from the published **Census 2021 tables**: accommodation type, number of rooms, cars and tenure. The default method is IPF.
4. **Sample forecast year/s households.** Each LA starts from its 2022 weights, which are then adjusted to the projections for the chosen year. 
6. **Generate persons.** A model trained on the Census 2021 safeguarded individual sample at grouped LA level (**SN 9155**, 5% of people) will generates employment, occupation, qualifications, health and similar attributes for each person.


The [Method](#method) section has the details and checks.

## Quick start

Needs [uv](https://docs.astral.sh/uv/) and two datasets from the [UK Data Service](https://ukdataservice.ac.uk/) (free, registration needed): SN 9156 and SN 6614, in tab format. The ONS data is downloaded for you.

1. Set `area`, `years` and the paths to the two datasets in [`config.yaml`](config.yaml). The paths can be the downloaded zips or unzipped folders.
2. Run it:

```bash
uv run python -m opencensus config.yaml
```

Start with one region, such as `area: North East`, which takes about a minute. All of England for two years takes about 25 minutes and 1.3 GB of disk.

| Setting | Options |
|---|---|
| `area` | `UK`, `England`, a region, a 2023 LA (name or code), or a list. **`UK` currently builds England only**, because we have no projections for the other nations |
| `years` | Any from 2022 to 2047 |
| `paths` | Inputs and outputs, relative to the config file |
| `fit` | `ipf`, or `entropy` (entropy balancing), which gives nearly the same weights. To add a method, add a function to `METHODS` in `opencensus/fit.py` |
| `attributes` | Which attributes to include, and whether each is sampled with target, sampled or modelled |
| `model` | `none` for now. `cpvae` is reserved for a pretrained model from robin and stops with an error |

Results go to `data/output/`:

| File | Content |
|---|---|
| `people_<region>_<year>.parquet` | One row per person: LA, household, age, sex, role, household type and the chosen attributes. Attributes use SN 9156 names and codes |
| `fit_<region>.csv` | Every target next to the fitted weights and the final output |
| `config_used.yaml` | The configuration of the last run |

`role` is `hrp` (household reference person), `partner`, `child` (dependent) or `other`. LA and region names are in `opencensus/areas.csv`.

## Method

Every attribute is one of three kinds:

| Term | Meaning | Attributes |
|---|---|---|
| **Sampled with target** | Comes with a real census household. IPF makes its LA totals match a published total | Age, sex, household type, accommodation type, rooms, cars, tenure |
| **Sampled** | Comes with the same household, but its LA totals are not controlled | Bedrooms, household size, occupancy ratings, central heating |
| **Modelled** | Generated from a learnt distribution, given LA, the household and its other members | Person attributes: employment, health, qualifications, travel to work etc. (*no model yet: for now they are sampled*) |

Summaries of the members, such as the number of employed adults, will be recounted from the modelled persons.

1. **Targets** (`targets.py`). Persons by single year of age and sex, and households by type and age of the household reference person (HRP), for each LA and year.
2. **Precise ages** (`ages.py`). The household sample has only 6 age bands, so everyone gets a precise age that fits the rest of their household. See [below](#precise-ages-that-fit-together).
3. **IPF, 2022** (`fit.py`). Each LA reweights the same regional sample of households (11,733 in the North East) to match its projection targets and its Census 2021 shares of four household attributes. Each household has one weight, shared by its members, so household and person targets are matched together.
4. **IPF, later years.** Each LA starts from its own 2022 weights and is refitted to that year's projections only. Similar households in an LA therefore keep their 2022 characteristics, and totals such as car ownership change only because the population does.
5. **Whole households** (`build.py`). Households are drawn in proportion to their weights.

### Precise ages that fit together

SN 9156 shows who lives together but only gives age bands. Drawing each person's age separately would give brothers and sisters unlikely ages, because all children under 16 share one band. Understanding Society has exact ages for whole households, so we copy ages from similar survey households, picked using the survey weights. We use the first of these steps that has at least 20 matching survey households:

| Step | Survey households that match | What is copied | North East | London |
|---|---|---|---|---|
| 1. Whole household | Same members in the same age bands, with the same people aged 16 to 24 being students | Everyone's ages, together | 87% | 74% |
| 2. Whole household, looser | As step 1, ignoring who is a student | Everyone's ages, together | 2% | 3% |
| 3. In parts | The same kind of couple or lone adult; then the same children, and the same other adults, with heads of similar ages | The couple's ages, then the children's together, then the other adults' together | 9% | 19% |
| 4. One at a time | Anyone with the same role and age band, and an HRP of similar age | One person's age | 2% | 5% |

The last two columns are shares of people. Ages always stay within the census band.

**Two definitions to align.** In the census, students aged 16 to 18 who live with a parent are dependent children, so we treat them that way in the survey too. Survey members aged 16 to 24 who weren't interviewed may be students or not, so they are never matched in step 1.

**Why before IPF?** IPF matches each LA's number of people at every single year of age, so it needs exact ages to work with. Each household is copied 10 times with different ages, and IPF chooses between the copies. We tested the alternatives in the North East for 2022:

| | Error in people by age and sex | Different households in an LA |
|---|---|---|
| Ages before IPF, 5 copies | 0.7% | 62% |
| **Ages before IPF, 10 copies (chosen)** | **1.0%** | **81%** |
| Ages before IPF, 20 copies | 1.4% | 87% |
| Ages after IPF | 7.0% | 82% |

Two households are the same if they come from the same census household and have the same ages. Ten copies give as much variety as drawing ages after IPF, without losing the match to the projections.

**Does it work?** (`experiments/compare_ages.py`, North East). Brothers, sisters and parents are compared with survey families kept out of the matching. Couples and students are compared with SN 9154, a 5% census sample that isn't used to build the population:

| | OpenCensus | Real |
|---|---|---|
| Siblings under 16 with the same age | 4.0% | 3.9% |
| Siblings 2 or 3 years apart | 48.1% | 51.2% |
| Siblings 10 or more years apart | 1.1% | 2.0% |
| Children less than 16 years younger than the woman | 0.4% | 0.1% |
| Partners of the same age | 12.8% | 12.8% |
| Partners 10 or more years apart | 8.5% | 7.5% |
| Partners' age gap, standard deviation | 4.9 years | 4.8 years |
| Student share at each age from 16 to 24, average error | 3.2 points | |

"Siblings" are neighbours in age among a household's dependent children. The survey covers the whole UK, so small differences are expected. It pools seven waves (2018 to 2025), in which a family can appear more than once, a year older each time.

## Datasets

### Census 2021 microdata (UK Data Service, safeguarded licence)

These are samples of real, anonymised census records. No single file has everything we need:

| | SN 9156 | SN 9154 | SN 9155 |
|---|---|---|---|
| **Unit** | **Whole households**, every member linked | Individuals | Individuals |
| **Sample** | 1% of households | 5% of people | 5% of people |
| **Finest area** | Region | Region | **Grouped LA** |
| **Age detail** | 6 bands (65+ is one band) | **Single years to 69**, then 70–74, 75–79, 80–84, 85+ | 18 categories |
| **Relationship to HRP** | No | Yes | Yes |
| **Records, England and Wales** | 0.6m people | 3.0m people | 3.0m people |
| **Used for** | The households that IPF samples | Checking ages only | Planned: LA differences in the person model |

Points to know:

- **No linking.** The files contain different people, so they can only be combined statistically, through attributes they share.
- **SN 9156** has no households of nine or more people. We drop vacant homes, and people who aren't usual residents (students at their out-of-term address and short-term residents), leaving 11,733 households and about 25,800 people in the North East. The region is the finest area, so every LA in a region draws on the same households. Relationships aren't recorded, so partners are inferred.
- **SN 9154 and 9155** also include people in communal establishments. We exclude them. Some household attributes are recorded for each person, but other members' records are not.
- **SN 9155** groups LAs with under 120,000 people. For example, Hartlepool is grouped with Stockton-on-Tees, and Darlington with Hambleton (North Yorkshire).

### Understanding Society (UK Data Service, SN 6614)

A UK-wide survey that follows the same households every year, with exact ages for every member. We use waves 10 to 16 (2018 to 2025), about 128,000 household interviews from 31,000 different reference persons. It is far smaller than the census samples and has no LA, so it is used **only** for ages within a household. IPF still sets the number of people of each age.

### Published ONS tables (open data)

These are totals, not records:

| Dataset | Content | Used for |
|---|---|---|
| Population projections, 2022-based | People by LA, single year of age and sex, 2022–2047 | Person targets |
| Household projections, 2022-based | Households by LA, 6 types and 16 HRP age groups, plus the household population, 2022–2047 | Household targets |
| Census 2021 single-attribute tables (TS) | Households by LA and one attribute, such as tenure | Targets for the four chosen attributes, and measuring error |
| Census 2021 two-way tables (RM) | Households by LA and a combination, such as tenure × cars | **Held-out tests only**, never targets |

- Both projections use the migration category variant on 2023 LA boundaries. ONS holds household formation rates constant from 2022.
- The population projections include communal residents. We scale them to the household population in the household projections.
- The census was on 21 March 2021, during lockdown, and the projections start in mid-2022. We apply census *shares* to 2022 household totals.

## Experiment: which attributes need a target?

**Question.** With targets for age, sex and household type only, all LAs look too similar. For example, 20% to 37% of households have no car across the 12 LAs in the census, but only 27% to 29% did in our first version. Which household attributes need their own target?

**Method** (`experiments/select_targets.py`, North East). Nine household attributes appear in both SN 9156 and the census tables. We measure the error of each by LA, give the worst one a target, refit, and repeat until all nine have one. Error is the percentage of households that would have to change category to match the census, averaged over LAs. An attribute with a target matches almost by definition, so we also track five two-way tables that are never targets.

![Error and effective sample against number of targets](docs/target_selection.png)

| Targets | Attributes: error | Held-out combinations: error | Effective sample, lowest LA |
|---|---|---|---|
| None | 3.2% | 6.4% | 8,307 |
| + accommodation type | 1.9% | 4.7% | 6,993 |
| + rooms | 1.1% | 4.4% | 6,785 |
| + cars | 0.7% | 3.4% | 6,520 |
| **+ tenure (chosen)** | **0.4%** | **2.2%** | **6,517** |
| + bedrooms | 0.2% | 2.2% | 6,509 |
| + household size | 0.1% | 2.1% | 5,906 |
| + 3 more | 0.1% | 2.0% | 5,344 |

**Result.** The elbow is at four targets. Further ones barely improve the held-out tables, and household size also conflicts with the projections (the misfit to them rises from 0.02% to 0.6%). Trying every remaining attribute at each step, instead of taking the worst, gives the same order.

The effective sample is the number of equally weighted households that would carry the same information. A low value means that an LA relies heavily on a few households.

**Limits**

- Four of the five held-out tables involve tenure, which favours choosing it.
- The held-out tables share their single-attribute totals with the targets, so they test combinations and are not fully independent.
- Combinations with accommodation type (4.4%) and with size and bedrooms (3.9%) remain the weakest.
- Household composition was left out because its definitions differ between the two sources.
- Only the North East has been tested. The order may differ in other regions.

## Known weaknesses

- Employment by LA, which has no target, improved from an average error of 2.1 to 1.6 percentage points. Giving every LA the regional average scores 2.0.
- Ages come from a UK-wide survey, so they miss regional differences within an age band, such as how many Londoners aged 16 to 18 are in education. IPF corrects the number of people of each age, but not who they are: in the North East, the share of students at each age from 16 to 24 is off by about 3 points (5 in London), and marital status by age by about 2.
- Employment isn't used when drawing ages. Someone aged 50 to 64 and retired is as likely to be 51 as 63.
- The survey can't correct the census sample. For example, partners are inferred, so some "other adults" may be partners.
- In 2041, the share of households with no car rises by about 2 points in every LA as the population ages. This assumes that older people in 2041 own cars at the same rate as older people in 2021, which may not hold.

## Code

```
config.yaml            the only file you need to edit
opencensus/
  __main__.py          runs the steps in order
  config.py            reads and checks the configuration
  download.py          ONS projections and census tables
  targets.py           LA targets from the projections
  sample.py            reads the household sample and the survey
  ages.py              precise ages that fit together
  census.py            census tables and how they match the sample
  fit.py               IPF and entropy balancing
  build.py             puts it together for one region
  model.py             person model (a stub)
  training.py          the person model's training table, from SN 9155 (run on its own)
docs/person_model_spec.md   inputs and outputs of the person model
experiments/           checks behind the choices above; not needed for a run
  compare_ages.py      ages within households, against real families (needs SN 9154, after a run)
  select_targets.py    which attributes need a target (--order best for the comparison)
  plot_selection.py    the plot of that
  check_local.py       cars, tenure and employment by LA, against the census (after a run)
```

Run an experiment with, for example, `uv run python -m experiments.compare_ages`.

**Do not share the outputs.** `data/` holds licensed census and survey records, and the synthetic files copy real sampled households. It is excluded from git. Whether outputs can be released is an open question for the UK Data Service and ONS.
