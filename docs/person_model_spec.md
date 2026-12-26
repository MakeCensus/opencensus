# Person model: inputs and outputs

The model generates nine attributes for each person aged 16 or over, given their LA, age, sex, role and household.
Build the training table with `uv run python -m opencensus.training` (about 10 seconds). Codes and counts below were checked against it.

## 1. Training data

| | |
|---|---|
| Dataset | Census 2021 safeguarded individual sample, grouped LA, 5% (UK Data Service SN 9155) |
| File | `data/raw/ukds/UKDA-9155-tab/tab/safeguarded_la_final_csv2023_07_12.tab` (tab-separated, one row per person) |
| Codebook | `data/raw/ukds/UKDA-9155-tab/mrdoc/excel/9155_updated_microdata_sample_codes.ods` |
| Training table | `data/model/person_train.parquet` |
| Rows | 2,242,323 (from 3,021,611 in the file) |
| Columns | 12 inputs + 9 outputs, all categorical, no missing values |

**Keep rows where:**

1. `residence_type = 1` (private household) and `usual_short_student = 1` (usual resident)
2. `gltla22cd` starts with `E` (England; the rest are Wales)
3. `hrp_age_16m > 0`
4. `role` can be assigned (section 2)
5. `resident_age_18m >= 4` (aged 16 or over)

Rule 4 drops 10,104 people aged 16 or over.

**Under 16s are not modelled.** Seven of the nine outputs are always `-8` for them. `in_full_time_education` is `-8` at ages 0-4 and set to `1` at 5-15 (true for 99.8%). `health_in_general` keeps the sampled child's value.

HRP = household reference person. `-8` = does not apply.

## 2. Inputs (controls)

"Our output" is `data/output/people_<region>_<year>.parquet`.

| Input | From SN 9155 | From our output | Codes |
|---|---|---|---|
| `la_group` | `gltla22cd` | `la_code`, by lookup (below) | 239 codes, `E68...` |
| `age_group` | `resident_age_18m` | `age`, banded | 4-18 (below) |
| `sex` | `sex` | `sex` | 1 female, 2 male |
| `role` | derived (below) | `role` | hrp, partner, child, other |
| `hh_adults_and_children_8m` | same name | **not in our output**: join from SN 9156 on `source_household_id` = `household_id_m` | 1 one person; 2 one adult (or none) with children; 3 two adults, no children; 4 two adults, 1-2 children; 5 two adults, 3+ children; 6 three+ adults with children; 7 three+ adults, no children |
| `hh_size` | `hh_size_7a` | `hh_size_9a`, capped at 6 | 1-5, 6 = 6 or more |
| `hh_tenure_4a` | `hh_tenure`: 0,1,2→0; 3,4→1; 5-9→2 | same name | 0 owned or shared, 1 social rented, 2 private rented or rent free |
| `number_of_cars_5a` | `number_of_cars_6a`, capped at 3 | same name | 0, 1, 2, 3 = 3 or more |
| `accommodation_type_5a` | same name | same name | 1 detached, 2 semi-detached, 3 terraced, 4 flat, 5 caravan or temporary |
| `occupancy_rating_rooms_3a` | `occupancy_rating_rooms_6a`: 1,2,3→1; 4,5→2 | same name | 1 enough rooms, 2 too few |
| `hrp_age_group` | `hrp_age_16m`; **0 if role is hrp** | HRP's `age_group` minus 3; 0 if hrp | 0-15 (1 = 16-18, 15 = 85+) |
| `hrp_ns_sec_10a` | `hrp_ns_sec`, recoded like `ns_sec_10a`; **0 if role is hrp** | the HRP's **generated** `ns_sec_10a`; 0 if hrp | 0-9 |

**The zeros prevent a leak.** For an HRP, `hrp_ns_sec` is their own `ns_sec`, which is an output.

**`age_group`:** 4 = 16-18, 5 = 19-24, 6 = 25-29, then five-year bands to 17 = 80-84, 18 = 85+.

**`role` in SN 9155,** first match wins:

| Role | Rule | Rows (16+) |
|---|---|---|
| hrp | `relat_to_hrp = -8`, `hrp_age_16m = resident_age_18m - 3`, and `hrp_ns_sec = ns_sec` | 1,172,368 |
| partner | `relat_to_hrp` in 1, 2, 3 | 640,046 |
| child | `relat_to_hrp` 4-13, `resident_age_18m = 4`, `in_full_time_education = 1`, and `family_dependent_children_8m >= 2` | 73,921 |
| other | `relat_to_hrp` 4-13, not a child | 355,988 |
| (dropped) | anyone else | |

`child` means a dependent child, so at 16-18 it always implies full-time education. This matches our sampled households, where the household type fixes who is a dependent child.

**`la_group` lookup.** Group names are in the codebook (`gltla22cd` labels). All 309 English census LAs match one group each, and 67 groups hold more than one LA. Four newer LAs span several groups, so give each of their households one group at random, in proportion to population:

| LA | Groups |
|---|---|
| Cumberland (E06000063) | E68000062, E68000063 |
| Westmorland and Furness (E06000064) | E68000063, E68000064 |
| North Yorkshire (E06000065) | E68000004, E68000013, E68000131, E68000132 |
| Somerset (E06000066) | E68000141, E68000142, E68000171 |

## 3. Outputs (features)

Output names and codes are those of SN 9156, so generated values replace the sampled ones directly. After recoding, shares for all ages are within 0.14 percentage points of SN 9156 in every category.

| Output | From SN 9155 | Recode (9155→output) |
|---|---|---|
| `economic_activity_status_4a` | `economic_activity_status_15m` | 1-6,8→1; 7,9→2; 10-14→3 |
| `occupation_10a` | `occupation_27a` | 1,2→1; 3-6→2; 7-11→3; 12,13→4; 14-17→5; 18-20→6; 21,22→7; 23,24→8; 25,26→9 |
| `industry_9a` | `industry_16a` | 1→1; 2→2; 3→3; 4,6→4; 5,7→5; 8-11→6; 12-14→7; 15→8 |
| `ns_sec_10a` | `ns_sec` | 1-3→1; 4-6→2; 7→3; 8,9→4; 10,11→5; 12→6; 13→7; 14,15→8; 16→9 |
| `highest_qualification_7a` | `highest_qualification` | 0→0; 1→1; 2→2; 4→3; 5→4; 3,6→5 |
| `in_full_time_education` | same name | none |
| `health_in_general` | same name | none |
| `workplace_travel_6m` | `workplace_travel` | 1-3→1; 4,5→2; 6-8→3; 9→4; 10→5 |
| `legal_partnership_status_6a` | `legal_partnership_status_7a` | 1→1; 2,3→2; 4→3; 5→4; 6→5 |

`-8` stays `-8`. It is a real category for occupation, industry and travel, and does not occur in the other six for people aged 16 or over.

**Expected categories and shares (England, 16+, %):**

| Output | Code = meaning (share) |
|---|---|
| `economic_activity_status_4a` | 1 employed (58.4), 2 unemployed (3.4), 3 inactive (38.2) |
| `occupation_10a` | -8 never worked (10.3), 1 managers (10.3), 2 professional (16.2), 3 associate professional (10.4), 4 administrative (9.7), 5 skilled trades (8.8), 6 caring and leisure (8.6), 7 sales (7.8), 8 plant and machine operatives (6.5), 9 elementary (11.2) |
| `industry_9a` | -8 never worked (10.3), 1 agriculture, energy, water (2.0), 2 manufacturing (7.4), 3 construction (7.0), 4 retail, hotels, restaurants (19.2), 5 transport and communication (8.2), 6 finance, property, professional, admin (14.5), 7 public admin, education, health (27.1), 8 other (4.3) |
| `ns_sec_10a` | 1 higher managerial and professional (13.4), 2 lower managerial and professional (20.3), 3 intermediate (11.6), 4 small employers, own account (10.8), 5 lower supervisory and technical (5.4), 6 semi-routine (11.4), 7 routine (12.1), 8 never worked, long-term unemployed (8.2), 9 full-time student (6.8) |
| `highest_qualification_7a` | 0 none (17.8), 1 level 1 (9.8), 2 level 2 (13.4), 3 level 3 (16.6), 4 level 4+ (34.3), 5 other, incl. apprenticeship (8.1) |
| `in_full_time_education` | 1 student (6.8), 2 not a student (93.2) |
| `health_in_general` | 1 very good (41.1), 2 good (37.9), 3 fair (14.9), 4 bad (4.7), 5 very bad (1.4) |
| `workplace_travel_6m` | -8 not employed (41.6), 1 under 10 km (20.6), 2 10-30 km (8.4), 3 30 km+ (2.5), 4 works from home (18.4), 5 offshore, no fixed place or abroad (8.4) |
| `legal_partnership_status_6a` | 1 never married (37.2), 2 married or civil partner (45.5), 3 separated (2.3), 4 divorced (9.2), 5 widowed (5.8) |

Occupation, industry and NS-SEC also cover people who have stopped working, so a retired person usually has an occupation.

## 4. Rules every generated person must satisfy

These hold for every person aged 16 or over in the training data:

1. `workplace_travel_6m = -8` exactly when `economic_activity_status_4a` is not 1
2. `occupation_10a = -8` exactly when `industry_9a = -8`
3. If employed, `occupation_10a` is not `-8`
4. If `occupation_10a = -8`, `ns_sec_10a` is 8 or 9
5. `ns_sec_10a = 9` exactly when `in_full_time_education = 1`
6. If role is child, `in_full_time_education = 1`

## 5. How it is used

1. Generate all HRPs (`hrp_age_group` and `hrp_ns_sec_10a` = 0).
2. Copy each HRP's age group and generated NS-SEC to the other members.
3. Generate everyone else aged 16 or over.
4. Fill in under 16s using section 1.

One call takes a table of the 12 inputs and returns the 9 outputs, one row per person in the same order, reproducible from a seed. A full England year needs about 46 million people aged 16+, so it must run in batches.

## 6. What to check in the VAE

- [ ] All 21 columns are treated as categories, including integer codes and `-8` (robin: list the 19 integer columns under `encoder.categorical`)
- [ ] Handles an input with 239 categories
- [ ] Outputs are **drawn at random** from the predicted probabilities, not set to the most likely category
- [ ] No reweighting of rare categories, which would shift the shares above
- [ ] The rules in section 4 hold: measure how often each is broken
- [ ] The inputs still matter: shares by LA, age, sex and role match held-out people, not just the England total
- [ ] Only training metrics and settings go to wandb; SN 9155 is licensed, so the data, generated people and checkpoints must not be uploaded

**How we'll judge it**

| Test | Compare with | Target |
|---|---|---|
| Shares of each output, overall and by each input | Held-out SN 9155 people | Close to the gap between two random halves of the held-out set |
| Pairs of outputs (e.g. occupation by NS-SEC) | Held-out SN 9155 people | As above |
| Employment by LA | Census 2021 tables, `experiments/check_local.py` | Under 1.61 points average error (North East, 2022) |
| Couples' attributes (e.g. both employed) | Couples in SN 9156 | No worse than the sampled households |

## 7. Limits

- LAs in the same group get the same LA effect.
- The data is from March 2021, during Covid restrictions, so travel to work and some employment answers are unusual. Later years inherit this.
- Members are linked only through the HRP's age and NS-SEC, so other similarities within a household may be too weak.
