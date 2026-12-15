# NHAMCS data spike (Phase 3)

Pre-implementation spike for `src/er_sim/data/nhamcs.py`, answering the open
question from the implementation plan: does NHAMCS support date-level
granularity for the forecaster, or does it only back a rate *shape*? Findings
below are from the CDC/NCHS 2022 ED micro-data file documentation
(`doc22-ed-508.pdf`, ftp.cdc.gov) and the NHAMCS "about" page.

## Availability

- **2022 is the final NHAMCS data collection year.** NCHS retired the survey;
  future ED utilization data comes from the National Hospital Care Survey
  (NHCS) instead, which uses claims/EHR data rather than this
  sample-survey-with-field-abstraction design. So `nhamcs_year: 2022` (already
  `DataConfig`'s default) isn't just "the current year" -- it's the only year
  this loader will ever need to support; there is no future vintage to design
  for.
- Download: `https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHAMCS/ed2022.zip`
  (1.6MB compressed / 37.3MB uncompressed), documented at
  `https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/NHAMCS/doc22-ed-508.pdf`.
  The archive is a single **fixed-width ASCII** file (`ED2022`), not CSV --
  every codebook item is specified by a `[START-END]` character range, not a
  delimiter. `nhamcs.py` needs `pandas.read_fwf` with explicit `colspecs`,
  not `read_csv`.
- 16,025 visit records in the file, weighted (via `PATWT`) to ~155.4 million
  national ED visits.

## Column layout (the fields this pipeline needs)

| Variable | File cols | Meaning | Missing/special codes |
|---|---|---|---|
| `VMONTH` | 1-2 | Month of visit (01-12) | -- |
| `VDAYR` | 3 | Day of week: **1=Sun, 2=Mon, ..., 7=Sat** | -- |
| `ARRTIME` | 4-7 | Arrival time, military (`HHMM`) | -9 = blank |
| `WAITTIME` | 8-11 | Minutes to first provider contact | -9 = blank, -7 = not seen by provider |
| `LOV` | 12-15 | Length of visit, minutes | -9 = blank |
| `AGE` | 16-18 | Patient age in years | -- |
| `IMMEDR` | 67-68 | Triage immediacy (**= ESI level**) | 1=Immediate..5=Nonurgent, 0='no triage', 7=ESA doesn't triage, -8=unknown, -9=blank |
| `PATWT` | 2359-2369 | Patient visit weight (national estimates) | -- |
| `EDWT` | 2370-2378 | ED-level weight | -- |

`IMMEDR`'s 1-5 scale *is* ESI -- the codebook states it's "based on PRF item
Triage Level" -- so it maps directly onto `SimConfig.esi_probabilities`'
index and `inference.priors.CALIBRATED_ESI_LEVELS` with no recoding beyond
dropping the 0/7/-8/-9 non-ESI codes.

**Day-of-week convention mismatch**: `VDAYR` is 1=Sunday..7=Saturday;
`sim.arrivals.RateProfile` (and everything built on it so far) uses Python's
`0=Monday..6=Sunday`. `derive.py` must remap: `dow = (vdayr - 2) % 7`.

## Date-level granularity: no, and don't try

This is the question the plan flagged as unresolved, and the answer is no:

- There is no date-of-visit field at all -- only `VMONTH` (month) and
  `VDAYR` (day-of-week *label*, not a date). Each sampled hospital reports
  from its own rotating 4-week window during the year, and those windows
  aren't published, so even "which Tuesday" is unrecoverable.
- Worse, for 2022 specifically (and 2021), NCHS's own documentation
  explicitly warns: *"the month of visit (VMONTH) variable [should] be used
  with caution and ... seasonal estimates should not be made"* -- low survey
  response meant no seasonal nonresponse-adjustment could be applied. So even
  month-level seasonality is explicitly disclaimed for this vintage, let alone
  anything finer.

**Conclusion**: the forecaster cannot be trained on real per-date arrival
counts, because no such series exists in this data. What NHAMCS *can* back is
exactly `derive.py`'s already-planned output (a): an **hour-of-day x
day-of-week relative-rate shape**, built from `ARRTIME` and `VDAYR` and
weighted by `PATWT` -- the same `(hourly_multipliers, weekday_multipliers)`
shape `RateProfile` already uses, just derived from real visits instead of
`SimConfig` defaults. `VMONTH` is read but not used for any seasonal
derivation, per NCHS's own caution.

This also means Phase 2b's `ArrivalForecaster` (trained on *timestamped*
synthetic counts) can't be directly retrained on real NHAMCS rows -- there
are no timestamps to train against, only a shape. Real data plugs in as a
direct `RateProfile` override (`derive.derive_rate_profile`), not as
additional training rows for the gradient-boosting model. No code change to
`forecast/` is needed for this; it's a note for whoever eventually wires
`fetch-data`'s output into `run-sim`/`forecast`.

## Wait-time data: good news for `x_obs`

Unlike arrival timing, `WAITTIME` (and `LOV`) *are* real per-visit
observations, and `IMMEDR` lets them be split by acuity -- i.e. NHAMCS can
supply the real counterpart of `inference.simulator_adapter`'s
`SUMMARY_STAT_KEYS` (`mean_wait_time`, `mean_wait_esi_1..5`), weighted by
`PATWT`. This is `derive.py`'s output (b).

Sample sizes per acuity are also much larger than Phase 2a's 24h simulated
horizon could produce: ESI 1 (~2% of visits) is still ~300+ unweighted
records here, and ESI 5 (~10%) ~1,600 -- both far above what made per-acuity
`mean_wait` unidentifiable in Phase 2a's SBC run. That's a note for a future
real-data calibration pass, not a reason to revisit Phase 2a now (that
phase's `CALIBRATED_ESI_LEVELS = (2, 3, 4)` restriction was about the
*simulated* 24h horizon's volume, not a property of real-world data).

## Synthea: not building it

The plan deferred `synthea.py` *"only build if derive.py reveals a real gap
NHAMCS can't fill."* It doesn't: NHAMCS already has arrival timing (`ARRTIME`,
`VDAYR`), triage acuity (`IMMEDR`), and wait/length-of-stay (`WAITTIME`,
`LOV`) for every visit, which covers everything `sim/`, `inference/`, and
`forecast/` consume. Synthea is FHIR/longitudinal-record-oriented and
wouldn't add ED-triage-specific signal this pipeline needs. **`synthea.py` is
not being built in this phase or planned for a later one** unless a concrete
gap shows up downstream.

## Implications for `nhamcs.py` / `nhamcs_schema.py` / `derive.py`

- `nhamcs_schema.py` validates (fail-fast on format drift): expected column
  count/positions for the fields above, `VDAYR` in 1-7, `IMMEDR` in the
  documented code set, `PATWT` > 0.
- `nhamcs.py` downloads+caches `ed2022.zip` under `data.raw_dir`, unzips, and
  `read_fwf`s only the columns this pipeline needs (not all ~900 codebook
  items -- no use for the rest).
- `derive.py` produces (a) a `RateProfile`-shaped hour x weekday table from
  `ARRTIME`/`VDAYR`/`PATWT`, ESI-level probabilities from weighted `IMMEDR`,
  and (b) weighted mean `WAITTIME` overall and by ESI level, in
  `SUMMARY_STAT_KEYS`-compatible form.
- One more scale caveat: `PATWT` sums to a *national* estimate (~155M
  visits/year, all EDs combined), not any single modeled ED's volume. So
  `derive_rate_profile` only replaces the *shape* (`hourly_multipliers`,
  `weekday_multipliers`) from real data -- `base_rate_per_hour` stays a
  caller-supplied parameter (from `SimConfig.base_arrival_rate_per_hour`),
  the same as it's always been.
- Tests use a small hand-written fixed-width fixture (`tests/data/fixtures/`)
  with a handful of rows covering normal values and each missing/special
  code -- never the real network file.
