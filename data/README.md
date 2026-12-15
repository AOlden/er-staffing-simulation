# data/

- `raw/` -- downloaded NHAMCS archives, fetched by `er_sim.data.nhamcs.download`
  (or `uv run er-sim fetch-data`). Gitignored: these are large, licensed-use,
  and reproducibly re-downloadable, so they don't belong in version control.
  Only `.gitkeep` is tracked, to keep the directory present in a fresh clone.

See `docs/nhamcs_notes.md` for what's in the NHAMCS file, its column layout,
and why 2022 is the only year this loader needs to support (it's NHAMCS's
final data collection year).
