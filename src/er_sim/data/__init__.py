"""Real-world data acquisition for the pipeline: NHAMCS, the 2022 (final)
National Hospital Ambulatory Medical Care Survey.

`nhamcs.load` is the entrypoint that downloads/parses/cleans the raw ED
file; `derive.py` turns the result into the shapes `sim/`/`inference/`
consume. `synthetic.py` lands earlier (Phase 2b) as a stand-in: it generates
arrival counts with a known seasonal pattern so `forecast/` could be built
and tested before this module existed. Synthea is not built here -- see
`docs/nhamcs_notes.md` for why NHAMCS alone covers what this pipeline needs.
"""
