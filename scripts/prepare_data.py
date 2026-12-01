"""Convert raw sources into data/processed/examples.parquet, then write the group split.

TODO (Phase 1): one loader per source in gradeai/data/sources/, each returning a DataFrame in the
common schema; concatenate, gradeai.data.schema.validate, add score_level, group_split, save.
Build and save the shifted set BEFORE any training run.
"""

raise SystemExit("prepare_data not implemented yet: see docs/STATUS.md Phase 1")
