# data/ (git-ignored)

Nothing in here is committed except this README and empty folder markers. Real student work and
downloaded datasets stay on your machine / Drive. Record what you put here in `docs/data/data_inventory.md`.

| Folder | Contents |
|---|---|
| `raw/` | Original downloads and PDFs, untouched. One subfolder per source (e.g. `raw/giki/`) |
| `interim/` | Intermediate outputs (extracted text, OCR results) |
| `processed/` | Final table in the common schema: `examples.parquet` |
| `splits/` | `split_seed<k>.csv`: example_id → train/val/test |
| `shifted_test/` | **LOCKED.** `shifted_test.parquet`. Load only via `gradeai.data.shifted.load_shifted_test` |
| `crops/` | Answer image crops referenced by `answer_image_path` |
| `app/` | Prototype database and uploads |
