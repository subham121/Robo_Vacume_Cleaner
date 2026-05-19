# Data Layout

- `raw/`: manually captured robot-camera footage before any processing.
- `external/`: downloaded public datasets, preserved in original layout.
- `interim/`: converted or synthetic variants such as low-light augmented copies.
- `processed/`: unified YOLO-format datasets used by training and evaluation.

Recommended convention:

- Keep original public datasets immutable in `external/`.
- Materialize training-ready datasets only through `rvac prepare-data`.
- Store optional per-frame metadata as CSV or parquet beside `processed/<dataset_name>/`.
