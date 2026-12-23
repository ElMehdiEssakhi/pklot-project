# AGENTS.md

## Project

PKLot parking-space occupancy detection: COCO boxes -> crop each space -> HOG + LBP -> `StandardScaler` + `LinearSVC` -> `empty` / `occupied`.

## Setup and commands

- `uv sync` installs the environment into `.venv` (Python 3.14, dependencies in `pyproject.toml` / `uv.lock`).
- Run notebooks from VS Code using the project `.venv` kernel. There is no test suite, linter config, or CLI.

## Pipeline (notebooks run in order)

1. `notebooks/01_explore.ipynb` - read-only exploration of the COCO annotations.
2. `notebooks/02_split.ipynb` - rebuilds `crops/` and `data/crops.csv` (`crop_path`, `label`, `split`, `source_image`, `original_image`). It deletes and recreates `crops/`.
3. `notebooks/03_preprocess.ipynb` - writes `data/features/X_{train,val,test}.npy` and `y_*.npy` (`empty=0`, `occupied=1`).
4. `notebooks/04_train.ipynb` - trains, selects `C` on `val`, evaluates on `test`, saves `data/svm_model.joblib`.
5. `notebooks/05_predict.ipynb` - loads the saved model and predicts single crops / full frames.

## Data

- Local only and git-ignored: `data/`, `crops/`, `.venv/`. Do not commit them.
- Layout: `data/{train,valid,test}/_annotations.coco.json` plus images. Roboflow export, all frames 640x640.
- COCO bboxes are `[x, y, w, h]` with top-left origin. Categories: `space-empty`, `space-occupied` (map by name, not id).
- Boxes mark the space, not the car; a tight crop labelled empty can still show part of a neighbouring car at the border. That is expected dataset noise.

## Code conventions and gotchas

- `src/features.py` is the single feature implementation and the only importable module. Inference (`05_predict.ipynb`) imports `extract_from_array` from it.
- Notebooks `03_preprocess.ipynb` and `04_train.ipynb` contain their own copies of the feature constants and functions. They **must** stay identical to `src/features.py`: `IMG_SIZE=64`, `GRID=4`, `LBP_P/LBP_R=8/1`, HOG `orientations=9`, `pixels_per_cell=(8,8)`, `cells_per_block=(2,2)`, `block_norm="L2-Hys"`. Vector length is 1924 (1764 HOG + 160 LBP). If you change features, update all copies and re-run 03 then 04 - the saved model is invalid otherwise.
- Feature vector layout: HOG at `0:1764`, LBP at `1764:1924`.
- Notebook paths assume the kernel's cwd is `notebooks/` (`Path.cwd().parent` is the project root), so run them from there.
- Notebooks normalize labels to `empty`/`occupied` strings; feature arrays and the model use `0`/`1`.
- `05_predict.ipynb` needs `PROJECT_ROOT` on `sys.path` to import `src.features`; keep that when editing it.
- HOG/LBP work is parallelized with joblib (`n_jobs=-1`) and `03_preprocess.ipynb` supports `MAX_PER_SPLIT` for quick runs; `04_train.ipynb` subsamples 100k train vectors stratified by label.
- The model is a joblib pickle of a scikit-learn pipeline - load it with the project's `.venv` (matching scikit-learn version from `uv.lock`).

## Verifying changes

There are no automated tests. For changes to features or training, re-run the affected notebooks in order and check validation/test classification reports. For inference changes, run `05_predict.ipynb` against the saved model.
