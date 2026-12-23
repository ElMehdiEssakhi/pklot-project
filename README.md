# pklot-project

Parking Space Occupancy Detection using the PKLot dataset.

Pipeline (planned): crop each parking space -> HOG + LBP features -> train a
LinearSVC (scikit-learn) -> classify each space as "empty" or "occupied".

## Setup

```bash
uv sync
```

Open `notebooks/01_explore.ipynb` in VS Code; it uses the project's `.venv` directly.

## Run the app

```bash
uv sync
uv run streamlit run app.py
```

Pick a dataset image in the sidebar; boxes are colored red (occupied) or green (empty).
For video, switch the sidebar Mode to **Video** and upload a video + mask (or use the
bundled `test_video/` sample). Every frame is classified, and each box's label is the
average of its last 5 per-frame predictions (occupied when the average is >= 0.5). To
keep Streamlit responsive, only one annotated frame is sent every 5th frame.

## Video CLI

```bash
# 1. mask image -> COCO-style boxes JSON (+ numbered preview at data/mask_preview.png)
uv run python src/mask_to_boxes.py test_video/mask_1920_1080.png test_video/parking_1920_1080.mp4 data/mask_boxes.json

# 2. predict every frame, average the last 5 predictions per box, write annotated video
uv run python src/run_video.py test_video/parking_1920_1080.mp4 data/mask_boxes.json data/mask_video.mp4
```

## Data

Dataset is downloaded into `data/` (git-ignored) via the Kaggle API.
See `notebooks/01_explore.ipynb`.
