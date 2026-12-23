import json
import sys
import tempfile
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.features import extract_from_array
from src.mask_to_boxes import PREVIEW_PATH, boxes_from_mask, read_first_frame, save_preview
from src.run_video import STEP, iter_frames

SPLITS = ["test", "valid", "train"]
MIN_SIZE = 10


@st.cache_resource
def load_model():
    return joblib.load(ROOT / "data" / "svm_model.joblib")


@st.cache_data
def load_coco(split):
    return json.loads((ROOT / "data" / split / "_annotations.coco.json").read_text())


def predict_frame(img, annotations, cat_name, model):
    """Draw predicted boxes on a copy of img. Returns (BGR image, free, total, accuracy)."""
    H, W = img.shape[:2]
    out = img.copy()
    boxes, vecs, truth = [], [], []
    for a in annotations:
        name = cat_name.get(a["category_id"], "").lower()
        if "occupied" not in name and "empty" not in name:
            continue
        x, y, w, h = a["bbox"]
        x1, y1 = max(int(x), 0), max(int(y), 0)
        x2, y2 = min(int(x + w), W), min(int(y + h), H)
        if (x2 - x1) < MIN_SIZE or (y2 - y1) < MIN_SIZE:
            continue
        vecs.append(extract_from_array(img[y1:y2, x1:x2]))
        boxes.append((x1, y1, x2, y2))
        truth.append(1 if "occupied" in name else 0)

    if not vecs:
        return out, 0, 0, 0.0

    preds = model.predict(np.array(vecs))
    for (x1, y1, x2, y2), p in zip(boxes, preds):
        color = (0, 0, 255) if p == 1 else (0, 200, 0)  # BGR: red / green
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

    acc = float((preds == np.array(truth)).mean())
    return out, int((preds == 0).sum()), len(preds), acc


def video_ui(model):
    st.subheader("Fixed-camera video")
    use_sample = st.checkbox("Use bundled sample from test_video/", value=True)
    if use_sample:
        video_path = ROOT / "test_video" / "parking_1920_1080.mp4"
        mask_path = ROOT / "test_video" / "mask_1920_1080.png"
    else:
        video_file = st.file_uploader("Video", type=["mp4", "avi", "mov", "mkv"])
        mask_file = st.file_uploader("Mask image (white = parking space)", type=["png", "jpg", "jpeg"])
        if video_file is None or mask_file is None:
            st.info("Upload a video and its mask image.")
            return
        # cv2.VideoCapture needs real files on disk, so store the uploads in a temp dir
        if "work_dir" not in st.session_state:
            st.session_state["work_dir"] = tempfile.mkdtemp(prefix="pklot_")
        work = Path(st.session_state["work_dir"])
        video_path = work / Path(video_file.name).name
        mask_path = work / Path(mask_file.name).name
        video_path.write_bytes(video_file.getvalue())
        mask_path.write_bytes(mask_file.getvalue())

    if not st.button("Start live prediction"):
        return

    frame, width, height = read_first_frame(video_path)
    mask_gray = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask_gray is None:
        st.error(f"Could not read mask: {mask_path}")
        return
    boxes = boxes_from_mask(mask_gray, width, height)
    if not boxes:
        st.error("No parking spaces found in the mask.")
        return
    save_preview(frame, boxes)
    st.image(str(PREVIEW_PATH), caption=f"{len(boxes)} spaces detected from the mask", width=400)

    # the labels are already averaged over the last STEP frames; only send every
    # STEP-th annotated frame because Streamlit cannot display 30 fps live
    st.caption("Live annotated frames — red = occupied, green = empty "
               f"(labels average the last {STEP} frames; one frame sent every {STEP} frames).")
    frame_slot = st.empty()
    info_slot = st.empty()
    progress = st.progress(0.0)

    last_idx, last_free, last_total, updates, n_frames = -1, 0, 0, 0, 0
    start = time.perf_counter()
    for idx, out, n_free, n_total, n_frames, fps in iter_frames(video_path, boxes, model):
        if idx % STEP != 0:
            continue  # only send every STEP-th annotated frame to Streamlit
        if updates == 0:
            start = time.perf_counter()
        shown = cv2.resize(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), (800, 450))
        frame_slot.image(shown, width=800)
        info_slot.markdown(f"Frame **{idx + 1}** / {n_frames or '?'} · "
                           f"**{n_free} free** / {n_total} spaces")
        if n_frames > 0:
            progress.progress(min((idx + 1) / n_frames, 1.0))
        # pace to the source timeline; never wait when already behind
        wait = start + (idx + 1) / fps - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        last_idx, last_free, last_total = idx, n_free, n_total
        updates += 1

    if last_idx >= 0:
        st.success(f"Done: {n_frames or last_idx + 1} frames ({updates} updates) · "
                   f"last frame {last_free} free / {last_total} spaces")
    else:
        st.error("No frames could be read from the video.")


def main():
    st.set_page_config(page_title="PKLot occupancy")
    st.title("Parking Space Occupancy")
    st.markdown("Boxes: **red = occupied**, **green = empty**.")

    model = load_model()
    mode = st.sidebar.radio("Mode", ["Image", "Video"])
    if mode == "Video":
        video_ui(model)
        return
    split = st.sidebar.selectbox("Split", SPLITS)
    coco = load_coco(split)
    images = {im["id"]: im["file_name"] for im in coco["images"]}
    image_id = st.sidebar.selectbox("Image", list(images), format_func=images.get)

    img_path = ROOT / "data" / split / images[image_id]
    img = cv2.imread(str(img_path))
    if img is None:
        st.error(f"Could not read {img_path}")
        return

    annotations = [a for a in coco["annotations"] if a["image_id"] == image_id]
    cat_name = {c["id"]: c["name"].lower() for c in coco["categories"]}
    out, n_free, n_total, acc = predict_frame(img, annotations, cat_name, model)

    shown = cv2.resize(cv2.cvtColor(out, cv2.COLOR_BGR2RGB), (800, 480))
    st.image(
        shown,
        caption=f"{images[image_id]} — {n_free} free / {n_total} spaces · accuracy on this image: {acc:.1%}",
        width=800,
    )


if __name__ == "__main__":
    main()
