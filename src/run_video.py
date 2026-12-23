"""Run the occupancy model on a fixed-camera video using fixed boxes from a JSON file.

Usage: python src/run_video.py <video> <boxes_json> <out_video>
"""
import json
import shutil
import subprocess
import sys
from collections import deque
from pathlib import Path

import cv2
import joblib
import numpy as np
from joblib import Parallel, delayed
from tqdm.auto import tqdm

ROOT = Path(__file__).resolve().parent.parent
# make "from src.features import ..." work when run as "python src/run_video.py"
sys.path.insert(0, str(ROOT))
from src.features import extract_from_array

MODEL_PATH = ROOT / "data" / "svm_model.joblib"
MIN_SIZE = 10
STEP = 5  # classify every frame, average each box's last 5 predictions


def load_boxes(boxes_json):
    """Read [x, y, w, h] boxes from the COCO-style JSON."""
    data = json.loads(Path(boxes_json).read_text())
    return [[int(v) for v in a["bbox"]] for a in data["annotations"]]


def classify_frame(frame, boxes, model):
    """Predict occupied (True/False) for each box in one frame."""
    H, W = frame.shape[:2]
    pred = np.zeros(len(boxes), dtype=bool)
    idxs, crops = [], []
    for i, (x, y, w, h) in enumerate(boxes):
        x1, y1 = max(x, 0), max(y, 0)
        x2, y2 = min(x + w, W), min(y + h, H)
        if x2 - x1 < MIN_SIZE or y2 - y1 < MIN_SIZE:
            continue
        idxs.append(i)
        crops.append(frame[y1:y2, x1:x2])
    if crops:
        # joblib is already a dependency (used in notebook 03); a warm pool is
        # several times faster than a serial loop for ~400 crops per frame
        feats = Parallel(n_jobs=-1)(delayed(extract_from_array)(c) for c in crops)
        # LinearSVC decision_function: > 0 means occupied
        pred[idxs] = model.decision_function(feats) > 0
    return pred


def draw_boxes(frame, boxes, occupied):
    """Copy of the frame with each box drawn red (occupied) or green (empty)."""
    out = frame.copy()
    for (x, y, w, h), occ in zip(boxes, occupied):
        color = (0, 0, 255) if occ else (0, 200, 0)  # BGR: red / green
        cv2.rectangle(out, (x, y), (x + w, y + h), color, 2)
    return out


def iter_frames(video, boxes, model, on_progress=None):
    """Yield (idx, annotated_bgr, n_free, n_total, n_frames, fps) one frame at a time.

    Every frame is classified. Each box's label is the average of its last STEP
    per-frame predictions (last 5; predictions so far during the warm-up), occupied
    when the average is >= 0.5.
    """
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video}")
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    history = deque(maxlen=STEP)
    try:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            history.append(classify_frame(frame, boxes, model))
            occupied = np.mean(np.stack(history), axis=0) >= 0.5  # ties count as occupied
            out = draw_boxes(frame, boxes, occupied)
            if on_progress is not None:
                on_progress(idx + 1, n_frames)
            yield idx, out, int((~occupied).sum()), len(boxes), n_frames, fps
            idx += 1
    finally:
        cap.release()


def transcode_h264(src, dst):
    """Re-encode to H.264 with ffmpeg so browsers (st.video) can play the mp4."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    cmd = [ffmpeg, "-y", "-loglevel", "error", "-i", str(src),
           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(dst)]
    return subprocess.run(cmd).returncode == 0


def main():
    if len(sys.argv) != 4:
        sys.exit("usage: python src/run_video.py <video> <boxes_json> <out_video>")
    video_path, boxes_json, out_path = [Path(a) for a in sys.argv[1:4]]

    model = joblib.load(MODEL_PATH)
    boxes = load_boxes(boxes_json)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        sys.exit(f"cannot open video: {video_path}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    # mp4v temp file; converted to H.264 afterwards when ffmpeg is available
    tmp_path = out_path.with_name(out_path.stem + ".tmp.mp4")
    writer = cv2.VideoWriter(str(tmp_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        sys.exit(f"cannot write video: {tmp_path}")

    last_free, last_total = 0, 0
    for _, frame, n_free, n_total, _, _ in tqdm(iter_frames(video_path, boxes, model), desc="video"):
        writer.write(frame)
        last_free, last_total = n_free, n_total
    writer.release()

    if transcode_h264(tmp_path, out_path):
        tmp_path.unlink(missing_ok=True)
    else:
        tmp_path.replace(out_path)
    print(f"saved {out_path} | last frame: {last_free} free / {last_total} spaces")


if __name__ == "__main__":
    main()
