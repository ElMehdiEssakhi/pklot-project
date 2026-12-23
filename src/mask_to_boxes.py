"""Turn a binary parking-space mask into COCO-style boxes for a fixed-camera video.

Usage: python src/mask_to_boxes.py <mask> <video> <out_json>
"""
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
PREVIEW_PATH = ROOT / "data" / "mask_preview.png"
MIN_SIZE = 10
THRESHOLD = 127


def boxes_from_mask(mask_gray, width, height):
    """Grayscale mask -> sorted list of [x, y, w, h] boxes in video frame coordinates."""
    if mask_gray.shape[:2] != (height, width):
        # mask was exported at another resolution: stretch it to the video size
        mask_gray = cv2.resize(mask_gray, (width, height), interpolation=cv2.INTER_NEAREST)
    _, binary = cv2.threshold(mask_gray, THRESHOLD, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = [list(cv2.boundingRect(c)) for c in contours]
    boxes = [b for b in boxes if b[2] >= MIN_SIZE and b[3] >= MIN_SIZE]
    # top-to-bottom, then left-to-right for boxes sharing a row
    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


def read_first_frame(video_path):
    """First video frame (BGR) plus its width and height."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError(f"Cannot read first frame of {video_path}")
        return frame, width, height
    finally:
        cap.release()


def write_coco(boxes, video_path, width, height, out_json):
    """Save boxes as a COCO-style JSON file (same layout as the dataset annotations)."""
    coco = {
        "info": {"description": "Parking space boxes generated from a mask image"},
        "images": [{
            "id": 1,
            "file_name": Path(video_path).name,
            "width": width,
            "height": height,
        }],
        "annotations": [
            {
                "id": i + 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": b,
                "area": b[2] * b[3],
                "iscrowd": 0,
            }
            for i, b in enumerate(boxes)
        ],
        "categories": [{"id": 1, "name": "parking-space"}],
    }
    Path(out_json).write_text(json.dumps(coco, indent=2))
    return coco


def save_preview(frame, boxes, out_png=PREVIEW_PATH):
    """Draw the numbered boxes on the first frame and save it as an image."""
    out = frame.copy()
    for i, (x, y, w, h) in enumerate(boxes, start=1):
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 0), 2)
        cv2.putText(out, str(i), (x + 2, y + min(h, 18)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1, cv2.LINE_AA)
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_png), out)
    return out_png


def main():
    if len(sys.argv) != 4:
        sys.exit("usage: python src/mask_to_boxes.py <mask> <video> <out_json>")
    mask_path, video_path, out_json = [Path(a) for a in sys.argv[1:4]]

    frame, width, height = read_first_frame(video_path)
    mask_gray = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask_gray is None:
        sys.exit(f"cannot read mask: {mask_path}")

    boxes = boxes_from_mask(mask_gray, width, height)
    write_coco(boxes, video_path, width, height, out_json)
    save_preview(frame, boxes)
    print(f"{len(boxes)} boxes -> {out_json} | preview -> {PREVIEW_PATH}")


if __name__ == "__main__":
    main()
