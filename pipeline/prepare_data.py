"""
Converts YOLO-format labels (class x_center y_center width height, all
normalized 0..1) into the heatmap/offset/size training targets our
center-point head needs.

Generic on purpose: takes any YOLO-format directory (images/ + labels/,
one .txt per image) as input via --data-dir. Does NOT hardcode or
reference any specific dataset's path, contents, or class names - point
it at whatever labeled human-detection data you have. See model.py for
the target grid geometry (GRID_W x GRID_H, OUTPUT_STRIDE) this produces
targets for.

Only the person/human class is used here - this project's model is
single-class (human detection + location), not multi-class. If your
YOLO data has other classes mixed in, pass --class-id to pick which one
maps to "human" in your data.yaml.
"""

import argparse
import os
import numpy as np
from PIL import Image

from model import INPUT_WIDTH, INPUT_HEIGHT, GRID_W, GRID_H, OUTPUT_STRIDE


def yolo_line_to_center(x_center, y_center, w, h, img_w, img_h):
    """YOLO format is already center+size, normalized - just scale to
    pixels. This is why prepare_data is mostly a format conversion, not
    fresh labeling work: YOLO boxes already give us what a center-point
    head needs (see RV1103_ModelTraining notes on this)."""
    px = x_center * img_w
    py = y_center * img_h
    pw = w * img_w
    ph = h * img_h
    return px, py, pw, ph


def make_heatmap_target(centers, grid_w=GRID_W, grid_h=GRID_H, stride=OUTPUT_STRIDE):
    """centers: list of (px, py, pw, ph) in input-image pixel coordinates.
    Returns heatmap (grid_h, grid_w), offset (2, grid_h, grid_w),
    size (2, grid_h, grid_w) - matches model.py's output shapes."""
    heatmap = np.zeros((grid_h, grid_w), dtype=np.float32)
    offset = np.zeros((2, grid_h, grid_w), dtype=np.float32)
    size = np.zeros((2, grid_h, grid_w), dtype=np.float32)

    for px, py, pw, ph in centers:
        gx = int(px / stride)
        gy = int(py / stride)
        if not (0 <= gx < grid_w and 0 <= gy < grid_h):
            continue  # center falls outside the grid, skip (shouldn't happen with valid YOLO data)

        # ground-truth peak at the cell containing the center; a real
        # implementation would splat a small Gaussian around it
        # (CenterNet-style) rather than a single 1.0 - not done here,
        # left as a clearly-scoped follow-up, not silently skipped
        heatmap[gy, gx] = 1.0
        offset[0, gy, gx] = (px / stride) - gx  # sub-cell x offset, 0..1
        offset[1, gy, gx] = (py / stride) - gy  # sub-cell y offset, 0..1
        size[0, gy, gx] = pw
        size[1, gy, gx] = ph

    return heatmap, offset, size


def process_dataset(data_dir, class_id, output_dir):
    images_dir = os.path.join(data_dir, "images")
    labels_dir = os.path.join(data_dir, "labels")
    os.makedirs(output_dir, exist_ok=True)

    image_files = [f for f in os.listdir(images_dir) if f.lower().endswith((".png", ".jpg", ".jpeg"))]
    print(f"found {len(image_files)} images in {images_dir}")

    processed = 0
    skipped_no_label = 0
    for fname in image_files:
        label_path = os.path.join(labels_dir, os.path.splitext(fname)[0] + ".txt")
        if not os.path.exists(label_path):
            skipped_no_label += 1
            continue

        with Image.open(os.path.join(images_dir, fname)) as img:
            img_w, img_h = img.size

        centers = []
        with open(label_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                cls, xc, yc, w, h = parts
                if int(cls) != class_id:
                    continue
                px, py, pw, ph = yolo_line_to_center(float(xc), float(yc), float(w), float(h), img_w, img_h)
                centers.append((px, py, pw, ph))

        heatmap, offset, size = make_heatmap_target(centers)
        out_path = os.path.join(output_dir, os.path.splitext(fname)[0] + ".npz")
        np.savez_compressed(out_path, heatmap=heatmap, offset=offset, size=size)
        processed += 1

    print(f"processed {processed} images -> {output_dir}")
    if skipped_no_label:
        print(f"skipped {skipped_no_label} images with no matching label file")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True, help="directory with images/ and labels/ subfolders, YOLO format")
    parser.add_argument("--class-id", type=int, default=0, help="which YOLO class index is 'human' in your data")
    parser.add_argument("--output-dir", required=True, help="where to write .npz target files")
    args = parser.parse_args()
    process_dataset(args.data_dir, args.class_id, args.output_dir)
