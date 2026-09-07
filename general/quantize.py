"""
ONNX -> .rknn quantization via RKNN-Toolkit2. Under general/ (not
pipeline/) - this step is "get any model onto RV1103," the API calls
don't depend on our specific architecture.

NOT TESTED - rknn-toolkit2 is a Rockchip-distributed package, not on PyPI,
not installed in this dev environment. Written to match the documented
API pattern from RESEARCH/MEMORY/RKNN_PROGRAMMING_INTERFACES.md (which
itself is sourced from Rockchip's official examples/mobilenet/python/
mobilenet.py), not verified by actually running it. Needs a real run once
rknn-toolkit2 is available.

Calibration images: pass a directory of REAL TC001 thermal captures, not
ImageNet-style data - RESEARCH/AI_FINDINGS_QUANTIZATION_AND_CLASSIFIER.md
notes thermal has a different pixel distribution than what the official
"20 images is enough" guidance was based on (an RGB/ImageNet model), so
this project likely needs more than 20 - unverified estimate, not measured.

RKNN-Toolkit2 version: RESEARCH/FORUM/CRITICAL_MODEL_COMPATIBILITY_FINDINGS.md
flags v2.2+ as producing a "model version 6" that official v5-expecting
firmware may reject - use v1.6.0 (minimum, fixes a documented convolution
bug) through v2.1.x, or a confirmed-compatible community-tested version,
not blindly "whatever's latest."
"""

import argparse
import os


# ImageNet mean/std would be wrong here - this is a single-channel thermal
# model, not a 3-channel RGB one. Quantization needs real per-channel
# statistics from actual calibration data, not copied from a vision-model
# example. Left as None/placeholder rather than guessing numbers.
QUANT_MEAN = [0]      # placeholder - derive from real TC001 captures
QUANT_STD = [255]     # placeholder - assumes 0..255 grayscale input


def build_calibration_list(calibration_dir, list_path):
    """RKNN-Toolkit2's dataset= argument wants a text file, one image path
    per line - not the directory itself."""
    images = [
        os.path.join(calibration_dir, f)
        for f in sorted(os.listdir(calibration_dir))
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]
    if not images:
        raise ValueError(f"no images found in {calibration_dir}")
    with open(list_path, "w") as f:
        f.write("\n".join(images) + "\n")
    print(f"{len(images)} calibration images listed in {list_path}")
    return list_path


def quantize(onnx_path, calibration_dir, output_path):
    from rknn.api import RKNN  # deferred import - only needed here, package may not be installed everywhere this repo is cloned

    calib_list_path = os.path.join(os.path.dirname(output_path) or ".", "calibration_list.txt")
    build_calibration_list(calibration_dir, calib_list_path)

    rknn = RKNN(verbose=True)

    print("configuring...")
    rknn.config(
        mean_values=[QUANT_MEAN],
        std_values=[QUANT_STD],
        target_platform="rv1103",  # RV1103-specific target - NOT the generic rk3xxx path
    )

    print(f"loading {onnx_path}...")
    ret = rknn.load_onnx(model=onnx_path)
    if ret != 0:
        raise RuntimeError(f"load_onnx failed, ret={ret}")

    print("building (quantizing)...")
    ret = rknn.build(do_quantization=True, dataset=calib_list_path)
    if ret != 0:
        raise RuntimeError(f"build failed, ret={ret}")

    print(f"exporting to {output_path}...")
    ret = rknn.export_rknn(output_path)
    if ret != 0:
        raise RuntimeError(f"export_rknn failed, ret={ret}")

    rknn.release()
    print(f"done: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--calibration-dir", required=True, help="directory of real TC001 thermal images")
    parser.add_argument("--output", default="rv1103_detector.rknn")
    args = parser.parse_args()
    quantize(args.onnx, args.calibration_dir, args.output)
