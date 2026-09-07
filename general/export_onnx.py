"""
Generic PyTorch -> ONNX export. Not specific to this project's architecture
(that's why it's under general/, not pipeline/) - same shape of code would
export any PyTorch model, just point it at a different checkpoint/model
class and input shape.

RKNN-Toolkit2 takes ONNX as the most reliable interchange format regardless
of source framework (RESEARCH/MEMORY/RKNN_PROGRAMMING_INTERFACES.md) - this
script produces that intermediate file for quantize.py to consume.
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "pipeline"))
import torch
from model import RV1103DetectionModel, INPUT_WIDTH, INPUT_HEIGHT, INPUT_CHANNELS


def export(checkpoint_path, output_path):
    model = RV1103DetectionModel()
    if checkpoint_path and os.path.exists(checkpoint_path):
        model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
        print(f"loaded weights from {checkpoint_path}")
    else:
        print("WARNING: no checkpoint given/found, exporting an untrained (random-weight) model - "
              "fine for verifying the export pipeline works, not for real deployment")
    model.eval()

    dummy_input = torch.randn(1, INPUT_CHANNELS, INPUT_HEIGHT, INPUT_WIDTH)

    torch.onnx.export(
        model,
        dummy_input,
        output_path,
        input_names=["input"],
        output_names=["heatmap", "offset", "size"],
        opset_version=12,  # RKNN-Toolkit2 compatibility - conservative, widely-supported opset
        do_constant_folding=True,
    )
    print(f"exported to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=None, help="path to a trained .pt state_dict (optional)")
    parser.add_argument("--output", default="rv1103_detector.onnx")
    args = parser.parse_args()
    export(args.checkpoint, args.output)
