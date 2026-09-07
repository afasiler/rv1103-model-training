# RV1103 Model Training Pipeline

Host-side (desktop/PC) pipeline that produces the `.rknn` file `RV1103_Pipeline/src/pipeline.c` loads at runtime. Separate from `RV1103_Pipeline/` (on-device C code) — nothing here runs on the board.

Architecture/design rationale (why this backbone, this head, this stride, this input format) lives in `RV1103_Pipeline/PIPELINE.md` and `rv1103_project_context.md` — this file covers what's actually implemented here and what's been verified to work.

## Layout

```
RV1103_ModelTraining/
├── pipeline/           (architecture-specific — changes if the model design changes)
│   ├── model.py         MobileNetV2 backbone + center-point head
│   └── prepare_data.py  YOLO labels -> heatmap/offset/size targets
└── general/             (architecture-independent — same shape for any model)
    ├── train.py          training loop, focal loss for the heatmap
    ├── export_onnx.py     PyTorch -> ONNX
    └── quantize.py        ONNX -> .rknn via RKNN-Toolkit2
```

## What's actually verified vs. only written

Everything here was run and checked, **except quantize.py's RKNN-Toolkit2 calls**, which weren't — that package isn't installed in this dev environment (Rockchip-distributed, not on PyPI). Written to match the documented API pattern from `RESEARCH/MEMORY/RKNN_PROGRAMMING_INTERFACES.md`, not tested by execution.

| File | Verified how |
|---|---|
| `model.py` | Ran a real forward pass: input `(1,1,192,256)` → `heatmap (1,1,12,16)`, `offset (1,2,12,16)`, `size (1,2,12,16)` — exactly matches the documented `GRID_W x GRID_H` from `PIPELINE.md`. 76,709 parameters. |
| `prepare_data.py` | Unit-tested `yolo_line_to_center` and `make_heatmap_target` with known inputs — center/size math and grid-cell placement both checked against hand-computed expected values. |
| `export_onnx.py` | Actually exported a real `.onnx` file, then loaded and validated it with `onnx.checker.check_model()` — inputs/outputs confirmed (`input` → `heatmap`, `offset`, `size`). |
| `train.py` | Ran 3 real epochs against 8 synthetic (random-image) examples — loss actually decreased (56.06 → 47.15 → 41.76), checkpoint saved and reloadable. Not real data, just proof the loop doesn't crash and gradients flow. |
| `quantize.py` | Only `build_calibration_list()` tested (pure file I/O, no RKNN dependency) — correctly filters to image files, writes the list format RKNN-Toolkit2's `dataset=` argument expects. The actual `rknn.config/load_onnx/build/export_rknn` calls are unexecuted. |

## Known gaps / not decided

- **No real training data wired in.** `prepare_data.py` takes any YOLO-format directory via `--data-dir` — deliberately generic, doesn't reference or include any specific dataset. Point it at your own labeled data.
- **192x256 vs 256x192 orientation conflict** — see `rv1103_project_context.md`. `model.py`'s `INPUT_WIDTH`/`INPUT_HEIGHT` assume 256x192; unresolved.
- **Heatmap targets are single-pixel, not Gaussian-splatted** — `prepare_data.py` marks exactly one grid cell as the target peak per person. CenterNet-style implementations typically splat a small Gaussian around the true center for a smoother training signal; not done here, noted as a real follow-up rather than silently skipped.
- **Quantization mean/std values are placeholders** (`QUANT_MEAN=[0]`, `QUANT_STD=[255]` — a naive 0..255 grayscale assumption). Real quantization needs per-channel statistics derived from actual calibration data, not guessed.
- **Calibration set size unresolved** — official examples use 20 images minimum, but that's for RGB/ImageNet-distributed data; thermal likely needs more (unverified estimate, see `RESEARCH/AI_FINDINGS_QUANTIZATION_AND_CLASSIFIER.md`).
- **RKNN-Toolkit2 version** not pinned in `quantize.py` — `RESEARCH/FORUM/CRITICAL_MODEL_COMPATIBILITY_FINDINGS.md` flags v2.2+ as producing firmware-incompatible model files on some setups; use a confirmed-compatible version, not just "latest."
