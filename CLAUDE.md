# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

GeCo2 (Generalized-Scale Object Counting with Gradual Query Aggregation) is the official PyTorch implementation of the AAAI 2026 paper. It performs few-shot detection-based object counting: given an image plus 1–3 exemplar bounding boxes, it predicts boxes (and optional SAM2 masks) for every instance of that category and reports a count. Benchmark target is FSCD147 (also referenced: FSCD-LVIS, MCAC).

## Environment setup

Preferred setup is **uv-based and cross-platform** (Windows + Ubuntu), defined in `pyproject.toml`. It installs PyTorch **cu128** wheels (Blackwell / sm_120 capable). Run the per-OS setup script, which does `uv sync`, builds the CUDA op, and copies it into `models/ops/`:

```powershell
pwsh scripts/setup.ps1   # Windows (needs CUDA Toolkit + Visual Studio 2022 / MSVC)
```
```bash
bash scripts/setup.sh    # Ubuntu (needs CUDA Toolkit + gcc)
```

What the scripts do (and gotchas):
- `uv sync` installs torch 2.7.1 + torchvision/torchaudio from the cu128 index (configured in `pyproject.toml` via `[[tool.uv.index]]` + `[tool.uv.sources]`).
- Builds the Deformable-DETR MSDeformAttn CUDA op (`uv pip install --no-build-isolation ./Deformable-DETR/models/ops`). **The build is best-effort** — if it fails (no compiler / no GPU), the op falls back to a pure-PyTorch implementation at runtime (slower but correct). The fallback is wired in `Deformable-DETR/models/ops/functions/ms_deform_attn_func.py` (`HAS_CUDA_EXT` flag) and `.../modules/ms_deform_attn.py`.
- **Copies** the `ops/` package into `models/ops/` — the model imports it from there (`from models.ops.modules.ms_deform_attn import MSDeformAttn` in `models/query_generator.py`). If you ever wipe `models/ops/`, re-run the copy step or the model will fail to import. (The compiled native module installs into the venv site-packages as `MultiScaleDeformableAttention`; the copy only provides the Python wrapper package.)

Run the entrypoints with `uv run`, e.g. `uv run python inference.py ...`, `uv run python demo_gradio.py`. (`uv run` keeps the manually-built native op; a bare `uv sync` **prunes** `multiscaledeformableattention` + `ninja` since they aren't project deps — re-run the setup script to rebuild, or the model silently uses the pure-PyTorch fallback.)

`gradio` is pinned to 4.44.1 with `fastapi`/`starlette` pinned to the tested combo (0.115.12 / 0.46.1); newer starlette breaks gradio 4.x's template rendering (`TypeError: unhashable type: 'dict'`).

`install.sh` (conda, cu126, Linux-only) is kept as a legacy fallback. `req.txt` is a frozen environment dump used by the `Dockerfile`, not a portable install file.

Evaluation of detection metrics (AP/AP50) additionally requires **Detectron2** — install it manually per the official instructions matching your torch/CUDA combo (not in the uv setup).

## Common commands

| Task | Command |
|---|---|
| Distributed training on FSCD147 (SLURM) | `bash train.sh` (edit `--data_path` / `--model_path` first) |
| Single-node training | `torchrun --nproc_per_node=N train.py --training --model_name <name> --data_path <fsc147> --model_path <ckpts> ...` (see `train.sh` for full arg list) |
| Inference / produce COCO JSON predictions | `python inference.py --model_name <ckpt_basename> --data_path <fsc147> --model_path <ckpts> ...` — writes `geco2_val.json` and `geco2_test.json` to CWD |
| Detection AP / AP50 evaluation | `python eval_bboxes.py --data_path <fsc147>` (consumes the `geco2_{val,test}.json` produced by `inference.py`) |
| Launch the Gradio demo | `python demo_gradio.py` (needs `CNTQG_multitrain_ca44.pth` in repo root) |

There are no tests, linters, or build steps in this repo.

## Architecture

Two near-identical model entry points exist and you must pick the right one:

- `models/counter.py` — `CNT` used by **training** (`train.py`). Has both main and auxiliary heads (`class_embed` / `class_embed_aux`, `bbox_embed` / `bbox_embed_aux`) so the loss can supervise the high-resolution aux branch. Wraps a `Box_correction` module at validation.
- `models/counter_infer.py` — `CNT` used by **inference / demo** (`inference.py`, `demo_gradio.py`, `app.py`). Same backbone + adapter, but the validation path swaps `Box_correction` for `MaskProcessor` (`models/sam_mask.py`), which runs SAM2-based mask refinement and replaces `pred_boxes` with the mask-derived corrected boxes and `scores` with mask IoUs.

Changes to model structure (new prototype features, head dims, etc.) almost always need to be mirrored in **both** files — they are not a shared base class.

### Forward pass at a glance

1. **Backbone**: SAM2 Hiera (`models/backbones/hieradet.py`) wrapped by an FPN neck (`image_encoder.py`). Instantiated via Hydra from `configs/sam2_hiera_base_plus.yaml`; weights are auto-downloaded from `dl.fbaipublicfiles.com/segment_anything_2/072824/`. Backbone runs under `torch.no_grad()` — it is frozen.
2. **Exemplar prototypes**: ROI-aligned at 3 FPN levels (`src` = vision_features, plus `backbone_fpn[0]` and `[1]`); spatial scales `1/reduction`, `1/(reduction*2)`, `1/(reduction*4)`. Concatenated with a shape MLP encoding of (w,h) → prototype embeddings per level.
3. **Cross-scale aggregation** (`models/query_generator.py`, `C_base`): three parallel stacks per resolution, each alternating `PrototypeAttentionBlock` (image↔prototype cross-attn) and `MSDeformAttn` (deformable self-attn over the feature map). The three levels are then upsampled/fused via `UpsamplingLayer` into a single high-resolution query map `src`, plus a separate `src_aux` at the highest resolution.
4. **Heads**: per-pixel `class_embed` (centerness) and `bbox_embed` (l,t,r,b offsets sigmoid'd); `boxes_with_scores` (`utils/box_ops.py`) converts to absolute boxes + scores.
5. **Post-processing** (inference only): SAM2 mask refinement updates boxes and replaces scores with mask IoUs.

### Note on `reduction`

Although `--reduction` is an arg (with `assert reduction in [4, 8, 16]`), both `CNT` modules overwrite `self.reduction = 1024 / w` at runtime from the backbone output, so the arg only really controls the `PromptEncoder` image-embedding grid sizing. The FPN levels passed to `C_base` are hardcoded as `[h, w]`, `[h*2, w*2]`, `[h*4, w*4]` with `h=w=64`, i.e. an effective image size of 1024 with reduction 16.

### Training loss

`utils/losses.SetCriterion` with Hungarian matching (`models/matcher.py`). The main and aux outputs are both supervised; the aux branch is weighted by `alpha` (default 0.3, raised to 1.0 in val when mean object size < 25px). Counting MAE/RMSE are tracked but not directly optimized — the count is simply `len(nms(pred_boxes))`.

### Data

`utils/data.FSC147DATASET` expects the FSC147 layout:
```
<data_path>/
  images_384_VarV2/
  gt_density_map_adaptive_512_512_object_VarV2/
  annotations/
    Train_Test_Val_FSC_147.json
    annotation_FSC147_384.json
    instances_{train,val,test}.json   # COCO-format
```
Training augmentation includes a tiling pass (`tiling_augmentation`) gated on object size and `--tiling_p`. `resize_and_pad` pads to 1024×1024.

### Vendored / third-party

- `Deformable-DETR/` — only `models/ops/` is used (compiled and copied into `models/ops/`); the rest is unused source.
- `sam2/` — vendored SAM2 source tree (Meta). Not imported directly; `models/backbones/` and `models/sam_mask.py` reimplement what GeCo2 needs and load SAM2 weights from URL.
- `configs/__init__.py` — calls `hydra.initialize_config_module("configs")` at import time, so `import configs` must happen before `compose(...)` is called (already wired through `from models.counter import build_model`).

## Things to know before editing

- The model loads SAM2 weights by URL on every construction; first run on a new machine needs internet. The hub cache directory is hardcoded in `models/counter.py:40` (`torch.hub.set_dir('/d/hpc/projects/FRI/pelhanj/...')`) — this is a known wart and may need overriding locally.
- `inference.py` checkpoint loading rewrites keys to add a `module.` prefix (line ~35) because the model is always wrapped in `DataParallel`. Checkpoints saved by `train.py` come from a `DistributedDataParallel` and already have `module.`-prefixed keys.
- The demo (`demo_gradio.py`) sets `args.zero_shot = True` and toggles a `return_masks` flag (`model.module.return_masks`) that is read inside `MaskProcessor` — the latter is not in the constructor signature, it's set dynamically by the demo.
- `train.py` was written for a SLURM 2-node × 2-GPU job; it reads `SLURM_PROCID`/`SLURM_NTASKS` first and falls back to `WORLD_SIZE`/`RANK`/`LOCAL_RANK`. Single-machine launches need `torchrun` (or equivalent env vars).
