# Plan: ABCD node UX & performance improvements

## Goal
Update `bit_depth_enhancement/nodes/abcd.py` to (a) emit an RGGB mosaic output alongside `enhanced_image`, (b) support a configurable model directory (default relative to ComfyUI so portable setups work), and (c) add optional tile-and-stitch processing for memory-efficient large-image enhancement. Port an RGGB Save DNG/TIFF node (with bit-depth options) from the RAW-Flow ComfyUI reference.

## Reference
`C:\Users\Name\Documents\GitHub\RAW-Flow ComfyUI\nodes.py` (`RAWFlowSaveRawNode`, `_save_rggb_dng_tiff`) and `bridge.py` (RGGB<->RGB, DNG CFA tags). Bayer sampling follows reference `vendor/.../*_train.py` (R=0::2,0::2; G1=0::2,1::2; G2=1::2,0::2; B=1::2,1::2).

## Decisions (assumptions)
1. Mosaic is always emitted as a second fixed return (`mosaic`, IMAGE `[B, H/2, W/2, 4]`); ComfyUI return types are static, so no conditional output. Users may leave it unconnected.
2. Mosaic planes are always ordered [R, G1, G2, B]; `mosaic_pattern` (RGGB/GRBG/GBRG/BGGR) selects which Bayer parity each color samples from.
3. Bit-depth options apply to the Save DNG node (required) and optionally quantize the mosaic output tensor (`mosaic_bit_depth` 8/10/12/14/16, default 16 = no change).
4. Tiling defaults: off; `tile_size_mp` 1.0; `tile_overlap` 32 px; `tile_feathering` 16 px. Tiles processed one at a time on `self.device`, stitched with feathering blend-mask accumulation (modeled on `deband.py:_create_blend_mask`/`_process_tiled`), output normalized by weight map.
5. Both `enhanced_image` and `mosaic` derive from the same stitched image when tiling is on.
6. Custom `model_directory` defaults to `folder_paths.models_dir / "bit_depth_enhancement"`; checkpoints at `{dir}/abcd/{filename}` (existing subdir kept). Cache key includes dir.
7. Scope: abcd node + new save node only. `deepDeband` already uses `folder_paths.models_dir` (relative-friendly); out of scope.

## Affected files
- `bit_depth_enhancement/nodes/abcd.py` — modify
- `bit_depth_enhancement/nodes/rggb_dng.py` — new (Save RGGB DNG/TIFF node)
- `bit_depth_enhancement/nodes/__init__.py` — register new node
- `bit_depth_enhancement/__init__.py` — register new node in top-level mappings
- `README.md` — document new inputs/outputs/node

## Tasks
1. Add `model_directory` input to abcd; rework `get_model_path` to resolve default from `folder_paths.models_dir` and use custom dir when provided; include dir in model cache key.
2. Add tiling inputs (`enable_tiling`, `tile_size_mp`, `tile_overlap`, `tile_feathering`) and implement `_tile_and_stitch` (split into tiles → per-tile ABCD → feathering-blend accumulate → normalize by weight map → crop).
3. Add mosaic outputs: `mosaic_pattern` input, `_mosaic_from_rgb` (Bayer plane sampling per pattern), optional `mosaic_bit_depth` quantization; return `(enhanced_output, mosaic_output)`.
4. Update `RETURN_TYPES`/`RETURN_NAMES` to `("IMAGE","IMAGE")`/`("enhanced_image","mosaic")`; update docstrings; keep batch loop, GPU memory handling, CPU fallback.
5. Create `rggb_dng.py` porting `RAWFlowSaveRawNode` + `_save_rggb_dng_tiff` with `bit_depth` (8/10/12/14/16) and `format` (DNG/TIFF) inputs; scale [0,1] → `(2^bits-1)` uint16; DNG CFA tags.
6. Register `RGGB_SaveDNG` in `nodes/__init__.py` and top-level `__init__.py`.
7. Sanity-check: `py_compile` changed/new files; import check; confirm tiling-off path is unchanged (no regressions).

## Validation
- `python -m py_compile` on all modified/new files.
- Confirm `NODE_CLASS_MAPPINGS` includes new node and abcd returns two images.
- Confirm default model dir no longer references `Path.home()`.
- Review diff: no new comments added (code style), retain existing debug prints.

## Out of scope
- ABCD checkpoint download/training.
- `deepDeband` model-directory refactor.
- DNG color matrices/camera calibration (pragmatic container only, per reference).

## Open questions
None blocking. Defaults above are assumptions; adjust in code if user disagrees.