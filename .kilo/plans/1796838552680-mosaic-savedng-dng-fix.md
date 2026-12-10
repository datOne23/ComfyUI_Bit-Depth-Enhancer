Plan: Fix Mosaic_SaveDNG DNG save failure (tifffile pack count + auto-detect mosaic pattern)

## Problem
`Mosaic_SaveDNG` (`bit_depth_enhancement/nodes/rggb_dng.py`) fails at `tifffile.imwrite` with:
`RuntimeError: Failed to save DNG (tifffile required): pack expected 4 items for packing (got 2)`

Two root causes:
1. DNG `extratags` count/value mismatch: `CFARepeatPatternDim` tag declared `count=4` but supplied only 2 values `[2, 2]` → `tifffile._pack` rejects it.
2. The save node had a `mosaic_pattern` selector that the user wants removed; the node must automatically know the pattern from its single `mosaic` IMAGE input.

## Research finding (validated)
ComfyUI custom nodes can attach a Python attribute to a torch.Tensor via `setattr(image, "_metadata", metadata)`, and the attribute rides on the same tensor object through the workflow (used by ComfyUI-Metadata-Tools, `comfy.icu/node/ImageSetMetadata`). Caveat: any op that rebuilds the tensor (resize, `torch.cat`, VAE round-trip) drops it — but ABCD → Mosaic_SaveDNG is a direct wire with no intermediate rebuild, so the attribute survives.

Design decision: ABCD attaches the mosaic pattern as `_metadata` (JSON) on the mosaic tensor it outputs; Mosaic_SaveDNG reads it via `getattr(mosaic, "_metadata", None)`, defaulting to `RGGB`. Single `mosaic` input, no selector.

## Affected files
- `bit_depth_enhancement/nodes/abcd.py` — attach `_metadata` to mosaic output tensor
- `bit_depth_enhancement/nodes/rggb_dng.py` — fix extratags, read pattern from `_metadata`, remove selector
- (`__init__.py` / `nodes/__init__.py` unchanged — class key/display name stay `Mosaic_SaveDNG` / "Mosaic save as DNG".)

## Changes

### 1. `abcd.py`: embed mosaic pattern on mosaic tensor
In `enhance_bit_depth`, after `mosaic_output = torch.stack(mosaic_batch, dim=0)`, attach:
```python
import json
setattr(mosaic_output, "_metadata", json.dumps({"mosaic_pattern": mosaic_pattern}))
```
(Ensure `import json` is present at top of abcd.py.)
Return `(enhanced_output, mosaic_output)` as before.

### 2. `rggb_dng.py`: fix extratags + read pattern from `_metadata`
Replace extratags block (lines ~61-66):
```python
extratags = [
    (50706, "B", 4, [1, 4, 0, 0], False),  # DNGVersion 1.4.0.0
    (50710, "B", 2, [2, 2], False),         # CFARepeatPatternDim (count matches 2 values)
    (33422, "B", 4, cfa_tag, False),         # CFAPattern
    (50711, "H", 1, [1], False),             # CFALayout = rectangular (single SHORT)
]
```

Remove `CFA_PATTERN_TAGS`-driven parameter; `_save_rggb_dng(raw_rggb_chw, path, bit_depth=16, mosaic_pattern="RGGB")` keeps `mosaic_pattern` as an internal parameter (default RGGB) looked up from `CFA_PATTERN_TAGS`.

`Mosaic_SaveDNG.INPUT_TYPES`: remove optional `mosaic_pattern` entry. Keep required `mosaic`, `bit_depth`, `filename_prefix`; optional `save_path`.

`Mosaic_SaveDNG.save(self, mosaic, bit_depth=16, filename_prefix="mosaic_rggb", save_path="")`:
```python
pattern = "RGGB"
meta = getattr(mosaic, "_metadata", None)
if meta:
    try:
        import json
        pattern = json.loads(meta).get("mosaic_pattern", "RGGB")
    except Exception:
        pattern = "RGGB"
```
Pass `mosaic_pattern=pattern` to `_save_rggb_dng`.

Update DESCRIPTION to note pattern is read automatically from the ABCD mosaic output.

## Sync to portable ComfyUI
Copy changed files per AGENTS.md sync list to:
`E:\ComfyUI\ComfyUI_windows_portable\ComfyUI\custom_nodes\comfyui-bit-depth-enhancer\`
then restart ComfyUI.

## Validation
- `python -m py_compile bit_depth_enhancement/nodes/abcd.py bit_depth_enhancement/nodes/rggb_dng.py` passes.
- In ComfyUI: ABCD `mosaic` output → Mosaic save as DNG (bit_depth=16, no pattern selector) → Queue Prompt → `.dng` written; tifffile reads it back with photometric=32803 and correct CFAPattern.

## Open question
None. `_metadata` attribute pattern is the standard ComfyUI way to carry side data on a single IMAGE tensor.
