Plan: Fix unreadable DNG output from Mosaic_SaveDNG node

## Problem
DNG files save without error but cannot be opened in raw developers (Lightroom, Camera Raw, darktable, RawTherapee, etc.). Files are unreadable.

## Root cause
The `extratags` block in `bit_depth_enhancement/nodes/rggb_dng.py` (lines 61-66) has incorrect DNG tag codes:

| Tag used | Intended meaning | Correct tag code | Correct type | Correct count |
|----------|-----------------|-----------------|--------------|---------------|
| 50710 | CFARepeatPatternDim | **33421** | H (SHORT) | 2 |
| 50710 | (missing) CFAPlaneColor | **50710** | B (BYTE) | 3 |

Tag 50710 is `CFAPlaneColor`, not `CFARepeatPatternDim`. `CFARepeatPatternDim` is tag 33421. The file writes CFAPlaneColor values `[2, 2]` where `CFARepeatPatternDim` should be, and omits `CFARepeatPatternDim` entirely — DNG readers require this tag for CFA images and reject the file without it.

Additionally, several recommended DNG tags are missing: `DNGBackwardVersion` (50707), `UniqueCameraModel` (50708), `WhiteLevel` (50717), `BlackLevel` (50714).

## Affected files
- `bit_depth_enhancement/nodes/rggb_dng.py` — fix `_save_rggb_dng` extratags block

## Changes

### 1. Fix extratags in `_save_rggb_dng`
Replace the extratags block with correct DNG tags:

```python
extratags = [
    (50706, "B", 4, [1, 4, 0, 0], True),   # DNGVersion 1.4.0.0
    (50707, "B", 4, [1, 1, 0, 0], True),   # DNGBackwardVersion 1.1.0.0
    (50708, "s", 0, "ABCD Bit-Depth Enhancer", True),  # UniqueCameraModel
    (33421, "H", 2, [2, 2], True),         # CFARepeatPatternDim = [2, 2]
    (33422, "B", 4, cfa_tag, True),         # CFAPattern
    (50710, "B", 3, [0, 1, 2], True),      # CFAPlaneColor = [R, G, B]
    (50711, "H", 1, [1], True),             # CFALayout = rectangular
    (50714, "H", 1, [0], True),             # BlackLevel = 0
    (50717, "H", 1, [65535], True),         # WhiteLevel = 65535
]
```

Key fixes:
- Tag 50710 → 33421 for `CFARepeatPatternDim`, type "B" → "H" (SHORT)
- Add `CFAPlaneColor` tag 50710 with `[0, 1, 2]`
- Add `DNGBackwardVersion` (50707), `UniqueCameraModel` (50708), `BlackLevel` (50714), `WhiteLevel` (50717)
- Set `writeonce=True` for all tags (matching working implementations)

## Validation
1. `python -m py_compile bit_depth_enhancement/nodes/rggb_dng.py` passes.
2. Sync to portable ComfyUI (per AGENTS.md sync list).
3. Restart ComfyUI.
4. Run ABCD → Mosaic_SaveDNG workflow, queue prompt, verify `.dng` opens in a DNG reader (photometric=32803, correct CFAPattern).