"""
Mosaic Save DNG node for ComfyUI

Saves a 4-channel RGGB/Bayer mosaic as a DNG container with CFA tags.
"""

import time
from pathlib import Path

import numpy as np
import torch


def _comfy_output_dir():
    try:
        import folder_paths
        out = Path(folder_paths.get_output_directory())
    except Exception:
        out = Path(__file__).resolve().parent / "output"
    out.mkdir(parents=True, exist_ok=True)
    return out


CFA_PATTERN_TAGS = {
    "RGGB": [0, 1, 1, 2],
    "GRBG": [1, 0, 2, 1],
    "GBRG": [1, 2, 0, 1],
    "BGGR": [2, 1, 1, 0],
}


def _save_rggb_dng(raw_rggb_chw, path, bit_depth=16, mosaic_pattern="RGGB"):
    arr = np.asarray(raw_rggb_chw, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != 4:
        raise ValueError(f"Expected RGGB [4,H,W], got {arr.shape}")
    arr = np.clip(arr, 0.0, 1.0)

    # ABCD owns mosaic quantization (mosaic_bit_depth). We keep this as a
    # defensive no-op/compat path: quantizing an already-quantized signal to the
    # same bit depth is idempotent.
    if bit_depth is not None and bit_depth < 16:
        levels = float(2 ** int(bit_depth) - 1)
        arr = np.round(arr * levels) / levels
    arr16 = (arr * 65535.0 + 0.5).astype(np.uint16)

    pattern = mosaic_pattern.upper()
    cfa_tag = CFA_PATTERN_TAGS.get(pattern)
    if cfa_tag is None:
        raise ValueError(f"Unsupported mosaic_pattern: {mosaic_pattern}")

    # Pack 4 planes into a single-plane 2x2 Bayer CFA mosaic.
    # ABCD emits planes in row-major CFA spatial order:
    # index 0 -> (row=0,col=0), 1 -> (0,1), 2 -> (1,0), 3 -> (1,1).
    # This contract holds for all 2x2 Bayer patterns; the mosaic_pattern only
    # determines which CFA color tag is written.
    _, h, w = arr16.shape
    cfa = np.empty((h * 2, w * 2), dtype=np.uint16)
    for idx, (ro, co) in enumerate(((0, 0), (0, 1), (1, 0), (1, 1))):
        cfa[ro::2, co::2] = arr16[idx]

    try:
        import tifffile

        photometric = 32803  # CFA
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
        tifffile.imwrite(
            str(path),
            cfa,
            photometric=photometric,
            planarconfig=1,
            extratags=extratags,
            metadata=None,
        )
        return str(path)
    except Exception as e:
        raise RuntimeError(f"Failed to save DNG (tifffile required): {e}")


class Mosaic_SaveDNG:
    """
    Save a 4-channel RGGB/Bayer mosaic as a DNG file.
    """

    DESCRIPTION = "Saves a 4-channel RGGB/Bayer mosaic as a DNG file with CFA tags. The mosaic pattern is read automatically from the ABCD mosaic output metadata (defaults to RGGB). Supports 8/10/12/14/16-bit output depth."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "mosaic": ("IMAGE", {
                    "tooltip": "RGGB mosaic IMAGE [B,H/2,W/2,4] (e.g. from ABCD node mosaic output).",
                }),
                "bit_depth": ([8, 10, 12, 14, 16], {
                    "default": 16,
                    "tooltip": "Output bit depth. 16 = full precision (no quantization).",
                }),
                "mosaic_pattern": ("STRING", {
                    "default": "RGGB",
                    "tooltip": "Bayer pattern for the mosaic (RGGB, GRBG, GBRG, BGGR). Connect from ABCD mosaic_pattern output for automatic matching.",
                }),
                "filename_prefix": ("STRING", {
                    "default": "mosaic_rggb",
                    "tooltip": "Filename prefix for the saved DNG file.",
                }),
            },
            "optional": {
                "save_path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Optional directory to save DNG files. Leave empty to use ComfyUI's default output directory.",
                }),
            },
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "bitdepth_enhancement"

    def _image_to_rggb_chw(self, image):
        if not isinstance(image, torch.Tensor):
            image = torch.as_tensor(image)
        while image.dim() > 4 and image.shape[0] == 1:
            image = image.squeeze(0)
        if image.dim() == 3:
            image = image.unsqueeze(0)
        if image.dim() != 4:
            raise ValueError(f"Expected IMAGE [B,H,W,C], got {tuple(image.shape)}")

        # Accept [B,H,W,4] or [B,4,H,W] (channels-first). Only permute when the
        # layout is unambiguous; reject ambiguous/invalid shapes to avoid silent
        # channel corruption.
        if image.shape[-1] == 4:
            pass
        elif image.shape[1] == 4 and image.shape[-1] != 4:
            image = image.permute(0, 2, 3, 1).contiguous()
        else:
            raise ValueError(f"Expected 4-channel RGGB IMAGE [B,H,W,4] (or [B,4,H,W]), got shape {tuple(image.shape)}")

        if image.shape[-1] != 4:
            raise ValueError(f"Expected 4-channel RGGB IMAGE [B,H,W,4] after normalization, got shape {tuple(image.shape)}")

        result = []
        for b in range(image.shape[0]):
            arr = image[b].detach().cpu().numpy().astype(np.float32)
            arr = np.transpose(arr, (2, 0, 1))
            if arr.shape[0] != 4:
                raise ValueError(f"Expected RGGB [4,H,W] after conversion, got {arr.shape}")
            result.append(arr)
        return result

    def save(self, mosaic, bit_depth=16, mosaic_pattern="RGGB", filename_prefix="mosaic_rggb", save_path=""):
        # Explicit input is the source of truth. Metadata is only a fallback when
        # the input is left at default and the ABCD metadata is present (direct wire).
        pattern = str(mosaic_pattern).upper().strip() or "RGGB"
        if pattern not in CFA_PATTERN_TAGS:
            raise ValueError(f"Unsupported mosaic_pattern: {mosaic_pattern!r}. Expected one of {list(CFA_PATTERN_TAGS.keys())}")
        if pattern == "RGGB":
            meta = getattr(mosaic, "_metadata", None)
            if meta:
                try:
                    import json

                    pattern = json.loads(meta).get("mosaic_pattern", pattern)
                except Exception:
                    pattern = "RGGB"
        if pattern not in CFA_PATTERN_TAGS:
            raise ValueError(f"Unsupported mosaic_pattern (from metadata): {pattern!r}. Expected one of {list(CFA_PATTERN_TAGS.keys())}")

        arrays = self._image_to_rggb_chw(mosaic)

        saved = []
        if save_path and str(save_path).strip():
            out_dir = Path(str(save_path).strip())
        else:
            out_dir = _comfy_output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")

        for idx, arr in enumerate(arrays):
            safe_prefix = "".join(
                c for c in filename_prefix if c.isalnum() or c in ("-", "_", ".")
            ).strip("._") or "mosaic_rggb"
            name = f"{safe_prefix}_{stamp}_{idx:02d}.dng"
            dest = out_dir / name
            saved_path = _save_rggb_dng(arr, dest, bit_depth=bit_depth, mosaic_pattern=pattern)
            saved.append(saved_path)

        return {"ui": {"text": saved}}


NODE_CLASS_MAPPINGS = {
    "Mosaic_SaveDNG": Mosaic_SaveDNG
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Mosaic_SaveDNG": "Mosaic save as DNG"
}
