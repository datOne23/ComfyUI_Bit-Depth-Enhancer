"""
RGGB Save DNG / TIFF node for ComfyUI

Saves a true 4-channel RGGB RAW array as a DNG or TIFF container.

Ported from the RAW-Flow ComfyUI reference (`RAWFlowSaveRawNode` + 
`_save_rggb_dng_tiff`) and extended with bit-depth options.

Expects an RGGB npy file [4, H, W] float32 [0, 1] (e.g. produced by an RGGB
mosaic node) and writes a 16-bit TIFF/DNG with CFA tags.
"""

import os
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


def _save_rggb_dng_tiff(raw_rggb_chw, path, fmt, bit_depth=16):
    """Save true 4-channel RGGB as DNG or TIFF.

    DNG: TIFF/DNG container via tifffile with CFA tags (RGGB).
    TIFF: 16-bit RGGB [H, W, 4] uint16.
    """
    arr = np.asarray(raw_rggb_chw, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[0] != 4:
        raise ValueError(f"Expected RGGB [4,H,W], got {arr.shape}")
    arr = np.clip(arr, 0.0, 1.0)

    # Quantize to the requested bit depth, then scale to uint16 range.
    if bit_depth is not None and bit_depth < 16:
        levels = float(2 ** int(bit_depth) - 1)
        arr = np.round(arr * levels) / levels
    arr16 = (arr * 65535.0 + 0.5).astype(np.uint16)

    hwc = np.transpose(arr16, (1, 2, 0))  # [H, W, 4]

    fmt = fmt.upper()
    if fmt not in ("DNG", "TIFF"):
        raise ValueError(f"Unsupported format: {fmt}")

    if fmt == "DNG":
        try:
            import tifffile

            photometric = 32803  # CFA
            cfa_pattern = np.array([[0, 1], [1, 2]], dtype=np.uint8)  # RGGB
            extratags = [
                (50706, "B", 4, cfa_pattern.flatten().tolist(), False),  # DNGVersion
                (50710, "B", 4, [0, 1, 1, 2], False),  # CFARepeatPatternDim
                (33422, "B", 4, cfa_pattern.flatten().tolist(), False),  # CFAPattern
                (50711, "H", 3, [1, 1, 1], False),  # CFALayout = rectangular
                (258, "H", 1, 16, False),  # BitsPerSample
                (277, "H", 1, 4, False),  # SamplesPerPixel
            ]
            tifffile.imwrite(
                str(path),
                hwc,
                photometric=photometric,
                planarconfig=1,
                extratags=extratags,
                metadata=None,
            )
            return str(path)
        except Exception:
            tiff_path = path.with_suffix(".tiff")
            return _save_rggb_dng_tiff(raw_rggb_chw, tiff_path, "TIFF", bit_depth=bit_depth)

    # TIFF
    try:
        import tifffile

        tifffile.imwrite(str(path), hwc, photometric="minisblack", planarconfig=1)
        return str(path)
    except Exception:
        try:
            from PIL import Image

            img = Image.fromarray(hwc, mode="RGBA")
            img.save(str(path), format="TIFF")
            return str(path)
        except Exception as e:
            raise RuntimeError(
                f"Failed to save TIFF/DNG (need tifffile or PIL with 4-channel TIFF support): {e}"
            )


class RGGB_SaveDNG:
    """
    Save true RGGB [4,H,W] RAW output to DNG/TIFF.

    Connect an RGGB npy path (e.g. from an RGGB mosaic-producing node) and
    choose the container format and output bit depth.
    """

    DESCRIPTION = "Saves a true 4-channel RGGB RAW array as a DNG or TIFF file with CFA tags. Supports 8/10/12/14/16-bit output depth."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "raw_path": ("STRING", {
                    "default": "",
                    "multiline": False,
                    "tooltip": "Path to an RGGB npy file [4,H,W] float32 [0,1]. Connect an RGGB mosaic node's npy output path.",
                }),
                "format": (["DNG", "TIFF"], {
                    "default": "DNG",
                    "tooltip": "Container format: DNG (with CFA tags) or TIFF.",
                }),
                "bit_depth": ([8, 10, 12, 14, 16], {
                    "default": 16,
                    "tooltip": "Output bit depth. 16 = full precision (no quantization).",
                }),
                "filename_prefix": ("STRING", {
                    "default": "rggb_raw",
                    "tooltip": "Filename prefix for the saved DNG/TIFF file.",
                }),
            }
        }

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "bitdepth_enhancement"

    def save(self, raw_path, format, bit_depth=16, filename_prefix="rggb_raw"):
        if not raw_path or not str(raw_path).strip():
            raise ValueError("raw_path is empty. Connect an RGGB npy path.")

        paths = [p.strip() for p in str(raw_path).splitlines() if p.strip()]
        saved = []
        out_dir = _comfy_output_dir()
        stamp = time.strftime("%Y%m%d_%H%M%S")

        for idx, p in enumerate(paths):
            src = Path(p)
            if not src.is_file():
                raise FileNotFoundError(f"RAW npy not found: {src}")
            arr = np.load(src)
            if arr.ndim != 3 or arr.shape[0] != 4:
                raise ValueError(f"Expected RGGB [4,H,W] in {src}, got {arr.shape}")

            ext = ".dng" if format.upper() == "DNG" else ".tiff"
            safe_prefix = "".join(
                c for c in filename_prefix if c.isalnum() or c in ("-", "_", ".")
            ).strip("._") or "rggb_raw"
            name = f"{safe_prefix}_{stamp}_{idx:02d}{ext}"
            dest = out_dir / name
            saved_path = _save_rggb_dng_tiff(arr, dest, format, bit_depth=bit_depth)
            saved.append(saved_path)

        return {"ui": {"text": saved}}


NODE_CLASS_MAPPINGS = {
    "RGGB_SaveDNG": RGGB_SaveDNG
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "RGGB_SaveDNG": "RGGB Save DNG/TIFF"
}
