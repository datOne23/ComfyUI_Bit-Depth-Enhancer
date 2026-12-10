"""
ABCD Bit-Depth Enhancement Node for ComfyUI

ML-based 8-bit to 16-bit enhancement using ABCD (CVPR 2023).
Reconstructs intermediate tonal values for true bit-depth expansion.

Paper: "Learning to Restore Compressed Images with Arbitrary Bit-depth"
Repository: https://github.com/WooKyoungHan/ABCD

Features:
- RGGB/Bayer mosaic output alongside enhanced_image.
- Configurable model directory (default: ComfyUI/models/bit_depth_enhancement,
  works on portable ComfyUI installs).
- Optional tile-and-stitch processing for memory-efficient large images.
"""

import json
import math
import os
import sys

import folder_paths
import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path

from comfy import model_management
from comfy import model_patcher

# Import the ABCD model architectures
current_dir = Path(__file__).parent.parent
if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

from models.abcd_model import make_edsr_abcd, make_rdn_abcd, make_swinir_abcd
from ..utils.checkpoint_utils import load_abcd_checkpoint


MODEL_FILES = {
    "SwinIR-ABCD": "swinir_abcd.pth",
    "RDN-ABCD": "rdn_abcd.pth",
    "EDSR-ABCD": "edsr_abcd.pth",
}

MOSAIC_PATTERNS = ["RGGB", "GRBG", "GBRG", "BGGR"]

# mosaic index -> (source_channel, row_offset, col_offset) per pattern
MOSAIC_PLANE_MAP = {
    "RGGB": [(0, 0, 0), (1, 0, 1), (1, 1, 0), (2, 1, 1)],
    "GRBG": [(1, 0, 0), (0, 0, 1), (2, 1, 0), (1, 1, 1)],
    "GBRG": [(1, 0, 0), (2, 0, 1), (0, 1, 0), (1, 1, 1)],
    "BGGR": [(2, 0, 0), (1, 0, 1), (1, 1, 0), (0, 1, 1)],
}

MOSAIC_BIT_DEPTHS = [8, 10, 12, 14, 16]


class ABCD_BitDepthEnhancement:
    """
    ComfyUI node for ABCD-based bit-depth enhancement (8-bit → 16-bit)

    Uses deep learning models (EDSR, RDN, SwinIR) with coordinate-based
    implicit neural representation for high-quality bit-depth conversion.

    Outputs:
      - enhanced_image: the full-resolution enhanced image [B, H, W, C]
      - mosaic: RGGB/Bayer mosaic [B, H/2, W/2, 4]

    Reduces banding artifacts and reconstructs smooth intermediate tonal values
    for professional cinematography and color grading workflows.
    """

    DESCRIPTION = "ML-based 8-bit to 16-bit enhancement using ABCD (CVPR 2023). Emits enhanced_image plus an RGGB/Bayer mosaic output. Supports configurable model directory and optional tile-and-stitch processing."

    # Class-level cache for loaded models
    _model_cache = {}

    def __init__(self):
        self.device = model_management.get_torch_device()

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {
                    "tooltip": "Input 8-bit image from ComfyUI. Will be enhanced to true 16-bit with learned intermediate tonal values using deep learning."
                }),
                "model": ([
                    "SwinIR-ABCD",
                    "RDN-ABCD",
                    "EDSR-ABCD",
                ], {
                    "default": "SwinIR-ABCD",
                    "tooltip": "ABCD model architecture: SwinIR-ABCD (highest quality) | RDN-ABCD (balanced) | EDSR-ABCD (fastest)."
                }),
                "model_directory": ("STRING", {
                    "default": "",
                    "tooltip": "Custom directory containing model checkpoints. Leave empty to use ComfyUI/models/bit_depth_enhancement/abcd (works on portable installs). Checkpoints expected at <dir>/abcd/<model_file>.pth.",
                }),
                "enable_tiling": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Process the image in overlapping tiles to save GPU memory, then stitch them back into a whole image.",
                }),
                "tile_size_mp": ("FLOAT", {
                    "default": 1.0,
                    "min": 0.1,
                    "max": 32.0,
                    "step": 0.1,
                    "tooltip": "Target tile size in megapixels (1 MP = 1,000,000 pixels). Only used when tiling is enabled.",
                }),
                "tile_overlap": ("INT", {
                    "default": 32,
                    "min": 0,
                    "max": 256,
                    "step": 8,
                    "tooltip": "Overlap between adjacent tiles in pixels. Only used when tiling is enabled.",
                }),
                "tile_feathering": ("INT", {
                    "default": 16,
                    "min": 0,
                    "max": 128,
                    "step": 4,
                    "tooltip": "Feathering width in pixels for smooth blending at tile boundaries. Only used when tiling is enabled.",
                }),
                "mosaic_pattern": (MOSAIC_PATTERNS, {
                    "default": "RGGB",
                    "tooltip": "Bayer mosaic pattern for the mosaic output: RGGB, GRBG, GBRG, or BGGR.",
                }),
                "mosaic_bit_depth": (MOSAIC_BIT_DEPTHS, {
                    "default": 16,
                    "tooltip": "Quantize the mosaic output to this bit depth. 16 = no quantization (full float precision).",
                }),
                "debug": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Print per-batch inference debug info (shapes, ranges).",
                }),
            },
        }

    RETURN_TYPES = ("IMAGE", "IMAGE", "STRING")
    RETURN_NAMES = ("enhanced_image", "mosaic", "mosaic_pattern")
    FUNCTION = "enhance_bit_depth"
    CATEGORY = "bitdepth_enhancement"

    # ------------------------------------------------------------------
    # Model directory / path resolution
    # ------------------------------------------------------------------

    def get_model_dir(self, model_directory):
        """
        Resolve the model directory.

        Uses the custom directory when provided; otherwise falls back to the
        ComfyUI models folder so portable installs work without hardcoded paths.
        """
        if model_directory and model_directory.strip():
            return Path(model_directory.strip())
        return Path(folder_paths.models_dir) / "bit_depth_enhancement"

    def get_model_path(self, model_name, model_directory=""):
        """
        Get the full path to the model checkpoint

        Args:
            model_name: Model name (e.g., "SwinIR-ABCD")
            model_directory: Custom model directory (empty = default ComfyUI dir)

        Returns:
            Path to model checkpoint file
        """
        filename = MODEL_FILES[model_name]
        model_dir = self.get_model_dir(model_directory)
        model_path = model_dir / "abcd" / filename

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model checkpoint not found: {model_path}\n"
                f"Please ensure model weights are installed at:\n"
                f"  {model_dir}/abcd/{filename}\n"
                f"\n"
                f"Set the model_directory input or place weights in the default ComfyUI models folder."
            )

        return str(model_path)

    def load_model(self, model_name, model_directory=""):
        """
        Load or retrieve cached ABCD model

        Args:
            model_name: Model name to load
            model_directory: Custom model directory (empty = default ComfyUI dir)

        Returns:
            Loaded model patcher managed by ComfyUI
        """
        cache_key = f"{model_name}_{model_directory}_{self.device}"
        if cache_key in self._model_cache:
            return self._model_cache[cache_key]

        print(f"Loading {model_name} model...")

        model_path = self.get_model_path(model_name, model_directory)

        model_type = model_name.replace("-ABCD", "").lower()

        if model_name == "SwinIR-ABCD":
            model = make_swinir_abcd()
        elif model_name == "RDN-ABCD":
            model = make_rdn_abcd()
        elif model_name == "EDSR-ABCD":
            model = make_edsr_abcd()
        else:
            raise ValueError(f"Unknown model: {model_name}")

        try:
            model = load_abcd_checkpoint(model, model_path, model_type, strict=True)
            print(f"Successfully loaded {model_name} from {model_path}")
        except Exception as e:
            raise RuntimeError(
                f"Failed to load model checkpoint from {model_path}\n"
                f"Error: {str(e)}\n"
                f"Please ensure the checkpoint file is valid and compatible."
            )

        model.eval()
        load_device = model_management.get_torch_device()
        offload_device = model_management.unet_offload_device()
        size = model_management.module_size(model)
        patcher = model_patcher.ModelPatcher(model, load_device=load_device, offload_device=offload_device, size=size)

        self._model_cache[cache_key] = patcher
        print(f"Model cached and ready for inference on {load_device}")

        return patcher

    # ------------------------------------------------------------------
    # Coordinate grid
    # ------------------------------------------------------------------

    def make_coord(self, shape, flatten=True):
        """
        Generate coordinate grid for the image

        Args:
            shape: Image shape (H, W)
            flatten: If True, return flattened coordinates [H*W, 2]

        Returns:
            Coordinate tensor in range [-1, 1]
        """
        h, w = shape

        y_range = torch.linspace(-1 + 1 / h, 1 - 1 / h, h)
        x_range = torch.linspace(-1 + 1 / w, 1 - 1 / w, w)

        y_grid, x_grid = torch.meshgrid(y_range, x_range, indexing='ij')

        coord = torch.stack([y_grid, x_grid], dim=-1)

        if flatten:
            coord = coord.view(-1, 2)

        return coord

    # ------------------------------------------------------------------
    # Single-image (full-frame) enhancement
    # ------------------------------------------------------------------

    def _basis(self):
        lowbit = 8
        highbit = 16
        return (2 ** (highbit - lowbit)) / ((2 ** highbit) - 1)

    def _enhance_tensor(self, img_tensor, abcd_model, model_type, debug=False):
        """
        Enhance a single [1, C, H, W] tensor with the ABCD model.

        Returns [1, H, W, C] tensor in range [0, 1].
        """
        B, C, H, W = img_tensor.shape
        img_tensor = img_tensor.to(self.device)

        coord = self.make_coord((H, W), flatten=True)
        coord = coord.unsqueeze(0).to(self.device)

        basis = self._basis()
        cell = torch.ones_like(coord[:, :, :1]) * basis
        cell = cell.to(self.device)

        if debug:
            print(f"\n=== ABCD Inference Debug ({model_type}) ===")
            print(f"Input shape: {img_tensor.shape}")
            print(f"Input range: [{img_tensor.min():.6f}, {img_tensor.max():.6f}]")

        abcd_model.gen_feat(img_tensor)

        if debug:
            print(f"Feature shape: {abcd_model.feat.shape}")
            print(f"Coordinate shape: {coord.shape}")
            print(f"Cell value: {cell[0, 0, 0]:.8f} (basis: {basis:.8f})")
            print(f"Total query points: {coord.shape[1]} ({H}x{W})")

        pred = abcd_model.query_rgb(coord, cell)

        if debug:
            print(f"Prediction shape: {pred.shape}")
            print(f"Prediction range: [{pred.min():.6f}, {pred.max():.6f}]")

        pred = pred.view(1, H, W, 3)

        img_for_residual = img_tensor.permute(0, 2, 3, 1)
        enhanced = pred * basis + img_for_residual
        enhanced = torch.clamp(enhanced, 0.0, 1.0)

        if debug:
            print(f"Enhanced range: [{enhanced.min():.6f}, {enhanced.max():.6f}]")
            print(f"=== Inference Complete ===\n")

        return enhanced

    # ------------------------------------------------------------------
    # Tile-and-stitch
    # ------------------------------------------------------------------

    def _create_blend_mask(self, tile_h, tile_w, feathering,
                           is_start_h, is_end_h, is_start_w, is_end_w,
                           dtype, device):
        """
        Create a feathering blend mask for a tile.

        1.0 in the center, ramps to 0 over `feathering` pixels at edges that
        overlap with adjacent tiles. Image-boundary edges stay at 1.0.
        """
        mask_h = torch.ones(tile_h, dtype=dtype, device=device)
        mask_w = torch.ones(tile_w, dtype=dtype, device=device)

        f = max(0, feathering)

        if f > 0:
            if not is_start_h and tile_h >= f:
                ramp = torch.linspace(0, 1, f, dtype=dtype, device=device)
                mask_h[:f] = ramp
            if not is_end_h and tile_h >= f:
                ramp = torch.linspace(1, 0, f, dtype=dtype, device=device)
                mask_h[-f:] = ramp
            if not is_start_w and tile_w >= f:
                ramp = torch.linspace(0, 1, f, dtype=dtype, device=device)
                mask_w[:f] = ramp
            if not is_end_w and tile_w >= f:
                ramp = torch.linspace(1, 0, f, dtype=dtype, device=device)
                mask_w[-f:] = ramp

        mask_2d = mask_h.unsqueeze(1) * mask_w.unsqueeze(0)
        return mask_2d.unsqueeze(2)

    def _tile_and_stitch(self, img_tensor, abcd_model, model_type,
                         tile_size_mp, tile_overlap, tile_feathering):
        """
        Enhance a [1, C, H, W] tensor by processing overlapping tiles one at a
        time, then stitching them back with feathering. Returns [1, H, W, C].
        """
        B, C, H, W = img_tensor.shape
        img_tensor = img_tensor.to(self.device)

        tile_pixels = max(64 * 64, int(tile_size_mp * 1_000_000))
        tile_side = max(64, int(math.sqrt(tile_pixels)))

        # Image fits in one tile -> process whole frame
        if H <= tile_side and W <= tile_side:
            return self._enhance_tensor(img_tensor, abcd_model, model_type, debug=False)

        overlap = max(0, tile_overlap)
        stride_h = max(1, tile_side - overlap)
        stride_w = max(1, tile_side - overlap)

        n_tiles_h = (H + stride_h - 1) // stride_h
        n_tiles_w = (W + stride_w - 1) // stride_w

        output = torch.zeros(1, H, W, C, dtype=img_tensor.dtype, device=self.device)
        weight_map = torch.zeros(1, H, W, 1, dtype=img_tensor.dtype, device=self.device)

        basis = self._basis()
        total_tiles = n_tiles_h * n_tiles_w
        tile_index = 0

        for i in range(n_tiles_h):
            y_start = i * stride_h
            y_end = min(y_start + tile_side, H)
            tile_h = y_end - y_start
            is_start_h = (i == 0)
            is_end_h = (y_end == H)

            for j in range(n_tiles_w):
                tile_index += 1
                print(f"ABCD tiling: tile {tile_index}/{total_tiles}")
                x_start = j * stride_w
                x_end = min(x_start + tile_side, W)
                tile_w = x_end - x_start
                is_start_w = (j == 0)
                is_end_w = (x_end == W)

                tile = img_tensor[:, :, y_start:y_end, x_start:x_end]

                enhanced_tile = self._enhance_tensor(
                    tile, abcd_model, model_type, debug=False
                )
                enhanced_tile = enhanced_tile.to(self.device)

                # Blend mask with feathering at overlap edges
                tile_weight = self._create_blend_mask(
                    tile_h, tile_w, tile_feathering,
                    is_start_h, is_end_h, is_start_w, is_end_w,
                    dtype=img_tensor.dtype, device=self.device,
                )

                output[:, y_start:y_end, x_start:x_end, :] += enhanced_tile * tile_weight
                weight_map[:, y_start:y_end, x_start:x_end, :] += tile_weight

        # Normalize by accumulated weights and clamp
        output = output / torch.clamp(weight_map, min=1e-8)
        output = torch.clamp(output, 0.0, 1.0)

        # Clear GPU cache after stitching to free tile activations
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return output

    # ------------------------------------------------------------------
    # Mosaic (RGGB/Bayer) output
    # ------------------------------------------------------------------

    def _quantize_bit_depth(self, x, bit_depth):
        """Quantize [0,1] tensor to `bit_depth` levels. 16 = no change."""
        if bit_depth is None or bit_depth >= 16:
            return x
        levels = float(2 ** int(bit_depth) - 1)
        return torch.round(x * levels) / levels

    def _mosaic_from_rgb(self, image, pattern, bit_depth):
        """
        Build a Bayer mosaic from an RGB image.

        Args:
            image: [B, H, W, C] in range [0, 1]
            pattern: one of RGGB, GRBG, GBRG, BGGR
            bit_depth: quantization bit depth (16 = no quantization)

        Returns:
            [B, H/2, W/2, 4] mosaic in range [0, 1], planes ordered [R, G1, G2, B]
        """
        B, H, W, C = image.shape
        hh = H // 2
        ww = W // 2
        mosaic = torch.zeros(B, hh, ww, 4, dtype=image.dtype, device=image.device)

        for idx, (c, ro, co) in enumerate(MOSAIC_PLANE_MAP[pattern]):
            plane = image[:, ro::2, co::2, c]
            ph = min(plane.shape[1], hh)
            pw = min(plane.shape[2], ww)
            mosaic[:, :ph, :pw, idx] = plane[:, :ph, :pw]

        mosaic = self._quantize_bit_depth(mosaic, bit_depth)
        mosaic = torch.clamp(mosaic, 0.0, 1.0)
        return mosaic

    # ------------------------------------------------------------------
    # Main entry point
    # ------------------------------------------------------------------

    def _clear_model_cache(self, abcd_model):
        """Release VRAM held by cached intermediate features."""
        for attr in ("feat", "coef_feat", "freq_feat"):
            if hasattr(abcd_model, attr):
                try:
                    delattr(abcd_model, attr)
                except Exception:
                    setattr(abcd_model, attr, None)

    def enhance_bit_depth(self, image, model, model_directory="",
                          enable_tiling=False, tile_size_mp=1.0,
                          tile_overlap=32, tile_feathering=16,
                          mosaic_pattern="RGGB", mosaic_bit_depth=16, debug=False):
        """
        Main enhancement function using ABCD models

        Args:
            image: ComfyUI image tensor [B, H, W, C] in range [0, 1]
            model: Model architecture name
            model_directory: Custom model directory (empty = default ComfyUI dir)
            enable_tiling: Tile-and-stitch for memory efficiency
            tile_size_mp: Target tile size in megapixels
            tile_overlap: Overlap between tiles in pixels
            tile_feathering: Feathering width in pixels
            mosaic_pattern: Bayer mosaic pattern
            mosaic_bit_depth: Mosaic quantization bit depth
            debug: Print per-batch inference debug info

        Returns:
            (enhanced_image, mosaic) both [B, H, W, C] / [B, H/2, W/2, 4]
        """
        abcd_patcher = self.load_model(model, model_directory)
        model_management.load_models_gpu([abcd_patcher])
        abcd_model = abcd_patcher.model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        model_type = model.replace("-ABCD", "").lower()
        batch_size = image.shape[0]

        enhanced_batch = []
        mosaic_batch = []

        try:
            with torch.no_grad():
                for b in range(batch_size):
                    img = image[b].to(self.device)
                    img_tensor = img.permute(2, 0, 1).unsqueeze(0)

                    if enable_tiling:
                        enhanced = self._tile_and_stitch(
                            img_tensor, abcd_model, model_type,
                            tile_size_mp, tile_overlap, tile_feathering,
                        )
                    else:
                        enhanced = self._enhance_tensor(
                            img_tensor, abcd_model, model_type, debug=debug
                        )

                    enhanced = torch.clamp(enhanced, 0.0, 1.0)
                    enhanced_batch.append(enhanced.cpu())

                    mosaic = self._mosaic_from_rgb(enhanced, mosaic_pattern, mosaic_bit_depth)
                    mosaic_batch.append(mosaic.cpu())

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()

            enhanced_output = torch.stack(enhanced_batch, dim=0)
            mosaic_output = torch.stack(mosaic_batch, dim=0)
            setattr(mosaic_output, "_metadata", json.dumps({"mosaic_pattern": mosaic_pattern}))

            return (enhanced_output, mosaic_output, mosaic_pattern)
        finally:
            self._clear_model_cache(abcd_model)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


# ====================================================================
# Node Registration
# ====================================================================

NODE_CLASS_MAPPINGS = {
    "ABCD_BitDepthEnhancement": ABCD_BitDepthEnhancement
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "ABCD_BitDepthEnhancement": "ABCD Bit-Depth Enhancement (8→16)"
}
