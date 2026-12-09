# AGENTS.md

## Project
ComfyUI Bit Depth Enhancer — custom nodes for bit-depth enhancement and banding removal in ComfyUI.

## Sync to ComfyUI custom nodes folder

The portable ComfyUI install location:

```
E:\ComfyUI\ComfyUI_windows_portable\ComfyUI\custom_nodes\comfyui-bit-depth-enhancer
```

### Sync command (PowerShell)

Run from the repo root:

```powershell
Copy-Item -LiteralPath "bit_depth_enhancement\nodes\abcd.py" -Destination "E:\ComfyUI\ComfyUI_windows_portable\ComfyUI\custom_nodes\comfyui-bit-depth-enhancer\bit_depth_enhancement\nodes\abcd.py" -Force
Copy-Item -LiteralPath "bit_depth_enhancement\nodes\rggb_dng.py" -Destination "E:\ComfyUI\ComfyUI_windows_portable\ComfyUI\custom_nodes\comfyui-bit-depth-enhancer\bit_depth_enhancement\nodes\rggb_dng.py" -Force
Copy-Item -LiteralPath "bit_depth_enhancement\nodes\__init__.py" -Destination "E:\ComfyUI\ComfyUI_windows_portable\ComfyUI\custom_nodes\comfyui-bit-depth-enhancer\bit_depth_enhancement\nodes\__init__.py" -Force
Copy-Item -LiteralPath "bit_depth_enhancement\__init__.py" -Destination "E:\ComfyUI\ComfyUI_windows_portable\ComfyUI\custom_nodes\comfyui-bit-depth-enhancer\bit_depth_enhancement\__init__.py" -Force
Copy-Item -LiteralPath "__init__.py" -Destination "E:\ComfyUI\ComfyUI_windows_portable\ComfyUI\custom_nodes\comfyui-bit-depth-enhancer\__init__.py" -Force
Copy-Item -LiteralPath "README.md" -Destination "E:\ComfyUI\ComfyUI_windows_portable\ComfyUI\custom_nodes\comfyui-bit-depth-enhancer\README.md" -Force
```

### Files to sync
- `bit_depth_enhancement/nodes/abcd.py` — ABCD node (model directory, tiling, mosaic output)
- `bit_depth_enhancement/nodes/rggb_dng.py` — RGGB Save DNG/TIFF node (new)
- `bit_depth_enhancement/nodes/__init__.py` — node registrations
- `bit_depth_enhancement/__init__.py` — node registrations
- `__init__.py` — package entry point
- `README.md` — documentation

### After syncing
Restart ComfyUI so the updated/new nodes are registered. Model checkpoints should be placed under:

```
ComfyUI/models/bit_depth_enhancement/abcd/{swinir_abcd,rdn_abcd,edsr_abcd}.pth
```

or pointed to via the `model_directory` input on the ABCD node.
