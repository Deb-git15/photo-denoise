# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch", "spandrel", "rawpy", "pillow", "pillow-heif", "numpy", "tifffile", "nagi-denoise @ https://github.com/uniuyuni/nagi_denoise/archive/4f958276ca2c43ba95f87b4b702069f16341f570.zip"]
# ///
"""One model x one tile size, timed on 24 MP; run each in a fresh process (VRAM fragmentation skews big tiles).
Usage: PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True uv run dlazdice.py MODEL TILE PHOTO REF_DIR [fp32] [tta]
MODEL = a file in models/ or the blend name (a+b). Times exactly what the app runs (compiled; first run compiles).
Prints one line: time, peak VRAM, deviation from the whole-photo fp32 result (cached in REF_DIR)."""
import sys, time
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # tools/ -> project root
import denoise

name = sys.argv[1]; tile = int(sys.argv[2]); photo = Path(sys.argv[3]); refd = Path(sys.argv[4])
model = denoise.load_model(denoise.MODELS / name)
half = "fp32" not in sys.argv[5:]  # app: fp16 (bf16 for Nagi)
tta = 4 if "tta" in sys.argv[5:] else 1
P = ("fp16" if half else "fp32") + (" tta4" if tta > 1 else "")
stem = name.replace(".pth", "").replace(".pt", "")

def go(img, tile, half, tta=1):
    return denoise.run(model, img, 1.0, half, tile, tta)

small = denoise.load(photo)[0]
ref_f = refd / f"{stem}_ref.npy"
if not ref_f.exists():
    refd.mkdir(parents=True, exist_ok=True); np.save(ref_f, go(small, 8192, False))  # whole photo, fp32
ref = np.load(ref_f)

big = np.asarray(Image.open(photo).convert("RGB").resize((6000, 4000), Image.LANCZOS), np.float32) / 255
try:
    t = time.perf_counter(); go(big, tile, half); warm = time.perf_counter() - t  # warm-up: compiles this tile size
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.perf_counter()
    go(big, tile, half, tta); torch.cuda.synchronize(); dt = time.perf_counter() - t
    mem = torch.cuda.max_memory_allocated() / 2**30
    d = np.abs(go(small, tile, half) - ref).max(2) * 255
    print(f"{stem:40} {P} dlaždice {tile:5}: {dt:6.2f} s/24 MP   VRAM {mem:4.1f} GB   odchylka max {d.max():4.1f}, průměr {d.mean():.3f}   (1. běh {warm:.0f} s)")
except torch.cuda.OutOfMemoryError:
    print(f"{stem:40} {P} dlaždice {tile:5}: nevejde se do VRAM")
