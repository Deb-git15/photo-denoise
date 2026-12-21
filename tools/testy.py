# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch", "spandrel", "rawpy", "pillow", "pillow-heif", "numpy", "tifffile", "nagi-denoise @ https://github.com/uniuyuni/nagi_denoise/archive/4f958276ca2c43ba95f87b4b702069f16341f570.zip"]
# ///
"""Speed/skip experiments, NOT wired into the app. Usage: uv run testy.py OUT_DIR PHOTO [PHOTO ...]
1) ISO from EXIF + measured noise per photo  2) Nagi fp32 vs fp16  3) tile sizes. Writes OUT_DIR/log.txt."""
import sys, time
from datetime import datetime
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # tools/ -> project root
import denoise
WEIGHTS = denoise.weights()

out, photos = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
out.mkdir(parents=True, exist_ok=True)
L = [f"Testy  {datetime.now():%Y-%m-%d %H:%M}  GPU: {torch.cuda.get_device_name()}", ""]
def log(s=""): L.append(s); print(s, flush=True)
W = {p.name.split("_")[0]: p for p in WEIGHTS}  # "scunet", "nagi"

def iso(f):
    ex = Image.open(f).getexif().get_ifd(0x8769)  # Exif sub-IFD
    return ex.get(0x8827)  # ISOSpeedRatings

def noise(rgb, model, n=256):
    """How much SCUNet would remove: residual std (0..255 levels) on 4 small crops, one per quadrant.
    A plain Laplacian estimator failed here: JPEG turns noise into blotches it can't see, but texture fools it."""
    h, w = rgb.shape[:2]; n = min(n, h // 2, w // 2)
    crops = [rgb[y:y + n, x:x + n] for y in (h // 4 - n // 2, 3 * h // 4 - n // 2) for x in (w // 4 - n // 2, 3 * w // 4 - n // 2)]
    return float(np.median([np.std(c - denoise.run(model, c, 1.0)) * 255 for c in crops]))

def jpeg(a, q=90):  # camera-like: noise goes through JPEG compression
    import io; b = io.BytesIO(); Image.fromarray((np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)).save(b, "JPEG", quality=q)
    return np.asarray(Image.open(b), np.float32) / 255

def timed(fn):
    torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); t = time.perf_counter()
    r = fn(); torch.cuda.synchronize()
    return r, time.perf_counter() - t, torch.cuda.max_memory_allocated() / 2**30

def diff(a, b):  # in 8-bit levels
    d = np.abs(a.astype(np.float32) - b) * 255
    return f"max {d.max():.1f}, průměr {d.mean():.3f}"

# --- 1) ISO + noise
log("== 1) ISO a změřený šum (σ = kolik by model ubral, v úrovních 0–255)")
scunet = denoise.load_model(W["scunet"])
noise(denoise.load(photos[0])[0], scunet)  # warm-up
for p in photos:
    rgb = denoise.load(p)[0]
    (est, dt, _), full = timed(lambda: noise(rgb, scunet)), float(np.std(rgb - denoise.run(scunet, rgb, 1.0)) * 255)
    log(f"  {p.name:8} ISO {iso(p) or 'v EXIF chybí':>12}   měřák σ {est:5.2f} ({dt * 1000:.0f} ms)   celá fotka σ {full:5.2f}")
# calibration: clean reference (4x4 average shrinks noise 4x) + known added noise, through JPEG like a camera
a = denoise.load(photos[0])[0]; a = a[:a.shape[0] // 4 * 4, :a.shape[1] // 4 * 4]
clean = a.reshape(a.shape[0] // 4, 4, a.shape[1] // 4, 4, 3).mean((1, 3))
rng = np.random.default_rng(0)
log("  kalibrace (přidaný šum σ -> naměřeno): " + ", ".join(
    f"{s} -> {noise(jpeg(clean + rng.normal(0, s / 255, clean.shape).astype(np.float32)), scunet):.1f}" for s in (0, 2, 4, 8, 16)))
log()

# speed on a 24 MP image like the a6400's (upscaled photo; speed/VRAM only depend on size),
# quality on the real photo vs. the whole photo in ONE tile at fp32 (no seams, no rounding = the reference)
small = denoise.load(photos[0])[0]
big = np.asarray(Image.open(photos[0]).convert("RGB").resize((6000, 4000), Image.LANCZOS), np.float32) / 255
NAME = {None: "fp32", torch.float16: "fp16", torch.bfloat16: "bf16"}

def sweep(title, fn, cases):
    log(f"== {title}")
    for amp, tile in ((None, 4096), (torch.float16, 4096), (None, 1024)):  # best reference that fits in VRAM
        try:
            ref = fn(small, tile, amp); log(f"  (reference: {NAME[amp]}, {'celá fotka' if tile == 4096 else f'dlaždice {tile}'})"); break
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
    for amp, tile in cases:
        try:
            y, dt, mem = timed(lambda: fn(big, tile, amp))
            log(f"  {NAME[amp]} dlaždice {tile:5}: {dt:6.2f} s   VRAM {mem:4.1f} GB   odchylka od celé fotky: {diff(fn(small, tile, amp), ref)}")
        except torch.cuda.OutOfMemoryError:
            log(f"  {NAME[amp]} dlaždice {tile:5}: nevejde se do VRAM"); torch.cuda.empty_cache()
    log()

def scu(img, tile, amp):
    x = torch.from_numpy(img).permute(2, 0, 1)[None]
    return denoise.tiled(scunet, x, tile=tile, half=amp is not None)[0].permute(1, 2, 0).cpu().numpy()
sweep("2) SCUNet přesnost × dlaždice", scu, [(torch.float16, t) for t in (512, 768, 1024, 1536)] + [(None, 512), (torch.bfloat16, 1024)])
del scunet; torch.cuda.empty_cache()

import nagi_denoise
def nagi(img, tile, amp):
    lin = np.where(img <= 0.04045, img / 12.92, ((img + 0.055) / 1.055) ** 2.4).astype(np.float32)
    y = np.clip(nagi_denoise.denoise(lin, weights=str(W["nagi"]), device="cuda", input_blend=0.0, allow_download=False,
                                     tile=tile, amp_dtype=amp), 0, 1)
    return np.where(y <= 0.0031308, y * 12.92, 1.055 * y ** (1 / 2.4) - 0.055)
sweep("3) Nagi přesnost × dlaždice", nagi, [(None, 512), (None, 768), (torch.float16, 768), (torch.float16, 1024),
                                             (torch.float16, 1536), (torch.bfloat16, 768), (torch.bfloat16, 1024)])

(out / "log.txt").write_text("\n".join(L) + "\n", encoding="utf-8")
