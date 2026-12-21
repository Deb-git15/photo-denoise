# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch", "spandrel", "rawpy", "pillow", "pillow-heif", "numpy", "tifffile", "nagi-denoise @ https://github.com/uniuyuni/nagi_denoise/archive/4f958276ca2c43ba95f87b4b702069f16341f570.zip"]
# ///
"""Time denoise at mix 100..0 % on one photo; saves every level + timings.md.
Usage: uv run bench.py PHOTO OUT_DIR [MODEL]"""
import sys, time, shutil
from pathlib import Path
import numpy as np, torch
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # tools/ -> project root
import denoise

src, out = Path(sys.argv[1]), Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
model = denoise.load_model(sys.argv[3] if len(sys.argv) > 3 else denoise.MODELS / denoise.DEFAULT_MODEL)
sync = torch.cuda.synchronize

rgb, _ = denoise.load(src)
denoise.run(model, rgb[:512, :512].copy(), 1.0); sync()  # warm-up: CUDA init + cudnn autotune, not counted
shutil.copy(src, out / f"{src.stem}_original{src.suffix}")

rows = []
for pct in range(100, -1, -10):
    sync(); t = time.perf_counter()
    dst, _, _ = denoise.process(model, src, out, pct / 100)  # real end-to-end: load + denoise + save
    sync(); dt = time.perf_counter() - t
    final = out / f"{src.stem}_odsumeni_{pct:03d}.jpg"; dst.replace(final)
    rows.append((pct, dt))

# real 24 MP timing: tile the photo up to 6000x4000 (a6400 size)
big = np.tile(rgb, (3, 3, 1))[:4000, :6000]; mp = big.shape[0] * big.shape[1] / 1e6
big_t = []
for _ in range(2):
    sync(); t = time.perf_counter(); denoise.run(model, big, 1.0); sync(); big_t.append(time.perf_counter() - t)

h, w = rgb.shape[:2]
L = [f"# Denoise benchmark: {src.name}", "", f"GPU: {torch.cuda.get_device_name(0)}, model: {Path(sys.argv[3]).name if len(sys.argv) > 3 else 'scunet_color_real_psnr'}", "",
     f"Photo: {w}x{h} px ({w*h/1e6:.1f} MP). Time = load + denoise + save JPG q95.", "", "| odsumeni | cas [s] |", "|---|---|"]
L += [f"| {p} % | {t:.2f} |" for p, t in rows]
L += ["", f"Real a6400 size {big.shape[1]}x{big.shape[0]} ({mp:.0f} MP), denoise only: " + ", ".join(f"{x:.1f} s" for x in big_t),
      f"400 photos at 24 MP: about {big_t[-1]*400/60:.0f} min (denoise only, plus load/save)."]
(out / "timings.md").write_text("\n".join(L) + "\n", encoding="utf-8"); print("\n".join(L))
