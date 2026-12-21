# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch", "spandrel", "rawpy", "pillow", "pillow-heif", "numpy", "tifffile", "nagi-denoise @ https://github.com/uniuyuni/nagi_denoise/archive/4f958276ca2c43ba95f87b4b702069f16341f570.zip"]
# ///
"""Every photo through every model (full strength), timed. Usage: uv run compare.py OUT_DIR PHOTO [PHOTO ...]
Writes OUT_DIR/<model>/<photo>_dn.jpg and OUT_DIR/log.txt."""
import sys, time
from datetime import datetime
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # tools/ -> project root
import denoise
WEIGHTS = denoise.weights()

out, photos = Path(sys.argv[1]), [Path(p) for p in sys.argv[2:]]
lines = [f"Porovnání modelů  {datetime.now():%Y-%m-%d %H:%M}  GPU: {torch.cuda.get_device_name()}", ""]
for w in WEIGHTS:
    name = w.stem
    t = time.perf_counter(); model = denoise.load_model(w); load = time.perf_counter() - t
    denoise.run(model, denoise.load(photos[0])[0][:256, :256], 1.0)  # warm-up: first CUDA call is slow, don't count it
    lines += [f"== {name} ({w.name})  načtení {load:.1f} s"]
    d = out / w.stem; d.mkdir(parents=True, exist_ok=True)
    total = mps = 0.0
    for p in photos:
        t = time.perf_counter()  # whole photo: read + model + save, like in the app
        dst, rgb, _ = denoise.process(model, p, d)
        torch.cuda.synchronize(); dt = time.perf_counter() - t
        mp = rgb.shape[0] * rgb.shape[1] / 1e6; total += dt; mps += mp
        lines += [f"  {p.name:20} {rgb.shape[1]}x{rgb.shape[0]} ({mp:.1f} MP)  {dt:6.2f} s  ({dt / mp:.2f} s/MP)  -> {dst.name}"]
        print(lines[-1], flush=True)
    s_mp = total / mps
    lines += [f"  celkem {total:.1f} s  |  odhad 24 MP: {s_mp * 24:.0f} s/fotka, 400 fotek: {s_mp * 24 * 400 / 60:.0f} min", ""]
    del model; torch.cuda.empty_cache()
(out / "log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
