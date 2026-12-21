# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch", "spandrel", "rawpy", "pillow", "pillow-heif", "numpy", "tifffile", "nagi-denoise @ https://github.com/uniuyuni/nagi_denoise/archive/4f958276ca2c43ba95f87b4b702069f16341f570.zip"]
# ///
"""Denoise quality on real camera noise, through the app's own pipeline (tiles, fp16, compile), as PSNR in dB:
higher = closer to the clean photo. Scores the 8-bit result, like a saved JPG.
  uv run tools/kvalita.py --pairs DIR MODEL...   noisy/clean pairs: *_real + *_mean (PolyU), *_noise + *_gt (Nam)
  uv run tools/kvalita.py --n2n A B MODEL...     two tripod shots of one scene, same settings: no clean photo needed.
      Noise2Noise estimate: the noise in B is independent of A, so MSE(f(A), B) - MSE(A, B)/2 = MSE(f(A), clean).
MODEL = file in models/ or a+b (blend), optionally :tta4 and/or :fp32, e.g. scunet_color_real_psnr.pth:tta4"""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # tools/ -> project root
import denoise

a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
a.add_argument("models", nargs="+")
g = a.add_mutually_exclusive_group(required=True)
g.add_argument("--pairs", metavar="DIR")
g.add_argument("--n2n", nargs=2, metavar=("A", "B"))
a = a.parse_args()

def psnr(mse): return 10 * np.log10(1 / mse)
def q8(y): return np.round(np.clip(y, 0, 1) * 255) / 255

if a.pairs:
    d = Path(a.pairs)
    names = [(n, n.with_name(n.name.replace(s, c))) for s, c in (("_real.", "_mean."), ("_noise.", "_gt.")) for n in sorted(d.glob(f"*{s}*"))]
    data = [(denoise.load(n)[0], denoise.load(c)[0]) for n, c in names]
    if not data: sys.exit(f"no *_real/*_mean or *_noise/*_gt pairs in {d}")
    def score(f): return np.mean([psnr(np.mean((q8(f(n)) - c) ** 2)) for n, c in data])
else:
    A, B = (denoise.load(p)[0] for p in a.n2n)
    c = np.s_[64:-64, 64:-64]  # edges: tripod drift, tile padding
    noise = np.mean((A[c] - B[c]) ** 2) / 2  # noise power of one shot
    def score(f): return psnr(np.mean([np.mean((q8(f(x))[c] - y[c]) ** 2) - noise for x, y in ((A, B), (B, A))]))
    data = [A]

print(f"{'bez odšumění':50} {score(lambda x: x):6.2f} dB  ({len(data)} fotek)", flush=True)
for spec in a.models:
    name, *opts = spec.split(":")
    model = denoise.load_model(denoise.MODELS / name)
    tta = 4 if "tta4" in opts else 2 if "tta2" in opts else 1
    print(f"{spec:50} {score(lambda x: denoise.run(model, x, 1.0, 'fp32' not in opts, tta=tta)):6.2f} dB", flush=True)
    del model
