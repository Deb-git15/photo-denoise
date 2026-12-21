# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch", "spandrel", "rawpy", "pillow", "pillow-heif", "numpy", "tifffile", "nagi-denoise @ https://github.com/uniuyuni/nagi_denoise/archive/4f958276ca2c43ba95f87b4b702069f16341f570.zip"]
# ///
"""Self-check of file handling (no GPU needed: uses an identity "model"). Run: uv run test_denoise.py"""
import tempfile
from pathlib import Path
import numpy as np, tifffile, torch
from PIL import Image, ImageCms
import denoise

import contextlib
real_autocast = torch.autocast
torch.autocast = lambda *a, **k: contextlib.nullcontext()  # CPU-only run
class Ident:  # stands in for a network: returns its input (no GPU needed)
    def infer(self, x, half, tile): return x.clone()
ID = Ident()

with tempfile.TemporaryDirectory() as d:
    d = Path(d)
    # portrait JPG: pixels stored landscape + EXIF Orientation=6, plus an ICC profile
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (40, 60, 3), dtype=np.uint8))
    exif = Image.Exif(); exif[0x0112] = 6; exif[0x010F] = "SONY"
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    img.save(d / "p.jpg", exif=exif.tobytes(), icc_profile=icc, quality=95)

    o = d / "out"; o.mkdir()
    dst, before, after = denoise.process(ID, d / "p.jpg", o)
    assert dst == o / "p.jpg", dst                            # same name as the original
    assert before.shape == (60, 40, 3), before.shape          # rotation baked in -> previews upright
    out = Image.open(dst)
    assert out.size == (40, 60), out.size
    assert out.getexif().get(0x0112, 1) == 1                  # tag removed -> viewers don't rotate twice
    assert out.getexif().get(0x010F) == "SONY"                # rest of EXIF kept
    assert out.info.get("icc_profile") == icc                 # colour profile kept

    # every other photo format comes back as itself, same extension, EXIF and colour profile kept
    for ext, fmt in ((".png", "PNG"), (".webp", "WEBP"), (".heic", "HEIF"), (".avif", "AVIF"), (".JPEG", "JPEG")):
        src = d / f"f{ext}"; img.save(src, denoise.SAVE[ext.lower()], exif=exif.tobytes(), icc_profile=icc)
        res = denoise.process(ID, src, o)[0]
        assert res == o / src.name, res
        with Image.open(res) as r:
            assert r.format == fmt and r.size == (40, 60), (ext, r.format, r.size)  # rotation baked in here too
            assert ext == ".png" or r.getexif().get(0x010F) == "SONY", ext
            assert r.info.get("icc_profile") == icc, ext
    window = (Path(denoise.__file__).parent / "window.py").read_text()  # its file filter must match (it can't import torch)
    assert set(__import__("re").findall(r'"(\.[0-9a-z]+)"', window.split("EXT =")[1].split("}")[0])) == denoise.RAW | denoise.IMG

    # never overwrite, also when 2 photos with the same name are saved at once (name is reserved up front)
    dst2 = denoise.process(ID, d / "p.jpg", o)[0]
    assert dst2.name == "p_2.jpg" and dst.exists(), dst2
    assert denoise.free_name(d, "q", ".jpg") != denoise.free_name(d, "q", ".jpg")
    assert denoise.run(None, before, float("nan")) is before
    img.save(d / "C.JPG", quality=95); Image.new("RGB", (8, 8)).save(d / "n.png")
    assert denoise.process(ID, d / "C.JPG", o)[0].name == "C.JPG"                       # extension case kept
    pn = denoise.process(ID, d / "n.png", o)[0]; assert pn.name == "n.png" and Image.open(pn).format == "PNG"

    # folder structure mirrored as is, inside one batch folder per run, never escaping the output folder
    assert denoise.subdir(d, "Výlet/den1") == d / "Výlet" / "den1"
    assert denoise.subdir(d, "") == d and denoise.subdir(d, "/a/./b/") == d / "a" / "b"
    import datetime
    assert denoise.batch_dir(d, datetime.datetime(2026, 12, 12, 23, 5)) == d / "batch 2026-12-12 23-05"
    assert denoise.batch_dir(d, "batch 2026-12-12 23-05") == d / "batch 2026-12-12 23-05"
    for bad in ("../x", "batch 2026-12-12 23:05", "batch x"):
        try: denoise.batch_dir(d, bad); raise AssertionError(bad)
        except ValueError: pass
    for bad in ("../x", "a/../../x"):
        try: denoise.subdir(d, bad); raise AssertionError(bad)
        except ValueError: pass

    # 16-bit TIFF in -> 16-bit TIFF out; float and gray TIFF load
    a16 = (np.linspace(0, 65535, 30 * 20 * 3).reshape(30, 20, 3)).astype(np.uint16)
    tifffile.imwrite(d / "t.tif", a16, photometric="rgb")
    dt = denoise.process(ID, d / "t.tif", d)[0]
    b = tifffile.imread(dt)
    assert dt.suffix == ".tif" and b.dtype == np.uint16 and np.abs(b.astype(int) - a16).max() <= 1
    tifffile.imwrite(d / "f.tif", np.full((8, 8, 3), 0.5, np.float32))
    assert abs(denoise.load(d / "f.tif")[0].mean() - 0.5) < 1e-6
    tifffile.imwrite(d / "g.tif", np.full((8, 8), 255, np.uint8))
    assert denoise.load(d / "g.tif")[0].shape == (8, 8, 3)

    # mix outside 0..1 must not wrap uint8 (used to produce black/garbage pixels)
    r = denoise.run(ID, np.ones((4, 4, 3), np.float32), 1.7)
    assert r.max() <= 1.0 and denoise.run(None, before, -1) is before

    # precision: auto = fp16 for JPG, fp32 for RAW/TIFF; explicit choice wins
    seen, real_run = [], denoise.run
    denoise.run = lambda m, rgb, mix, half=True, tile=0, tta=1, gpu=None: seen.append(half) or rgb
    for f, prec in (("p.jpg", "auto"), ("t.tif", "auto"), ("p.jpg", "fp32"), ("t.tif", "fp16")):
        denoise.process(ID, d / f, d, prec=prec)
    assert seen == [True, False, False, True], seen
    denoise.run = real_run

    # out of VRAM: tile is halved and retried instead of failing the photo
    tiles = []
    class OOM:
        def infer(self, x, half, tile):
            tiles.append(tile)
            if tile > 500: raise torch.cuda.OutOfMemoryError("test")
            return x.clone()
    assert denoise.run(OOM(), before, 1.0, tile=1536) is not None and tiles == [1536, 768, 384], tiles

    # flip averaging undoes every flip (else the photo would come back mirrored); blend weights
    assert np.allclose(denoise.run(ID, before, 1.0, tta=4), before, atol=1e-6)
    class Zero:
        def infer(self, x, half, tile): return x * 0
    assert np.allclose(denoise.run(denoise.Blend(ID, Zero()), before, 1.0), 0.7 * before, atol=1e-6)

    # CPU post-processing (Nagi's chroma pass) runs after the GPU lock is released
    import threading
    lock = threading.Lock()
    class Post(Ident):
        def finish(self, y):
            assert not lock.locked(); return y
    denoise.run(Post(), before, 1.0, gpu=lock)

    # presets: the blend needs both weight files; without Nagi only SCUNet presets remain
    real = denoise.MODELS
    denoise.MODELS = d / "m"; denoise.MODELS.mkdir()
    (denoise.MODELS / denoise.DEFAULT_MODEL).touch()
    assert denoise.presets() == {"fast": (denoise.DEFAULT_MODEL, 1), "best": (denoise.DEFAULT_MODEL, 4)}, denoise.presets()
    (denoise.MODELS / denoise.NAGI).touch()
    assert denoise.choices()[0] == denoise.BLEND and denoise.presets()["balanced"] == (denoise.BLEND, 1)

    # models.json edited by hand: broken or odd files fall back or skip the bad entry, never crash the app
    real_cfg = denoise.CONFIG
    denoise.CONFIG = d / "models.json"
    shipped = {"fast": (denoise.DEFAULT_MODEL, 1), "balanced": (denoise.BLEND, 1), "best": (denoise.BLEND, 4)}
    for text in ("", "{", "[]", '{"presets": {}}', '{"models": []}'):
        denoise.CONFIG.write_text(text)
        assert denoise.presets() == shipped and denoise.choices()[0] == denoise.BLEND, (text, denoise.presets())
    denoise.CONFIG.unlink()
    assert denoise.presets() == shipped  # missing file: same modes as the shipped models.json
    denoise.CONFIG.write_text('{"presets": ["x", {"id": 5, "model": "%s"}, {"id": "a", "model": 7, "fallback": "%s"},'
                              ' {"id": "b", "model": "../%s"}, {"id": "c", "model": "%s", "tta": 3}],'
                              ' "models": {"%s": "x", "%s": {"weight": "0.5"}}}' % ((denoise.DEFAULT_MODEL,) * 4 + (denoise.BLEND,) * 2))
    assert denoise.presets() == {"a": (denoise.DEFAULT_MODEL, 1)}, denoise.presets()  # bad id, path, tta skipped
    try: denoise.load_model(denoise.MODELS / denoise.BLEND); raise AssertionError("weight as text accepted")
    except ValueError as e: assert "weight" in str(e)
    denoise.CONFIG = real_cfg
    denoise.MODELS = real

torch.autocast = real_autocast
print("ok")
