# AI Photo Denoise

**English** · [Čeština](README.cs.md)

Local AI photo denoising for Linux, Windows and macOS (Apple Silicon), on your own GPU. Drop in photos or whole folders, the app runs them through a model and saves the results in a new folder with the same structure. Nothing is sent to the internet.

The interface is in English, French, Czech, Russian and Ukrainian. The app asks for the language on first start; you can change it later in the settings.

![Main window: before/after comparison, photo queue below, settings panel on the right](docs/screenshot-main.png)

<sub>Screenshots: a synthetic test chart with simulated noise (ISO 12800); regenerate them with `tools/screenshots.py`.</sub>

## Features

- **JPG, PNG, HEIC, WebP, AVIF, TIFF and RAW** from all common cameras (Sony ARW, Nikon NEF, Canon CR2/CR3, Fujifilm RAF, Olympus ORF, Panasonic RW2, Pentax PEF, DNG and more, anything LibRaw reads). Every file keeps its name, extension and format, with its EXIF and colour profile; RAW, which can't be written back, becomes a 16-bit TIFF.
- **Batches of hundreds of photos**: whole folders including subfolders, a queue with a time estimate, stop and continue at any time. Every run gets its own folder with the same structure as the source, so originals are never touched:

  ```
  Trip/                      Pictures/denoised/batch 2026-12-12 23-15/
  ├── day1/photo1.JPG   →    ├── day1/photo1.JPG
  ├── day2/photo2.ARW        ├── day2/photo2.tif
  └── photo3.JPG             └── photo3.JPG
  ```

  When the queue is done, *Open folder* shows the result in your file manager.
- **Before/after comparison** with a slider, and a full-screen viewer that zooms down to single pixels.
- **Denoise strength** 0–100 %: below 100 % some of the original grain comes back so the photo does not look plastic.
- **Three modes**: *Fast* (SCUNet), *Balanced* (SCUNet and Nagi averaged, measured best) and *Best quality* (also averages 4 flipped copies of the photo). Without the Nagi weights you get Fast and Best quality.
- **Model picker** with a note on what each model is good at. Add more models by dropping a file into `models/`.
- **Precision and tile size** with a time and GPU-memory estimate right in the app. When memory runs out, the app shrinks the tile by itself.
- Light and dark mode, native window (GTK4 + WebKitGTK) launched from the desktop.

| | |
|---|---|
| ![Full-screen comparison with zoom](docs/screenshot-viewer.png) | ![Light mode, panel on the left](docs/screenshot-light.png) |

## Speed

One 24 MP photo (Sony a6400 size), RTX 3080 10 GB, a batch through the app including loading and saving. JPG with 2048 px tiles, RAW/TIFF with 1024 px:

| Mode | JPG (fp16) | RAW/TIFF (fp32) | 400 JPG photos |
|---|---|---|---|
| Fast (SCUNet) | 3.8 s | ~9 s | ~25 min |
| Balanced (SCUNet + Nagi) | 5.6 s | ~19 s | ~38 min |
| Best quality | ~19 s | ~75 s | ~2 h |

RAW also needs developing (rawpy), which is not in the table. What made it fast:
- `torch.compile` (SCUNet 5.9 → 3.6 s, Nagi on the GPU 7.5 → 2 s).
- All tiles have the same size, so the compiled model only ever sees one shape.
- Two photos are processed at once: one is loaded and saved while the GPU works on the other.

A GPU with 6 GB of memory handles smaller tiles (768–1024 px), only a little slower. If memory runs out, the app shrinks the tile by itself.

## Quality

How much of the noise is gone compared with the noisy photo; in brackets PSNR in dB (higher = closer to the clean photo). Measured through the same code path as the app (`tools/kvalita.py`):

| | PolyU (100 crops) | Nam (25 crops) | a6400, ISO 16000 |
|---|---|---|---|
| no denoising | 0 % (35.97) | 0 % (37.06) | 0 % (27.71) |
| SCUNet | 21 % (38.03) | 47 % (42.50) | 42 % (32.50) |
| Nagi | 36 % (39.81) | 30 % (40.20) | 26 % (30.33) |
| **SCUNet + Nagi (70/30)** | **31 % (39.19)** | **51 % (43.19)** | **46 % (33.00)** |

- **PolyU** and **Nam** are noisy/clean photo pairs from real cameras. Nagi was trained on PolyU, which is why it scores best there.
- **a6400 ISO 16000** is two shots from a tripod. There is no clean photo; the error is estimated from the difference of the two noises (Noise2Noise).
- Averaging two different models cancels part of each one's errors.
- Averaging flipped copies (Best quality mode) adds only ~0.05 dB. fp32 over fp16 adds nothing measurable.

### All models tested

15 models on the same data (December 2026). Time = one 24 MP photo on an RTX 3080 without `torch.compile`; the app compiles the model and is up to 4× faster.

| Model | PolyU | Nam | a6400, ISO 16000 | Time |
|---|---|---|---|---|
| **SCUNet + Nagi (70/30)** | **31 % (39.19)** | **51 % (43.19)** | **46 % (33.00)** | 22 s |
| SCUNet | 21 % (38.03) | 47 % (42.50) | 42 % (32.50) | 6 s |
| SCUNet GAN | 12 % (37.09) | 32 % (40.38) | 41 % (32.27) | 6 s |
| MIRNet v2 | 15 % (37.39) | 25 % (39.57) | 34 % (31.34) | 35 s |
| NAFNet-32 (SIDD) | 13 % (37.13) | 28 % (39.88) | 33 % (31.15) | 4 s |
| Uformer-16 (SIDD) | 17 % (37.61) | 31 % (40.29) | 27 % (30.47) | 4 s |
| MPRNet (SIDD) | 16 % (37.47) | 27 % (39.76) | 27 % (30.47) | 21 s |
| Nagi | 36 % (39.81) | 30 % (40.20) | 26 % (30.33) | 15 s |
| Uformer-B (SIDD) | 16 % (37.44) | 27 % (39.77) | 25 % (30.18) | 9 s |
| Restormer | 17 % (37.63) | 32 % (40.43) | 22 % (29.86) | 28 s |
| RealPLKSR DeNoise | worse (29.78) | worse (30.22) | 27 % (30.39) | 21 s |
| NIND UtNet | 0 % (36.01) | 13 % (38.28) | 2 % (27.91) | 2 s |
| PromptIR | worse (29.96) | worse (31.27) | worse (27.24) | 24 s |
| NAFNet-64 (SIDD) | 1 % (36.04) | 21 % (39.09) | breaks in fp16 | 9 s |
| DRUNet | 5 % (36.39) | 10 % (37.98) | — | — |
| RAM | 7 % (36.61) | 14 % (38.34) | — | — |

- None of them beats SCUNet + Nagi. Models trained on phone noise (SIDD: NAFNet, Uformer, MPRNet) or on synthetic noise (DRUNet, RAM, PromptIR) do worse on camera photos; PromptIR and RealPLKSR even score below the untouched photo.
- A third model in the blend (Uformer, MPRNet, NAFNet, SCUNet GAN, NIND) adds at most 0.15 dB (about 1 %), not worth the extra time.
- SCUNet + NAFNet-32 would be the best pair on the a6400 photo (48 %), but NAFNet overflows in fp16: the 64-wide version wipes out whole areas of the photo. So it is not used.
- DRUNet and RAM need the noise level as an input; it was estimated from each photo and tuned for the best score.

## Installation

| | GPU | Notes |
|---|---|---|
| **Linux** (Arch, CachyOS, Ubuntu, Debian, Fedora, openSUSE, …) | NVIDIA GeForce RTX 20 series or newer, driver 580+ | tested on CachyOS + RTX 3080 |
| **Windows 10/11** | the same | experimental, not tested yet |
| **macOS 12.3+** | Apple Silicon (M1 or newer) | experimental, not tested yet; slower than NVIDIA, no Intel Macs |

At least 4 GB of GPU memory. Without a usable GPU the app still runs on the CPU, but takes minutes per photo; it says so in the settings.

### Download

| | File | How to start |
|---|---|---|
| **Linux** | [AppImage](https://github.com/Deb-git15/photo-denoise/releases/latest/download/AI-Photo-Denoise-linux-x86_64.AppImage) | Make it executable (`chmod +x`), double-click. It copies itself to `~/.local/share/ai-photo-denoise` and adds a menu entry. |
| **Windows** | [ZIP](https://github.com/Deb-git15/photo-denoise/releases/latest/download/AI-Photo-Denoise-windows-x64.zip) | Extract the whole folder, double-click *AI Photo Denoise*. SmartScreen may warn: More info, Run anyway. |
| **macOS** | [ZIP](https://github.com/Deb-git15/photo-denoise/releases/latest/download/AI-Photo-Denoise-macos-arm64.zip) | Extract, open. The app is not signed: allow it once in System Settings, Privacy & Security. |

SCUNet and uv are inside. The first start downloads Python and the GPU libraries once: a few minutes, several GB, about 15 GB of free disk space. The Nagi weights are not included because of their licence, so you get *Fast* and *Best quality*; see [Nagi](#nagi-denoise-optional) for *Balanced*. Checksums are in `SHA256SUMS.txt` in the release. `tools/release.py` builds these files.

The steps below install from the source instead.

### Linux

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) (it downloads Python and the libraries itself; the first run takes a few minutes) and, for the native window, GTK4 + WebKitGTK 6 and PyGObject. Without them the app opens in your browser.

| Distribution | Window packages (optional) |
|---|---|
| Arch / CachyOS / Manjaro | `sudo pacman -S webkitgtk-6.0 python-gobject zenity` |
| Ubuntu 24.04+ / Debian 13+ | `sudo apt install gir1.2-webkit-6.0 python3-gi zenity` |
| Fedora | `sudo dnf install webkitgtk6.0 python3-gobject zenity` |

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/Deb-git15/photo-denoise.git
cd photo-denoise
./install.sh
```

`install.sh` downloads the SCUNet model (72 MB) into `models/` and adds Denoise to the application menu and the desktop. Check your NVIDIA driver with `nvidia-smi`: it must show version 580 or newer (CUDA 13).

### macOS (experimental, not tested yet)

Apple Silicon (M1 or newer), macOS 12.3 or newer:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
git clone https://github.com/Deb-git15/photo-denoise.git
cd photo-denoise
./install.sh
```

`install.sh` puts `AI Photo Denoise.app` into `~/Applications`. It opens the app in your browser; a small window with *Stop* quits it. The GPU is used through Metal (MPS), without `torch.compile`, so it is slower than on NVIDIA.

### Windows (experimental, not tested yet)

You need Windows 10/11, an NVIDIA GPU with a current driver (CUDA 13), [Git](https://git-scm.com/download/win) and [uv](https://docs.astral.sh/uv/getting-started/installation/):

```powershell
powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"
git clone https://github.com/Deb-git15/photo-denoise.git
cd photo-denoise
powershell -ExecutionPolicy Bypass -File install.ps1
```

`install.ps1` downloads the model and puts an AI Photo Denoise shortcut on the desktop. The shortcut runs `AI Photo Denoise.bat`, which opens the app in your browser; closing its console window stops the app. On Windows torch comes from the PyTorch CUDA index and `torch.compile` uses [triton-windows](https://github.com/woct0rdho/triton-windows). If compiling fails, the app keeps working without it, about 40 % slower.

For the command line on Windows, use the same options as `AI Photo Denoise.bat`, otherwise uv installs the CPU-only torch:

```powershell
uv run --python 3.12 --index https://download.pytorch.org/whl/cu132 --with "triton-windows>=3.9,<3.10" denoise.py C:\Photos\evening -o C:\Photos\evening-dn
```

## Running

- **From the menu / desktop**: the AI Photo Denoise icon.
- **In a browser**: `uv run gui.py` (opens http://127.0.0.1:8765; if another program holds that port, the next free one up to 8774, or set `DENOISE_PORT`).
- **From the command line**, without a window:

```bash
uv run denoise.py ~/Pictures/evening -o ~/Pictures/denoised --mix 0.9
```

  The results go to `~/Pictures/denoised/batch <date time>/` with the same subfolders as `evening/`. Options: `--preset fast|balanced|best` (any mode from `models.json`), `--model models/…` (also `a.pth+b.pt` = blend), `--tta 1|2|4`, `--mix 0..1` (strength), `--prec auto|fp16|fp32`, `--tile 1536`, `--quality 95`.

The server listens on `127.0.0.1` only and accepts requests only from its own page.

## Settings

The side panel, top to bottom:

| Option | What it does |
|---|---|
| Mode | *Fast*, *Balanced* or *Best quality* pick the model and flip averaging for you. *Custom*: you choose the model and precision. |
| Denoise strength | Mixes the result with the original. Time does not depend on it. |
| Model | See below. |
| Precision | *Automatic*: JPG in fp16 (the difference to fp32 is under 0.2 levels of 255, invisible in JPG), RAW and TIFF in fp32 because they get edited further and shadows get pushed. |
| Tile size | The photo is processed in pieces so it fits in GPU memory. Larger = faster, but more VRAM. Below it: how much graphics memory it needs, out of what your card has. |

**Settings** (gear at the bottom of the panel): language (English, Français, Čeština, Русский, Українська), the output folder (*Choose…* opens the system folder dialog) and the log. Next to it, the panel moves left or right and the app switches between dark and light. The first start asks for the language and the panel side.

## When something goes wrong

Settings shows the log file and which system the app runs on; **Show** opens its folder. Send that file with a bug report: it holds the system, GPU, errors and file names, no photos.

| System | Log |
|---|---|
| Linux | `~/.cache/denoise/denoise.log` |
| macOS | `~/Library/Logs/Denoise/denoise.log` |
| Windows | `%LOCALAPPDATA%\Denoise\denoise.log` |

## Models

| Model | Good for | Weights licence |
|---|---|---|
| **SCUNet** (`scunet_color_real_psnr.pth`) | Default. Reliable, faithful, invents nothing, fast. Trained on realistic noise. | Apache-2.0 ([cszn/SCUNet](https://github.com/cszn/SCUNet), file from [cszn/KAIR](https://github.com/cszn/KAIR/releases), MIT) |
| **Nagi Denoise V2-L** (optional) | Trained on real camera noise, keeps more detail in textures. Slower. | **CC BY-NC 4.0, non-commercial only** |

### Nagi Denoise (optional)

The [nagi_denoise](https://github.com/uniuyuni/nagi_denoise) library code is Apache-2.0 and the app can use it. **The model weights are not included**: they are licensed CC BY-NC 4.0 (non-commercial use only) because they were also trained on the non-commercial PolyU dataset. If you want them, download them yourself:

```bash
curl -L -o models/nagi_v2_l_ft2_final.pt \
  https://huggingface.co/uniuyuni/nagi_denoise/resolve/2a13afef7de960c4b38b3a9d70e25a7396ef3429/nagi_v2_l_ft2_final.pt
```

By downloading you accept the [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms: do not use the model or its results commercially. Author: uniuyuni.

## For professionals: models, modes and tuning

Everything the app offers is set in one file, [`models.json`](models.json); no code changes needed. Restart the app after editing.

```json
{
  "presets": [
    {"id": "fast", "model": "scunet_color_real_psnr.pth", "tta": 1,
     "title": {"en": "Fast", "cs": "Rychlý"}, "note": {"en": "SCUNet only."}},
    {"id": "best", "model": "scunet_color_real_psnr.pth+nagi_v2_l_ft2_final.pt", "fallback": "scunet_color_real_psnr.pth", "tta": 4}
  ],
  "models": {
    "scunet_color_real_psnr.pth+nagi_v2_l_ft2_final.pt": {"weight": 0.7, "title": "SCUNet + Nagi"},
    "NAFNet-SIDD-width64.pth": {"title": "NAFNet", "note": {"en": "Trained on phone noise (SIDD)."}}
  }
}
```

- **presets** are the modes in the *Mode* menu and for `--preset`, in this order. `tta` = 1, 2 or 4 flipped copies averaged. A mode whose model files are missing uses `fallback`, or is hidden.
- **models** add a title and a note to a file in `models/` (text as one string, or per language: `en`, `fr`, `cs`, `ru`, `uk`; English is the fallback). A name `a+b` is a **blend** of two files; `weight` is the share of `a` (0–1, default 0.7).
- Environment variables: `DENOISE_COMPILE=0` turns off `torch.compile`, `TORCHINDUCTOR_CACHE_DIR` moves the compiled-kernel cache (default `~/.cache/denoise/inductor`).

### Adding another model

1. Put the **weights file** (`.pth`, `.pt` or `.safetensors`) into `models/`. It shows up in the picker after restarting the app; an entry in `models.json` is optional.
2. Any model that [spandrel](https://github.com/chaiNNer-org/spandrel#model-architecture-support) can load and that takes **a colour sRGB 0–1 photo and returns one of the same size** works: e.g. SCUNet, NAFNet, KBNet, Uformer, SwinIR (the list depends on the spandrel version). Beware of models trained only on synthetic (Gaussian) noise: they tend to do worse on camera photos.
3. To make it a mode, add it to `presets` in `models.json`.

4. A **model with a different input** (linear light, a noise-level map, its own library) needs a wrapper. Use the `Nagi` class in [`denoise.py`](denoise.py) as the template:
   - `infer(x, half, tile)` gets a 1×3×H×W tensor (sRGB 0–1, on the CPU) and returns the same.
   - Optional `finish(y)` gets the result as a `numpy` H×W×3 array and runs on the CPU outside the GPU lock.

   Then hook the wrapper into `load_model()` by file name.
5. **Measure quality**: `uv run tools/kvalita.py --pairs folder/ MODEL…` (pairs `*_real`/`*_mean` or `*_noise`/`*_gt`), or `--n2n A.JPG B.JPG MODEL…` for two tripod shots. **Measure speed**: `uv run tools/compare.py results photo1.jpg photo2.jpg` runs the photos through every model in `models/` and writes the times to `results/log.txt`. `uv run tools/dlazdice.py MODEL 1536 photo.jpg ref/` measures time and VRAM for one tile size. The estimates in the settings live in the `EST` table in [`index.html`](index.html).

## Layout

| File | |
|---|---|
| `denoise.py` | Core: loading photos and RAW, tiles, models, saving. Also works on its own from the command line. |
| `gui.py` | Local server (Python standard library only). |
| `index.html` | The whole user interface including translations, no dependencies. |
| `models.json` | Models, blends and modes with their texts in 5 languages. |
| `window.py`, `denoise-app.sh` | Native window (Linux) and launcher (Linux, macOS). |
| `install.sh` | Model download, menu entry (Linux) or `AI Photo Denoise.app` (macOS). |
| `install.ps1`, `AI Photo Denoise.bat` | The same for Windows. |
| `test_denoise.py` | Self-test without a GPU: `uv run test_denoise.py`. |
| `tools/` | Measurements (speed by strength, model comparison, tiles, noise; output in Czech) and `screenshots.py`, which renders the images in `docs/`. |

## Limitations

- The first time, the model is compiled (`torch.compile`) for each tile size and precision, which takes 2–10 minutes. After that it is cached in `~/.cache/denoise/inductor` and start-up takes only ~15 s. To disable: `DENOISE_COMPILE=0`, processing is then about 40 % slower.
- NVIDIA needs a GeForce RTX 20 series or newer (CUDA 13 dropped older cards). On a Mac only Apple Silicon is supported. On a CPU one photo takes minutes.
- RAW is developed simply (camera white balance, no auto brightening), so the result tends to be darker. No EXIF is written into the 16-bit TIFF.
- Windows and macOS support is new and untested.

## Licence

Code: [MIT](LICENSE). Model weights are not part of the repository and have their own licences (see [Models](#models)). Libraries: PyTorch (BSD), spandrel (MIT), rawpy (MIT), tifffile (BSD), Pillow (MIT-CMU), nagi_denoise (Apache-2.0).
