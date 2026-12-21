"""Builds the downloads for a GitHub release into dist/ (on Linux). Usage: python3 tools/release.py VERSION
AppImage for Linux, ZIPs for Windows and macOS: the app, uv and the SCUNet weights. Never the Nagi weights (CC BY-NC)."""
import hashlib, io, json, os, plistlib, shutil, subprocess, sys, tarfile, urllib.request, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST, WORK = ROOT / "dist", ROOT / "dist" / "work"
FILES = ["gui.py", "denoise.py", "index.html", "models.json", "window.py", "denoise.svg", "LICENSE", "README.md", "packaging/THIRD-PARTY.txt"]
UNIX, WIN = ["denoise-app.sh", "install.sh"], ["AI Photo Denoise.bat"]
MODEL = "scunet_color_real_psnr.pth"
MODEL_SHA = "fa78899ba2caec9d235a900e91d96c689da71c42029230c2028b00f09f809c2e"
UV = "0.14.0"
NAME = "AI Photo Denoise"

def get(repo, tag, name):
    """A release file, checked against the SHA-256 GitHub lists for it."""
    f = WORK / "dl" / f"{tag}-{name}"
    if not f.exists():
        f.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"https://api.github.com/repos/{repo}/releases/tags/{tag}") as r:
            a = next(a for a in json.load(r)["assets"] if a["name"] == name)
        with urllib.request.urlopen(a["browser_download_url"]) as r: data = r.read()
        if "sha256:" + hashlib.sha256(data).hexdigest() != a["digest"]: raise SystemExit(f"checksum mismatch: {name}")
        f.write_bytes(data)
    return f

def uv(target, exe="uv"):
    win = exe.endswith(".exe")
    data = io.BytesIO(get("astral-sh/uv", UV, f"uv-{target}" + (".zip" if win else ".tar.gz")).read_bytes())
    return zipfile.ZipFile(data).read(exe) if win else tarfile.open(fileobj=data).extractfile(f"uv-{target}/{exe}").read()

def app(dst, extra, exe, data, version):
    """The app folder shared by all packages."""
    shutil.rmtree(dst, True); (dst / "models").mkdir(parents=True)
    for f in FILES + extra: shutil.copy(ROOT / f, dst / Path(f).name)
    model = (ROOT / "models" / MODEL).read_bytes()
    if hashlib.sha256(model).hexdigest() != MODEL_SHA: raise SystemExit("unexpected SCUNet weights")
    (dst / "models" / MODEL).write_bytes(model)
    (dst / "VERSION").write_text(version + "\n")
    (dst / exe).write_bytes(data); (dst / exe).chmod(0o755)
    for f in dst.glob("*.sh"): f.chmod(0o755)
    for f in dst.glob("*.bat"): f.write_bytes(f.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))  # cmd.exe needs CRLF

def zipdir(folder, out):
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(p for p in folder.rglob("*") if p.is_file()):
            z.write(f, f.relative_to(folder.parent))  # built on Linux: keeps the executable bit for the Mac

def linux(version):
    d = WORK / "AppDir"; shutil.rmtree(d, True)
    app(d / "app", UNIX, "uv", uv("x86_64-unknown-linux-gnu"), version)
    shutil.copy(ROOT / "packaging/start.sh", d / "AppRun"); (d / "AppRun").chmod(0o755)
    shutil.copy(ROOT / "denoise.svg", d / "denoise.svg")
    (d / "local.denoise.Denoise.desktop").write_text(f"[Desktop Entry]\nType=Application\nName={NAME}\nComment=AI photo denoising\n"
        "Exec=AppRun\nIcon=denoise\nCategories=Graphics;Photography;\nStartupWMClass=local.denoise.Denoise\n")
    tool = get("AppImage/appimagetool", "continuous", "appimagetool-x86_64.AppImage"); tool.chmod(0o755)
    runtime = get("AppImage/type2-runtime", "continuous", "runtime-x86_64")
    out = DIST / "AI-Photo-Denoise-linux-x86_64.AppImage"
    subprocess.run([tool, "--appimage-extract-and-run", "--no-appstream", "--runtime-file", runtime, d, out], check=True, env={**os.environ, "ARCH": "x86_64"})
    out.chmod(0o755)

def windows(version):
    d = WORK / "win" / NAME
    app(d, WIN, "uv.exe", uv("x86_64-pc-windows-msvc", "uv.exe"), version)
    zipdir(d, DIST / "AI-Photo-Denoise-windows-x64.zip")

def mac(version):
    d = WORK / "mac" / f"{NAME}.app"; shutil.rmtree(d, True)
    app(d / "Contents/Resources/app", UNIX, "uv", uv("aarch64-apple-darwin"), version)
    (d / "Contents/MacOS").mkdir()
    shutil.copy(ROOT / "packaging/start.sh", d / "Contents/MacOS/start"); (d / "Contents/MacOS/start").chmod(0o755)
    (d / "Contents/Info.plist").write_bytes(plistlib.dumps({
        "CFBundleName": NAME, "CFBundleIdentifier": "local.denoise.Denoise", "CFBundleExecutable": "start", "CFBundlePackageType": "APPL",
        "CFBundleShortVersionString": version, "LSMinimumSystemVersion": "12.3"}))
    zipdir(d, DIST / "AI-Photo-Denoise-macos-arm64.zip")

if __name__ == "__main__":
    if len(sys.argv) != 2: raise SystemExit(__doc__)
    for build in (linux, windows, mac): build(sys.argv[1])
    out = sorted(DIST.glob("AI-Photo-Denoise-*"))
    (DIST / "SHA256SUMS.txt").write_text("".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in out))
    for p in out: print(f"{p.stat().st_size / 1e6:.0f} MB  {p.name}")
