# /// script
# requires-python = ">=3.10,<3.14"
# dependencies = ["torch", "spandrel", "rawpy", "pillow", "pillow-heif", "numpy", "tifffile", "nagi-denoise @ https://github.com/uniuyuni/nagi_denoise/archive/4f958276ca2c43ba95f87b4b702069f16341f570.zip"]
# ///
"""Local GUI for denoise.py. Run: uv run gui.py   (opens http://127.0.0.1:8765)"""
import atexit, contextlib, json, os, shutil, signal, subprocess, sys, tempfile, threading, time, webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

if sys.platform != "win32":  # Windows has no expandable segments (torch only warns)
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # less fragmentation: big tiles fit more reliably
import numpy as np, torch
from PIL import Image

import denoise

HERE = Path(__file__).parent
PORT = int(os.environ.get("DENOISE_PORT", 8765))  # the launcher sets it when 8765 is taken by another program
HOSTS = set()  # filled once the port is bound: the Host/Origin the page may use
DEFAULT_OUT = str(Path.home() / "Pictures" / "denoised")
lock = threading.Lock()  # one image on the GPU at a time; reading/saving JPGs runs outside it (the page sends 2 photos at once)
model, model_name = None, None
CFG = denoise.config()  # models.json: titles and notes per language, blends, modes
NAMES = denoise.choices()
PRESETS = denoise.presets()

DONE = {}  # preview id -> output file, so /api/full needs no path from the page
LAST = {}  # "dir": batch folder of the latest photo, for /api/open (the page never sends a path to open)
# previews on disk (not /tmp: tmpfs = RAM on CachyOS), removed on exit
cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "denoise"
cache.mkdir(parents=True, exist_ok=True)
PREV = Path(tempfile.mkdtemp(prefix="previews-", dir=cache))
atexit.register(shutil.rmtree, PREV, True)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # the launcher stops us with SIGTERM; run atexit cleanup

def system_name():
    """'Linux (CachyOS)', 'Windows 11 (26100)', 'macOS 15.2': for the log header and the Settings sheet."""
    import platform
    if sys.platform == "win32":
        b = int(platform.version().split(".")[-1] or 0)
        return f"Windows {'11' if b >= 22000 else platform.release()} ({b})"
    if sys.platform == "darwin": return f"macOS {platform.mac_ver()[0]} ({platform.machine()})"
    try: return f"Linux ({platform.freedesktop_os_release().get('PRETTY_NAME', '?')})"
    except OSError: return "Linux"

# the log people can send when something breaks: same place on every start, per system convention
LOGDIR = (Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local")) / "Denoise" if sys.platform == "win32"
          else Path.home() / "Library" / "Logs" / "Denoise" if sys.platform == "darwin" else cache)
LOGDIR.mkdir(parents=True, exist_ok=True)
LOG = LOGDIR / "denoise.log"
with contextlib.suppress(OSError):  # Windows: another running copy holds it open, then just keep appending
    if LOG.exists() and LOG.stat().st_size > 2_000_000: LOG.replace(LOG.with_suffix(".old.log"))  # keep it small enough to e-mail
class Tee:
    """Console output also goes to the log (Windows has no launcher that could redirect it)."""
    def __init__(self, con, log): self.con, self.log = con, log
    def write(self, x):
        self.log.write(x); self.log.flush()
        if self.con:
            with contextlib.suppress(Exception): self.con.write(x); self.con.flush()  # a console that can't print a file name must not break the request
        return len(x)
    def flush(self): pass
    def __getattr__(self, a): return getattr(self.con or self.log, a)  # isatty, encoding, fileno... for libraries that ask
_log = open(LOG, "a", encoding="utf-8", errors="replace")
sys.stdout, sys.stderr = Tee(sys.__stdout__, _log), Tee(sys.__stderr__, _log)
print(f"\n=== Denoise {time.strftime('%Y-%m-%d %H:%M:%S')} | {system_name()} | Python {sys.version.split()[0]} | torch {torch.__version__} | "
      f"{denoise.DEV.type}{': ' + torch.cuda.get_device_name(0) + ', driver CUDA ' + str(torch.version.cuda) if denoise.DEV.type == 'cuda' else ''}", flush=True)

def reveal(path):
    """Show a file or folder in the system file manager."""
    if sys.platform == "win32": subprocess.Popen(["explorer", "/select,", str(path)] if path.is_file() else ["explorer", str(path)])
    elif sys.platform == "darwin": subprocess.Popen(["open", "-R", str(path)] if path.is_file() else ["open", str(path)])
    else: subprocess.Popen(["xdg-open", str(path.parent if path.is_file() else path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def save_preview(rgb, dst, maxside=None):
    im = Image.fromarray((np.clip(rgb, 0, 1) * 255 + .5).astype(np.uint8))
    if maxside: im.thumbnail((maxside, maxside))
    tmp = dst.with_suffix(".part")
    im.save(tmp, "JPEG", quality=90)
    tmp.replace(dst)  # atomic: the page never reads a half-written file

KEEP_FULL = 20  # full-size before/after kept for the newest photos: zooming opens at once; older ones are rebuilt on demand
FULL, full_lock, SAVING = [], threading.Lock(), set()  # SAVING: uids whose full-size previews are being written

def save_full(uid, before, after):
    """Full-size previews for the zoom view, written right after the photo (in the background) instead of on the first click."""
    try:
        save_preview(after, PREV / f"{uid}_a.jpg")
        save_preview(before, PREV / f"{uid}_b.jpg")  # written last: its existence means both are ready
    finally:
        SAVING.discard(uid)
    with full_lock:
        FULL.append(uid)
        while len(FULL) > KEEP_FULL:  # 2 x ~8 MB per photo: a 400-photo batch would fill the disk
            old = FULL.pop(0)
            for t in ("b", "a"): (PREV / f"{old}_{t}.jpg").unlink(missing_ok=True)

def get_model(name):
    """Load weights lazily; keep only one on the GPU."""
    global model, model_name
    if name != model_name:
        if name not in NAMES: raise ValueError(f"unknown model: {name}")
        model = None; denoise.empty_cache()
        model = denoise.load_model(denoise.MODELS / name)
        model_name = name
    return model

def warm_up():
    """Compile the default preset's models for the default tile now, not on the first photo (cached: ~15 s, first time ever minutes)."""
    name = PRESETS["balanced"][0] if "balanced" in PRESETS else next(iter(PRESETS.values()), (NAMES[0],))[0]
    t = time.perf_counter()
    with lock:
        try:
            m = get_model(name)
            if denoise.COMPILE:  # only a compiled model gains from a dry run; on a Mac or CPU it would just burn time
                denoise.run(m, np.full((denoise.TILE + 128,) * 2 + (3,), .5, np.float32), 1.0, True)
        except Exception as e:  # never fatal: the first photo just pays for it
            print("model warm-up failed:", e, file=sys.stderr, flush=True)
        denoise.empty_cache()
    print(f"model ready in {time.perf_counter() - t:.0f} s", flush=True)

class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def send(self, code, body, ctype="application/json"):
        if isinstance(body, (dict, list)): body = json.dumps(body).encode()
        elif isinstance(body, str): body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")  # no other site can frame the page (clickjacking)
        self.end_headers(); self.wfile.write(body)

    def trusted(self):
        """Only our own page: blocks other websites (CSRF) and DNS rebinding from driving the GPU / writing files."""
        origin = self.headers.get("Origin")
        ok = self.headers.get("Host") in HOSTS and (origin is None or origin.removeprefix("http://") in HOSTS)
        if not ok: self.send(403, {"error": "forbidden"})
        return ok

    def body(self):
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def do_GET(self):
        if not self.trusted(): return
        path = urlparse(self.path).path
        if path == "/":
            self.send(200, (HERE / "index.html").read_bytes(), "text/html; charset=utf-8")  # bytes: Windows would decode it as cp1252 and fail
        elif path == "/api/config":
            self.send(200, {"out": DEFAULT_OUT, "tile": denoise.TILE, "vram": denoise.mem_gb(), "device": denoise.DEV.type,
                            "log": str(LOG), "os": system_name(), "raw": sorted(denoise.RAW), "img": sorted(denoise.IMG), "gpu": torch.cuda.get_device_name(0).removeprefix("NVIDIA ").removeprefix("GeForce ") if denoise.DEV.type == "cuda" else "",
                            "models": [{"file": n, **{k: v for k, v in CFG["models"].get(n, {}).items() if k in ("title", "note")}} for n in NAMES],
                            "presets": [{"id": k, "model": m, "tta": t, **{a: v for a, v in next(p for p in CFG["presets"] if p.get("id") == k).items() if a in ("title", "note")}}
                                        for k, (m, t) in PRESETS.items()]})
        elif path == "/api/full":
            self.full(None)
        elif path.startswith("/p/"):
            f = PREV / Path(path[3:]).name  # basename only: no path traversal
            if f.is_file(): self.send(200, f.read_bytes(), "image/jpeg")
            else: self.send(404, {"error": "not found"})
        else:
            self.send(404, {"error": "not found"})

    def full(self, data):
        """Full-res before/after for fullscreen zoom. POST body = the original file (the page still holds it)."""
        q = parse_qs(urlparse(self.path).query)
        uid = q.get("id", [""])[0]
        if uid not in DONE: return self.send(404, {"error": "unknown id"})
        for _ in range(100):  # clicked while the background save still runs: wait for it rather than redo it
            if uid not in SAVING: break
            time.sleep(.1)
        if (PREV / f"{uid}_b.jpg").is_file(): return self.send(200, {"ok": True})
        if data is None: return self.send(404, {"ok": False})
        name = Path(q.get("name", ["x.jpg"])[0]).name or "x.jpg"
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
            src = Path(td) / name
            src.write_bytes(data)
            before = denoise.load(src)[0]
        save_full(uid, before, denoise.load(DONE[uid])[0])
        self.send(200, {"ok": True})

    def open_folder(self):
        """Show the latest batch folder in the file manager. Only that folder: the page can't name a path."""
        d = LAST.get("dir")
        if not d or not d.is_dir(): return self.send(404, {"error": "nothing saved yet"})
        reveal(d)
        self.send(200, {"ok": True, "dir": str(d)})

    def pick_dir(self, start):
        """The system's folder dialog, for the output folder (a web page can't learn a real path itself)."""
        start = start if Path(start).is_dir() else str(Path.home())
        env = {**os.environ, "START": start}  # path goes in through the environment, never into the command text
        if sys.platform == "win32":
            cmd = ["powershell", "-NoProfile", "-STA", "-Command", "Add-Type -AssemblyName System.Windows.Forms; $d = New-Object System.Windows.Forms.FolderBrowserDialog;"
                   " $d.SelectedPath = $env:START; $d.ShowNewFolderButton = $true; if ($d.ShowDialog() -eq 'OK') { $d.SelectedPath }"]
        elif sys.platform == "darwin":
            cmd = ["osascript", "-e", 'POSIX path of (choose folder default location (POSIX file (system attribute "START")))']
        elif shutil.which("kdialog") and "KDE" in os.environ.get("XDG_CURRENT_DESKTOP", ""):
            cmd = ["kdialog", "--getexistingdirectory", start]
        elif shutil.which("zenity"):
            cmd = ["zenity", "--file-selection", "--directory", f"--filename={start.rstrip('/')}/"]
        else:
            return self.send(501, {"error": "no folder dialog (install zenity), type the path instead"})
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        self.send(200, {"dir": r.stdout.strip().rstrip("/\\") or "" if r.returncode == 0 else ""})  # cancelled: empty

    def do_POST(self):
        if not self.trusted(): return
        data = self.body()  # read the upload first: replying early resets the connection and the page sees only "Failed to fetch"
        u = urlparse(self.path)
        q = parse_qs(u.query)
        try:
            if u.path == "/api/full": return self.full(data)
            if u.path == "/api/open": return self.open_folder()
            if u.path == "/api/openlog": reveal(LOG); return self.send(200, {"ok": True})
            if u.path == "/api/pickdir": return self.pick_dir(q.get("start", [""])[0])
            if u.path != "/api/process": return self.send(404, {"error": "not found"})
            name = Path(q["name"][0]).name
            if not name: raise ValueError("missing file name")
            mix = float(q.get("mix", ["1"])[0])
            if not 0 <= mix <= 1: raise ValueError(f"mix must be 0 to 1: {mix}")  # also catches nan
            quality = min(max(int(q.get("quality", ["95"])[0]), 50), 100)
            prec = q.get("prec", ["auto"])[0]
            if prec not in ("auto", "fp16", "fp32"): raise ValueError(f"unknown precision: {prec}")
            tile = min(max(int(q.get("tile", [denoise.TILE])[0]), 256), 4096)
            tta = int(q.get("tta", ["1"])[0])
            if tta not in (1, 2, 4): raise ValueError(f"tta must be 1, 2 or 4: {tta}")
            out = Path((q.get("out", [""])[0].strip() or DEFAULT_OUT)).expanduser()
            if not out.is_absolute(): raise ValueError(f"output folder must be an absolute path: {out}")
            batch = denoise.batch_dir(out, q.get("batch", [None])[0] or None)  # page sends one batch name per run
            out = denoise.subdir(batch, q.get("rel", [""])[0])
            out.mkdir(parents=True, exist_ok=True)
            # keep the original stem so the output name matches; temp dir per request
            waited = []
            @contextlib.contextmanager
            def gpu():
                t = time.perf_counter()
                with lock:
                    waited.append(time.perf_counter() - t); yield
            t0 = time.perf_counter()
            with gpu():
                m = get_model(q.get("model", [model_name])[0] or model_name)
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
                src = Path(td) / name
                src.write_bytes(data)
                dst, before, after = denoise.process(m, src, out, mix, quality, prec, tile, gpu(), tta)
            if lock.acquire(blocking=False):  # GPU idle: hand the cached VRAM back so games/other apps can use it
                denoise.empty_cache(); lock.release()
            uid = os.urandom(6).hex(); DONE[uid] = dst; LAST["dir"] = batch
            for tag, a in (("b", before), ("a", after)):  # small ones for the page; full size in the background (save_full)
                save_preview(a, PREV / f"{uid}_{tag}s.jpg", 1400)
            SAVING.add(uid); threading.Thread(target=save_full, args=(uid, before, after), daemon=True).start()
            self.send(200, {"out": str(dst), "id": uid, "secs": round(time.perf_counter() - t0 - sum(waited), 2)})  # work only, not queueing
        except Exception as e:
            import traceback; traceback.print_exc()  # into denoise.log (LOG): the page only shows the message
            self.send(400, {"error": str(e)})

if __name__ == "__main__":
    if not NAMES: raise SystemExit("no model weights in models/ (run ./install.sh)")
    for port in [PORT] if "DENOISE_PORT" in os.environ else range(PORT, PORT + 10):  # 8765 taken by another program: the next free one
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), H); PORT = port; break  # loopback only; bind before the model loads: a busy port fails fast
        except OSError as e:
            busy = e
    else:
        raise SystemExit(f"port {PORT} is in use by another program ({busy}); set DENOISE_PORT to a free one")
    HOSTS.update({f"127.0.0.1:{PORT}", f"localhost:{PORT}"})
    for d in cache.glob("previews-*"):  # left by a killed run (closing the console on Windows skips atexit)
        if d != PREV and time.time() - d.stat().st_mtime > 2 * 86400: shutil.rmtree(d, True)  # old only: another copy may be running
    threading.Thread(target=warm_up, daemon=True).start()  # the window opens meanwhile; the first photo waits for the lock
    print(f"http://127.0.0.1:{PORT}  ({denoise.DEV.type})", flush=True)
    if denoise.DEV.type == "cpu":
        print("No usable GPU (NVIDIA: RTX 20 series or newer with driver 580+; Mac: Apple Silicon). Running on the CPU: minutes per photo.", file=sys.stderr, flush=True)
    if "--no-browser" not in sys.argv:
        threading.Timer(0.5, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}")).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
