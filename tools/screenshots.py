"""README screenshots from the real app window (GTK4 + WebKitGTK, same as window.py).
Needs the server running (uv run gui.py --no-browser). Usage: python3 tools/screenshots.py PHOTO [PHOTO ...]
Writes docs/screenshot-{main,viewer,light}.png. Uses a throwaway browser profile: your app settings stay untouched."""
import base64, json, os, shutil, sys, tempfile
from pathlib import Path
import gi
gi.require_version("Gtk", "4.0"); gi.require_version("WebKit", "6.0")
from gi.repository import GLib, Gtk, WebKit

URL = f"http://127.0.0.1:{os.environ.get('DENOISE_PORT', 8765)}"
DOCS = Path(__file__).resolve().parent.parent / "docs"
PHOTOS = [Path(p) for p in sys.argv[1:]] or sys.exit(__doc__)
WORK = tempfile.mkdtemp(prefix="denoise-shots-")  # server writes the results here; removed at the end
SHOWN = "/home/user/Pictures/denoised"  # path shown in the screenshots instead of the real one

# each step: async JS body, then a snapshot (name, whole page?) or None
STEPS = [
    (f"""document.head.insertAdjacentHTML('beforeend','<style>*,*::before,*::after{{transition:none!important}}</style>');  // the hidden window never finishes transitions: a theme switch would stay half done
        document.documentElement.dataset.theme='dark'; document.documentElement.dataset.side='right'; localStorage.clear(); setLang('en'); $('#langPick').hidden=true;
        $('#out').value={WORK!r}; const m=$('#mix'); m.value=90; m.dispatchEvent(new Event('input'));
        const fs=photos.map(([n,b])=>new File([Uint8Array.from(atob(b),c=>c.charCodeAt(0))],n,{{type:'image/jpeg'}}));
        add(fs); pump();
        await new Promise(r=>{{const t=setInterval(()=>{{if(busy===0){{clearInterval(t);r()}}}},300)}});
        $('#out').value={SHOWN!r}; document.querySelector('#top .path').textContent={SHOWN!r}+'/'+batch+'/'+active.dst.split(/[\\/]/).pop();
        scrollTo(0,0); await new Promise(r=>setTimeout(r,800));""", ("screenshot-main.png", False)),
    ("""document.querySelector('#top .exp').click();
        await new Promise(r=>{const t=setInterval(()=>{if(V.w){clearInterval(t);r()}},200)});
        V.s=2; V.x=innerWidth/2-2*V.w*0.13; V.y=innerHeight/2-2*V.h*0.742; V.sp=50; draw();
        await new Promise(r=>setTimeout(r,800));""", ("screenshot-viewer.png", False)),
    ("""closeView(); const d=document.documentElement; d.dataset.theme='light'; d.dataset.side='left'; toggleModels(true);
        await new Promise(r=>setTimeout(r,800));""", ("screenshot-light.png", False)),
]

def run(view, i=0):
    if i == len(STEPS): return view.get_root().get_application().quit()
    body, shot = STEPS[i]
    args = GLib.Variant("a{sv}", {"photos": GLib.Variant("s", json.dumps([[p.name, base64.b64encode(p.read_bytes()).decode()] for p in PHOTOS]))})
    def snapped(v, res):
        v.get_snapshot_finish(res).save_to_png(str(DOCS / shot[0])); print("ok", shot[0], flush=True); run(v, i + 1)
    def done(v, res):
        try:
            v.call_async_javascript_function_finish(res)
        except GLib.Error as e:
            print("chyba:", e.message, file=sys.stderr); return v.get_root().get_application().quit()
        region = WebKit.SnapshotRegion.FULL_DOCUMENT if shot[1] else WebKit.SnapshotRegion.VISIBLE
        v.get_snapshot(region, WebKit.SnapshotOptions.NONE, None, snapped)
    view.call_async_javascript_function("const $=s=>document.querySelector(s); photos=JSON.parse(photos);\n" + body,
                                        -1, args, None, None, None, done)

def activate(app):
    win = Gtk.ApplicationWindow(application=app, title="AI Photo Denoise", default_width=1440, default_height=900)
    view = WebKit.WebView(network_session=WebKit.NetworkSession.new_ephemeral())
    view.connect("load-changed", lambda v, e: e == WebKit.LoadEvent.FINISHED and GLib.timeout_add(800, lambda: run(v) and False))
    view.load_uri(URL); win.set_child(view); win.present()

DOCS.mkdir(exist_ok=True)
app = Gtk.Application(application_id="local.denoise.Screenshots")
app.connect("activate", activate)
try:
    app.run([sys.argv[0]])
finally:
    shutil.rmtree(WORK, ignore_errors=True)
