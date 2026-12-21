"""Native window (GTK4 + WebKitGTK) around the local denoise server. Usage: python3 window.py URL"""
import json, sys
from pathlib import Path
import gi
gi.require_version("Gtk", "4.0"); gi.require_version("WebKit", "6.0")
from gi.repository import Gtk, WebKit

EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".avif", ".tif", ".tiff",  # = denoise.RAW | denoise.IMG (test checks it)
       ".arw", ".srf", ".sr2", ".nef", ".nrw", ".cr2", ".cr3", ".crw", ".raf", ".orf", ".rw2", ".raw", ".rwl", ".pef", ".ptx",
       ".srw", ".x3f", ".3fr", ".fff", ".iiq", ".mos", ".mef", ".mrw", ".erf", ".kdc", ".dcr", ".dng"}

def photos_in(folders):
    """WebKitGTK doesn't expand a chosen folder into its files (tested): walk it here, subfolders included."""
    return sorted(str(p) for d in folders for p in Path(d).rglob("*") if p.suffix.lower() in EXT and p.is_file())

def pick_folders(view, req):
    """WebKitGTK's own chooser can only pick files; the folder <input> is marked accept="inode/directory"."""
    if "inode/directory" not in (req.get_mime_types() or []):
        return False  # normal file picker
    def done(dlg, res):
        try:
            folders = dlg.select_multiple_folders_finish(res)
        except Exception:  # dialog cancelled
            return req.cancel()
        roots = [Path(folders.get_item(i).get_path()) for i in range(folders.get_n_items())]
        files = photos_in(roots)
        if not files: return req.cancel()
        # WebKitGTK leaves File.webkitRelativePath empty (tested): hand the page each file's folder, same order
        rel = [str(Path(f).parent.relative_to(next(r for r in roots if Path(f).is_relative_to(r)).parent)) for f in files]
        view.evaluate_javascript(f"window.pickedRel={json.dumps(rel)}", -1, None, None, None,
                                 lambda v, res: req.select_files(files))
    Gtk.FileDialog(title="Choose photo folders").select_multiple_folders(view.get_root(), None, done)
    return True

def on_activate(app):
    if app.get_active_window():  # launched again while open: just raise the window
        return app.get_active_window().present()
    win = Gtk.ApplicationWindow(application=app, title="AI Photo Denoise", default_width=1280, default_height=860)
    view = WebKit.WebView()
    view.connect("run-file-chooser", pick_folders)
    view.load_uri(sys.argv[1])
    win.set_child(view)
    win.present()

if __name__ == "__main__":
    app = Gtk.Application(application_id="local.denoise.Denoise")
    app.connect("activate", on_activate)
    sys.exit(app.run([sys.argv[0]]))
