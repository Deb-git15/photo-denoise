#!/usr/bin/env bash
# Entry point of the AppImage (Linux) and of the .app in the Mac ZIP. Both are read-only, so the app is copied
# to the user's data folder on the first start and after an update; your own files in models/ stay.
HERE="$(cd "$(dirname "$(readlink -f "$0" 2>/dev/null || echo "$0")")" && pwd -P)"
if [ "$(uname -s)" = Darwin ]; then
  SRC="$HERE/../Resources/app"; DST="$HOME/Library/Application Support/AI Photo Denoise"
else
  SRC="$HERE/app"; DST="${XDG_DATA_HOME:-$HOME/.local/share}/ai-photo-denoise"
fi
if ! cmp -s "$SRC/VERSION" "$DST/VERSION"; then
  # a failed copy leaves no VERSION, so the next start repeats it
  { mkdir -p "$DST" && rm -f "$DST/VERSION" "$DST/uv" && cp -R "$SRC/." "$DST/" && chmod -R u+w "$DST"; } || {
    rm -f "$DST/VERSION"; echo "Can't copy the app to $DST (disk full?)" >&2; exit 1; }
  [ "$(uname -s)" = Darwin ] || bash "$DST/install.sh"  # application menu and desktop icon
fi
exec "$DST/denoise-app.sh"
