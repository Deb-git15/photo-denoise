#!/usr/bin/env bash
# Desktop launcher for Linux and macOS: starts the server (if needed), opens the app, stops the server when you close it.
SELF="$(readlink -f "$0" 2>/dev/null || echo "$0")"  # follow a symlinked launcher; older macOS readlink has no -f
DIR="$(cd "$(dirname "$SELF")" && pwd -P)"
LOG="${XDG_CACHE_HOME:-$HOME/.cache}/denoise-app.log"
MAC=; [ "$(uname -s)" = Darwin ] && MAC=1
# the downloadable packages bring their own uv next to this script;
# desktop sessions and Finder start apps with a minimal PATH: look where uv's installer and Homebrew put it
UV="$([ -x "$DIR/uv" ] && echo "$DIR/uv" || command -v uv || for u in "$HOME/.local/bin/uv" "$HOME/.cargo/bin/uv" /opt/homebrew/bin/uv /usr/local/bin/uv; do [ -x "$u" ] && echo "$u" && break; done)"
mkdir -p "$(dirname "$LOG")"

say() {  # $1 = error|info, $2 = text; no terminal behind a desktop icon, so use a dialog
  if [ -n "$MAC" ]; then
    osascript -e "display dialog \"$2\" with title \"AI Photo Denoise\" buttons {\"OK\"} default button 1 with icon $([ "$1" = error ] && echo stop || echo note)" >/dev/null 2>&1
  else
    zenity --"$1" --title="AI Photo Denoise" --text="$2" 2>/dev/null
  fi || echo "$2" >&2
}
fail() { say error "$1\n\nDetails: $LOG"; exit 1; }

# a Denoise server answers /api/config with its modes; another program on the port does not
ours() { curl -fs -m 5 "http://127.0.0.1:$1/api/config" 2>/dev/null | grep -q '"presets"'; }
started= URL=
for p in $(seq 8765 8774); do ours $p && URL=http://127.0.0.1:$p && break; done  # already running: reuse it
if [ -z "$URL" ]; then
  [ -x "$UV" ] || fail "uv is missing (https://docs.astral.sh/uv/)."
  PORT=; for p in $(seq 8765 8774); do (exec 3<>"/dev/tcp/127.0.0.1/$p") 2>/dev/null || { PORT=$p; break; }; done  # first port nobody listens on
  [ -n "$PORT" ] || fail "Ports 8765 to 8774 are all in use by other programs."
  URL=http://127.0.0.1:$PORT
  (cd "$DIR" && DENOISE_PORT=$PORT exec "$UV" run --python 3.12 gui.py --no-browser) >"$LOG" 2>&1 &
  SRV=$!; started=1
  # first start may install packages: wait as long as the server process is alive, and say so after a while
  BUSY= n=0
  until ours $PORT; do
    kill -0 "$SRV" 2>/dev/null || { [ -n "$BUSY" ] && kill "$BUSY" 2>/dev/null; fail "The app server did not start. Check your internet connection and free disk space (about 10 GB for the first start)."; }
    n=$((n+1))
    if [ $n = 15 ]; then
      MSG="First start: downloading the AI libraries for your graphics card (several GB).\nThis happens once and can take a few minutes. The app opens by itself."
      if [ -n "$MAC" ]; then osascript -e "display notification \"Downloading the AI libraries (once, a few minutes). The app opens by itself.\" with title \"AI Photo Denoise\"" >/dev/null 2>&1
      elif command -v zenity >/dev/null; then zenity --progress --pulsate --width=460 --title="AI Photo Denoise" --text="$MSG" < <(while kill -0 "$SRV" 2>/dev/null; do sleep 1; done) 2>/dev/null & BUSY=$!; fi
    fi
    if [ -n "$BUSY" ] && ! kill -0 "$BUSY" 2>/dev/null; then
      wait "$BUSY"; [ $? = 1 ] && { kill "$SRV" 2>/dev/null; exit 0; }  # Cancel pressed
      BUSY=
    fi
    sleep 1
  done
  [ -n "$BUSY" ] && kill "$BUSY" 2>/dev/null
fi

if [ -n "$MAC" ]; then
  open "$URL"
  # the dialog is the app's "window": closing it stops the server
  osascript -e 'display dialog "AI Photo Denoise is running in your browser." & return & "Click Stop to quit the app." with title "AI Photo Denoise" buttons {"Stop"} default button 1' >/dev/null 2>&1 \
    || read -rp "Enter = stop Denoise "
else
  # native GTK/WebKit window; without WebKitGTK fall back to the default browser
  if ! /usr/bin/python3 "$DIR/window.py" "$URL"; then
    xdg-open "$URL"
    zenity --info --title="AI Photo Denoise" --text="AI Photo Denoise is running in your browser ($URL).\nClosing this window stops the app." 2>/dev/null || read -rp "Enter = stop Denoise "
  fi
fi
[ -n "$started" ] && kill "$SRV" 2>/dev/null
exit 0
