#!/usr/bin/env bash
# Linux and macOS installer: downloads the default model and adds Denoise to the app menu / Applications. Safe to run again.
set -e
SELF="$(readlink -f "$0" 2>/dev/null || echo "$0")"
DIR="$(cd "$(dirname "$SELF")" && pwd -P)"

mkdir -p "$DIR/models"
M="$DIR/models/scunet_color_real_psnr.pth"
if [ ! -f "$M" ]; then
  echo "Downloading SCUNet (72 MB, github.com/cszn/KAIR) ..."
  curl -fL --progress-bar -o "$M.part" https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth
  mv "$M.part" "$M"
fi
chmod +x "$DIR/denoise-app.sh"

if [ "$(uname -s)" = Darwin ]; then
  # a minimal app bundle that runs the launcher; made here, so macOS doesn't quarantine it
  APP="$HOME/Applications/AI Photo Denoise.app"
  mkdir -p "$APP/Contents/MacOS"
  printf '#!/bin/bash\nexec %q\n' "$DIR/denoise-app.sh" > "$APP/Contents/MacOS/Denoise"  # %q: any characters in the path
  chmod +x "$APP/Contents/MacOS/Denoise"
  cat > "$APP/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>AI Photo Denoise</string>
  <key>CFBundleIdentifier</key><string>local.denoise.Denoise</string>
  <key>CFBundleExecutable</key><string>Denoise</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>LSMinimumSystemVersion</key><string>12.3</string>
</dict></plist>
EOF
  [ "$(uname -m)" = arm64 ] || echo "Warning: this Mac has an Intel CPU. Denoise needs Apple Silicon (M1 or newer) for its GPU."
  echo "Done. AI Photo Denoise is in $APP (open it from Finder or Launchpad)."
else
  APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
  ICONS="${XDG_DATA_HOME:-$HOME/.local/share}/icons"
  mkdir -p "$APPS" "$ICONS"
  cp "$DIR/denoise.svg" "$ICONS/denoise.svg"
  cat > "$APPS/local.denoise.Denoise.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=AI Photo Denoise
Comment=AI photo denoising
Comment[cs]=AI odšumění fotek
Comment[fr]=Débruitage de photos par IA
Comment[ru]=ИИ-шумоподавление для фото
Comment[uk]=ШІ-шумозаглушення для фото
Exec="$DIR/denoise-app.sh"
Icon=$ICONS/denoise.svg
Terminal=false
Categories=Graphics;Photography;
StartupWMClass=local.denoise.Denoise
StartupNotify=true
EOF
  DESK="$(xdg-user-dir DESKTOP 2>/dev/null || echo "$HOME/Desktop")"
  if [ -d "$DESK" ]; then
    rm -f "$DESK/Denoise.desktop"  # the icon under the old name
    cp "$APPS/local.denoise.Denoise.desktop" "$DESK/AI Photo Denoise.desktop"
    chmod +x "$DESK/AI Photo Denoise.desktop"
    gio set "$DESK/AI Photo Denoise.desktop" metadata::trusted true 2>/dev/null || true
  fi
  command -v nvidia-smi >/dev/null || echo "Note: nvidia-smi not found. Denoise needs an NVIDIA GPU (RTX 20 series or newer, driver 580+); without it it runs on the CPU, very slowly."
  echo "Done. AI Photo Denoise is in your application menu."
fi
[ -x "$DIR/uv" ] || command -v uv >/dev/null || [ -x "$HOME/.local/bin/uv" ] || [ -x /opt/homebrew/bin/uv ] \
  || echo "Warning: uv is missing. Install it with: curl -LsSf https://astral.sh/uv/install.sh | sh"
