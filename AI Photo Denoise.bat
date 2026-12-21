@echo off
rem Windows launcher: starts the server and opens Denoise in the browser. Closing this window stops the app.
rem PyPI only has CPU-only torch for Windows, so torch comes from the PyTorch CUDA index; triton-windows makes torch.compile work.
cd /d "%~dp0"
title AI Photo Denoise - close this window to stop the app
if not exist gui.py (
  echo Extract the whole ZIP first, then start this file from the extracted folder.
  pause
  exit /b 1
)
set "UV=uv"
where uv >nul 2>nul || set "UV=%USERPROFILE%\.local\bin\uv.exe"
rem the downloadable ZIP brings its own uv
if exist uv.exe set "UV=%~dp0uv.exe"
echo Starting AI Photo Denoise. The first start downloads several GB of AI libraries, once. The app then opens in your browser.
"%UV%" run --python 3.12 --index https://download.pytorch.org/whl/cu132 --with "triton-windows>=3.9,<3.10" gui.py
if errorlevel 1 (
  echo.
  echo AI Photo Denoise stopped with an error. See the messages above.
  pause
)
