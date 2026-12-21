# Windows installer: downloads the default model and puts a Denoise shortcut on the desktop. Safe to run again.
# Run: powershell -ExecutionPolicy Bypass -File install.ps1
$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"  # the progress bar makes Invoke-WebRequest many times slower on Windows PowerShell 5.1
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12  # GitHub needs TLS 1.2
$Dir = $PSScriptRoot

New-Item -ItemType Directory -Force "$Dir\models" | Out-Null
$M = "$Dir\models\scunet_color_real_psnr.pth"
if (-not (Test-Path $M)) {
    Write-Host "Downloading SCUNet (72 MB, github.com/cszn/KAIR) ..."
    Invoke-WebRequest "https://github.com/cszn/KAIR/releases/download/v1.0/scunet_color_real_psnr.pth" -OutFile "$M.part" -UseBasicParsing
    Move-Item "$M.part" $M
}

$Desk = [Environment]::GetFolderPath("Desktop")
$Lnk = (New-Object -ComObject WScript.Shell).CreateShortcut("$Desk\AI Photo Denoise.lnk")
$Lnk.TargetPath = "$Dir\AI Photo Denoise.bat"
$Lnk.WorkingDirectory = $Dir
$Lnk.Description = "AI photo denoising"
$Lnk.Save()

if (-not (Get-Command uv -ErrorAction SilentlyContinue) -and -not (Test-Path "$env:USERPROFILE\.local\bin\uv.exe")) {
    Write-Host "Warning: uv is missing. Install it with:"
    Write-Host '  powershell -ExecutionPolicy Bypass -c "irm https://astral.sh/uv/install.ps1 | iex"'
}
Write-Host "Done. Start AI Photo Denoise from the shortcut on your desktop."
