# One-command launcher for Windows (PowerShell).
#   .\run.ps1               -> sets up .venv on first run, starts the server, opens the browser
#   .\run.ps1 -Port 8080    -> use another port
# If scripts are blocked: powershell -ExecutionPolicy Bypass -File .\run.ps1
param([int]$Port = 8000)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

$py = ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "Creating virtualenv (first run only)..."
    if (Get-Command py -ErrorAction SilentlyContinue) { py -3 -m venv .venv } else { python -m venv .venv }
    & $py -m pip install --upgrade pip
    & $py -m pip install -r requirements.txt
}

if (-not $env:TESSERACT_CMD -and -not (Get-Command tesseract -ErrorAction SilentlyContinue) -and -not (Test-Path "C:\Program Files\Tesseract-OCR\tesseract.exe")) {
    Write-Host "Tesseract not found: samples use cached results; uploads show no Tesseract comparison."
    Write-Host "See README.md, 'Tesseract (optional)'."
}

$env:PYTHONWARNINGS = "ignore"
$env:PYTHONIOENCODING = "utf-8"
Start-Job -ScriptBlock { param($p) Start-Sleep -Seconds 8; Start-Process "http://localhost:$p" } -ArgumentList $Port | Out-Null
& $py -m uvicorn app:app --app-dir backend --host 127.0.0.1 --port $Port
