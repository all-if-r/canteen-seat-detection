<#
.SYNOPSIS
  Launch both the FastAPI real-model inference backend (port 8000) and
  the React + Vite frontend (port 5173) for "Ada Yang Duduk?".
#>
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$PythonExe = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $PythonExe)) {
    $PythonExe = "python"
}

Write-Host "Starting FastAPI inference backend on http://127.0.0.1:8000 ..." -ForegroundColor Green
$Backend = Start-Process -FilePath $PythonExe `
    -ArgumentList @("-m", "uvicorn", "api.server:app", "--host", "127.0.0.1", "--port", "8000") `
    -WorkingDirectory $Root `
    -PassThru

try {
    Write-Host "Starting React + Vite web app on http://localhost:5173 ..." -ForegroundColor Cyan
    Write-Host "Press Ctrl+C to stop both servers." -ForegroundColor Yellow
    Push-Location (Join-Path $Root "web-app")
    npm run dev
} finally {
    Pop-Location -ErrorAction SilentlyContinue
    if ($Backend -and -not $Backend.HasExited) {
        Write-Host "Stopping FastAPI backend (PID $($Backend.Id))..." -ForegroundColor Yellow
        Stop-Process -Id $Backend.Id -Force -ErrorAction SilentlyContinue
    }
}
