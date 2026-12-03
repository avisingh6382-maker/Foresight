$ErrorActionPreference = "Stop"
Write-Host "Starting FORESIGHT FastAPI + React Intelligence Server on http://127.0.0.1:8000 ..."
& "$PSScriptRoot\.venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
