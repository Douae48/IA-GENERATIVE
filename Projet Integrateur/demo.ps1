param([switch]$Multimodal)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$python = Join-Path $PSScriptRoot ".venv/Scripts/python.exe"
if (!(Test-Path $python)) { uv sync --frozen }
if (!(Test-Path "data/processed/demo/catalog.json")) { & $python -m src.demo }
$env:MAINT_MODE = "local"
if ($Multimodal) {
    $env:INDEX_VERSION = "demo1"
    $env:VLM = "qwen2.5vl:3b"
    $env:LLM = "qwen2.5:3b"
    $env:OMP_NUM_THREADS = "4"
    $env:LOW_MEMORY = "1"
    $env:MAINT_MODE = "multimodal"
    $models = (Invoke-RestMethod http://127.0.0.1:11434/api/tags).models.name
    if ($models -contains "maintidoc-text:latest") { $env:LLM = "maintidoc-text:latest" }
    if ($models -contains "maintidoc-vision:latest") { $env:VLM = "maintidoc-vision:latest" }
    if ($env:LLM -eq "maintidoc-text:latest" -and (Test-Path "data/processed/maintidoc/demo1")) {
        $env:HF_HUB_OFFLINE = "1"
    }
    foreach ($model in @($env:LLM,$env:VLM)) {
        if ($models -notcontains $model) { throw "Modele Ollama requis : $model" }
    }
    if (!(Test-Path "data/processed/maintidoc/demo1")) {
        & $python -m src.maintidoc data/processed/demo/catalog.json
        if ($LASTEXITCODE -ne 0) { throw "Indexation incomplete" }
    }
}
$key = [guid]::NewGuid().ToString()
$env:MAINTIDOC_KEYS = (@{$key='tech'} | ConvertTo-Json -Compress)
Write-Host "Cle temporaire : $key"
$backend = Start-Process -FilePath $python -ArgumentList "-m uvicorn src.maintidoc:app --host 127.0.0.1 --port 8000" -WindowStyle Hidden -PassThru
try {
    for ($i=0; $i -lt 120; $i++) {
        if ($backend.HasExited) { throw "API inaccessible. Verifier le port 8000." }
        try { Invoke-RestMethod http://127.0.0.1:8000/openapi.json | Out-Null; break }
        catch { Start-Sleep -Seconds 1 }
    }
    if ($i -eq 120) { throw "Demarrage API trop long" }
    & $python -m streamlit run maintidoc_ui.py --server.address 127.0.0.1
} finally {
    if (!$backend.HasExited) { Stop-Process -Id $backend.Id }
}