# One-time setup after cloning (Windows PowerShell). Safe to re-run.
#   powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
# The same steps as scripts/setup.sh on macOS / Linux.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")

function Run([string]$exe, [string[]]$argv) {
    & $exe @argv
    if ($LASTEXITCODE -ne 0) { throw "failed: $exe $($argv -join ' ')" }
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host 'Install uv first: powershell -c "irm https://astral.sh/uv/install.ps1 | iex"'
    exit 1
}
Run git @("submodule", "update", "--init", "--recursive")   # ARC-RL robot code, pinned commit
Run uv @("sync", "--all-extras")                             # Python 3.12 + all packages in .venv
Run uv @("run", "pre-commit", "install")                     # lint on every commit
Run uv @("run", "pace", "doctor")
Run uv @("run", "pytest", "-q")
Write-Host "Setup done. In VS Code: Python: Select Interpreter -> .venv"
