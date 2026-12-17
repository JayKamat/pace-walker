# End-to-end check of a clone (Windows PowerShell), simulation only. Safe to re-run.
#   powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1
# The quick path of scripts/reproduce.sh: setup check, tests, every robot's demo run without a
# window, effort model fit and job A route prices. The long studies are listed in README.md.
$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$out = "runs/reproduce"
New-Item -ItemType Directory -Force -Path $out | Out-Null

function Run([string]$exe, [string[]]$argv) {
    & $exe @argv
    if ($LASTEXITCODE -ne 0) { throw "failed: $exe $($argv -join ' ')" }
}

Run git @("submodule", "update", "--init", "--recursive")
Run uv @("sync", "--all-extras")

Write-Host "`n== 1/6 Setup check, and the external robot models at pinned commits"
Run uv @("run", "pace", "doctor")
Run uv @("run", "python", "-c", "from pace.sim.go1 import fetch_go1_assets; fetch_go1_assets()")
Run git @("-C", "data/external/mujoco_menagerie", "sparse-checkout", "add",
          "anybotics_anymal_c", "boston_dynamics_spot", "unitree_go2")
Write-Host "`n== 2/6 Tests"
Run uv @("run", "pytest", "-q")
Write-Host "`n== 3/6 Every demo has its walker and route files"
Run uv @("run", "pace", "demo", "--check")

Write-Host "`n== 4/6 Every robot on job A, no window"
foreach ($demo in @("leaper-vs-go1", "leaper-gait", "go1-gait", "carrier", "blind-vs-lidar",
                    "routes", "motor-heat", "carrier-75kg", "carrier-90kg", "lineup")) {
    Run uv @("run", "pace", "demo", $demo, "--headless")
}

Write-Host "`n== 5/6 Effort model from the 21,600 patch walks"
Run uv @("run", "python", "data/interim/cost/scripts/terrain_effort.py",
         "data/interim/cost/patch_energy/main", "$out/fit")
Write-Host "`n== 6/6 Job A routes priced in dollars at 60 kg"
Run uv @("run", "python", "data/interim/cost/scripts/route_cost.py", "$out/fit/effort_model.pkl",
         "data/interim/cost/prices_estimate.yaml", "60", "$out/route60")

Write-Host "`nDone (simulation only). Compare with docs/project/STATUS.md; outputs in runs/."
