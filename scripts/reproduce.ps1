# End-to-end check of a clone (Windows PowerShell), simulation only. Safe to re-run.
#   powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1          quick (~6 min)
#   powershell -ExecutionPolicy Bypass -File scripts\reproduce.ps1 -Full    + headline studies
# Same steps as scripts/reproduce.sh: setup check, tests, every robot's demo run without a
# window, effort model fit and job A route prices; -Full also re-runs the headline studies.
param([switch]$Full)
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

if ($Full) {
    Write-Host "`n== Full: walk the priced routes, 30 trips each at 60 kg"
    Run uv @("run", "python", "data/interim/cost/scripts/route_validate.py", "$out/route60_routes.npz",
             "shortest,fastest,least_energy,least_usd", "60", "30", "$out/val60.csv")
    Write-Host "`n== Full: obstacle trials"
    Run uv @("run", "pace", "chaos", "--seeds", "10", "--workers", "4")
    Write-Host "`n== Full: ground trials with the ground estimator"
    Run uv @("run", "pace", "ground", "--seeds", "20", "--workers", "4",
             "--adapt", "runs/ground_models/ground_adapt_module.pt")
    Write-Host "`n== Full: mixed-ground crossings"
    Run uv @("run", "pace", "ground-nav", "trials", "--adapt", "runs/ground_models/ground_adapt_module.pt",
             "--classifier", "runs/ground_models/ground_camera_classifier_v2.pt",
             "--first-seed", "40", "--workers", "4")
    Write-Host "`n== Full: balance stress test"
    Run uv @("run", "pace", "stress", "--seeds", "30", "--workers", "4")
}

Write-Host "`nDone (simulation only). Compare with docs/project/STATUS.md; outputs in runs/."
