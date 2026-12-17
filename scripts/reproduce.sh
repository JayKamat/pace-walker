#!/usr/bin/env bash
# End-to-end check of a clone (macOS / Linux), simulation only. Safe to re-run.
#   ./scripts/reproduce.sh          quick: setup check, tests, every robot's demo run without a
#                                   window, effort model fit and job A route prices (~6 min on a laptop)
#   ./scripts/reproduce.sh --full   also re-runs the headline studies (an hour or more)
# New outputs go to runs/ (timestamped run folders) and runs/reproduce/; nothing shipped is
# overwritten. Windows: scripts\reproduce.ps1.
set -euo pipefail
cd "$(dirname "$0")/.."
FULL=0; [ "${1:-}" = "--full" ] && FULL=1
OUT=runs/reproduce
mkdir -p "$OUT"
step() { printf '\n== %s\n' "$*"; }

command -v uv >/dev/null || { echo "Install uv first: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
git submodule update --init --recursive
uv sync --all-extras

step "1/6 Setup check, and the external robot models at pinned commits"
uv run pace doctor
uv run python -c "from pace.sim.go1 import fetch_go1_assets; fetch_go1_assets()"
# the lineup demo's extra Menagerie robots (ANYmal C, Spot, Go2)
git -C data/external/mujoco_menagerie sparse-checkout add \
  anybotics_anymal_c boston_dynamics_spot unitree_go2

step "2/6 Tests (unit, simulator, contracts)"
uv run pytest -q

step "3/6 Every demo has its walker and route files"
uv run pace demo --check

step "4/6 Every robot on job A, no window (falls, stalls, minutes per trip)"
# leaper-vs-go1: course robot and Go1; carrier / blind-vs-lidar / routes / motor-heat: the
# 85.5 kg heavy carrier; lineup: every robot we tried
for demo in leaper-vs-go1 leaper-gait go1-gait carrier blind-vs-lidar routes motor-heat \
  carrier-75kg carrier-90kg lineup; do
  uv run pace demo "$demo" --headless
done

step "5/6 Effort model from the 21,600 patch walks (power and speed R² on held-out patches)"
uv run python data/interim/cost/scripts/terrain_effort.py \
  data/interim/cost/patch_energy/main "$OUT/fit"

step "6/6 Job A routes priced in dollars at 60 kg (shortest, fastest, least energy, least \$)"
uv run python data/interim/cost/scripts/route_cost.py "$OUT/fit/effort_model.pkl" \
  data/interim/cost/prices_estimate.yaml 60 "$OUT/route60"

if [ "$FULL" = 1 ]; then
  step "Full: walk the priced routes, 30 trips each at 60 kg"
  uv run python data/interim/cost/scripts/route_validate.py "$OUT/route60_routes.npz" \
    shortest,fastest,least_energy,least_usd 60 30 "$OUT/val60.csv"
  step "Full: obstacle trials"
  uv run pace chaos --seeds 10 --workers 4
  step "Full: ground trials with the ground estimator"
  uv run pace ground --seeds 20 --workers 4 --adapt runs/ground_models/ground_adapt_module.pt
  step "Full: mixed-ground crossings"
  uv run pace ground-nav trials --adapt runs/ground_models/ground_adapt_module.pt \
    --classifier runs/ground_models/ground_camera_classifier_v2.pt --first-seed 40 --workers 4
  step "Full: balance stress test"
  uv run pace stress --seeds 30 --workers 4
fi

step "Done (simulation only). Compare with docs/project/STATUS.md; outputs in runs/."
