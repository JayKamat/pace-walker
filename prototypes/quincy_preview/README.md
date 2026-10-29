# Quincy Quarries planner preview (Oct 19, 2026)

Real data: USGS 3DEP 1 m lidar tile USGS_1M_19_x33y468_MA_CentralEastern_2021_B21 (public domain), read by HTTP range requests.
Risk: stand-in slope curve (p = 1e-4 on flat ground, 0.5 at 30 deg, from Spot's rated slope), NOT a learned model.

Steps (Python 3, `pip install rasterio pyproj numpy matplotlib`):
1. `python probe.py USGS_1M_19_x33y468_MA_CentralEastern_2021_B21.tif 332200 4678500 600 quincy2.npy`  (1.2 km window, UTM 19N)
2. `python plan_preview.py 440 840 220 620 180 10 15 190`  (400 m crop, 2 m cells, start/goal cells, lambda sweep)
3. `python thresh.py`  (slope cut-off baselines)
4. `python fig_preview1.py preview_quincy.png`

Results are in prev_routes.json and prev_thresh.json (runtimes depend on the machine).
