"""Figures for the terrain effort study (SIMULATION ONLY, HYPOTHETICAL heavy-lift Go1).
uv run python effort_figures.py <patch_energy prefix> <fit dir> <route prefix> <validate.csv> <out_dir>"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

TAG = "SIMULATION ONLY · hypothetical 85.5 kg heavy-lift Go1, lidar walker · ESTIMATE power model"
ETA_G, ETA_D = 0.90, 0.95
LOADS = (0, 30, 60, 90)


def parts_w(r):
    """Battery power by part (W) from the run's energy totals."""
    t = r.time_s
    mech = r.E_mech_pos / t
    gear = mech * (1 / ETA_G - 1)
    cu = r.E_copper / t
    drv = (mech / ETA_G + cu) * (1 / ETA_D - 1)
    return pd.DataFrame({"mechanical work": mech, "gearbox loss": gear, "motor copper heat": cu,
                         "driver loss": drv, "computer + lidar": r.E_base / t})  # fmt: skip


def segments(samples, runs, win=6, skip=4):
    """3 s windows of each clean run (first 2 s dropped): distance, grade, battery energy."""
    keep = set(runs[~runs.fell & ~runs.stalled].run_id)
    s = samples[samples.run_id.isin(keep)].sort_values(["run_id", "t"])
    s = s.assign(i=s.groupby("run_id").cumcount())
    s = s[(s.i >= skip) & ((s.i - skip) % win == 0)]
    g = s.groupby("run_id")
    d = pd.DataFrame({"run_id": s.run_id,
                      "ds": np.hypot(g.x.diff(), g.y.diff()), "dz": g.gz.diff(),
                      "dE": g.E_electric.diff(), "dt": g.t.diff()}).dropna()  # fmt: skip
    d = d[d.ds > 0.5].merge(runs[["run_id", "payload_kg", "speed_cmd", "rocks", "t_rough_m"]], on="run_id")
    d["grade"] = d.dz / d.ds
    d["j_per_m"] = d.dE / d.ds
    return d


def main(prefix, fit_dir, route_prefix, val_csv, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    runs = pd.read_csv(Path(fit_dir) / "runs_with_features.csv")
    clean = runs[~runs.fell & ~runs.stalled].copy()
    clean["power_w"] = clean.E_electric / clean.time_s
    clean["v"] = clean.dist_m / clean.time_s
    clean["j_per_m"] = clean.E_electric / clean.dist_m
    clean["wh_per_km_kg"] = clean.j_per_m / 3.6 / (85.5 + clean.payload_kg)

    # 1. where the power goes, by load (0.8 m/s, no rocks)
    f = clean[(clean.speed_cmd == 0.8) & (clean.rocks == "none")]
    P = parts_w(f).groupby(f.payload_kg).mean()
    regen = (f.E_electric - f.E_regen_electric).groupby(f.payload_kg).mean() / f.time_s.groupby(f.payload_kg).mean()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    bottom = np.zeros(len(P))
    for c, col in zip(P.columns, ("#4e79a7", "#a0cbe8", "#e15759", "#f28e2b", "#bab0ac")):
        ax[0].bar(P.index.astype(int).astype(str), P[c], bottom=bottom, label=c, color=col)
        bottom += P[c].to_numpy()
    for i, (b, rg) in enumerate(zip(bottom, regen)):
        ax[0].text(i, b + 30, f"{b:,.0f} W\n(regen: −{rg:.0f} W)", ha="center", fontsize=8)
    ax[0].set(xlabel="payload (kg)", ylabel="average battery power (W)", ylim=(0, bottom.max() * 1.2),
              title="Where the power goes (0.8 m/s command, Quincy patches, no rocks)")
    ax[0].legend(fontsize=8, loc="upper left")
    s = clean[clean.rocks == "none"].groupby(["payload_kg", "speed_cmd"]).agg(
        P=("power_w", "mean"), v=("v", "mean"), e=("j_per_m", "mean")).reset_index()
    for kg, t in s.groupby("payload_kg"):
        ax[1].plot(t.v, t.e / 3.6, "o-", label=f"{kg:.0f} kg")
        for _, r in t.iterrows():
            ax[1].annotate(f"{r.P / 1000:.1f} kW", (r.v, r.e / 3.6), fontsize=7, xytext=(3, 3),
                           textcoords="offset points")
    ax[1].set(xlabel="achieved speed (m/s)", ylabel="battery energy (Wh per km)",
              title="Faster is cheaper per km (power labelled)")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    fig.suptitle(TAG, fontsize=10); fig.tight_layout(); fig.savefig(out / "e1_power_breakdown.png", dpi=120)
    plt.close(fig)

    # 2. energy per metre against terrain: grade (3 s segments), roughness, rocks
    samples = pd.read_parquet(prefix + "_samples.parquet")
    seg = segments(samples, runs)
    seg = seg[(seg.speed_cmd == 0.8) & (seg.rocks == "none")]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    bins = np.arange(-0.30, 0.31, 0.05)
    for kg in LOADS:
        t = seg[seg.payload_kg == kg]
        b = pd.cut(t.grade, bins)
        m = t.groupby(b, observed=True).j_per_m.agg(["median", "size"])
        m = m[m["size"] >= 30]
        ax[0].plot([i.mid * 100 for i in m.index], m["median"] / 3.6, "o-", label=f"{kg} kg")
    ax[0].set(xlabel="grade along the walk (%)", ylabel="battery energy (Wh per km)",
              title="Uphill costs most, gentle downhill least (3 s segments, medians)")
    ax[0].legend(fontsize=8); ax[0].grid(alpha=0.3)
    f = clean[(clean.speed_cmd == 0.8) & (clean.rocks == "none")]
    rb = pd.qcut(f.t_rough_m, 5)
    for kg in LOADS:
        t = f[f.payload_kg == kg]
        m = t.groupby(rb[t.index], observed=True).j_per_m.median()
        ax[1].plot([i.mid * 100 for i in m.index], m / 3.6, "o-", label=f"{kg} kg")
    ax[1].set(xlabel="ground roughness, lidar (cm, spread around a 9 m plane)",
              ylabel="battery energy (Wh per km)", title="Rougher lidar ground costs more")
    ax[1].legend(fontsize=8); ax[1].grid(alpha=0.3)
    g = clean[clean.speed_cmd == 0.8].groupby(["rocks", "payload_kg"]).j_per_m.mean().unstack("rocks")
    g = g[["none", "rocks15", "rocks20"]] / 3.6
    g.plot.bar(ax=ax[2], color=("#59a14f", "#edc948", "#e15759"))
    ax[2].set(xlabel="payload (kg)", ylabel="battery energy (Wh per km)",
              title="Hidden rocks (made-up, below lidar resolution)")
    ax[2].legend(["no rocks", "rocks ≤ 15 cm", "rocks ≤ 20 cm"], fontsize=8)
    fig.suptitle(TAG, fontsize=10); fig.tight_layout(); fig.savefig(out / "e2_energy_vs_terrain.png", dpi=120)
    plt.close(fig)

    # 3. patch types
    def ptype(r):
        if r.rocks != "none":
            return "rocky (hidden rocks)"
        if r.grade > 0.06:
            return "uphill > 6 %"
        if r.grade < -0.06:
            return "downhill > 6 %"
        if r.t_rough_m > runs.t_rough_m.quantile(0.75):
            return "rough, level"
        return "smooth, level"

    runs["ptype"] = runs.apply(ptype, axis=1)
    clean = clean.join(runs.ptype)
    v08 = runs[runs.speed_cmd == 0.8]
    order = ["smooth, level", "rough, level", "uphill > 6 %", "downhill > 6 %", "rocky (hidden rocks)"]
    tab = []
    for p in order:
        for kg in LOADS:
            a = v08[(v08.ptype == p) & (v08.payload_kg == kg)]
            c = clean[(clean.speed_cmd == 0.8) & (clean.ptype == p) & (clean.payload_kg == kg)]
            tab.append({"patch type": p, "payload_kg": kg, "runs": len(a),
                        "power_kw": c.power_w.mean() / 1000, "speed_mps": c.v.mean(),
                        "wh_per_km": c.j_per_m.mean() / 3.6, "wh_per_km_kg": c.wh_per_km_kg.mean(),
                        "copper_share": (c.E_copper / c.E_electric).mean(),
                        "fall_pct": 100 * a.fell.mean(), "stall_pct": 100 * a.stalled.mean()})  # fmt: skip
    tab = pd.DataFrame(tab)
    tab.to_csv(out / "patch_types.csv", index=False)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.6))
    for p in order:
        t = tab[tab["patch type"] == p]
        ax[0].plot(t.payload_kg, t.wh_per_km, "o-", label=p)
        ax[1].plot(t.payload_kg, t.fall_pct + t.stall_pct, "o-", label=p)
    ax[0].set(xlabel="payload (kg)", ylabel="battery energy (Wh per km)", title="Energy per km by patch type (0.8 m/s)")
    ax[1].set(xlabel="payload (kg)", ylabel="% of 18 m crossings with a fall or stall",
              title="Trouble per crossing by patch type")
    for a in ax:
        a.grid(alpha=0.3); a.legend(fontsize=8)
    fig.suptitle(TAG, fontsize=10); fig.tight_layout(); fig.savefig(out / "e3_patch_types.png", dpi=120)
    plt.close(fig)

    # 4. map with routes
    M = np.load(route_prefix + "_maps.npz")
    R = np.load(route_prefix + "_routes.npz")
    rt = pd.read_csv(route_prefix + "_routes.csv").set_index("route")
    w0, n0, org, half = float(M["w0"]), float(M["n0"]), M["origin"], float(M["half"])
    h, w = M["z"].shape
    ext = [w0, w0 + 2 * w, n0 - 2 * h, n0]
    fig, ax = plt.subplots(1, 2, figsize=(16, 7.2))
    for a, key, ttl, lab in ((ax[0], "j_per_m", "Battery energy to walk east (Wh per km, 0.8 m/s)", "Wh/km"),
                             (ax[1], "usd_per_m", "Price of each metre, best speed ($ per km, log)", "$/km")):
        arr = M[key] * (1 / 3.6 if key == "j_per_m" else 1000)
        if key == "usd_per_m":
            im = a.imshow(np.log10(arr), extent=ext, cmap="magma_r", vmin=np.log10(np.nanpercentile(arr, 2)),
                          vmax=np.log10(np.nanpercentile(arr, 98)))
            cb = fig.colorbar(im, ax=a, shrink=0.8); cb.set_label("log10 " + lab)
        else:
            im = a.imshow(arr, extent=ext, cmap="viridis", vmin=np.nanpercentile(arr, 2),
                          vmax=np.nanpercentile(arr, 98))
            cb = fig.colorbar(im, ax=a, shrink=0.8); cb.set_label(lab)
        a.contour(np.linspace(ext[0], ext[1], w), np.linspace(ext[3], ext[2], h), M["z"], 12,
                  colors="w", linewidths=0.3, alpha=0.5)
        for name, col in (("shortest", "#ffffff"), ("least_energy", "#59a14f"), ("fastest", "#f28e2b"),
                          ("old_least_cost", "#76b7b2"), ("least_usd", "#e15759")):
            if f"xy_{name}" not in R:
                continue
            xy = R[f"xy_{name}"] + org
            r = rt.loc[name]
            a.plot(xy[:, 0], xy[:, 1], color=col, lw=2.2 if name == "least_usd" else 1.4,
                   label=f"{name}: {r.length_m:.0f} m, {r.kwh * 1000:.0f} Wh, ${r.usd:,.0f}")
        a.set(xlim=(org[0] - 15, org[0] + 2 * half - 5), ylim=(org[1] - half, org[1] + half), title=ttl,
              xlabel="UTM east (m)", ylabel="UTM north (m)")
        a.legend(fontsize=7, loc="lower left")
    fig.suptitle("Job A, Quincy lidar. Predicted per trip at 60 kg. " + TAG, fontsize=9)
    fig.tight_layout(); fig.savefig(out / "e4_route_map.png", dpi=120)
    plt.close(fig)

    # 5. route prices: predicted vs walked
    from route_cost import rates
    import yaml

    rate = rates(yaml.safe_load(open("data/interim/cost/prices_estimate.yaml")))
    v = pd.read_csv(val_csv)
    v["usd_time"] = (v.time_min / 60 + (v.falls + v.stalls) * rate["assist_h"]) * rate["per_h"]
    v["usd_energy"] = v.E_electric / 3.6e6 * rate["kwh"]
    v["usd_fall"] = v.falls * rate["fall"]
    v["usd"] = v.usd_time + v.usd_energy + v.usd_fall
    sv = v.groupby("candidate").agg(trips=("seed", "size"), clean=("clean", "mean"), falls=("falls", "mean"),
                                    stalls=("stalls", "mean"), time_min=("time_min", "mean"),
                                    kwh=("E_electric", lambda e: e.mean() / 3.6e6),
                                    usd_time=("usd_time", "mean"), usd_energy=("usd_energy", "mean"),
                                    usd_fall=("usd_fall", "mean"), usd=("usd", "mean"),
                                    route_m=("route_m", "first"))  # fmt: skip
    sv.to_csv(out / "routes_walked.csv")
    names = [n for n in ("shortest", "fastest", "least_energy", "old_least_cost", "least_usd") if n in sv.index]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.8))
    x = np.arange(len(names))
    ax[0].bar(x - 0.2, rt.loc[names].at08_usd, 0.4, label="predicted (effort model)", color="#bab0ac")
    ax[0].bar(x + 0.2, sv.loc[names].usd, 0.4, label=f"walked ({int(sv.trips.iloc[0])} trips each)", color="#e15759")
    ax[0].set_yscale("log")
    ax[0].set(xticks=x, xticklabels=names, ylabel="$ per trip (log)", title="Price per trip at 60 kg, 0.8 m/s")
    ax[0].legend(fontsize=8)
    ax[1].bar(x - 0.2, rt.loc[names].at08_kwh * 1000, 0.4, label="predicted", color="#bab0ac")
    ax[1].bar(x + 0.2, sv.loc[names].kwh * 1000, 0.4, label="walked", color="#4e79a7")
    ax[1].set(xticks=x, xticklabels=names, ylabel="battery energy per trip (Wh)", title="Energy per trip")
    ax[1].legend(fontsize=8)
    bottom = np.zeros(len(names))
    for c, col, lab in (("usd_time", "#4e79a7", "time (robot + operator)"), ("usd_energy", "#59a14f", "electricity"),
                        ("usd_fall", "#e15759", "falls")):
        ax[2].bar(x, sv.loc[names][c], bottom=bottom, color=col, label=lab)
        bottom += sv.loc[names][c].to_numpy()
    for i, n in enumerate(names):
        ax[2].text(i, bottom[i], f"{100 * sv.loc[n].clean:.0f} % clean", ha="center", va="bottom", fontsize=8)
    ax[2].set(xticks=x, xticklabels=names, ylabel="$ per trip, walked", title="What each trip's price is made of")
    ax[2].legend(fontsize=8)
    for a in ax:
        a.tick_params(axis="x", labelrotation=20, labelsize=8)
    fig.suptitle(TAG + " · prices ESTIMATE (C_fall $2,000 ASSUMPTION)", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "e5_route_prices.png", dpi=120)
    plt.close(fig)
    print(sv.round(3).to_string())
    print(tab.round(3).to_string(index=False))


if __name__ == "__main__":
    sys.path.insert(0, "data/interim/cost/scripts")
    main(*sys.argv[1:6])
