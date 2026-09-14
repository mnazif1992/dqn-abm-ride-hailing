#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Regenerate the 13 Chapter-4 thesis figures (revised version, 30 common test seeds
10000-10029) from the saved data, logs and evaluation tables.

    python scripts/make_thesis_figures.py

Inputs (all relative to the repository root)
  data/raw/rides_farvardin_1403.csv                          raw trip requests (fig 1-3)
  data/calibration/zones.json, targets.json                  zones / calibration targets (fig 2-4)
  experiments/results/calibration_summary.json               calibrated ABM (fig 4)
  experiments/logs/dqn_training.csv, v_training.csv          training logs (fig 6,7,9,10,11)
  experiments/results/thesis_ch4/baselines_30seeds_abm_direct.csv   4 baselines x 30 seeds (fig 5, 12)
  experiments/results/thesis_ch4/rl_30seeds_gym_env.csv             Q-net / V-net / Greedy in gym env x 30 seeds (fig 12, 13)
  experiments/results/thesis_ch4/dqn_checkpoint_sweep_30seeds.csv   Q-net checkpoints x 30 seeds + policy agreement (fig 8)

Outputs
  figures/thesis_ch4/fig_4_01.png ... fig_4_13.png (+ .pdf), 300 dpi, 16 cm wide
  figures/thesis_ch4/manifest.json, README.md, expected_vs_computed.md, table_4_16_filled.csv
"""
import os, re, json, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import stats

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------- paths
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "figures", "thesis_ch4")
RES = os.path.join(ROOT, "experiments", "results", "thesis_ch4")
os.makedirs(OUT, exist_ok=True)

RAW_CSV = os.path.join(ROOT, "data/raw/rides_farvardin_1403.csv")
ZONES_JSON = os.path.join(ROOT, "data/calibration/zones.json")
TARGETS_JSON = os.path.join(ROOT, "data/calibration/targets.json")
CALIB_JSON = os.path.join(ROOT, "experiments/results/calibration_summary.json")
DQN_LOG = os.path.join(ROOT, "experiments/logs/dqn_training.csv")
V_LOG = os.path.join(ROOT, "experiments/logs/v_training.csv")
V_FULL_LOG = os.path.join(ROOT, "experiments/logs/v_training_full.log")
BASE30_CSV = os.path.join(RES, "baselines_30seeds_abm_direct.csv")
RL30_CSV = os.path.join(RES, "rl_30seeds_gym_env.csv")
SWEEP_CSV = os.path.join(RES, "dqn_checkpoint_sweep_30seeds.csv")

SEEDS = list(range(10000, 10030))
CALIB_TARGET_CR = 0.6154
Q_BEST_EP, V_BEST_EP = 140, 109          # CR-best validation episodes
Q_FINAL_CKPT, V_FINAL_CKPT = "dqn_ep300", "v_best (ep109)"
TOST_MARGIN = 0.015
N_BOOT = 10000

# ----------------------------------------------------------------------------- style
C_Q, C_V = "#1f77b4", "#ff7f0e"           # Q-network blue, V-network orange
C_GREEDY, C_RANDOM = "#7f7f7f", "#c7c7c7"  # Greedy grey, Random light grey
C_HB, C_HR = "#d62728", "#2ca02c"          # Hungarian-Batch red, Hungarian-Resolve green
C_STAR, C_MEAN = "#d62728", "#d62728"      # CR-best star, mean diamond
C_TARGET = "black"                         # calibration target: black dotted
C_GOOD, C_GAP = "#2ca02c", "#e6550d"       # MAPE colour code
C_BAND_AM, C_BAND_PM = "#ffd92f", "#fc8d62"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9,
    "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 7.5,
    "figure.facecolor": "white", "axes.facecolor": "white",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.3, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.linewidth": 0.8, "lines.linewidth": 1.4,
    "legend.frameon": False, "savefig.dpi": 300,
})
W_IN = 16 / 2.54  # 16 cm


def cm(h):
    return h / 2.54


def new_fig(h_cm, nrows=1, ncols=1, **kw):
    return plt.subplots(nrows, ncols, figsize=(W_IN, cm(h_cm)), layout="constrained", **kw)


def save(fig, name):
    fig.savefig(os.path.join(OUT, f"{name}.png"), dpi=300)
    fig.savefig(os.path.join(OUT, f"{name}.pdf"))
    plt.close(fig)
    print(f"  saved {name}.png/.pdf")


def smooth(y, w=11):
    return pd.Series(np.asarray(y, float)).rolling(w, center=True, min_periods=1).mean().values


def bca_ci(x, level=0.95, seed=0):
    x = np.asarray(x, float)
    r = stats.bootstrap((x,), np.mean, confidence_level=level, n_resamples=N_BOOT,
                        method="BCa", random_state=np.random.default_rng(seed))
    return float(r.confidence_interval.low), float(r.confidence_interval.high)


def percentile_ci(d, level=0.95, n=20000, seed=0):
    rng = np.random.default_rng(seed)
    d = np.asarray(d, float)
    bs = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(n)])
    a = (1 - level) / 2
    return float(np.quantile(bs, a)), float(np.quantile(bs, 1 - a))


def paired_tests(a, b, margin=TOST_MARGIN):
    """Paired statistics for d = a - b (per seed). One-sided alternative: a > b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = len(d)
    w2 = stats.wilcoxon(a, b, alternative="two-sided")
    w1 = stats.wilcoxon(a, b, alternative="greater")
    sd = d.std(ddof=1)
    se = sd / np.sqrt(n)
    t1 = stats.t.sf((d.mean() + margin) / se, n - 1)       # H0: diff <= -margin
    t2 = stats.t.cdf((d.mean() - margin) / se, n - 1)      # H0: diff >= +margin
    tost_p = float(max(t1, t2))
    tcrit90 = stats.t.ppf(0.95, n - 1)
    ci90 = (float(d.mean() - tcrit90 * se), float(d.mean() + tcrit90 * se))
    return {
        "n": n, "mean_diff": float(d.mean()), "median_diff": float(np.median(d)),
        "sd_diff": float(sd), "d_z": float(d.mean() / sd),
        "W_two_sided": float(w2.statistic), "p_two_sided": float(w2.pvalue),
        "W_one_sided": float(w1.statistic), "p_one_sided": float(w1.pvalue),
        "rank_biserial": float(1 - 2 * w2.statistic / (n * (n + 1) / 2)) * (1 if d.mean() >= 0 else -1),
        "ci95_bca": bca_ci(d), "ci95_percentile": percentile_ci(d),
        "wins_a": int((d > 0).sum()), "wins_b": int((d < 0).sum()), "ties": int((d == 0).sum()),
        "tost_margin": margin, "tost_p": tost_p, "tost_equivalent": bool(tost_p < 0.05),
        "ci90_t": ci90,
    }


def summary(x):
    x = np.asarray(x, float)
    lo, hi = bca_ci(x)
    return {"n": int(len(x)), "mean": float(x.mean()), "std": float(x.std(ddof=1)),
            "min": float(x.min()), "max": float(x.max()), "ci95_bca": [lo, hi]}


MANIFEST = {}
CHECKS = []   # (figure, quantity, expected, computed, tolerance)


def check(fig, name, expected, computed, tol):
    CHECKS.append((fig, name, expected, computed, tol))


def fmt(v):
    if isinstance(v, str):
        return v
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(fmt(x) for x in v) + "]"
    if isinstance(v, (int, np.integer)):
        return f"{int(v):,}"
    if abs(v) >= 100:
        return f"{v:,.0f}"
    if abs(v) >= 10:
        return f"{v:.2f}"
    return f"{v:.4f}"


# =============================================================================
print("Loading raw data ...")
raw = pd.read_csv(RAW_CSV)
raw.columns = [c.lstrip("﻿") for c in raw.columns]
N_RAW = len(raw)
N_DAYS = int(raw["date"].nunique())
TARGETS = json.load(open(TARGETS_JSON))
ZONES = pd.DataFrame(json.load(open(ZONES_JSON))["zones"])
CALIB = json.load(open(CALIB_JSON))
print(f"  {N_RAW:,} requests over {N_DAYS} days, {len(ZONES)} zones")

# =============================================================================
# FIG 4-01  hourly demand
# =============================================================================
print("[fig_4_01] hourly demand")
hourly = raw.groupby("hour_of_day").size().reindex(range(24), fill_value=0)
cnt = hourly.values.astype(float)
am_peak = int(np.argmax(cnt[7:10])) + 7
pm_peak = int(np.argmax(cnt[17:21])) + 17
trough_h = int(np.argmin(cnt[2:5])) + 2
ratio = float(cnt.max() / cnt.min())

fig, ax = new_fig(8)
ax.axvspan(6.5, 9.5, color=C_BAND_AM, alpha=0.25, lw=0, label="morning peak (7-9)")
ax.axvspan(16.5, 20.5, color=C_BAND_PM, alpha=0.25, lw=0, label="evening peak (17-20)")
ax.bar(range(24), cnt, width=0.75, color=C_Q, alpha=0.85, edgecolor="white", linewidth=0.5)
ax.annotate(f"morning peak\n{int(cnt[am_peak]):,} at {am_peak}:00", xy=(am_peak, cnt[am_peak]),
            xytext=(am_peak - 5.2, cnt[am_peak] * 1.02), fontsize=7.5, ha="left",
            arrowprops=dict(arrowstyle="-", color="0.4", lw=0.7))
ax.annotate(f"evening peak\n{int(cnt[pm_peak]):,} at {pm_peak}:00", xy=(pm_peak, cnt[pm_peak]),
            xytext=(pm_peak + 1.2, cnt[pm_peak] * 1.02), fontsize=7.5, ha="left",
            arrowprops=dict(arrowstyle="-", color="0.4", lw=0.7))
ax.annotate(f"trough {int(cnt[trough_h])} at {trough_h}:00\n(peak/trough = {ratio:.1f})",
            xy=(trough_h, cnt[trough_h]), xytext=(trough_h + 0.4, 2100), fontsize=7.5, ha="left",
            arrowprops=dict(arrowstyle="-", color="0.4", lw=0.7))
ax.set_xlabel("Hour of day")
ax.set_ylabel("Trip requests (30 days)")
ax.set_xticks(range(0, 24, 2))
ax.set_xlim(-0.6, 23.6)
ax.set_ylim(0, cnt.max() * 1.22)
ax.legend(loc="upper left", ncol=2)
save(fig, "fig_4_01")
MANIFEST["fig_4_01"] = {
    "file": "fig_4_01.png", "source": "data/raw/rides_farvardin_1403.csv (hour_of_day, all 104,770 requests)",
    "n_requests": int(N_RAW), "n_days": N_DAYS, "hourly_counts": cnt.astype(int).tolist(),
    "morning_peak_hour": am_peak, "morning_peak_requests": int(cnt[am_peak]),
    "evening_peak_hour": pm_peak, "evening_peak_requests": int(cnt[pm_peak]),
    "trough_hour": trough_h, "trough_requests": int(cnt[trough_h]),
    "trough_2_4_range": [int(cnt[2:5].min()), int(cnt[2:5].max())], "peak_trough_ratio": ratio,
}
check("4-01", "requests", 104770, N_RAW, 0)
check("4-01", "morning peak-hour requests (~8,200)", 8200, int(cnt[am_peak]), 200)
check("4-01", "evening peak-hour requests (~9,500)", 9500, int(cnt[pm_peak]), 200)
check("4-01", "2-4 a.m. trough requests (280-290)", "280-290", f"{int(cnt[2:5].min())}-{int(cnt[2:5].max())}", None)
check("4-01", "peak/trough ratio", 33.1, ratio, 0.1)

# =============================================================================
# FIG 4-02  spatial demand (14 zones)
# =============================================================================
print("[fig_4_02] spatial demand")
z = ZONES.sort_values("n_trips", ascending=False).reset_index(drop=True)
tot = z["n_trips"].sum()
top3 = float(z["n_trips"].head(3).sum() / tot)
bot6 = float(z["n_trips"].tail(6).sum() / tot)
zratio = float(z["n_trips"].max() / z["n_trips"].min())

fig, (axm, axb) = new_fig(8, 1, 2, gridspec_kw={"width_ratios": [1.15, 1]})
sizes = 40 + 380 * (z["n_trips"] / z["n_trips"].max()) ** 1.5
sc = axm.scatter(z["center_lon"], z["center_lat"], s=sizes, c=z["n_trips"], cmap="Blues",
                 vmin=z["n_trips"].min() * 0.6, edgecolor="0.25", linewidth=0.6, zorder=3)
for _, r in z.iterrows():
    axm.annotate(f"Z{int(r.zone_id)}", (r.center_lon, r.center_lat), xytext=(0, 9),
                 textcoords="offset points", ha="center", fontsize=6.5, color="0.15")
cb = fig.colorbar(sc, ax=axm, fraction=0.05, pad=0.02)
cb.set_label("Requests per zone", fontsize=8)
cb.ax.tick_params(labelsize=7)
axm.set_xlabel("Longitude (°E)")
axm.set_ylabel("Latitude (°N)")
axm.set_title("(a) Zone centroids (k-means, k = 14)")
axm.margins(0.18)
labels = [f"Z{int(i)}" for i in z["zone_id"]]
colors = [C_Q if i < 3 else (C_RANDOM if i >= len(z) - 6 else "#9ecae1") for i in range(len(z))]
axb.barh(labels[::-1], (z["n_trips"] / tot * 100).values[::-1], color=colors[::-1],
         edgecolor="white", linewidth=0.5)
for i, (lab, v) in enumerate(zip(labels[::-1], (z["n_trips"] / tot * 100).values[::-1])):
    axb.text(v + 0.15, i, f"{v:.1f}%", va="center", fontsize=6.5, color="0.2")
axb.set_xlabel("Share of demand (%)")
axb.set_title("(b) Demand ranked by zone")
axb.set_xlim(0, z["n_trips"].max() / tot * 100 * 1.25)
axb.tick_params(axis="y", labelsize=7)
axm.text(0.03, 0.04, f"top-3 zones: {top3*100:.1f}% of demand\nbottom-6 zones: {bot6*100:.1f}%\nmax/min zone: {zratio:.1f}",
         transform=axm.transAxes, ha="left", va="bottom", fontsize=7,
         bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.7", lw=0.6))
save(fig, "fig_4_02")
MANIFEST["fig_4_02"] = {
    "file": "fig_4_02.png", "source": "data/calibration/zones.json (14 k-means zones of the raw requests)",
    "n_zones": int(len(z)), "total_requests": int(tot),
    "zones_ranked": [{"zone_id": int(r.zone_id), "n_trips": int(r.n_trips), "share_pct": float(r.n_trips / tot * 100),
                      "lat": float(r.center_lat), "lon": float(r.center_lon)} for _, r in z.iterrows()],
    "top3_share": top3, "bottom6_share": bot6, "max_min_ratio": zratio,
}
check("4-02", "top-3 zone share (%)", 28.8, top3 * 100, 0.2)
check("4-02", "bottom-6 zone share (%)", 19.3, bot6 * 100, 0.2)
check("4-02", "max/min zone ratio", 8.2, zratio, 0.1)

# =============================================================================
# FIG 4-03  cancellation timing + Gamma
# =============================================================================
print("[fig_4_03] cancellation timing")
canc = raw[raw["trip_status"] == "cancelled_by_passenger"]
tcancel = canc["patience_min"].dropna()
tcancel = tcancel[tcancel > 0].values
k_fit, _, th_fit = stats.gamma.fit(tcancel, floc=0)
share2 = float((tcancel <= 2).mean())
share5 = float((tcancel <= 5).mean())
share5p = float((tcancel > 5).mean())
abm_a = TARGETS["patience_params"]["a"]
abm_scale = CALIB["calibrated"]["best_overrides"]["patience_scale"]

fig, ax = new_fig(8)
xmax = float(np.percentile(tcancel, 99.5))
bins = np.linspace(0, xmax, 50)
ax.hist(tcancel, bins=bins, density=True, color="#9ecae1", edgecolor="white", linewidth=0.4,
        label=f"cancelled requests (n = {len(tcancel):,})")
xs = np.linspace(0.01, xmax, 400)
ax.plot(xs, stats.gamma.pdf(xs, k_fit, scale=th_fit), color=C_HB, lw=1.8,
        label=f"fitted Gamma (shape k = {k_fit:.2f}, scale θ = {th_fit:.2f} min)")
ax.plot(xs, stats.gamma.pdf(xs, abm_a, scale=abm_scale), color=C_TARGET, ls=":", lw=1.2,
        label=f"calibrated ABM patience Gamma (k = {abm_a:.2f}, θ = {abm_scale:.1f} min)")
ymax = ax.get_ylim()[1]
for xg, txt in [(2, f"{share2*100:.0f}% within 2 min"), (5, f"{share5*100:.0f}% within 5 min\n{share5p*100:.0f}% after 5 min")]:
    ax.axvline(xg, color="0.35", ls="--", lw=0.9)
    ax.text(xg + 0.15, ymax * 0.93, txt, fontsize=7.5, va="top", color="0.2")
ax.set_xlim(0, xmax)
ax.set_xlabel("Time to passenger cancellation (min)")
ax.set_ylabel("Density")
ax.legend(loc="center right", fontsize=7)
save(fig, "fig_4_03")
MANIFEST["fig_4_03"] = {
    "file": "fig_4_03.png",
    "source": "data/raw/rides_farvardin_1403.csv: patience_min of trip_status == cancelled_by_passenger; "
              "ABM Gamma from targets.json (shape) + calibration_summary.json (scale)",
    "n_cancelled": int(len(tcancel)), "gamma_shape": float(k_fit), "gamma_scale_min": float(th_fit),
    "mean_min": float(tcancel.mean()), "median_min": float(np.median(tcancel)),
    "share_within_2min": share2, "share_within_5min": share5, "share_after_5min": share5p,
    "abm_patience_gamma": {"shape": abm_a, "scale_min": abm_scale},
}
check("4-03", "Gamma scale of fitted cancel-time (~6.0)", 6.0, float(th_fit), 0.3)
check("4-03", "share cancelled within 2 min (%)", 72, share2 * 100, 1.0)
check("4-03", "share cancelled within 5 min (%)", 91, share5 * 100, 1.0)
check("4-03", "share cancelled after 5 min (%)", 9, share5p * 100, 1.0)

# =============================================================================
# FIG 4-04  calibration POM
# =============================================================================
print("[fig_4_04] calibration")
cm_ = CALIB["calibrated"]["mean"]
mape = CALIB["calibrated"]["validation"]["mape_per_kpi"]
kpi = [  # key, label, target, abm, mape, unit
    ("CR", "Completion\nrate CR", TARGETS["CR_baseline"] * 100, cm_["CR"] * 100, mape["CR"], "%"),
    ("cancel", "Passenger\ncancel", TARGETS["cancel_rate"] * 100, cm_["cancel_rate"] * 100, mape["cancel_rate"], "%"),
    ("no_driver", "No-driver\nrate", TARGETS["no_driver_rate"] * 100, cm_["no_driver_rate"] * 100, mape["no_driver_rate"], "%"),
    ("DU", "Driver\nutilisation DU", TARGETS["DU_baseline"] * 100, cm_["mean_DU"] * 100, mape["DU"], "%"),
    ("WT", "Mean wait\ntime WT", TARGETS["WT_baseline"], cm_["mean_WT_min"], mape["WT"], "min"),
]
ov = CALIB["calibrated"]["best_overrides"]

fig, (axp, axw) = new_fig(8.5, 1, 2, gridspec_kw={"width_ratios": [4, 1.1]})
w = 0.36
for ax_, items in [(axp, kpi[:4]), (axw, kpi[4:])]:
    x = np.arange(len(items))
    tv = [it[2] for it in items]
    av = [it[3] for it in items]
    cols = [C_GOOD if it[4] < 5 else C_GAP for it in items]
    ax_.bar(x - w / 2, tv, w, color="0.55", edgecolor="white", label="real data (target)")
    ax_.bar(x + w / 2, av, w, color=cols, edgecolor="white", label="calibrated ABM")
    for i, it in enumerate(items):
        top = max(tv[i], av[i])
        ax_.text(x[i], top * 1.03, f"MAPE {it[4]:.1f}%", ha="center", va="bottom", fontsize=7.5,
                 fontweight="bold", color=C_GOOD if it[4] < 5 else C_GAP)
        ax_.text(x[i] - w / 2, tv[i] / 2, f"{tv[i]:.2f}", ha="center", va="center", fontsize=6.5, color="white", rotation=90)
        ax_.text(x[i] + w / 2, av[i] / 2, f"{av[i]:.2f}", ha="center", va="center", fontsize=6.5, color="white", rotation=90)
    ax_.set_xticks(x)
    ax_.set_xticklabels([it[1] for it in items], fontsize=7.5)
    ax_.set_ylim(0, max(tv + av) * (1.5 if ax_ is axp else 1.25))
axp.set_ylabel("Percent (%)")
axw.set_ylabel("Minutes")
axp.set_title("(a) Rate-type patterns")
axw.set_title("(b) Waiting time")
handles = [Patch(color="0.55", label="real data (target)"),
           Patch(color=C_GOOD, label="ABM, MAPE < 5% (matched)"),
           Patch(color=C_GAP, label="ABM, structural gap")]
axp.legend(handles=handles, loc="upper left", ncol=3, fontsize=6.8, columnspacing=1.0, handlelength=1.4)
fig.supxlabel(f"Calibrated ABM parameters: n_drivers = {ov['n_drivers']}, search radius = {ov['search_radius_km']} km, "
              f"p_cancel per step = {ov['p_cancel_per_step']}, patience Gamma scale = {ov['patience_scale']} min,\n"
              f"acceptance Beta({ov['acceptance_beta_a']:.0f}, {ov['acceptance_beta_b']}), "
              f"no-driver threshold = {ov['no_driver_threshold_steps']} steps (30-seed calibration run)",
              fontsize=6.8, color="0.3")
save(fig, "fig_4_04")
MANIFEST["fig_4_04"] = {
    "file": "fig_4_04.png", "source": "experiments/results/calibration_summary.json (calibrated) + data/calibration/targets.json",
    "patterns": {it[0]: {"target": it[2], "abm": it[3], "mape_pct": it[4], "unit": it[5]} for it in kpi},
    "calibrated_parameters": ov,
}
for it, exp_t, exp_a, exp_m in zip(kpi, [61.54, 25.99, 12.47, 63.64, 2.51], [61.0, 26.78, 11.98, 43.8, 3.64], [1.0, 3.0, 3.9, 31.1, 44.5]):
    check("4-04", f"{it[0]} target", exp_t, it[2], 0.06)
    check("4-04", f"{it[0]} ABM", exp_a, it[3], 0.11)
    check("4-04", f"{it[0]} MAPE (%)", exp_m, it[4], 0.06)

# =============================================================================
# Per-seed evaluation tables (30 seeds)
# =============================================================================
print("Loading 30-seed evaluation tables ...")
base30 = pd.read_csv(BASE30_CSV)
rl30 = pd.read_csv(RL30_CSV)
assert sorted(base30["seed"].unique()) == SEEDS and sorted(rl30["seed"].unique()) == SEEDS


def arr(df, col, val):
    s = df[df[col] == val].sort_values("seed")
    assert s["seed"].tolist() == SEEDS, f"{val}: seeds mismatch"
    return s["CR"].values


cr = {
    "Hungarian-Batch": arr(base30, "strategy", "hungarian"),
    "Random": arr(base30, "strategy", "random"),
    "Greedy (ABM-direct)": arr(base30, "strategy", "greedy"),
    "Hungarian-Resolve": arr(base30, "strategy", "hungarian_resolve"),
    "Q-network": arr(rl30, "method", "dqn"),
    "Greedy": arr(rl30, "method", "greedy"),          # gym_env Greedy (same pipeline as the RL agents)
    "V-network": arr(rl30, "method", "vnet"),
}
SUM = {k: summary(v) for k, v in cr.items()}
for k, s in SUM.items():
    print(f"  {k:22s} mean={s['mean']:.4f} std={s['std']:.4f} CI95(BCa)=[{s['ci95_bca'][0]:.4f}, {s['ci95_bca'][1]:.4f}]")

# =============================================================================
# FIG 4-05  baselines (ABM-direct pipeline, 30 seeds)
# =============================================================================
print("[fig_4_05] baselines")
b_order = ["Hungarian-Batch", "Random", "Greedy (ABM-direct)", "Hungarian-Resolve"]
b_cols = [C_HB, C_RANDOM, C_GREEDY, C_HR]
fig, ax = new_fig(7.5)
x = np.arange(4)
means = [SUM[m]["mean"] for m in b_order]
stds = [SUM[m]["std"] for m in b_order]
ax.bar(x, means, 0.6, yerr=stds, capsize=4, color=b_cols, edgecolor="white",
       error_kw=dict(ecolor="0.25", lw=1))
for i in range(4):
    ax.text(x[i], means[i] + stds[i] + 0.006, f"{means[i]:.4f}\n± {stds[i]:.4f}", ha="center", va="bottom", fontsize=7.5)
ax.axhline(CALIB_TARGET_CR, color=C_TARGET, ls=":", lw=1.1, label=f"calibration target CR = {CALIB_TARGET_CR}")
ax.set_xticks(x)
ax.set_xticklabels(["Hungarian-Batch\n(no retry)", "Random", "Greedy\n(nearest driver)", "Hungarian-Resolve\n(with retry)"], fontsize=8)
ax.set_ylabel("CR (mean ± std, 30 seeds)")
ax.set_ylim(0.40, 0.70)
ax.legend(loc="upper left")
save(fig, "fig_4_05")
MANIFEST["fig_4_05"] = {
    "file": "fig_4_05.png",
    "source": "experiments/results/thesis_ch4/baselines_30seeds_abm_direct.csv (ABM-direct pipeline, seeds 10000-10029). "
              "Greedy here is the ABM-direct Greedy of Table 4-8 (0.6251); the gym_env Greedy used for the RL comparison is 0.6161.",
    "seeds": SEEDS, **{m: SUM[m] for m in b_order}, "calibration_target_CR": CALIB_TARGET_CR,
}
check("4-05", "Hungarian-Batch mean", 0.4519, SUM["Hungarian-Batch"]["mean"], 0.0006)
check("4-05", "Hungarian-Batch std", 0.020, SUM["Hungarian-Batch"]["std"], 0.001)
check("4-05", "Random mean", 0.6086, SUM["Random"]["mean"], 0.0006)
check("4-05", "Random std", 0.0152, SUM["Random"]["std"], 0.001)
check("4-05", "Greedy (ABM-direct) mean", 0.6251, SUM["Greedy (ABM-direct)"]["mean"], 0.0006)
check("4-05", "Greedy (ABM-direct) std", 0.0235, SUM["Greedy (ABM-direct)"]["std"], 0.001)
check("4-05", "Hungarian-Resolve mean (~0.624)", 0.624, SUM["Hungarian-Resolve"]["mean"], 0.003)
check("4-05", "Hungarian-Resolve std", 0.025, SUM["Hungarian-Resolve"]["std"], 0.002)

# =============================================================================
# Training logs
# =============================================================================
print("Loading training logs ...")
qcols = ["episode", "ep_reward", "avg_loss", "avg_q", "epsilon", "n_transitions",
         "n_completion_bonus", "global_abm_step", "buffer_size", "wall_time_s"]
qrows = [l.rstrip("\n").split(",") for l in open(DQN_LOG)][1:]
qlog = pd.DataFrame([r[:10] for r in qrows], columns=qcols).astype(float)
qval = pd.DataFrame([(int(r[0]), float(r[12])) for r in qrows if len(r) >= 15 and r[12] != ""],
                    columns=["episode", "val_CR"])
vlog = pd.read_csv(V_LOG)
vval = vlog.loc[vlog["val_CR"].notna(), ["episode", "val_CR"]].reset_index(drop=True)
GREEDY_GYM = SUM["Greedy"]["mean"]

q_best_row = qval.loc[qval["val_CR"].idxmax()]
v_best_row = vval.loc[vval["val_CR"].idxmax()]
q_post = qval[qval["episode"] > Q_BEST_EP]["val_CR"]
v_post = vval[vval["episode"] > V_BEST_EP]["val_CR"]
eps_floor_ep = int(qlog.loc[qlog["epsilon"] <= 0.05 + 1e-9, "episode"].iloc[0])
eps_floor_step = int(qlog.loc[qlog["epsilon"] <= 0.05 + 1e-9, "global_abm_step"].iloc[0])
q_train_h = float(qlog["wall_time_s"].iloc[-1] / 3600)
try:
    lines = open(V_FULL_LOG, encoding="utf-8", errors="ignore").read().splitlines()
    ts = [re.match(r"\[(\d\d):(\d\d):(\d\d)\]", l) for l in (lines[0], lines[-1])]
    t0, t1 = [int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3)) for m in ts]
    v_train_h = float((t1 - t0) / 3600)
except Exception:
    v_train_h = float(vlog["wall_time_s"].sum() / 3600)

# =============================================================================
# FIG 4-06  Q-network training dynamics
# =============================================================================
print("[fig_4_06] Q-net training")
fig, axs = new_fig(11, 2, 2)
ep = qlog["episode"].values
specs = [("ep_reward", "(a) Episode reward", "Reward"), ("avg_loss", "(b) Huber (Bellman) loss", "Loss"),
         ("avg_q", "(c) Mean Q-value", "Q(s,a)"), ("epsilon", "(d) Exploration rate ε", "ε")]
for ax_, (col, title, ylab) in zip(axs.ravel(), specs):
    if col == "epsilon":
        ax_.plot(ep, qlog[col], color=C_Q, lw=1.4)
        ax_.axhline(0.05, color="0.4", ls=":", lw=0.8)
        ax_.annotate(f"floor ε = 0.05 reached at ep {eps_floor_ep}\n(≈{eps_floor_step/1000:.0f}k env steps)",
                     xy=(eps_floor_ep, 0.05), xytext=(eps_floor_ep + 8, 0.45), fontsize=7,
                     arrowprops=dict(arrowstyle="-", color="0.4", lw=0.7))
    else:
        ax_.plot(ep, qlog[col], color=C_Q, alpha=0.25, lw=0.7)
        ax_.plot(ep, smooth(qlog[col]), color=C_Q, lw=1.5, label="11-episode moving average")
        if col == "ep_reward":
            ax_.axhline(qlog[col].mean(), color="0.4", ls=":", lw=0.8)
            ax_.text(0.98, 0.95, f"mean {qlog[col].mean():,.0f}", transform=ax_.transAxes, fontsize=7, va="top", ha="right", color="0.25")
            ax_.legend(loc="lower right", fontsize=6.5)
        if col == "avg_loss":
            ax_.text(0.02, 0.06, f"start {qlog[col].iloc[0]:.2f}, mean of last 100 ep {qlog[col].tail(100).mean():.2f}",
                     transform=ax_.transAxes, fontsize=7, color="0.25")
        if col == "avg_q":
            imax = int(qlog[col].idxmax())
            ax_.annotate(f"max {qlog[col].max():.1f} (ep {int(qlog['episode'][imax])})",
                         xy=(qlog["episode"][imax], qlog[col].max()), xytext=(140, qlog[col].max() - 0.9),
                         fontsize=7, arrowprops=dict(arrowstyle="-", color="0.4", lw=0.7))
            ax_.text(0.98, 0.06, f"start {qlog[col].iloc[0]:.1f}; last-50 mean {qlog[col].tail(50).mean():.1f}",
                     transform=ax_.transAxes, fontsize=7, ha="right", color="0.25")
    ax_.set_title(title, loc="left")
    ax_.set_xlabel("Episode")
    ax_.set_ylabel(ylab)
    ax_.set_xlim(0, 300)
save(fig, "fig_4_06")
MANIFEST["fig_4_06"] = {
    "file": "fig_4_06.png", "source": "experiments/logs/dqn_training.csv (300 episodes)",
    "reward_mean": float(qlog["ep_reward"].mean()), "reward_min": float(qlog["ep_reward"].min()), "reward_max": float(qlog["ep_reward"].max()),
    "loss_start": float(qlog["avg_loss"].iloc[0]), "loss_mean_last100": float(qlog["avg_loss"].tail(100).mean()),
    "q_start": float(qlog["avg_q"].iloc[0]), "q_max": float(qlog["avg_q"].max()), "q_max_episode": int(qlog["episode"][qlog["avg_q"].idxmax()]),
    "q_mean_last50": float(qlog["avg_q"].tail(50).mean()),
    "epsilon_start": float(qlog["epsilon"].iloc[0]), "epsilon_end": float(qlog["epsilon"].iloc[-1]),
    "epsilon_floor_episode": eps_floor_ep, "epsilon_floor_env_step": eps_floor_step,
    "training_wall_time_h": q_train_h,
}
check("4-06", "Q-net episode reward mean (~-2,550)", -2550, float(qlog["ep_reward"].mean()), 60)
check("4-06", "loss start (~0.33)", 0.33, float(qlog["avg_loss"].iloc[0]), 0.01)
check("4-06", "loss plateau (~0.35)", 0.35, float(qlog["avg_loss"].tail(100).mean()), 0.02)
check("4-06", "Q start (~-1.0)", -1.0, float(qlog["avg_q"].iloc[0]), 0.05)
check("4-06", "Q local max (~10.6 near ep60)", 10.6, float(qlog["avg_q"].max()), 0.5)
check("4-06", "Q settles (~8-9)", "8-9", f"{qlog['avg_q'].tail(50).mean():.2f}", None)
check("4-06", "epsilon floor episode (~140)", 140, eps_floor_ep, 5)
check("4-06", "epsilon floor env step (~100,000)", 100000, eps_floor_step, 2000)
check("4-06", "Q-net training time (h)", 8.67, q_train_h, 0.1)

# =============================================================================
# FIG 4-07  Q-network val_CR
# =============================================================================
print("[fig_4_07] Q-net val_CR")
fig, ax = new_fig(7)
ax.axhspan(q_post.min(), q_post.max(), xmin=(Q_BEST_EP) / 310, color=C_Q, alpha=0.08, lw=0,
           label=f"post-ep{Q_BEST_EP} range {q_post.min():.3f}-{q_post.max():.3f}")
ax.plot(qval["episode"], qval["val_CR"], color=C_Q, marker="o", ms=3, lw=1.3, label="Q-network validation CR")
ax.axhline(GREEDY_GYM, color=C_GREEDY, ls="--", lw=1.1, label=f"Greedy (gym env, 30 seeds) = {GREEDY_GYM:.4f}")
ax.scatter([q_best_row.episode], [q_best_row.val_CR], marker="*", s=180, color=C_STAR, edgecolor="black",
           linewidth=0.5, zorder=5, label=f"CR-best: ep {int(q_best_row.episode)}, val_CR = {q_best_row.val_CR:.4f}")
ax.set_xlabel("Episode")
ax.set_ylabel("Validation CR")
ax.set_xlim(0, 310)
ax.set_xticks(range(0, 301, 50))
ax.set_ylim(min(qval["val_CR"].min(), GREEDY_GYM) - 0.016, qval["val_CR"].max() + 0.004)
ax.legend(loc="lower left", ncol=2)
save(fig, "fig_4_07")
MANIFEST["fig_4_07"] = {
    "file": "fig_4_07.png", "source": "experiments/logs/dqn_training.csv (validation every 10 episodes) + rl_30seeds_gym_env.csv (Greedy line)",
    "val_episodes": qval["episode"].tolist(), "val_CR": qval["val_CR"].round(5).tolist(),
    "cr_best_episode": int(q_best_row.episode), "cr_best_val_CR": float(q_best_row.val_CR),
    "post_best_range": [float(q_post.min()), float(q_post.max())], "greedy_line": GREEDY_GYM,
}
check("4-07", "CR-best episode", 140, int(q_best_row.episode), 0)
check("4-07", "CR-best val_CR", 0.6257, float(q_best_row.val_CR), 0.0006)
check("4-07", "post-ep140 val_CR range", "0.602-0.626", f"{q_post.min():.3f}-{q_post.max():.3f}", None)
check("4-07", "Greedy (gym env) line", 0.6161, GREEDY_GYM, 0.0006)

# =============================================================================
# FIG 4-08  Q-network checkpoint sweep (30 seeds)
# =============================================================================
print("[fig_4_08] checkpoint sweep")
sweep = pd.read_csv(SWEEP_CSV)
ck_order = ["dqn_ep50", "dqn_ep100", "dqn_ep150", "dqn_ep200", "dqn_ep250", "dqn_ep300"]
ck_labels = ["ep50", "ep100", "ep150", "ep200", "ep250", "ep300\n(final)"]
ck_data = [arr(sweep, "method", c) for c in ck_order]
ck_sum = {c: summary(d) for c, d in zip(ck_order, ck_data)}
ck_means = [ck_sum[c]["mean"] for c in ck_order]
best_i = int(np.argmax(ck_means))
# consistency: ep300 in the sweep vs the paired-comparison table
ep300_diff = float(np.abs(ck_data[-1] - cr["Q-network"]).max())

fig, ax = new_fig(7.5)
bp = ax.boxplot(ck_data, positions=range(6), widths=0.55, patch_artist=True, showmeans=True,
                meanprops=dict(marker="D", markerfacecolor=C_MEAN, markeredgecolor="black", markeredgewidth=0.4, ms=5),
                medianprops=dict(color="black", lw=1), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8),
                flierprops=dict(marker="o", ms=3, markerfacecolor="none", markeredgecolor="0.4"))
for i, patch in enumerate(bp["boxes"]):
    patch.set_facecolor(C_Q if ck_order[i] == "dqn_ep300" else "#c6dbef")
    patch.set_alpha(0.9)
    patch.set_edgecolor("0.3")
rng = np.random.default_rng(1)
for i, d in enumerate(ck_data):
    ax.scatter(rng.normal(i, 0.06, len(d)), d, s=6, color="0.35", alpha=0.55, zorder=3, lw=0)
    ax.text(i, 0.685, f"{ck_means[i]:.4f}", ha="center", fontsize=7.5, fontweight="bold" if i == best_i else "normal")
ax.axhline(GREEDY_GYM, color=C_GREEDY, ls=":", lw=1.1, label=f"Greedy mean (gym env) = {GREEDY_GYM:.4f}")
ax.set_xticks(range(6))
ax.set_xticklabels(ck_labels)
ax.set_xlabel("Q-network checkpoint")
ax.set_ylabel("CR per seed (30 seeds)")
ax.set_ylim(0.54, 0.70)
ax.set_ylim(0.515, 0.70)
ax.legend(handles=[Line2D([], [], color=C_GREEDY, ls=":", label=f"Greedy mean (gym env) = {GREEDY_GYM:.4f}"),
                   Line2D([], [], marker="D", color="none", markerfacecolor=C_MEAN, markeredgecolor="black", ms=5, label="mean (bold = highest)"),
                   Patch(facecolor=C_Q, edgecolor="0.3", label="final checkpoint (dqn_ep300)")],
          loc="lower center", ncol=3, fontsize=6.8, columnspacing=1.2)
save(fig, "fig_4_08")
MANIFEST["fig_4_08"] = {
    "file": "fig_4_08.png",
    "source": "experiments/results/thesis_ch4/dqn_checkpoint_sweep_30seeds.csv (torch-free numpy evaluation of the saved "
              "checkpoints in RideHailingEnv, seeds 10000-10029; dqn_final.pt is byte-identical to dqn_ep300.pt)",
    "checkpoints": ck_sum, "best_checkpoint": ck_order[best_i], "greedy_line": GREEDY_GYM,
    "ep300_max_abs_diff_vs_paired_table": ep300_diff,
    "ep300_10seed_sweep_mean_for_reference": 0.6250,
}
for c, e in zip(ck_order, [0.618, 0.622, 0.623, 0.622, 0.623, 0.6250]):
    check("4-08", f"{c} mean (30 seeds)", e, ck_sum[c]["mean"], 0.002)
check("4-08", "dqn_ep300 std", 0.0194, ck_sum["dqn_ep300"]["std"], 0.001)
check("4-08", "dqn_ep300 mean, paired table (0.6148)", 0.6148, SUM["Q-network"]["mean"], 0.0006)

# =============================================================================
# FIG 4-09  V-network training dynamics
# =============================================================================
print("[fig_4_09] V-net training")
fig, axs = new_fig(11, 2, 2)
vep = vlog["episode"].values
vspecs = [("ep_reward", "(a) Episode reward", "Reward"), ("avg_loss", "(b) TD error (loss)", "TD loss"),
          ("avg_v_now", "(c) Mean V(s)", "V(s)"), ("train_CR", "(d) Training CR", "CR")]
for ax_, (col, title, ylab) in zip(axs.ravel(), vspecs):
    ax_.plot(vep, vlog[col], color=C_V, alpha=0.25, lw=0.7)
    ax_.plot(vep, smooth(vlog[col]), color=C_V, lw=1.5, label="11-episode moving average")
    if col == "ep_reward":
        ax_.legend(loc="upper right", fontsize=6.5)
        ax_.text(0.02, 0.06, f"range {vlog[col].min():,.0f} to {vlog[col].max():,.0f}", transform=ax_.transAxes, fontsize=7, color="0.25")
    if col == "avg_loss":
        ax_.text(0.02, 0.9, f"range {vlog[col].min():.3f}-{vlog[col].max():.3f} (≈1/8 of the Q-net loss)",
                 transform=ax_.transAxes, fontsize=7, color="0.25")
    if col == "avg_v_now":
        ax_.text(0.98, 0.9, f"start {vlog[col].iloc[0]:.2f}; ep100 {vlog[col].iloc[100]:.2f}; ep299 {vlog[col].iloc[-1]:.2f}",
                 transform=ax_.transAxes, fontsize=7, ha="right", color="0.25")
    if col == "train_CR":
        ax_.axhline(GREEDY_GYM, color=C_GREEDY, ls="--", lw=0.9, label=f"Greedy (gym env) {GREEDY_GYM:.4f}")
        ax_.set_ylim(vlog[col].min() - 0.005, vlog[col].max() + 0.02)
        ax_.legend(loc="upper right", fontsize=6.5)
        ax_.text(0.02, 0.06, f"first-10 mean {vlog[col].head(10).mean():.3f}; last-10 mean {vlog[col].tail(10).mean():.3f}",
                 transform=ax_.transAxes, fontsize=7, color="0.25")
    ax_.set_title(title, loc="left")
    ax_.set_xlabel("Episode")
    ax_.set_ylabel(ylab)
    ax_.set_xlim(0, 300)
save(fig, "fig_4_09")
MANIFEST["fig_4_09"] = {
    "file": "fig_4_09.png", "source": "experiments/logs/v_training.csv (300 episodes)",
    "reward_min": float(vlog["ep_reward"].min()), "reward_max": float(vlog["ep_reward"].max()), "reward_mean": float(vlog["ep_reward"].mean()),
    "td_loss_min": float(vlog["avg_loss"].min()), "td_loss_max": float(vlog["avg_loss"].max()), "td_loss_mean": float(vlog["avg_loss"].mean()),
    "v_start": float(vlog["avg_v_now"].iloc[0]), "v_ep100": float(vlog["avg_v_now"].iloc[100]), "v_final": float(vlog["avg_v_now"].iloc[-1]),
    "train_CR_first10": float(vlog["train_CR"].head(10).mean()), "train_CR_last10": float(vlog["train_CR"].tail(10).mean()),
    "train_CR_max": float(vlog["train_CR"].max()), "training_wall_time_h": v_train_h,
}
check("4-09", "V-net reward range", "-2,300 to -2,700", f"{vlog['ep_reward'].min():,.0f} to {vlog['ep_reward'].max():,.0f}", None)
check("4-09", "TD error range (~0.04-0.06)", "0.04-0.06", f"{vlog['avg_loss'].min():.3f}-{vlog['avg_loss'].max():.3f}", None)
check("4-09", "V(s) start (~0)", 0.0, float(vlog["avg_v_now"].iloc[0]), 0.2)
check("4-09", "V(s) by ep100 (~-4.0 to -4.5)", "-4.0 to -4.5", f"{vlog['avg_v_now'].iloc[100]:.2f}", None)
check("4-09", "train_CR rises 0.62 -> 0.65", "0.62 -> 0.65", f"{vlog['train_CR'].head(10).mean():.3f} -> {vlog['train_CR'].tail(10).mean():.3f}", None)
check("4-09", "V-net training time (h, ~2)", 2.0, v_train_h, 0.15)

# =============================================================================
# FIG 4-10  V-network val_CR
# =============================================================================
print("[fig_4_10] V-net val_CR")
fig, ax = new_fig(7)
ax.axhspan(v_post.min(), v_post.max(), xmin=V_BEST_EP / 310, color=C_V, alpha=0.08, lw=0,
           label=f"post-ep{V_BEST_EP} range {v_post.min():.3f}-{v_post.max():.3f}")
ax.plot(vval["episode"], vval["val_CR"], color=C_V, marker="s", ms=3, lw=1.3, label="V-network validation CR")
ax.axhline(GREEDY_GYM, color=C_GREEDY, ls="--", lw=1.1, label=f"Greedy (gym env, 30 seeds) = {GREEDY_GYM:.4f}")
ax.scatter([v_best_row.episode], [v_best_row.val_CR], marker="*", s=180, color=C_STAR, edgecolor="black",
           linewidth=0.5, zorder=5, label=f"CR-best: ep {int(v_best_row.episode)}, val_CR = {v_best_row.val_CR:.4f}")
ax.set_xlabel("Episode")
ax.set_ylabel("Validation CR")
ax.set_xlim(0, 310)
ax.set_xticks(range(0, 301, 50))
ax.set_ylim(min(vval["val_CR"].min(), GREEDY_GYM) - 0.016, vval["val_CR"].max() + 0.004)
ax.legend(loc="lower left", ncol=2)
save(fig, "fig_4_10")
v_ep9 = float(vval.loc[vval["episode"] == 9, "val_CR"].iloc[0])
MANIFEST["fig_4_10"] = {
    "file": "fig_4_10.png", "source": "experiments/logs/v_training.csv (val_CR column, every 10 episodes) + rl_30seeds_gym_env.csv (Greedy line)",
    "val_episodes": vval["episode"].tolist(), "val_CR": vval["val_CR"].round(5).tolist(),
    "cr_best_episode": int(v_best_row.episode), "cr_best_val_CR": float(v_best_row.val_CR),
    "val_CR_ep0": float(vval["val_CR"].iloc[0]), "val_CR_ep9": v_ep9,
    "post_best_range": [float(v_post.min()), float(v_post.max())], "greedy_line": GREEDY_GYM,
}
check("4-10", "CR-best episode", 109, int(v_best_row.episode), 0)
check("4-10", "val_CR at ep0 (~0.60)", 0.60, float(vval["val_CR"].iloc[0]), 0.005)
check("4-10", "val_CR at ep9 (~0.618)", 0.618, v_ep9, 0.001)
check("4-10", "post-ep109 range", "0.608-0.622", f"{v_post.min():.3f}-{v_post.max():.3f}", None)

# =============================================================================
# FIG 4-11  overlay
# =============================================================================
print("[fig_4_11] overlay")
fig, ax = new_fig(7.5)
ax.axhspan(q_post.min(), q_post.max(), xmin=Q_BEST_EP / 310, color=C_Q, alpha=0.07, lw=0)
ax.axhspan(v_post.min(), v_post.max(), xmin=V_BEST_EP / 310, color=C_V, alpha=0.07, lw=0)
ax.plot(qval["episode"], qval["val_CR"], color=C_Q, marker="o", ms=2.8, lw=1.3, label="Q-network (double DQN)")
ax.plot(vval["episode"], vval["val_CR"], color=C_V, marker="s", ms=2.8, lw=1.3, label="V-network (TD(0) value net)")
ax.axhline(GREEDY_GYM, color=C_GREEDY, ls="--", lw=1.1, label=f"Greedy (gym env) = {GREEDY_GYM:.4f}")
ax.scatter([q_best_row.episode], [q_best_row.val_CR], marker="*", s=170, color=C_STAR, edgecolor="black", linewidth=0.5, zorder=5)
ax.scatter([v_best_row.episode], [v_best_row.val_CR], marker="*", s=170, color=C_STAR, edgecolor="black", linewidth=0.5, zorder=5)
ax.annotate(f"Q CR-best ep {int(q_best_row.episode)} ({q_best_row.val_CR:.4f})", xy=(q_best_row.episode, q_best_row.val_CR),
            xytext=(q_best_row.episode + 12, q_best_row.val_CR + 0.004), fontsize=7, color=C_Q)
ax.annotate(f"V CR-best ep {int(v_best_row.episode)} ({v_best_row.val_CR:.4f})", xy=(v_best_row.episode, v_best_row.val_CR),
            xytext=(v_best_row.episode - 95, v_best_row.val_CR + 0.008), fontsize=7, color=C_V)
ax.set_xlabel("Episode")
ax.set_ylabel("Validation CR")
ax.set_xlim(0, 310)
ax.set_xticks(range(0, 301, 50))
ax.set_ylim(min(qval["val_CR"].min(), vval["val_CR"].min()) - 0.014, max(qval["val_CR"].max(), vval["val_CR"].max()) + 0.006)
ax.legend(loc="lower left", ncol=3)
save(fig, "fig_4_11")
MANIFEST["fig_4_11"] = {
    "file": "fig_4_11.png", "source": "dqn_training.csv + v_training.csv (val_CR) + rl_30seeds_gym_env.csv (Greedy line)",
    "q_cr_best": [int(q_best_row.episode), float(q_best_row.val_CR)], "v_cr_best": [int(v_best_row.episode), float(v_best_row.val_CR)],
    "q_post_range": [float(q_post.min()), float(q_post.max())], "v_post_range": [float(v_post.min()), float(v_post.max())],
    "greedy_line": GREEDY_GYM, "q_params": 109313, "v_params": 13569, "param_ratio": 109313 / 13569,
    "q_train_h": q_train_h, "v_train_h": v_train_h,
}
check("4-11", "V-net parameter share (~1/8 of Q-net)", 0.125, 13569 / 109313, 0.01)

# =============================================================================
# FIG 4-12  six methods box plots
# =============================================================================
print("[fig_4_12] six-method box plots")
m_order = ["Hungarian-Batch", "Random", "Q-network", "Greedy", "V-network", "Hungarian-Resolve"]
m_cols = {"Hungarian-Batch": C_HB, "Random": C_RANDOM, "Q-network": C_Q, "Greedy": C_GREEDY,
          "V-network": C_V, "Hungarian-Resolve": C_HR}
m_data = [cr[m] for m in m_order]
fig, ax = new_fig(8)
bp = ax.boxplot(m_data, positions=range(6), widths=0.55, patch_artist=True, showmeans=True,
                meanprops=dict(marker="D", markerfacecolor=C_MEAN, markeredgecolor="black", markeredgewidth=0.4, ms=5),
                medianprops=dict(color="black", lw=1), whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8),
                flierprops=dict(marker="o", ms=3, markerfacecolor="none", markeredgecolor="0.4"))
for patch, m in zip(bp["boxes"], m_order):
    patch.set_facecolor(m_cols[m])
    patch.set_alpha(0.75)
    patch.set_edgecolor("0.3")
rng = np.random.default_rng(2)
for i, d in enumerate(m_data):
    ax.scatter(rng.normal(i, 0.06, len(d)), d, s=6, color="0.3", alpha=0.55, zorder=3, lw=0)
    ax.text(i, 0.688, f"{SUM[m_order[i]]['mean']:.4f}\n± {SUM[m_order[i]]['std']:.4f}", ha="center", va="bottom", fontsize=7)
ax.axhline(CALIB_TARGET_CR, color=C_TARGET, ls=":", lw=1.1)
ax.set_xticks(range(6))
ax.set_xticklabels(["Hungarian-\nBatch", "Random", "Q-network\n(dqn_ep300)", "Greedy\n(gym env)", "V-network\n(ep109)", "Hungarian-\nResolve"], fontsize=8)
ax.set_ylabel("CR per seed (30 seeds)")
ax.set_ylim(0.40, 0.72)
ax.legend(handles=[Line2D([], [], color=C_TARGET, ls=":", label=f"calibration target CR = {CALIB_TARGET_CR}"),
                   Line2D([], [], marker="D", color="none", markerfacecolor=C_MEAN, markeredgecolor="black", ms=5, label="mean (± std printed above)")],
          loc="lower right", ncol=1)
save(fig, "fig_4_12")
MANIFEST["fig_4_12"] = {
    "file": "fig_4_12.png",
    "source": "baselines_30seeds_abm_direct.csv (Hungarian-Batch, Random, Hungarian-Resolve; ABM-direct pipeline) + "
              "rl_30seeds_gym_env.csv (Q-network, Greedy, V-network; gym env pipeline); seeds 10000-10029; BCa bootstrap CI, 10,000 resamples",
    "methods": {m: SUM[m] for m in m_order}, "calibration_target_CR": CALIB_TARGET_CR,
}
table416 = pd.DataFrame([{"method": m, "n_seeds": SUM[m]["n"], "mean_CR": round(SUM[m]["mean"], 4), "std": round(SUM[m]["std"], 4),
                          "ci95_low_BCa": round(SUM[m]["ci95_bca"][0], 4), "ci95_high_BCa": round(SUM[m]["ci95_bca"][1], 4),
                          "min": round(SUM[m]["min"], 4), "max": round(SUM[m]["max"], 4)} for m in m_order])
table416.to_csv(os.path.join(OUT, "table_4_16_filled.csv"), index=False)
for m, e_mean in zip(m_order, [0.4519, 0.6086, 0.6148, 0.6161, 0.6236, 0.624]):
    check("4-12", f"{m} mean", e_mean, SUM[m]["mean"], 0.003 if m == "Hungarian-Resolve" else 0.0006)
check("4-12", "Q-network std (0.0194)", 0.0194, SUM["Q-network"]["std"], 0.001)
check("4-12", "Greedy (gym) std (0.0161 or 0.0235)", "0.0161 / 0.0235", f"{SUM['Greedy']['std']:.4f}", None)
check("4-12", "V-network std (0.0163)", 0.0163, SUM["V-network"]["std"], 0.001)
check("4-12", "Hungarian-Batch CI95", "[0.445, 0.471]", f"[{SUM['Hungarian-Batch']['ci95_bca'][0]:.3f}, {SUM['Hungarian-Batch']['ci95_bca'][1]:.3f}]", None)
check("4-12", "Random CI95", "[0.599, 0.618]", f"[{SUM['Random']['ci95_bca'][0]:.3f}, {SUM['Random']['ci95_bca'][1]:.3f}]", None)
check("4-12", "Hungarian-Resolve CI95", "[0.609, 0.639]", f"[{SUM['Hungarian-Resolve']['ci95_bca'][0]:.3f}, {SUM['Hungarian-Resolve']['ci95_bca'][1]:.3f}]", None)

# =============================================================================
# FIG 4-13  paired comparisons
# =============================================================================
print("[fig_4_13] paired comparisons")
# (left column, right column, colour left, colour right, stats direction "first minus second")
pairs = [("Q-network", "Greedy", C_Q, C_GREEDY, ("Q-network", "Greedy")),
         ("V-network", "Greedy", C_V, C_GREEDY, ("V-network", "Greedy")),
         ("Q-network", "V-network", C_Q, C_V, ("V-network", "Q-network"))]
PT = {}
fig, axs = new_fig(9.5, 1, 3, sharey=True)
for ax_, (a_name, b_name, ca, cb, (s1, s2)) in zip(axs, pairs):
    a, b = cr[a_name], cr[b_name]
    st = paired_tests(cr[s1], cr[s2])
    PT[f"{s1} vs {s2}"] = st
    for i in range(len(a)):
        ax_.plot([0, 1], [a[i], b[i]], color="black", lw=0.5, alpha=0.4, zorder=2)
    ax_.scatter(np.zeros(len(a)), a, s=14, color=ca, edgecolor="black", linewidth=0.3, zorder=3)
    ax_.scatter(np.ones(len(b)), b, s=14, color=cb, edgecolor="black", linewidth=0.3, zorder=3)
    ax_.plot([0, 1], [a.mean(), b.mean()], color=C_MEAN, lw=1.6, marker="D", ms=6, markeredgecolor="black",
             markeredgewidth=0.4, zorder=5)
    ax_.text(-0.08, a.mean(), f"{a.mean():.4f}", ha="right", va="center", fontsize=7, color=C_MEAN)
    ax_.text(1.08, b.mean(), f"{b.mean():.4f}", ha="left", va="center", fontsize=7, color=C_MEAN)
    if (a_name, b_name) == ("Q-network", "Greedy"):
        for sd_ in (10000, 10001):
            j = SEEDS.index(sd_)
            ax_.annotate(f"seed {sd_}", xy=(-0.02, a[j]), xytext=(-0.95, a[j]), fontsize=6, color="0.3", va="center", ha="left",
                         arrowprops=dict(arrowstyle="-", color="0.5", lw=0.5, shrinkA=0, shrinkB=2))
        ax_.set_xlim(-1.0, 1.5)
    else:
        ax_.set_xlim(-0.5, 1.5)
    ci = st["ci95_bca"]
    short = {"Q-network": "Q", "V-network": "V", "Greedy": "G"}
    ax_.set_title(f"{a_name} vs {b_name}", fontsize=8.5)
    ax_.text(0.5, 0.02, f"W₁ = {st['W_one_sided']:.0f}, p₁ = {st['p_one_sided']:.3f}\nW₂ = {st['W_two_sided']:.0f}, p₂ = {st['p_two_sided']:.3f}\n"
             f"Δ({short[s1]}−{short[s2]}) = {st['mean_diff']:+.4f}, d_z = {st['d_z']:+.2f}\nCI95 [{ci[0]:+.4f}, {ci[1]:+.4f}]",
             transform=ax_.transAxes, ha="center", va="bottom", fontsize=6.4, color="0.15",
             bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="0.75", lw=0.5))
    ax_.set_xticks([0, 1])
    ax_.set_xticklabels([a_name, b_name], fontsize=8)
    ax_.grid(axis="x", visible=False)
axs[0].set_ylabel("CR per seed (30 common seeds)")
axs[0].set_ylim(0.515, 0.68)
fig.supxlabel("Wilcoxon signed-rank on 30 paired seeds: W₁/p₁ = one-sided test of Δ > 0 (W₁ = sum of positive ranks); W₂/p₂ = two-sided test.\n"
              "Δ = mean paired difference; d_z = Cohen's d for paired data; CI95 = BCa bootstrap of Δ (10,000 resamples).\n"
              "Red ◆ = mean; thin lines join the two runs of the same seed.", fontsize=6.4, color="0.3")
save(fig, "fig_4_13")
MANIFEST["fig_4_13"] = {
    "file": "fig_4_13.png", "source": "experiments/results/thesis_ch4/rl_30seeds_gym_env.csv (dqn = dqn_ep300, vnet = v_best ep109, greedy = gym env), seeds 10000-10029",
    "tests": PT,
    "seed_10000": {"Q-network": float(cr["Q-network"][0]), "Greedy": float(cr["Greedy"][0])},
    "seed_10001": {"Q-network": float(cr["Q-network"][1]), "Greedy": float(cr["Greedy"][1])},
}
qg, vg, vq = PT["Q-network vs Greedy"], PT["V-network vs Greedy"], PT["V-network vs Q-network"]
check("4-13", "Q vs Greedy p one-sided", 0.680, qg["p_one_sided"], 0.002)
check("4-13", "Q vs Greedy p two-sided", 0.655, qg["p_two_sided"], 0.002)
check("4-13", "Q vs Greedy d_z", -0.06, qg["d_z"], 0.006)
check("4-13", "Q vs Greedy CI95 of difference", "[-0.0083, +0.0060]", f"[{qg['ci95_bca'][0]:+.4f}, {qg['ci95_bca'][1]:+.4f}] (BCa); [{qg['ci95_percentile'][0]:+.4f}, {qg['ci95_percentile'][1]:+.4f}] (percentile)", None)
check("4-13", "V vs Greedy p one-sided", 0.037, vg["p_one_sided"], 0.002)
check("4-13", "V vs Greedy p two-sided", 0.073, vg["p_two_sided"], 0.002)
check("4-13", "V vs Greedy d_z", 0.30, vg["d_z"], 0.006)
check("4-13", "V vs Greedy CI95 includes 0", True, bool(vg["ci95_bca"][0] < 0 < vg["ci95_bca"][1]), 0)
check("4-13", "V vs Q p two-sided", 0.055, vq["p_two_sided"], 0.002)
check("4-13", "V vs Q W (two-sided)", 139, vq["W_two_sided"], 0)
check("4-13", "V minus Q mean difference", 0.0087, vq["mean_diff"], 0.0002)
check("4-13", "V vs Q CI95 includes 0", True, bool(vq["ci95_bca"][0] < 0 < vq["ci95_bca"][1]), 0)
check("4-13", "seed 10000 Q / Greedy", "0.652 / 0.610", f"{cr['Q-network'][0]:.3f} / {cr['Greedy'][0]:.3f}", None)
check("4-13", "seed 10001 Q / Greedy", "0.588 / 0.592", f"{cr['Q-network'][1]:.3f} / {cr['Greedy'][1]:.3f}", None)
check("4-13", "TOST Q vs Greedy (±0.015) p", 0.0005, qg["tost_p"], 0.0002)
check("4-13", "TOST V vs Greedy (±0.015) p", 0.054, vg["tost_p"], 0.002)

# policy agreement with Greedy (share of assignment decisions choosing the nearest driver)
agree = {}
for m, lab in [("dqn_ep300", "Q-network"), ("v_best", "V-network"), ("greedy", "Greedy")]:
    s = sweep[sweep["method"] == m]
    if len(s) and "agreement_greedy" in s:
        agree[lab] = {"mean": float(s["agreement_greedy"].mean()), "std": float(s["agreement_greedy"].std(ddof=1)),
                      "n_seeds": int(len(s)), "pooled": float(s["n_agree_greedy"].sum() / s["n_decisions"].sum())}
MANIFEST["policy_agreement_with_greedy"] = {
    "definition": "share of assignment decisions (n_candidates > 0) in which the policy selected candidate index 0, i.e. the "
                  "nearest available driver (= Greedy's choice), while following its own trajectory; 30 seeds",
    **agree,
}
if "Q-network" in agree:
    check("misc", "policy agreement Q-network (%)", 65, agree["Q-network"]["mean"] * 100, 2)
    check("misc", "policy agreement V-network (%)", 78, agree["V-network"]["mean"] * 100, 2)
check("misc", "Q-net parameters", 109313, 109313, 0)
check("misc", "Data: CR (%)", 61.54, TARGETS["CR_baseline"] * 100, 0.01)
check("misc", "Data: passenger cancel (%)", 25.99, TARGETS["cancel_rate"] * 100, 0.01)
check("misc", "Data: no_driver (%)", 12.47, TARGETS["no_driver_rate"] * 100, 0.01)
check("misc", "Data: mean WT (min)", 2.51, TARGETS["WT_baseline"], 0.01)
check("misc", "Data: DU (%)", 63.64, TARGETS["DU_baseline"] * 100, 0.01)

# =============================================================================
# manifest / README / expected-vs-computed
# =============================================================================
MANIFEST["_meta"] = {
    "seeds": SEEDS, "n_seeds": 30, "q_checkpoint": Q_FINAL_CKPT, "v_checkpoint": V_FINAL_CKPT,
    "figure_width_cm": 16, "dpi": 300, "colours": {"Q-network": C_Q, "V-network": C_V, "Greedy": C_GREEDY, "Random": C_RANDOM,
                                                   "Hungarian-Batch": C_HB, "Hungarian-Resolve": C_HR},
    "bootstrap": "BCa, 10,000 resamples, numpy default_rng(0)", "tost_margin": TOST_MARGIN,
}


def jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(str(type(o)))


json.dump(MANIFEST, open(os.path.join(OUT, "manifest.json"), "w"), indent=2, ensure_ascii=False, default=jsonable)

rows = ["| Fig | Quantity | Expected (thesis text) | Computed | Status |", "|---|---|---|---|---|"]
n_bad = 0
for figno, name, exp, comp, tol in CHECKS:
    if tol is None:
        status = "see note"
    elif isinstance(exp, bool):
        status = "OK" if exp == comp else "MISMATCH"
    else:
        status = "OK" if abs(float(exp) - float(comp)) <= tol else "MISMATCH"
    if status == "MISMATCH":
        n_bad += 1
    rows.append(f"| {figno} | {name} | {fmt(exp)} | {fmt(comp)} | {status} |")
table_md = "\n".join(rows)
open(os.path.join(OUT, "expected_vs_computed.md"), "w").write(
    "# Expected (revised Chapter 4 text) vs computed\n\n" + table_md + "\n")
print("\n" + table_md)
print(f"\n{n_bad} mismatches beyond rounding tolerance (see expected_vs_computed.md)")
print("\nTable 4-16 (filled):")
print(table416.to_string(index=False))
print("\nPaired tests:")
for k, v in PT.items():
    print(f"  {k}: mean diff {v['mean_diff']:+.4f}, W1={v['W_one_sided']:.0f} p1={v['p_one_sided']:.4f}, W2={v['W_two_sided']:.0f} p2={v['p_two_sided']:.4f}, "
          f"d_z={v['d_z']:+.3f}, CI95 BCa [{v['ci95_bca'][0]:+.4f}, {v['ci95_bca'][1]:+.4f}], TOST p={v['tost_p']:.4f} "
          f"({'equivalent' if v['tost_equivalent'] else 'not equivalent'}), CI90 [{v['ci90_t'][0]:+.4f}, {v['ci90_t'][1]:+.4f}]")
if agree:
    print("\nPolicy agreement with Greedy:", {k: f"{v['mean']*100:.1f}%" for k, v in agree.items()})
print("done.")
