"""
====================================================================
step10_paper_figures.py  —  Publication-Quality Figures for Phase 2 (SUMO)
====================================================================
PURPOSE
-------
Generate all figures, tables and charts needed for the research paper
from the Phase-2 SUMO results stored in the results/ JSON files.

FIGURES PRODUCED
----------------
  Fig 1  — Training curves: episode reward vs episode
             (single-agent and multi-agent, high and low traffic)
  Fig 2  — Waiting-time convergence during training
             (WT per episode, smoothed, both modes side-by-side)
  Fig 3  — Table 1 bar chart: WT comparison across all 4 controllers
             (side-by-side high vs low traffic)
  Fig 4  — Queue length comparison bar chart (same layout as Fig 3)
  Fig 5  — EVP impact: grouped bars showing EV waiting time
             EVP ON vs EVP OFF for each controller
  Fig 6  — EVP presence activity: heatmap / stacked bar
             showing EV-presence percentage during evaluation
  Fig 7  — Improvement ratio: how much RL beats Fixed-Time (%)
             (heat-table style, both modes)
  Fig 8  — Combined learning progress radar chart
             (multi-axis showing reward, WT, convergence speed)

INPUT FILES  (from results/)
-----------------------------
  sumo_table1_low.json          (Table 1 results, low traffic)
  sumo_table1_high.json         (Table 1 results, high traffic)
  sumo_single_history_low.json  (single-agent training history, low)
  sumo_single_history_high.json (single-agent training history, high)
  sumo_multi_history_low.json   (multi-agent training history, low)
  sumo_multi_history_high.json  (multi-agent training history, high)
  demo_eval_low.json            (demo evaluation results, low)
  evp_results_low.json          (EVP evaluation, low)   — optional
  evp_results_high.json         (EVP evaluation, high)  — optional

OUTPUT
------
  results/fig1_training_rewards.png
  results/fig2_wt_convergence.png
  results/fig3_wt_bar_table1.png
  results/fig4_ql_bar_table1.png
  results/fig5_evp_wt_comparison.png
  results/fig6_evp_presence.png
  results/fig7_improvement_table.png
  results/fig8_radar.png
  results/paper_summary_table.csv    (LaTeX-ready summary)

HOW TO RUN
----------
  cd phase2_sumo
  python step10_paper_figures.py

  All JSON input files must exist in results/.
  EVP figures are skipped gracefully if evp_results_*.json are absent.

====================================================================
"""

import os
import sys
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")          # no display required; saves PNGs
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator
import warnings
warnings.filterwarnings("ignore")

# ── path setup ───────────────────────────────────────────────────────
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
_RESULTS_DIR = os.path.join(_THIS_DIR, "results")

os.makedirs(_RESULTS_DIR, exist_ok=True)

# ════════════════════════════════════════════════════════════════════
#  STYLE CONSTANTS  (IEEE / ACM paper quality)
# ════════════════════════════════════════════════════════════════════
FONT_FAMILY  = "DejaVu Sans"
TITLE_SIZE   = 13
LABEL_SIZE   = 11
TICK_SIZE    = 9
LEGEND_SIZE  = 9
DPI          = 200         # 200 dpi for paper; use 300 for final submission

# Colour palette — accessible (works in greyscale too)
C_FIXED      = "#e63946"   # red
C_ACTUATED   = "#f4a261"   # orange
C_SINGLE     = "#457b9d"   # blue
C_MULTI      = "#2a9d8f"   # teal / green
C_EVP_ON     = "#2a9d8f"
C_EVP_OFF    = "#e63946"
C_LOW        = "#457b9d"
C_HIGH       = "#e63946"

CTRL_COLORS  = {
    "Fixed-Time":       C_FIXED,
    "Actuated":         C_ACTUATED,
    "Single-RL":        C_SINGLE,
    "Decentralized-RL": C_MULTI,
}

plt.rcParams.update({
    "font.family":       FONT_FAMILY,
    "font.size":         LABEL_SIZE,
    "axes.titlesize":    TITLE_SIZE,
    "axes.labelsize":    LABEL_SIZE,
    "xtick.labelsize":   TICK_SIZE,
    "ytick.labelsize":   TICK_SIZE,
    "legend.fontsize":   LEGEND_SIZE,
    "axes.grid":         True,
    "grid.alpha":        0.3,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "figure.dpi":        DPI,
})


# ════════════════════════════════════════════════════════════════════
#  UTILITY FUNCTIONS
# ════════════════════════════════════════════════════════════════════
def load_json(filename: str) -> dict | None:
    path = os.path.join(_RESULTS_DIR, filename)
    if not os.path.exists(path):
        print(f"  [WARN] File not found (skipping): {path}")
        return None
    with open(path, "r") as f:
        return json.load(f)


def smooth(values, window=10):
    """Simple moving-average smoother."""
    if len(values) < window:
        return values
    result = []
    for i in range(len(values)):
        lo = max(0, i - window // 2)
        hi = min(len(values), i + window // 2 + 1)
        result.append(np.mean(values[lo:hi]))
    return result


def save_fig(fig, name: str):
    path = os.path.join(_RESULTS_DIR, name)
    fig.savefig(path, bbox_inches="tight", dpi=DPI)
    plt.close(fig)
    print(f"  [OK] Saved → {path}")


# ════════════════════════════════════════════════════════════════════
#  FIG 1 — Training reward curves (4-panel)
# ════════════════════════════════════════════════════════════════════
def fig1_training_rewards():
    print("\n[Fig 1] Training reward curves ...")

    data = {
        ("single", "low"):  load_json("sumo_single_history_low.json"),
        ("single", "high"): load_json("sumo_single_history_high.json"),
        ("multi",  "low"):  load_json("sumo_multi_history_low.json"),
        ("multi",  "high"): load_json("sumo_multi_history_high.json"),
    }

    if all(v is None for v in data.values()):
        print("  [SKIP] No training history files found.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("DQN Training Reward Curves — SUMO Grid Network", fontsize=TITLE_SIZE + 1)

    configs = [
        (("single", "low"),  axes[0, 0], "Single-Agent  |  Low Traffic",  "episode_rewards", C_SINGLE),
        (("single", "high"), axes[0, 1], "Single-Agent  |  High Traffic", "episode_rewards", C_SINGLE),
        (("multi",  "low"),  axes[1, 0], "Multi-Agent   |  Low Traffic",  "episode_total_rewards", C_MULTI),
        (("multi",  "high"), axes[1, 1], "Multi-Agent   |  High Traffic", "episode_total_rewards", C_MULTI),
    ]

    for (agent, mode), ax, title, key, color in configs:
        d = data[(agent, mode)]
        if d is None:
            ax.set_title(f"{title}\n(data unavailable)")
            continue

        raw     = d.get(key, [])
        if not raw:
            ax.set_title(f"{title}\n(no data)")
            continue

        episodes = list(range(1, len(raw) + 1))
        smoothed = smooth(raw, window=15)

        ax.plot(episodes, raw,      color=color, alpha=0.25, linewidth=0.8, label="Raw")
        ax.plot(episodes, smoothed, color=color, alpha=0.90, linewidth=1.8, label="Smoothed (w=15)")

        # mark best episode
        best_idx = int(np.argmax(smoothed))
        ax.axvline(best_idx + 1, color="grey", linestyle="--", linewidth=0.8, alpha=0.6)
        ax.text(best_idx + 2, smoothed[best_idx], f"Best ep.{best_idx+1}",
                fontsize=7, color="grey")

        ax.set_title(title)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Total Episode Reward")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=8))
        ax.legend(loc="lower right")

    fig.tight_layout()
    save_fig(fig, "fig1_training_rewards.png")


# ════════════════════════════════════════════════════════════════════
#  FIG 2 — Waiting-time convergence during training
# ════════════════════════════════════════════════════════════════════
def fig2_wt_convergence():
    print("\n[Fig 2] Waiting-time convergence ...")

    data = {
        ("single", "low"):  load_json("sumo_single_history_low.json"),
        ("single", "high"): load_json("sumo_single_history_high.json"),
        ("multi",  "low"):  load_json("sumo_multi_history_low.json"),
        ("multi",  "high"): load_json("sumo_multi_history_high.json"),
    }

    # Also load Table 1 baselines to draw reference lines
    t1_low  = load_json("sumo_table1_low.json")
    t1_high = load_json("sumo_table1_high.json")

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Waiting-Time Convergence During SUMO Training", fontsize=TITLE_SIZE + 1)

    for col_idx, (mode, ax) in enumerate([("low", axes[0]), ("high", axes[1])]):
        t1 = t1_low if mode == "low" else t1_high

        single_d = data[("single", mode)]
        multi_d  = data[("multi",  mode)]

        if single_d is not None:
            wt_s = single_d.get("total_wt", [])
            if wt_s:
                eps_s = list(range(1, len(wt_s) + 1))
                ax.plot(eps_s, wt_s,          color=C_SINGLE, alpha=0.2, linewidth=0.7)
                ax.plot(eps_s, smooth(wt_s, 15), color=C_SINGLE, linewidth=2.0,
                        label="Single-RL (training)")

        if multi_d is not None:
            wt_m = multi_d.get("total_wt", [])
            if wt_m:
                eps_m = list(range(1, len(wt_m) + 1))
                ax.plot(eps_m, wt_m,           color=C_MULTI, alpha=0.2, linewidth=0.7)
                ax.plot(eps_m, smooth(wt_m, 15), color=C_MULTI, linewidth=2.0,
                        label="Decentralized-RL (training)")

        # reference horizontal lines for baselines
        if t1:
            for ctrl, style, color in [
                ("Fixed-Time",  "--", C_FIXED),
                ("Actuated",    ":",  C_ACTUATED),
            ]:
                val = t1.get(ctrl, {}).get("WT(s)", None)
                if val is not None:
                    ax.axhline(val, color=color, linestyle=style, linewidth=1.3,
                               alpha=0.8, label=f"{ctrl} baseline")

        ax.set_title(f"{'Low' if mode == 'low' else 'High'} Traffic ({mode})")
        ax.set_xlabel("Training Episode")
        ax.set_ylabel("Total Waiting Time per Episode (s)")
        ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    save_fig(fig, "fig2_wt_convergence.png")


# ════════════════════════════════════════════════════════════════════
#  FIG 3 — Table 1 bar chart: waiting time
# ════════════════════════════════════════════════════════════════════
def fig3_wt_bar_table1():
    print("\n[Fig 3] Table 1 — Waiting Time bar chart ...")

    t1_low  = load_json("sumo_table1_low.json")
    t1_high = load_json("sumo_table1_high.json")
    demo    = load_json("demo_eval_low.json")      # optional additional source

    if t1_low is None and t1_high is None:
        print("  [SKIP] No Table 1 data found.")
        return

    controllers = ["Fixed-Time", "Actuated", "Single-RL", "Decentralized-RL"]
    colors      = [CTRL_COLORS[c] for c in controllers]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    fig.suptitle("Table 1: Total Waiting Time — SUMO Grid Network", fontsize=TITLE_SIZE + 1)

    datasets = [
        (t1_low,  axes[0], "Low Traffic  (500 veh/h)"),
        (t1_high, axes[1], "High Traffic (1000 veh/h)"),
    ]

    for data, ax, title in datasets:
        if data is None:
            ax.set_title(f"{title}\n(data unavailable)")
            continue

        wt_vals = [data.get(c, {}).get("WT(s)", 0) for c in controllers]
        x       = np.arange(len(controllers))
        bars    = ax.bar(x, wt_vals, color=colors, width=0.55, edgecolor="white",
                         linewidth=0.5, zorder=3)

        # value labels on bars
        for bar, val in zip(bars, wt_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(wt_vals) * 0.01,
                    f"{val:,}", ha="center", va="bottom", fontsize=8, fontweight="bold")

        # improvement annotation: Decentralized vs Fixed-Time
        ft_val   = data.get("Fixed-Time",       {}).get("WT(s)", 1)
        dec_val  = data.get("Decentralized-RL", {}).get("WT(s)", None)
        if dec_val and ft_val:
            improv = (1 - dec_val / ft_val) * 100
            ax.annotate(
                f"↓{improv:.1f}% vs\nFixed-Time",
                xy=(x[-1], dec_val), xytext=(x[-1] + 0.6, dec_val + max(wt_vals) * 0.1),
                fontsize=8, color=C_MULTI,
                arrowprops=dict(arrowstyle="->", color=C_MULTI, lw=1.0),
            )

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(controllers, rotation=15, ha="right")
        ax.set_ylabel("Total Waiting Time (s)")
        ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(
            lambda v, _: f"{int(v):,}"))

    fig.tight_layout()
    save_fig(fig, "fig3_wt_bar_table1.png")


# ════════════════════════════════════════════════════════════════════
#  FIG 4 — Table 1 bar chart: queue length
# ════════════════════════════════════════════════════════════════════
def fig4_ql_bar_table1():
    print("\n[Fig 4] Table 1 — Queue Length bar chart ...")

    t1_low  = load_json("sumo_table1_low.json")
    t1_high = load_json("sumo_table1_high.json")

    if t1_low is None and t1_high is None:
        print("  [SKIP] No Table 1 data found.")
        return

    controllers = ["Fixed-Time", "Actuated", "Single-RL", "Decentralized-RL"]
    colors      = [CTRL_COLORS[c] for c in controllers]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    fig.suptitle("Table 1: Total Queue Length — SUMO Grid Network", fontsize=TITLE_SIZE + 1)

    datasets = [
        (t1_low,  axes[0], "Low Traffic  (500 veh/h)"),
        (t1_high, axes[1], "High Traffic (1000 veh/h)"),
    ]

    for data, ax, title in datasets:
        if data is None:
            ax.set_title(f"{title}\n(data unavailable)")
            continue

        ql_vals = [data.get(c, {}).get("QL", 0) for c in controllers]
        x       = np.arange(len(controllers))
        bars    = ax.bar(x, ql_vals, color=colors, width=0.55, edgecolor="white",
                         linewidth=0.5, zorder=3)

        for bar, val in zip(bars, ql_vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(ql_vals) * 0.01,
                    f"{val:,}", ha="center", va="bottom", fontsize=8, fontweight="bold")

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(controllers, rotation=15, ha="right")
        ax.set_ylabel("Total Queue Length (vehicles)")

    # shared legend
    patches = [mpatches.Patch(color=CTRL_COLORS[c], label=c) for c in controllers]
    fig.legend(handles=patches, loc="lower center", ncol=4, fontsize=9,
               bbox_to_anchor=(0.5, -0.04))

    fig.tight_layout()
    save_fig(fig, "fig4_ql_bar_table1.png")


# ════════════════════════════════════════════════════════════════════
#  FIG 5 — EVP impact: EV waiting time ON vs OFF
# ════════════════════════════════════════════════════════════════════
def fig5_evp_wt_comparison():
    print("\n[Fig 5] EVP impact — EV waiting time comparison ...")

    evp_low  = load_json("evp_results_low.json")
    evp_high = load_json("evp_results_high.json")

    if evp_low is None and evp_high is None:
        print("  [SKIP] evp_results_*.json not found.")
        print("         Run step9_evp_evaluation.py first, then re-run this script.")
        return

    controllers = ["Fixed-Time", "Actuated", "Single-RL", "Decentralized-RL"]
    fig, axes   = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("EVP Impact: Emergency Vehicle Waiting Time\n(EVP Enabled vs Disabled)",
                 fontsize=TITLE_SIZE + 1)

    datasets = [(evp_low, axes[0], "Low Traffic"), (evp_high, axes[1], "High Traffic")]

    for data, ax, title in datasets:
        if data is None:
            ax.set_title(f"{title}\n(data unavailable)")
            continue

        evp_on_vals  = []
        evp_off_vals = []
        labels       = []

        for ctrl in controllers:
            ctrl_data = data.get(ctrl, {})
            on_val  = ctrl_data.get("EVP_ON",  {}).get("ev_total_wt", None)
            off_val = ctrl_data.get("EVP_OFF", {}).get("ev_total_wt", None)
            if on_val is not None and off_val is not None:
                evp_on_vals.append(on_val)
                evp_off_vals.append(off_val)
                labels.append(ctrl)

        if not labels:
            ax.set_title(f"{title}\n(no EVP data)")
            continue

        x      = np.arange(len(labels))
        width  = 0.35
        bars_on  = ax.bar(x - width/2, evp_on_vals,  width, color=C_EVP_ON,  label="EVP Enabled",
                          edgecolor="white", linewidth=0.5, zorder=3)
        bars_off = ax.bar(x + width/2, evp_off_vals, width, color=C_EVP_OFF, label="EVP Disabled",
                          edgecolor="white", linewidth=0.5, zorder=3, alpha=0.85)

        max_val = max(evp_on_vals + evp_off_vals) if (evp_on_vals or evp_off_vals) else 1

        for bars, vals in [(bars_on, evp_on_vals), (bars_off, evp_off_vals)]:
            for bar, val in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max_val * 0.01,
                        f"{val:,.0f}", ha="center", va="bottom", fontsize=7)

        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15, ha="right")
        ax.set_ylabel("Total EV Waiting Time (s)")
        ax.legend()

    fig.tight_layout()
    save_fig(fig, "fig5_evp_wt_comparison.png")


# ════════════════════════════════════════════════════════════════════
#  FIG 6 — EVP presence / override activity
# ════════════════════════════════════════════════════════════════════
def fig6_evp_presence():
    print("\n[Fig 6] EVP presence activity ...")

    evp_low  = load_json("evp_results_low.json")
    evp_high = load_json("evp_results_high.json")

    if evp_low is None and evp_high is None:
        print("  [SKIP] evp_results_*.json not found.")
        return

    controllers = ["Fixed-Time", "Actuated", "Single-RL", "Decentralized-RL"]
    fig, axes   = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("EVP Override Activity: % of Steps with EV Present\n"
                 "(shows how often emergency vehicles entered the network)",
                 fontsize=TITLE_SIZE)

    datasets = [(evp_low, axes[0], "Low Traffic"), (evp_high, axes[1], "High Traffic")]

    for data, ax, title in datasets:
        if data is None:
            ax.set_title(f"{title}\n(data unavailable)")
            continue

        pct_vals = []
        labels   = []
        for ctrl in controllers:
            ctrl_data = data.get(ctrl, {})
            on_data   = ctrl_data.get("EVP_ON", {})
            pct       = on_data.get("ev_presence_pct", None)
            if pct is not None:
                pct_vals.append(pct)
                labels.append(ctrl)

        if not labels:
            ax.set_title(f"{title}\n(no data)")
            continue

        colors = [CTRL_COLORS.get(l, C_SINGLE) for l in labels]
        bars   = ax.bar(labels, pct_vals, color=colors, width=0.55,
                        edgecolor="white", linewidth=0.5, zorder=3)

        for bar, val in zip(bars, pct_vals):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                    f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

        ax.set_title(title)
        ax.set_xlabel("Controller")
        ax.set_ylabel("Steps with EV Present (%)")
        ax.set_ylim(0, max(pct_vals + [5]) * 1.3)
        ax.set_xticklabels(labels, rotation=15, ha="right")

    fig.tight_layout()
    save_fig(fig, "fig6_evp_presence.png")


# ════════════════════════════════════════════════════════════════════
#  FIG 7 — Improvement ratio table (heatmap-style)
# ════════════════════════════════════════════════════════════════════
def fig7_improvement_table():
    print("\n[Fig 7] Improvement ratio heat-table ...")

    t1_low  = load_json("sumo_table1_low.json")
    t1_high = load_json("sumo_table1_high.json")

    if t1_low is None and t1_high is None:
        print("  [SKIP] No Table 1 data found.")
        return

    controllers = ["Fixed-Time", "Actuated", "Single-RL", "Decentralized-RL"]
    modes       = ["Low", "High"]
    t1_data     = {"Low": t1_low, "High": t1_high}
    metrics     = ["WT(s)", "QL"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle("Improvement Over Fixed-Time Baseline (%)\n"
                 "(positive = better; negative = worse)",
                 fontsize=TITLE_SIZE + 1)

    for ax, metric in zip(axes, metrics):
        # Build matrix: rows = controllers (excl. Fixed-Time), cols = modes
        ctrl_show = ["Actuated", "Single-RL", "Decentralized-RL"]
        matrix    = []
        for ctrl in ctrl_show:
            row = []
            for mode in modes:
                d = t1_data.get(mode)
                if d is None:
                    row.append(np.nan)
                    continue
                base = d.get("Fixed-Time", {}).get(metric, None)
                val  = d.get(ctrl, {}).get(metric, None)
                if base and val:
                    pct = (1 - val / base) * 100
                    row.append(pct)
                else:
                    row.append(np.nan)
            matrix.append(row)

        matrix_np = np.array(matrix, dtype=float)
        vmax = np.nanmax(np.abs(matrix_np)) if not np.all(np.isnan(matrix_np)) else 1
        im   = ax.imshow(matrix_np, cmap="RdYlGn", vmin=-vmax, vmax=vmax, aspect="auto")

        ax.set_xticks(range(len(modes)))
        ax.set_xticklabels(modes)
        ax.set_yticks(range(len(ctrl_show)))
        ax.set_yticklabels(ctrl_show)
        ax.set_title(f"Metric: {metric}")

        for i in range(len(ctrl_show)):
            for j in range(len(modes)):
                val = matrix_np[i, j]
                if not np.isnan(val):
                    ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                            fontsize=11, fontweight="bold",
                            color="black" if abs(val) < vmax * 0.6 else "white")

        plt.colorbar(im, ax=ax, shrink=0.85, label="% improvement vs Fixed-Time")

    fig.tight_layout()
    save_fig(fig, "fig7_improvement_table.png")


# ════════════════════════════════════════════════════════════════════
#  FIG 8 — Radar chart: multi-dimension controller comparison
# ════════════════════════════════════════════════════════════════════
def fig8_radar():
    print("\n[Fig 8] Radar chart ...")

    t1_low  = load_json("sumo_table1_low.json")
    t1_high = load_json("sumo_table1_high.json")

    if t1_low is None or t1_high is None:
        print("  [SKIP] Need both low and high Table 1 data.")
        return

    # Build 5-dimension normalised scores for each controller
    # Dimensions: WT_low, WT_high, QL_low, QL_high, convergence_speed
    # All inverted so higher = better
    controllers = ["Fixed-Time", "Actuated", "Single-RL", "Decentralized-RL"]

    wt_low  = np.array([t1_low.get(c,  {}).get("WT(s)", 1) for c in controllers], dtype=float)
    wt_high = np.array([t1_high.get(c, {}).get("WT(s)", 1) for c in controllers], dtype=float)
    ql_low  = np.array([t1_low.get(c,  {}).get("QL",    1) for c in controllers], dtype=float)
    ql_high = np.array([t1_high.get(c, {}).get("QL",    1) for c in controllers], dtype=float)

    def norm_inv(arr):
        """Normalise so best (lowest) = 1, worst = 0."""
        lo, hi = arr.min(), arr.max()
        if hi == lo:
            return np.ones_like(arr)
        return 1 - (arr - lo) / (hi - lo)

    # convergence speed: estimated from training histories
    # proxy: episode at which smoothed reward crosses –200 for single-agent
    def convergence_score(hist_key, reward_key, threshold=-200):
        d = load_json(f"sumo_single_history_{hist_key}.json")
        if d is None:
            return 0.5
        rw = d.get(reward_key, [])
        sm = smooth(rw, 15)
        for i, v in enumerate(sm):
            if v >= threshold:
                return 1 - i / len(sm)   # earlier convergence → higher score
        return 0.0

    conv_low_s  = convergence_score("low",  "episode_rewards")
    conv_high_s = convergence_score("high", "episode_rewards")
    conv_scores = np.array([0.0, 0.0, conv_low_s, (conv_low_s + conv_high_s) / 2])

    scores = np.column_stack([
        norm_inv(wt_low),
        norm_inv(wt_high),
        norm_inv(ql_low),
        norm_inv(ql_high),
        conv_scores,
    ])

    labels = ["WT\n(Low)", "WT\n(High)", "QL\n(Low)", "QL\n(High)", "Convergence\nSpeed"]
    N = len(labels)

    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw={"polar": True})
    fig.suptitle("Multi-Dimension Controller Performance\n(normalised; higher = better)",
                 fontsize=TITLE_SIZE + 1, y=1.02)

    for i, ctrl in enumerate(controllers):
        vals = list(scores[i]) + [scores[i][0]]
        ax.plot(angles, vals, linewidth=2, color=CTRL_COLORS[ctrl], label=ctrl)
        ax.fill(angles, vals, alpha=0.10, color=CTRL_COLORS[ctrl])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 1)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.5", "0.75", "1.0"], fontsize=7)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15), fontsize=9)

    save_fig(fig, "fig8_radar.png")


# ════════════════════════════════════════════════════════════════════
#  BONUS: FIG 9 — side-by-side reward comparison (single vs multi)
# ════════════════════════════════════════════════════════════════════
def fig9_single_vs_multi():
    print("\n[Fig 9] Single vs Multi-Agent learning curves ...")

    data = {
        ("single", "low"):  load_json("sumo_single_history_low.json"),
        ("single", "high"): load_json("sumo_single_history_high.json"),
        ("multi",  "low"):  load_json("sumo_multi_history_low.json"),
        ("multi",  "high"): load_json("sumo_multi_history_high.json"),
    }

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Single-Agent vs Multi-Agent: Reward Convergence Comparison",
                 fontsize=TITLE_SIZE + 1)

    for ax, mode in zip(axes, ["low", "high"]):
        sd = data[("single", mode)]
        md = data[("multi",  mode)]

        if sd is not None:
            rw_s = sd.get("episode_rewards", [])
            if rw_s:
                ax.plot(range(1, len(rw_s)+1), smooth(rw_s, 15),
                        color=C_SINGLE, linewidth=2.0, label="Single-Agent (smoothed)")

        if md is not None:
            rw_m = md.get("episode_total_rewards", [])
            if rw_m:
                ax.plot(range(1, len(rw_m)+1), smooth(rw_m, 15),
                        color=C_MULTI, linewidth=2.0, label="Decentralized-RL (smoothed)")

        ax.set_title(f"{'Low' if mode == 'low' else 'High'} Traffic")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Total Episode Reward (smoothed)")
        ax.legend()
        ax.axhline(0, color="grey", linestyle="--", linewidth=0.8, alpha=0.5)

    fig.tight_layout()
    save_fig(fig, "fig9_single_vs_multi.png")


# ════════════════════════════════════════════════════════════════════
#  SUMMARY CSV TABLE  (LaTeX-friendly)
# ════════════════════════════════════════════════════════════════════
def summary_csv():
    print("\n[CSV] Generating summary table ...")

    t1_low  = load_json("sumo_table1_low.json")
    t1_high = load_json("sumo_table1_high.json")

    if t1_low is None and t1_high is None:
        return

    controllers = ["Fixed-Time", "Actuated", "Single-RL", "Decentralized-RL"]
    lines = ["Controller,WT_Low,QL_Low,WT_High,QL_High,WT_Improv_Low%,WT_Improv_High%"]

    ft_wt_low  = (t1_low  or {}).get("Fixed-Time", {}).get("WT(s)", 1)
    ft_wt_high = (t1_high or {}).get("Fixed-Time", {}).get("WT(s)", 1)

    for ctrl in controllers:
        wt_l = (t1_low  or {}).get(ctrl, {}).get("WT(s)", "N/A")
        ql_l = (t1_low  or {}).get(ctrl, {}).get("QL",    "N/A")
        wt_h = (t1_high or {}).get(ctrl, {}).get("WT(s)", "N/A")
        ql_h = (t1_high or {}).get(ctrl, {}).get("QL",    "N/A")

        if isinstance(wt_l, (int, float)) and ft_wt_low:
            improv_l = f"{(1 - wt_l/ft_wt_low)*100:.1f}"
        else:
            improv_l = "N/A"

        if isinstance(wt_h, (int, float)) and ft_wt_high:
            improv_h = f"{(1 - wt_h/ft_wt_high)*100:.1f}"
        else:
            improv_h = "N/A"

        lines.append(f"{ctrl},{wt_l},{ql_l},{wt_h},{ql_h},{improv_l},{improv_h}")

    out_path = os.path.join(_RESULTS_DIR, "paper_summary_table.csv")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"  [OK] Saved → {out_path}")

    # also print as ASCII table
    print()
    print("  " + "─"*72)
    header = f"  {'Controller':<22} {'WT Low':>10} {'QL Low':>8} {'WT High':>10} {'QL High':>9} {'Improv Low':>11} {'Improv High':>12}"
    print(header)
    print("  " + "─"*72)
    for line in lines[1:]:
        p = line.split(",")
        print(f"  {p[0]:<22} {p[1]:>10} {p[2]:>8} {p[3]:>10} {p[4]:>9} {p[5]:>10}% {p[6]:>11}%")
    print("  " + "─"*72)


# ════════════════════════════════════════════════════════════════════
#  MAIN
# ════════════════════════════════════════════════════════════════════
def main():
    print("\n" + "="*65)
    print("  STEP 10 — PAPER FIGURES GENERATOR")
    print(f"  Reading from : {_RESULTS_DIR}")
    print(f"  Writing to   : {_RESULTS_DIR}")
    print("="*65)

    # ── core figures (always attempted) ──────────────────────────
    fig1_training_rewards()
    fig2_wt_convergence()
    fig3_wt_bar_table1()
    fig4_ql_bar_table1()
    fig7_improvement_table()
    fig8_radar()
    fig9_single_vs_multi()

    # ── EVP figures (skipped gracefully if JSON missing) ─────────
    fig5_evp_wt_comparison()
    fig6_evp_presence()

    # ── summary CSV ───────────────────────────────────────────────
    summary_csv()

    print("\n" + "="*65)
    print("  All figures saved to:", _RESULTS_DIR)
    print("  Files generated:")
    for fname in sorted(os.listdir(_RESULTS_DIR)):
        if fname.endswith(".png") or fname.endswith(".csv"):
            fpath = os.path.join(_RESULTS_DIR, fname)
            size_kb = os.path.getsize(fpath) // 1024
            print(f"    {fname:<45} {size_kb:>4} KB")
    print("="*65)


if __name__ == "__main__":
    main()