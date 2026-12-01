"""
CV Capacitance Analysis — Cdl from Δi/2, BET-normalized
=========================================================
Materials:  blank carbon paper, TAPT, TAPyT, TpPy
Excluded:   PVDF (binder control)

Outputs saved to OUTPUT_DIR:
  1. i_vs_scanrate.png      — Δi/2 vs scan rate, N2/CO2 per material, linear fit + Cdl annotation
  2. cdl_bar.png            — grouped bars N2 vs CO2 per material, ΔCdl annotated (raw + BET)
  3. delta_cdl_summary.png  — single bar per material: ΔCdl (CO2−N2), raw and BET-normalised
  4. cdl_summary.csv / delta_cdl.csv
"""

import os
import re
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from scipy.stats import linregress

matplotlib.use("Agg")

# ─────────────────────────────────────────────────────────────────────────────
# USER SETTINGS
# ─────────────────────────────────────────────────────────────────────────────

CSV_PATH   = r"C:\Users\Marco\OneDrive - University of Copenhagen\Desktop\MASTERARBEIT\Marco\Scripts\cv_extraction_results.csv"
OUTPUT_DIR = os.path.dirname(CSV_PATH)

# BET surface areas in m²/g  (blank = no COF, so None)
BET = {
    "TpPy":  745,
    "TAPyT": 285,
    "TAPT":  391,
    "blank": None,
}

# COF mass deposited per electrode (mg)
# You drop-cast 100 µL of a 500 µL suspension containing 5 mg → 1 mg on electrode
COF_LOADING_MG = 1.0

# Scan numbers considered "stable" (1-indexed)
STABLE_SCANS = [3, 4, 5]

# Display order and axis labels
MAT_ORDER  = ["blank", "TAPT", "TAPyT", "TpPy"]
MAT_LABELS = {
    "blank": "Blank\n(carbon paper)",
    "TAPT":  "TAPT\n(no pyridine)",
    "TAPyT": "TAPyT\n(mixed N)",
    "TpPy":  "TpPy1\n(pyridine-rich)",
}

# Wiley single-column figure style
DPI = 300
plt.rcParams.update({
    "font.family":       "sans-serif",
    "font.sans-serif":   ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size":         7,
    "axes.labelsize":    8,
    "axes.titlesize":    8,
    "legend.fontsize":   6.5,
    "xtick.labelsize":   7,
    "ytick.labelsize":   7,
    "axes.linewidth":    0.8,
    "xtick.direction":   "in",
    "ytick.direction":   "in",
    "xtick.major.size":  3,
    "ytick.major.size":  3,
    "xtick.top":         False,
    "ytick.right":       False,
    "axes.spines.top":   False,
    "axes.spines.right": False,
    "lines.linewidth":   1.0,
})

GAS_COLOR  = {"N2": "#2171b5", "CO2": "#cb181d"}
GAS_MARKER = {"N2": "o",       "CO2": "s"}
GAS_LABEL  = {"N2": "N$_2$",      "CO2": "CO$_2$"}


# ─────────────────────────────────────────────────────────────────────────────
# LOAD & CLEAN
# ─────────────────────────────────────────────────────────────────────────────

def load_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df.rename(columns={
        "Scan Rate":       "scan_rate",
        "Scan #":          "scan_num",
        "Gas":             "gas",
        "Δi (uA)":         "delta_i",
        "i_forward (uA)":  "i_fwd",
        "i_backward (uA)": "i_bwd",
        "Experiment":      "experiment",
    }, inplace=True)

    def extract_material(exp: str) -> str:
        m = re.search(r"Carbon\s+Paper\s+(.*?)\s+\d+\s*mV", exp, re.IGNORECASE)
        if m:
            mat = m.group(1).strip().rstrip("|").strip()
            return mat if mat else "blank"
        return "unknown"

    df["material"] = df["experiment"].apply(extract_material)
    df["material"]  = df["material"].replace("", "blank")

    for col in ["scan_rate", "scan_num", "delta_i", "i_fwd", "i_bwd"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["gas"] = df["gas"].str.upper().str.strip()

    # Exclude PVDF
    df = df[~df["material"].str.upper().eq("PVDF")].copy()

    # Capacitive current = Δi / 2
    df["i_cap"] = df["delta_i"] / 2.0

    return df


# ─────────────────────────────────────────────────────────────────────────────
# COMPUTE Cdl
# ─────────────────────────────────────────────────────────────────────────────

def compute_cdl(df: pd.DataFrame) -> pd.DataFrame:
    """
    Average i_cap over STABLE_SCANS at each scan rate, then fit i_cap vs ν.
    C_dl (µF)     = slope (µA per mV/s) × 1000
    C_dl (µF m⁻²) = C_dl / (BET_m2g × loading_g)
    """
    stable = df[df["scan_num"].isin(STABLE_SCANS)].copy()
    avg = (stable
           .groupby(["material", "gas", "scan_rate"])["i_cap"]
           .mean()
           .reset_index()
           .rename(columns={"i_cap": "i_cap_mean"}))

    rows = []
    for (mat, gas), grp in avg.groupby(["material", "gas"]):
        grp = grp.dropna(subset=["i_cap_mean"]).sort_values("scan_rate")
        if len(grp) < 2:
            continue

        sr = grp["scan_rate"].values.astype(float)
        ic = grp["i_cap_mean"].values.astype(float)

        slope, intercept, r, _, _ = linregress(sr, ic)
        Cdl = slope * 1000  # µF

        bet_area = BET.get(mat)
        if bet_area is not None:
            total_m2 = bet_area * (COF_LOADING_MG / 1000.0)
            Cdl_bet  = round(Cdl / total_m2, 3)
        else:
            Cdl_bet = np.nan

        rows.append({
            "material": mat,
            "gas":      gas,
            "Cdl_uF":   round(Cdl, 2),
            "Cdl_bet":  Cdl_bet,
            "R2":       round(r**2, 4),
            "n_points": int(len(grp)),
            "_sr":      sr,
            "_ic":      ic,
        })

    return pd.DataFrame(rows)


def delta_table(cdl_df: pd.DataFrame, value_col: str) -> pd.DataFrame:
    pivot = cdl_df.pivot_table(
        index="material", columns="gas", values=value_col, aggfunc="first"
    ).reset_index()
    for g in ["N2", "CO2"]:
        if g not in pivot.columns:
            pivot[g] = np.nan
    pivot["delta"]     = pivot["CO2"] - pivot["N2"]
    pivot["delta_pct"] = (pivot["delta"] / pivot["N2"].abs() * 100).round(1)
    return pivot


# ─────────────────────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def ordered_materials(available):
    return [m for m in MAT_ORDER if m in available] + \
           [m for m in available if m not in MAT_ORDER]

def mat_label(m):
    return MAT_LABELS.get(m, m)


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 1 — i_cap vs scan rate  (one subplot per material)
# ─────────────────────────────────────────────────────────────────────────────

def plot_i_vs_scanrate(df: pd.DataFrame, cdl_df: pd.DataFrame,
                       out_dir: str) -> None:
    stable = df[df["scan_num"].isin(STABLE_SCANS)]
    avg = (stable
           .groupby(["material", "gas", "scan_rate"])["i_cap"]
           .mean().reset_index())

    materials = ordered_materials(df["material"].unique())
    n     = len(materials)
    ncols = min(n, 4)
    nrows = (n + ncols - 1) // ncols
    sr_fit = np.linspace(0, 550, 300)

    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(2.7 * ncols, 2.5 * nrows),
                             squeeze=False)

    for idx, mat in enumerate(materials):
        ax = axes[idx // ncols][idx % ncols]
        md = avg[avg["material"] == mat]

        for gas in ["N2", "CO2"]:
            gd = md[md["gas"] == gas].sort_values("scan_rate")
            if gd.empty:
                continue
            sr = gd["scan_rate"].values.astype(float)
            ic = gd["i_cap"].values.astype(float)

            ax.scatter(sr, ic,
                       color=GAS_COLOR[gas], marker=GAS_MARKER[gas],
                       s=24, zorder=4, label=GAS_LABEL[gas])

            if len(sr) >= 2:
                sl, intc, *_ = linregress(sr, ic)
                ax.plot(sr_fit, sl * sr_fit + intc,
                        color=GAS_COLOR[gas], lw=0.9, zorder=3)

                row = cdl_df[(cdl_df["material"] == mat) & (cdl_df["gas"] == gas)]
                if not row.empty:
                    Cdl = row["Cdl_uF"].values[0]
                    ypos = 0.26 if gas == "N2" else 0.12
                    ax.annotate(f"$C_{{dl}}$ = {Cdl:.0f} µF",
                                xy=(0.97, ypos), xycoords="axes fraction",
                                ha="right", fontsize=6, color=GAS_COLOR[gas])

        ax.set_xlabel("Scan rate / mV s⁻¹", fontsize=7)
        ax.set_ylabel("$i_{cap}$ = Δ$i$/2  /  µA", fontsize=7)
        ax.set_title(mat_label(mat), fontsize=7.5, pad=3)
        ax.legend(frameon=False, handlelength=1.2,
                  loc="upper left", borderaxespad=0.3)
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].set_visible(False)

    fig.suptitle("Capacitive current vs scan rate  (Δ$i$/2)",
                 fontsize=8, y=1.01)
    plt.tight_layout(h_pad=1.4, w_pad=1.2)
    path = os.path.join(out_dir, "i_vs_scanrate.png")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 2 — grouped bar  (raw Cdl left, BET-normalised right)
# ─────────────────────────────────────────────────────────────────────────────

def _grouped_bar_ax(ax, materials, cdl_df, value_col, ylabel, title, delta_df):
    x = np.arange(len(materials))
    w, gap = 0.32, 0.05

    # Find y-max for annotation placement
    all_vals = []
    for mat in materials:
        for gas in ["N2", "CO2"]:
            r = cdl_df[(cdl_df["material"] == mat) & (cdl_df["gas"] == gas)]
            if not r.empty and not np.isnan(r[value_col].values[0]):
                all_vals.append(r[value_col].values[0])
    ymax = max(all_vals) if all_vals else 1

    for i, mat in enumerate(materials):
        for j, gas in enumerate(["N2", "CO2"]):
            row = cdl_df[(cdl_df["material"] == mat) & (cdl_df["gas"] == gas)]
            val = row[value_col].values[0] if not row.empty else np.nan
            if np.isnan(val):
                continue
            xpos = x[i] + (j - 0.5) * (w + gap)
            ax.bar(xpos, val, width=w,
                   color=GAS_COLOR[gas], edgecolor="white", linewidth=0.4,
                   label=GAS_LABEL[gas] if i == 0 else "_")
            ax.text(xpos, val + ymax * 0.01,
                    f"{val:.1f}",
                    ha="center", va="bottom", fontsize=5.5,
                    color=GAS_COLOR[gas])

        # ΔCdl annotation above the pair
        drow = delta_df[delta_df["material"] == mat]
        if not drow.empty:
            d   = drow["delta"].values[0]
            pct = drow["delta_pct"].values[0]
            if not np.isnan(d):
                n2r  = cdl_df[(cdl_df["material"] == mat) & (cdl_df["gas"] == "N2")][value_col]
                co2r = cdl_df[(cdl_df["material"] == mat) & (cdl_df["gas"] == "CO2")][value_col]
                top  = max(
                    n2r.values[0]  if not n2r.empty  and not np.isnan(n2r.values[0])  else 0,
                    co2r.values[0] if not co2r.empty and not np.isnan(co2r.values[0]) else 0,
                ) + ymax * 0.07
                sign = "+" if d >= 0 else ""
                ax.annotate(
                    f"{sign}{d:.1f}\n({sign}{pct:.1f}%)",
                    xy=(x[i], top), ha="center", va="bottom",
                    fontsize=5.5,
                    color=GAS_COLOR["CO2"] if d > 0 else GAS_COLOR["N2"],
                )

    ax.set_xticks(x)
    ax.set_xticklabels([mat_label(m) for m in materials], fontsize=6.5)
    ax.set_ylabel(ylabel, fontsize=7)
    ax.set_title(title, fontsize=8)
    ax.set_xlim(-0.6, len(materials) - 0.4)
    ax.set_ylim(bottom=0, top=ymax * 1.30)
    ax.axhline(0, color="k", lw=0.5)
    ax.legend(handles=[Patch(facecolor=GAS_COLOR[g], label=GAS_LABEL[g])
                        for g in ["N2", "CO2"]],
              frameon=False, fontsize=7, loc="upper left")


def plot_cdl_bars(cdl_df: pd.DataFrame, out_dir: str) -> None:
    materials  = ordered_materials(cdl_df["material"].unique())
    delta_raw  = delta_table(cdl_df, "Cdl_uF")
    delta_bet  = delta_table(cdl_df, "Cdl_bet")
    bet_mats   = [m for m in materials
                  if not np.isnan(cdl_df[cdl_df["material"] == m]["Cdl_bet"].mean())]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.2))

    _grouped_bar_ax(ax1, materials, cdl_df, "Cdl_uF",
                    "$C_{dl}$ / µF",
                    "Double-layer capacitance  (raw)",
                    delta_raw)

    _grouped_bar_ax(ax2, bet_mats, cdl_df, "Cdl_bet",
                    "$C_{dl}$ / µF m⁻²",
                    "BET-normalised capacitance",
                    delta_bet)

    plt.tight_layout(w_pad=2.5)
    path = os.path.join(out_dir, "cdl_bar.png")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# PLOT 3 — ΔCdl summary  (raw left, BET-normalised right)
# ─────────────────────────────────────────────────────────────────────────────

def plot_delta_summary(cdl_df: pd.DataFrame, out_dir: str) -> None:
    materials  = ordered_materials(cdl_df["material"].unique())
    delta_raw  = delta_table(cdl_df, "Cdl_uF")
    delta_bet  = delta_table(cdl_df, "Cdl_bet")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.0))

    for ax, dtab, ylabel, title in [
        (ax1, delta_raw,
         "Δ$C_{dl}$  (CO$_2$ − N$_2$)  /  µF",
         "CO₂-induced ΔC$_{dl}$  (raw)"),
        (ax2, delta_bet,
         "Δ$C_{dl}$  (CO$_2$ − N$_2$)  /  µF m⁻²",
         "CO₂-induced ΔC$_{dl}$  (BET-normalised)"),
    ]:
        mats   = [m for m in materials
                  if m in dtab["material"].values
                  and not np.isnan(dtab[dtab["material"] == m]["delta"].values[0])]
        deltas = [dtab[dtab["material"] == m]["delta"].values[0]     for m in mats]
        percs  = [dtab[dtab["material"] == m]["delta_pct"].values[0] for m in mats]
        colors = [GAS_COLOR["CO2"] if d > 0 else GAS_COLOR["N2"] for d in deltas]

        x    = np.arange(len(mats))
        bars = ax.bar(x, deltas, color=colors, width=0.5,
                      edgecolor="white", linewidth=0.4)
        ax.axhline(0, color="k", lw=0.6)

        abs_max = max(abs(d) for d in deltas) if deltas else 1
        for bar, d, p in zip(bars, deltas, percs):
            offset = abs_max * 0.04
            va     = "bottom" if d >= 0 else "top"
            sign   = "+" if d >= 0 else ""
            ax.text(bar.get_x() + bar.get_width() / 2,
                    d + (offset if d >= 0 else -offset),
                    f"{sign}{d:.1f}\n({sign}{p:.1f}%)",
                    ha="center", va=va, fontsize=6)

        ax.set_xticks(x)
        ax.set_xticklabels([mat_label(m) for m in mats], fontsize=6.5)
        ax.set_ylabel(ylabel, fontsize=7)
        ax.set_title(title, fontsize=8)
        ypad = abs_max * 0.25
        ax.set_ylim(min(deltas) - ypad, max(deltas) + ypad)
        ax.text(x[-1] + 0.45, 0,
                "← no\n   effect",
                fontsize=5.5, color="gray", va="center")

    plt.tight_layout(w_pad=2.5)
    path = os.path.join(out_dir, "delta_cdl_summary.png")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print(f"Loading: {CSV_PATH}")
    df = load_and_clean(CSV_PATH)
    print(f"  {len(df)} rows")
    print(f"  Materials : {sorted(df['material'].unique())}")
    print(f"  Gases     : {sorted(df['gas'].unique())}")
    print(f"  Scan rates: {sorted(df['scan_rate'].unique())} mV/s")
    print(f"  PVDF excluded ✓   |   i_cap = Δi/2 ✓")

    print("\nComputing Cdl …")
    cdl_df    = compute_cdl(df)
    delta_raw = delta_table(cdl_df, "Cdl_uF")
    delta_bet = delta_table(cdl_df, "Cdl_bet")

    print("\n── Cdl per (material, gas) ──────────────────────────────────────")
    print(cdl_df[["material", "gas", "Cdl_uF", "Cdl_bet", "R2", "n_points"]]
          .sort_values(["material", "gas"]).to_string(index=False))

    print("\n── ΔCdl raw (CO₂ − N₂) ─────────────────────────────────────────")
    print(delta_raw[["material", "N2", "CO2", "delta", "delta_pct"]]
          .to_string(index=False))

    print("\n── ΔCdl BET-normalised ──────────────────────────────────────────")
    print(delta_bet[["material", "N2", "CO2", "delta", "delta_pct"]]
          .dropna(subset=["N2"]).to_string(index=False))

    # Save CSVs
    cdl_df[["material", "gas", "Cdl_uF", "Cdl_bet", "R2", "n_points"]].to_csv(
        os.path.join(OUTPUT_DIR, "cdl_summary.csv"), index=False)
    delta_raw.to_csv(
        os.path.join(OUTPUT_DIR, "delta_cdl.csv"), index=False)
    print(f"\nSaved CSVs to: {OUTPUT_DIR}")

    # Generate plots
    print("\nGenerating plots …")
    plot_i_vs_scanrate(df, cdl_df, OUTPUT_DIR)
    plot_cdl_bars(cdl_df, OUTPUT_DIR)
    plot_delta_summary(cdl_df, OUTPUT_DIR)

    print("\nDone. Outputs:")
    for f in ["i_vs_scanrate.png", "cdl_bar.png",
              "delta_cdl_summary.png", "cdl_summary.csv", "delta_cdl.csv"]:
        print(f"  {os.path.join(OUTPUT_DIR, f)}")


if __name__ == "__main__":
    main()