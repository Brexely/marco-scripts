"""
wiley_style.py
--------------
Shared matplotlib styling module for Wiley-journal-standard figures
(Advanced Materials / Advanced Science / Small style guidelines).

Import and call `apply_wiley_style()` once near the top of a plotting
script, then use the helper constants (FIG_WIDTH_1COL, FIG_WIDTH_2COL,
COLORS) for consistent sizing/coloring across all tools (TGA, CV, QCM,
XRD, FTIR, BET, PL, zeta, CO2 sensor, ...).
"""

import matplotlib.pyplot as plt
import matplotlib as mpl

# --- Standard Wiley figure widths (in inches) ---
FIG_WIDTH_1COL = 3.34   # ~8.5 cm single column
FIG_WIDTH_2COL = 7.00   # ~17.8 cm double column
FIG_HEIGHT_DEFAULT = 2.6

# --- Consistent color palette across all tools ---
COLORS = {
    "blue":   "#1f77b4",
    "red":    "#d62728",
    "green":  "#2ca02c",
    "orange": "#ff7f0e",
    "purple": "#9467bd",
    "gray":   "#7f7f7f",
    "black":  "#000000",
    "teal":   "#17becf",
}
COLOR_CYCLE = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e",
               "#9467bd", "#17becf", "#7f7f7f", "#8c564b"]


def apply_wiley_style():
    """Apply global rcParams matching Wiley single/double column figure specs."""
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "legend.fontsize": 7,
        "axes.linewidth": 0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.minor.width": 0.6,
        "ytick.minor.width": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": True,
        "ytick.minor.visible": True,
        "lines.linewidth": 1.0,
        "savefig.dpi": 600,
        "figure.dpi": 150,
        "axes.prop_cycle": mpl.cycler(color=COLOR_CYCLE),
        "pdf.fonttype": 42,   # editable text in Illustrator
        "ps.fonttype": 42,
        "legend.frameon": False,
    })


def style_axes(ax):
    """Apply per-axes touch-ups (spines, tick params) after creation."""
    for spine in ax.spines.values():
        spine.set_linewidth(0.75)
    ax.tick_params(which="both", direction="in", top=True, right=True)
    return ax