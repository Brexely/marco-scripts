"""
Wiley Export Utilities — Shared Module
=====================================
Publication-ready figure export with consistent styling.

Features:
- Full rectangular frame (all four spines visible)
- Automatic y-axis tick removal for arbitrary units
- Standard frameless legend styling
- CMYK-safe University of Vienna color palette
"""

from __future__ import annotations

import sys
import os
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np

# Force QtAgg backend BEFORE importing pyplot
# This ensures matplotlib integrates with Qt event loop properly
import matplotlib
matplotlib.use('QtAgg')

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ──────────────────────────────────────────────────────────────────────────────
# Constants (Wiley journal specifications)
# ──────────────────────────────────────────────────────────────────────────────

SINGLE_W_MM = 85          # Single-column width
DOUBLE_W_MM = 170         # Double-column width
DEFAULT_H_MM = 65         # Default figure height

SINGLE_W_IN = SINGLE_W_MM / 25.4
DOUBLE_W_IN = DOUBLE_W_MM / 25.4
DEFAULT_H_IN = DEFAULT_H_MM / 25.4

_PREVIEW_IN = 3.1         # Square preview size

# ──────────────────────────────────────────────────────────────────────────────
# University of Vienna Color Palette (CMYK-safe, colorblind-accessible)
# ──────────────────────────────────────────────────────────────────────────────

UNIWIEN_COLORS = [
    "#002147",  # dark navy
    "#005F83",  # teal
    "#4E7AB1",  # mid-blue
    "#8FB339",  # olive-green
    "#FFCC00",  # yellow
    "#6D6E70",  # mid-grey
    "#FF9D00",  # amber
    "#D71920",  # red (reserved for QY/AQE secondary axis)
]

QY_COLOR = "#D71920"
QY_MARKER = "X"

# ──────────────────────────────────────────────────────────────────────────────
# Style Configuration
# ──────────────────────────────────────────────────────────────────────────────

def apply_wiley_style(full_box: bool = True) -> None:
    """
    Apply Wiley-compliant rcParams.

    Args:
        full_box: If True, show all four spines (top, bottom, left, right).
                  If False, hide top and right spines.
    """
    params = {
        # Typography
        "font.family": "Arial",
        "font.size": 7,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "legend.title_fontsize": 6,
        # Legend
        "legend.frameon": False,
        # Lines
        "lines.linewidth": 0.75,
        "lines.markersize": 2,
        "axes.linewidth": 0.75,  # Clearly visible spine linewidth
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.direction": "in",
        "ytick.direction": "in",
        # Grid
        "axes.grid": False,
        # Background
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        # DPI
        "figure.dpi": 150,
        "savefig.dpi": 600,
    }

    # Spine configuration
    if full_box:
        params["axes.spines.top"] = True
        params["axes.spines.right"] = True
        params["xtick.top"] = True
        params["ytick.right"] = True
    else:
        params["axes.spines.top"] = False
        params["axes.spines.right"] = False

    matplotlib.rcParams.update(params)

    # Enable interactive mode for Qt integration
    plt.ion()


def style_axes(ax: plt.Axes, xlabel: str, ylabel: str, full_box: bool = True) -> None:
    """
    Apply consistent axis styling.

    Automatically removes y-axis tick labels if ylabel contains 'a.u.'
    (arbitrary units convention in spectroscopy).

    Args:
        ax: Axes to style
        xlabel: X-axis label
        ylabel: Y-axis label
        full_box: Show all four spines
    """
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    # Minor ticks on both axes
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

    # Full box styling
    if full_box:
        for spine in ax.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.75)
        ax.tick_params(which="both", top=False, right=False, direction="in", width=0.5)

    # Remove y-axis numbers for arbitrary units
    if "a.u." in ylabel.lower() or "arbitrary" in ylabel.lower():
        ax.set_yticklabels([])


def add_standard_legend(ax: plt.Axes, loc: str = "best", **kwargs) -> None:
    """
    Add a standard legend to the plot using Wiley-compliant styling.
    
    Make sure to pass `label="..."` in your plotting functions 
    (e.g., ax.plot(x, y, label="Trace 1")) before calling this.

    Args:
        ax: Axes containing the plotted data
        loc: Legend location (default "best")
        **kwargs: Additional arguments passed directly to ax.legend()
    """
    ax.legend(loc=loc, **kwargs)

# ──────────────────────────────────────────────────────────────────────────────
# Figure Export
# ──────────────────────────────────────────────────────────────────────────────

def save_figure(
    fig: plt.Figure,
    fig_number: int | str,
    out_dir: str | Path = ".",
    dpi: int = 600,
    column: str = "single",
    height_mm: float = DEFAULT_H_MM,
) -> List[Path]:
    """
    Export figure in Wiley-compliant TIFF + PDF format.

    Args:
        fig: Matplotlib Figure to export
        fig_number: Figure label for filename (e.g., 1 -> Figure1.pdf)
        out_dir: Destination directory
        dpi: 300 (draft) or 600 (final)
        column: "single" (85 mm) or "double" (170 mm)
        height_mm: Figure height in mm

    Returns:
        List of saved file paths
    """
    if dpi not in (300, 600):
        raise ValueError(f"dpi must be 300 or 600, got {dpi}.")
    if column not in ("single", "double"):
        raise ValueError(f"column must be 'single' or 'double', got '{column}'.")

    w_in = SINGLE_W_IN if column == "single" else DOUBLE_W_IN
    h_in = height_mm / 25.4
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Temporarily resize for export
    orig_size = fig.get_size_inches()
    fig.set_size_inches(w_in, h_in)

    saved: List[Path] = []
    stem = f"Figure{fig_number}"
    save_kwargs = dict(dpi=dpi, bbox_inches="tight", facecolor="white")

    # PDF export
    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(pdf_path, format="pdf", **save_kwargs)
    saved.append(pdf_path)
    print(f"  Saved: {pdf_path}  ({pdf_path.stat().st_size / 1024:.0f} KB)")

    # TIFF export with LZW compression
    tiff_path = out_dir / f"{stem}.tiff"
    fig.savefig(tiff_path, format="tiff", pil_kwargs={"compression": "tiff_lzw"}, **save_kwargs)
    saved.append(tiff_path)
    size_kb = tiff_path.stat().st_size / 1024
    flag = "  ⚠ >10 MB" if size_kb > 10_000 else ""
    print(f"  Saved: {tiff_path}  ({size_kb:.0f} KB){flag}")

    # Restore original size
    fig.set_size_inches(*orig_size)
    return saved


def make_preview_fig() -> Tuple[plt.Figure, plt.Axes]:
    """Create a standard preview figure (3.1 x 3.1 inches)."""
    return plt.subplots(figsize=(_PREVIEW_IN, _PREVIEW_IN))


def make_export_fig(column: str = "single", height_mm: float = DEFAULT_H_MM) -> Tuple[plt.Figure, plt.Axes]:
    """Create a figure sized for export."""
    w_in = SINGLE_W_IN if column == "single" else DOUBLE_W_IN
    h_in = height_mm / 25.4
    return plt.subplots(figsize=(w_in, h_in))

# ──────────────────────────────────────────────────────────────────────────────
# Export Dialogs
# ──────────────────────────────────────────────────────────────────────────────

def export_dialog_tk(fig: plt.Figure, out_dir: Optional[str] = None) -> Optional[List[Path]]:
    """Tkinter export dialog."""
    import tkinter as tk
    from tkinter import simpledialog, filedialog, messagebox

    root = tk._default_root or tk.Tk()

    fig_num = simpledialog.askstring(
        "Figure Number",
        "Figure number (e.g., 1 → Figure1.pdf / Figure1.tiff):",
        parent=root,
    )
    if fig_num is None:
        return None

    col = messagebox.askyesno(
        "Column Width",
        "Single-column (85 mm)?\n\nNo → double-column (170 mm)",
        parent=root,
    )
    column = "single" if col else "double"

    draft = messagebox.askyesno(
        "Resolution",
        "Draft quality (300 dpi)?\n\nNo → final submission (600 dpi)",
        parent=root,
    )
    dpi = 300 if draft else 600

    if out_dir is None:
        out_dir = filedialog.askdirectory(title="Choose export folder", parent=root)
        if not out_dir:
            return None

    return save_figure(fig, fig_num.strip(), out_dir=out_dir, dpi=dpi, column=column)


def export_dialog_qt(fig: plt.Figure, out_dir: Optional[str] = None) -> Optional[List[Path]]:
    """PyQt6 export dialog."""
    from PyQt6.QtWidgets import QInputDialog, QFileDialog, QMessageBox

    fig_num, ok = QInputDialog.getText(
        None, "Figure Number",
        "Figure number (e.g., 1 → Figure1.pdf / Figure1.tiff):",
    )
    if not ok or not fig_num.strip():
        return None

    col_reply = QMessageBox.question(
        None, "Column Width",
        "Single-column (85 mm)?\n\nNo → double-column (170 mm)",
    )
    column = "single" if col_reply == QMessageBox.StandardButton.Yes else "double"

    dpi_reply = QMessageBox.question(
        None, "Resolution",
        "Draft quality (300 dpi)?\n\nNo → final submission (600 dpi)",
    )
    dpi = 300 if dpi_reply == QMessageBox.StandardButton.Yes else 600

    if out_dir is None:
        out_dir = QFileDialog.getExistingDirectory(None, "Choose export folder")
        if not out_dir:
            return None

    return save_figure(fig, fig_num.strip(), out_dir=out_dir, dpi=dpi, column=column)


def export_dialog(fig: plt.Figure, out_dir: Optional[str] = None, use_qt: bool = False):
    """Unified export dialog."""
    if use_qt:
        return export_dialog_qt(fig, out_dir)
    return export_dialog_tk(fig, out_dir)

# ──────────────────────────────────────────────────────────────────────────────
# Utility Functions
# ──────────────────────────────────────────────────────────────────────────────

def format_chemical_formula(text: str) -> str:
    """Auto-subscript numbers in chemical names."""
    skip_prefixes = ("TpPa-", "Tp-T", "TAB", "TAP", "COF-", "UiO-", "MOF-")
    parts = text.split("/")
    out = []
    for part in parts:
        if any(part.startswith(p) for p in skip_prefixes):
            out.append(part)
        else:
            out.append(_subscript_numbers(part))
    return "/".join(out)


def _subscript_numbers(text: str) -> str:
    """Convert numbers to subscripts in chemical formulas."""
    result, i, n = [], 0, len(text)
    while i < n:
        if text[i].isalpha() and text[i].isupper():
            elem = text[i]
            i += 1
            while i < n and text[i].islower():
                elem += text[i]
                i += 1
            result.append(elem)
            num = ""
            while i < n and text[i].isdigit():
                num += text[i]
                i += 1
            if num:
                result.append(f"$_{num}$")
        else:
            result.append(text[i])
            i += 1
    return "".join(result)


def get_color(index: int) -> str:
    """Get color from palette by index (cycles through)."""
    return UNIWIEN_COLORS[index % len(UNIWIEN_COLORS)]


def show_figure(fig: plt.Figure = None, block: bool = False) -> None:
    """
    Safely show a matplotlib figure.

    When running inside a Qt application, draws without blocking
    to avoid "event loop already running" errors.

    Args:
        fig: Figure to show (None for current figure)
        block: Whether to block (True for scripts, False for Qt apps)
    """
    # Draw the figure first to ensure it's ready
    if fig is not None:
        fig.canvas.draw()


def add_inline_labels(
    ax: plt.Axes,
    traces: list,
    x_pos: str = "right",
    fontsize: float = 7,
) -> None:
    """
    Add inline text labels to the right (or left) end of each trace.

    Args:
        ax: Axes containing the plotted traces
        traces: List of (x, y, label, color) tuples
        x_pos: "right" places label at max x, "left" at min x
        fontsize: Font size for labels
    """
    for x, y, label, color in traces:
        if x is None or y is None or len(x) == 0:
            continue
        if x_pos == "right":
            idx = np.argmax(x)
        else:
            idx = np.argmin(x)
        ax.text(
            x[idx], y[idx], f"  {label}",
            color=color,
            fontsize=fontsize,
            va="center",
            ha="left" if x_pos == "right" else "right",
            clip_on=True,
        )

    # Check if we're in a Qt application
    try:
        from PyQt6.QtWidgets import QApplication
        app = QApplication.instance()
        if app is not None:
            # We're inside a Qt app - use non-blocking show
            # and ensure the figure is visible
            plt.show(block=False)
            fig.canvas.flush_events() if fig else None
            return
    except ImportError:
        pass

    # Standard show for standalone scripts
    plt.show(block=block)