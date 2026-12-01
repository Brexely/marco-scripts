"""
Photoluminescence Emission Plotter
-----------------------------------
- Wiley-compliant full rectangular frame
- Auto-detects EasyTau .dat header (skips metadata before 'Data:')
- Auto-detects wavelength units (m → nm)
- University of Vienna color palette
- Drag-drop file reordering, double-click to rename labels
- Stacked or overlap mode with configurable offset
- Wavelength range cutoff (Min / Max)
- Normalization to [0, 1]
- Savitzky-Golay smoothing (optional)
- Export to PDF, PNG, SVG, TIFF (300 DPI)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from PyQt6.QtWidgets import (
    QApplication, QWidget, QFileDialog, QGroupBox, QCheckBox,
    QLineEdit, QPushButton, QHBoxLayout, QVBoxLayout, QRadioButton,
    QListWidget, QLabel, QMessageBox, QAbstractItemView, QInputDialog,
)


# ─────────────────────────────────────────────
# WILEY STYLE
# ─────────────────────────────────────────────

UNIWIEN_COLORS = [
    "#002147",
    "#005F83",
    "#4E7AB1",
    "#8FB339",
    "#FFCC00",
    "#6D6E70",
    "#FF9D00",
    "#D71920",
]


def apply_wiley_style():
    matplotlib.rcParams.update({
        "font.family":        "sans-serif",
        "font.sans-serif":    ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size":          8,
        "axes.labelsize":     8,
        "xtick.labelsize":    7,
        "ytick.labelsize":    7,
        "legend.fontsize":    7,
        "lines.linewidth":    0.75,
        "axes.linewidth":     0.75,
        "xtick.major.width":  0.75,
        "ytick.major.width":  0.75,
        "xtick.direction":    "in",
        "ytick.direction":    "in",
        "figure.dpi":         300,
        "savefig.dpi":        300,
        "savefig.bbox":       "tight",
    })


def style_axes(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.spines["top"].set_visible(True)
    ax.spines["right"].set_visible(True)
    for spine in ax.spines.values():
        spine.set_linewidth(0.75)
    ax.tick_params(which="both", direction="in",
                   top=True, right=True, width=0.75)


# ─────────────────────────────────────────────
# FILE PARSING
# ─────────────────────────────────────────────

def _tab_rows(lines, skip_to: int) -> list[tuple]:
    """Parse tab-separated numeric rows starting at line index skip_to."""
    rows = []
    for ln in lines[skip_to:]:
        parts = ln.strip().split("\t")
        if len(parts) >= 2:
            try:
                rows.append((float(parts[0]), float(parts[1])))
            except ValueError:
                pass
    return rows


def parse_pl_file(path: str):
    """
    Read PL data.  Handles three EasyTau variants and generic files:
      1. EasyTau PlotBox Export  — 1 title line + 1 header line + tab data (m)
      2. EasyTau full .dat       — metadata block + 'Data:' marker + header + tab data (nm)
      3. Generic two-column file — tab / comma / semicolon / whitespace
    Auto-converts meters → nanometers when median x < 1e-3.
    Returns (x_nm, y) or (None, None) on failure.
    """
    p = Path(path)
    try:
        raw = p.read_text(encoding="utf-8", errors="ignore")
    except Exception as e:
        print(f"Could not open {path}: {e}")
        return None, None

    lines = raw.splitlines()

    # ── Variant 1: EasyTau PlotBox Export ──
    # First line: "EasyTau … Export", second line: column headers, rest: data
    if lines and "easytau" in lines[0].lower():
        rows = _tab_rows(lines, 2)
        if rows:
            arr = np.array(rows)
            x, y = arr[:, 0], arr[:, 1]
            if np.median(x) < 1e-3:
                x = x * 1e9
            return x, y

    # ── Variant 2: EasyTau full .dat with 'Data:' section ──
    data_start = None
    for i, line in enumerate(lines):
        if line.strip() == "Data:":
            data_start = i + 2   # skip 'Data:' line and column-header line
            break

    if data_start is not None:
        rows = _tab_rows(lines, data_start)
        if rows:
            arr = np.array(rows)
            x, y = arr[:, 0], arr[:, 1]
            if np.median(x) < 1e-3:
                x = x * 1e9
            return x, y

    # ── Variant 3: Generic fallback ──
    for sep in ("\t", ",", ";", r"\s+"):
        try:
            df = pd.read_csv(
                p, sep=sep, header=None, comment="#",
                engine="python", encoding="utf-8", encoding_errors="ignore",
            )
            df = df.apply(pd.to_numeric, errors="coerce").dropna(how="all")
            df = df.dropna(axis=1, how="all")
            if df.shape[1] < 2:
                continue
            x = df.iloc[:, 0].astype(float).values
            y = df.iloc[:, 1].astype(float).values
            if len(x) < 2:
                continue
            if np.median(x) < 1e-3:
                x = x * 1e9
            return x, y
        except Exception:
            continue

    print(f"Could not parse: {path}")
    return None, None


# ─────────────────────────────────────────────
# MAIN WINDOW
# ─────────────────────────────────────────────

class PLPlotter(QWidget):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("PL Emission Plotter")
        self.file_list = []        # list of {"path": ..., "label": ..., "color": ...}
        self.current_figure = None
        self._build_ui()

    # ── UI ────────────────────────────────────

    def _build_ui(self):
        main = QVBoxLayout(self)

        # File controls
        file_grp = QGroupBox("Files")
        fl = QVBoxLayout(file_grp)

        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list_widget.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.list_widget.itemDoubleClicked.connect(self._rename_item)
        fl.addWidget(self.list_widget)

        btn_row = QHBoxLayout()
        add_btn = QPushButton("Add Files")
        add_btn.clicked.connect(self._add_files)
        rem_btn = QPushButton("Remove Selected")
        rem_btn.clicked.connect(self._remove_files)
        btn_row.addWidget(add_btn)
        btn_row.addWidget(rem_btn)
        fl.addLayout(btn_row)

        main.addWidget(file_grp)

        # Plot mode
        mode_grp = QGroupBox("Plot Mode")
        ml = QHBoxLayout(mode_grp)
        self.radio_overlap = QRadioButton("Overlap")
        self.radio_stack   = QRadioButton("Stacked")
        self.radio_overlap.setChecked(True)
        ml.addWidget(self.radio_overlap)
        ml.addWidget(self.radio_stack)
        main.addWidget(mode_grp)

        # Parameters
        param_grp = QGroupBox("Parameters")
        pl = QVBoxLayout(param_grp)

        self.offset_input = QLineEdit()
        self.offset_input.setPlaceholderText("Stack offset (default 1.1)")

        self.cutoff_lo = QLineEdit()
        self.cutoff_lo.setPlaceholderText("Min wavelength nm (default: data min)")

        self.cutoff_hi = QLineEdit()
        self.cutoff_hi.setPlaceholderText("Max wavelength nm (default: data max)")

        pl.addWidget(QLabel("Stack offset:"))
        pl.addWidget(self.offset_input)
        pl.addWidget(QLabel("Min wavelength (nm):"))
        pl.addWidget(self.cutoff_lo)
        pl.addWidget(QLabel("Max wavelength (nm):"))
        pl.addWidget(self.cutoff_hi)
        main.addWidget(param_grp)

        # Options
        opt_grp = QGroupBox("Options")
        ol = QVBoxLayout(opt_grp)
        self.norm_cb = QCheckBox("Normalize to [0, 1]")
        self.norm_cb.setChecked(True)
        self.sg_cb = QCheckBox("Savitzky-Golay Smoothing")
        ol.addWidget(self.norm_cb)
        ol.addWidget(self.sg_cb)
        main.addWidget(opt_grp)

        note = QLabel("Double-click a file in the list to rename its legend label.")
        note.setStyleSheet("color: gray; font-size: 10px;")
        main.addWidget(note)

        # Action buttons
        btn_row2 = QHBoxLayout()
        plot_btn   = QPushButton("Plot")
        export_btn = QPushButton("Export")
        plot_btn.clicked.connect(self._plot)
        export_btn.clicked.connect(self._export)
        btn_row2.addWidget(plot_btn)
        btn_row2.addWidget(export_btn)
        main.addLayout(btn_row2)

    # ── FILE MANAGEMENT ───────────────────────

    def _add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select PL Files", "",
            "PL Files (*.dat *.txt *.csv);;All Files (*)"
        )
        for p in paths:
            color = UNIWIEN_COLORS[len(self.file_list) % len(UNIWIEN_COLORS)]
            label = Path(p).stem
            self.file_list.append({"path": p, "label": label, "color": color})
            self.list_widget.addItem(label)

    def _remove_files(self):
        for item in reversed(self.list_widget.selectedItems()):
            row = self.list_widget.row(item)
            self.list_widget.takeItem(row)
            self.file_list.pop(row)

    def _rename_item(self, item):
        row = self.list_widget.row(item)
        new_label, ok = QInputDialog.getText(
            self, "Rename", "Label:", text=self.file_list[row]["label"]
        )
        if ok and new_label.strip():
            self.file_list[row]["label"] = new_label.strip()
            item.setText(new_label.strip())

    def _synced_file_list(self):
        """Return file_list in current list-widget drag-drop order."""
        result = []
        for i in range(self.list_widget.count()):
            label = self.list_widget.item(i).text()
            match = next(
                (fi for fi in self.file_list if fi["label"] == label), None
            )
            if match:
                result.append(match)
        return result or self.file_list

    # ── HELPERS ───────────────────────────────

    def _get_float(self, field, default=None):
        try:
            t = field.text().strip()
            return float(t) if t else default
        except ValueError:
            return default

    # ── PROCESSING ────────────────────────────

    def _process(self, path):
        x, y = parse_pl_file(path)
        if x is None:
            return None, None

        lo = self._get_float(self.cutoff_lo)
        hi = self._get_float(self.cutoff_hi)

        if lo is not None:
            mask = x >= lo
            x, y = x[mask], y[mask]
        if hi is not None:
            mask = x <= hi
            x, y = x[mask], y[mask]

        if len(x) < 2:
            return None, None

        if self.sg_cb.isChecked() and len(y) > 11:
            wl = 11
            y = savgol_filter(y, wl, 3)

        if self.norm_cb.isChecked():
            mn, mx = y.min(), y.max()
            if mx - mn > 0:
                y = (y - mn) / (mx - mn)

        return x, y

    # ── PLOT ──────────────────────────────────

    def _plot(self):
        if not self.file_list:
            QMessageBox.warning(self, "No files", "Please add PL files first.")
            return

        if self.current_figure:
            plt.close(self.current_figure)

        fig, ax = plt.subplots(figsize=(3.1, 3.1))
        self.current_figure = fig

        offset   = self._get_float(self.offset_input, 1.1)
        stacked  = self.radio_stack.isChecked()
        curr_off = 0.0

        for fi in self._synced_file_list():
            x, y = self._process(fi["path"])
            if x is None:
                continue

            ax.plot(
                x, y + curr_off,
                color     = fi["color"],
                linewidth = 0.75,
                label     = fi["label"],
            )

            if stacked:
                curr_off += offset

        style_axes(ax, "Wavelength (nm)", "Intensity (a.u.)")
        ax.set_yticks([])

        ax.legend(
            frameon=False,
            loc="upper right",
            fontsize=7,
        )

        fig.tight_layout()
        plt.show()

    # ── EXPORT ────────────────────────────────

    def _export(self):
        self._plot()
        if not self.current_figure:
            return

        path, _ = QFileDialog.getSaveFileName(
            self, "Export Figure", "",
            "PDF (*.pdf);;PNG 300 dpi (*.png);;SVG (*.svg);;TIFF 300 dpi (*.tiff)"
        )
        if path:
            self.current_figure.savefig(path, dpi=300, bbox_inches="tight")


# ─────────────────────────────────────────────

if __name__ == "__main__":
    apply_wiley_style()
    app = QApplication(sys.argv)
    win = PLPlotter()
    win.show()
    sys.exit(app.exec())
