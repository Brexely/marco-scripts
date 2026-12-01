"""
TGA Data Plotter — Wiley Style
================================
- PyQt6 GUI
- Normalizes weight to 100°C baseline
- Wiley Small Graphic style (90x90 mm single panel)
- Annotates final weight loss % on each trace
- Export to PDF/PNG/SVG/TIFF
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QFileDialog,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QMessageBox, QPushButton, QVBoxLayout, QWidget
)


# ─────────────────────────────────────────────
# WILEY STYLE
# ─────────────────────────────────────────────

COLORS = [
    "#003DA5",  # blue
    "#C8102E",  # red
    "#007A53",  # green
    "#F28C00",  # orange
    "#6E2585",  # purple
    "#009CA6",  # teal
]


def apply_wiley_style():
    matplotlib.rcParams.update({
        "font.family":       "sans-serif",
        "font.sans-serif":   ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size":         8,
        "axes.labelsize":    8,
        "xtick.labelsize":   7,
        "ytick.labelsize":   7,
        "legend.fontsize":   7,
        "lines.linewidth":   0.75,
        "axes.linewidth":    0.75,
        "xtick.major.width": 0.75,
        "ytick.major.width": 0.75,
        "xtick.direction":   "in",
        "ytick.direction":   "in",
        "figure.dpi":        300,
        "savefig.dpi":       300,
        "savefig.bbox":      "tight",
    })


def style_axes(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.75)
    ax.tick_params(which="both", direction="in",
                   top=True, right=True, width=0.75)


# ─────────────────────────────────────────────
# DATA PARSING
# ─────────────────────────────────────────────

def parse_tga_csv(filepath: str) -> tuple:
    """
    Parse TGA CSV file.
    Returns (temperature, weight) as numpy arrays.
    Tries to auto-detect column headers.
    """
    temperature, weight = [], []

    with open(filepath, encoding="utf-8", errors="ignore") as fh:
        # Sniff for header
        sample = fh.read(4096)
        fh.seek(0)
        has_header = csv.Sniffer().has_header(sample)
        reader = csv.reader(fh)

        if has_header:
            headers = [h.strip() for h in next(reader)]

            # Try to find temperature and weight columns
            temp_col = next(
                (i for i, h in enumerate(headers)
                 if any(k in h.lower() for k in ["program temp", "temperature", "temp"])),
                None
            )
            weight_col = next(
                (i for i, h in enumerate(headers)
                 if any(k in h.lower() for k in ["unsubtracted weight", "weight", "mass"])),
                None
            )

            if temp_col is None or weight_col is None:
                # Fallback: assume col 0 = temp, col 1 = weight
                temp_col, weight_col = 0, 1

            for row in reader:
                try:
                    temperature.append(float(row[temp_col]))
                    weight.append(float(row[weight_col]))
                except (ValueError, IndexError):
                    continue
        else:
            # No header — assume two columns: temp, weight
            for row in reader:
                parts = row
                if len(parts) >= 2:
                    try:
                        temperature.append(float(parts[0]))
                        weight.append(float(parts[1]))
                    except ValueError:
                        continue

    return np.array(temperature), np.array(weight)


def normalize_from_100(temperature: np.ndarray,
                        weight: np.ndarray) -> tuple:
    """
    Normalize weight to 100% at the first datapoint >= 100°C.
    Returns (temperature_trimmed, normalized_weight_pct).
    """
    idx = next((i for i, t in enumerate(temperature) if t >= 100), 0)
    w0 = weight[idx]
    if w0 == 0:
        return temperature[idx:], weight[idx:]
    norm = weight[idx:] / w0 * 100.0
    return temperature[idx:], norm


# ─────────────────────────────────────────────
# MAIN WINDOW
# ─────────────────────────────────────────────

class TGAPlotter(QWidget):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("TGA Plotter — Wiley Style")
        self.file_list = []
        self.current_figure = None
        self._build_ui()

    def _build_ui(self):
        main = QVBoxLayout(self)

        # Files
        fg = QGroupBox("Files")
        fl = QVBoxLayout(fg)
        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        fl.addWidget(self.list_widget)
        br = QHBoxLayout()
        add_btn = QPushButton("Add Files")
        add_btn.clicked.connect(self._add_files)
        rem_btn = QPushButton("Remove Selected")
        rem_btn.clicked.connect(self._remove_files)
        br.addWidget(add_btn)
        br.addWidget(rem_btn)
        fl.addLayout(br)
        main.addWidget(fg)

        # Options
        og = QGroupBox("Options")
        ol = QVBoxLayout(og)

        self.normalize_cb = QCheckBox("Normalize to 100°C (recommended)")
        self.normalize_cb.setChecked(True)
        ol.addWidget(self.normalize_cb)

        self.annotate_cb = QCheckBox("Annotate final weight loss (%)")
        self.annotate_cb.setChecked(True)
        ol.addWidget(self.annotate_cb)

        self.legend_cb = QCheckBox("Show legend")
        self.legend_cb.setChecked(True)
        ol.addWidget(self.legend_cb)

        # Temperature range
        tr = QHBoxLayout()
        self.tmin_input = QLineEdit("25")
        self.tmax_input = QLineEdit("800")
        tr.addWidget(QLabel("T min (°C):"))
        tr.addWidget(self.tmin_input)
        tr.addWidget(QLabel("T max (°C):"))
        tr.addWidget(self.tmax_input)
        ol.addLayout(tr)

        main.addWidget(og)

        # Buttons
        br2 = QHBoxLayout()
        plot_btn   = QPushButton("Plot")
        export_btn = QPushButton("Export")
        plot_btn.clicked.connect(self._plot)
        export_btn.clicked.connect(self._export)
        br2.addWidget(plot_btn)
        br2.addWidget(export_btn)
        main.addLayout(br2)

    # ── FILE MANAGEMENT ───────────────────────

    def _add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select TGA CSV Files", "",
            "CSV Files (*.csv *.txt *.dat);;All Files (*)"
        )
        for p in paths:
            label = Path(p).stem
            self.file_list.append({"path": p, "label": label})
            self.list_widget.addItem(label)

    def _remove_files(self):
        for item in self.list_widget.selectedItems():
            row = self.list_widget.row(item)
            self.list_widget.takeItem(row)
            self.file_list.pop(row)

    def _get_float(self, field, default):
        try:
            return float(field.text().strip())
        except ValueError:
            return default

    # ── PLOT ──────────────────────────────────

    def _plot(self):
        if not self.file_list:
            QMessageBox.warning(self, "No files", "Please add TGA files first.")
            return

        if self.current_figure:
            plt.close(self.current_figure)

        normalize  = self.normalize_cb.isChecked()
        annotate   = self.annotate_cb.isChecked()
        show_legend = self.legend_cb.isChecked()
        tmin = self._get_float(self.tmin_input, 25.0)
        tmax = self._get_float(self.tmax_input, 800.0)

        # 90x90 mm single panel
        fig, ax = plt.subplots(figsize=(90 / 25.4, 90 / 25.4))
        self.current_figure = fig

        for i, fi in enumerate(self.file_list):
            color = COLORS[i % len(COLORS)]

            try:
                temp, wt = parse_tga_csv(fi["path"])
            except Exception as e:
                QMessageBox.warning(self, "Parse error",
                                    f"Could not read {fi['label']}:\n{e}")
                continue

            if normalize:
                temp, wt = normalize_from_100(temp, wt)
                ylabel = "Weight (%)"
            else:
                ylabel = "Weight (mg)"

            # Trim to temperature range
            mask = (temp >= tmin) & (temp <= tmax)
            temp, wt = temp[mask], wt[mask]

            if len(temp) == 0:
                continue

            ax.plot(temp, wt, color=color, linewidth=0.75,
                    label=fi["label"])

            # Annotate final weight loss
            if annotate and normalize:
                loss = 100.0 - wt[-1]
                ax.annotate(
                    f"−{loss:.1f}%",
                    xy=(temp[-1], wt[-1]),
                    xytext=(5, 0),
                    textcoords="offset points",
                    fontsize=6,
                    color=color,
                    va="center",
                )

        style_axes(ax, "Temperature (°C)", ylabel)
        ax.set_xlim(tmin, tmax)

        if show_legend:
            ax.legend(frameon=False, loc="upper right")

        fig.tight_layout()
        plt.show()

    # ── EXPORT ────────────────────────────────

    def _export(self):
        self._plot()
        if not self.current_figure:
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Figure", "",
            "PDF (*.pdf);;PNG 300 dpi (*.png);;SVG (*.svg);;TIFF (*.tiff)"
        )
        if path:
            self.current_figure.savefig(path, dpi=300, bbox_inches="tight")
            QMessageBox.information(self, "Saved", f"Saved to:\n{path}")


# ─────────────────────────────────────────────

if __name__ == "__main__":
    apply_wiley_style()
    app = QApplication(sys.argv)
    win = TGAPlotter()
    win.show()
    sys.exit(app.exec())