"""
CO2 Trace Plotter
=================
Select and overlay multiple CO2 sensor CSV logs.
- Aligns traces to elapsed time (t=0 at first data point)
- Marks light-on/off events as vertical dashed lines
- Wiley single-column figure style (3.3 in wide)

Usage:
    python co2_trace_plotter.py [file1.csv file2.csv ...]

Dependencies:
    pip install pandas matplotlib PyQt6
"""

import sys
import os
import pandas as pd
import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QListWidget, QListWidgetItem, QFileDialog, QLabel,
    QSplitter, QCheckBox, QGroupBox, QComboBox, QDoubleSpinBox,
    QSpinBox, QMessageBox, QFrame
)
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont

# ── Wiley single-column style ──────────────────────────────────────────────
WILEY = {
    "figure.figsize":       (3.3, 2.6),
    "figure.dpi":           150,
    "font.family":          "sans-serif",
    "font.sans-serif":      ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size":            7,
    "axes.labelsize":       8,
    "axes.titlesize":       8,
    "xtick.labelsize":      7,
    "ytick.labelsize":      7,
    "legend.fontsize":      6,
    "legend.frameon":       True,
    "legend.framealpha":    0.8,
    "axes.linewidth":       0.8,
    "xtick.major.width":    0.8,
    "ytick.major.width":    0.8,
    "lines.linewidth":      1.0,
    "axes.grid":            True,
    "grid.linewidth":       0.4,
    "grid.alpha":           0.4,
    "savefig.dpi":          600,
    "savefig.bbox":         "tight",
    "savefig.transparent":  False,
}

PALETTE = [
    "#1f77b4", "#d62728", "#2ca02c", "#ff7f0e",
    "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
]

LIGHT_COLOR = "#e6a817"


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp").reset_index(drop=True)
    t0 = df["timestamp"].iloc[0]
    df["elapsed_s"] = (df["timestamp"] - t0).dt.total_seconds()
    df["elapsed_min"] = df["elapsed_s"] / 60.0
    return df


def get_light_events(df: pd.DataFrame):
    """Return list of (elapsed_min, label) for rows with a light_event value."""
    mask = df["light_event"].notna() & (df["light_event"].astype(str).str.strip() != "")
    events = df.loc[mask, ["elapsed_min", "light_event"]].copy()
    return list(zip(events["elapsed_min"], events["light_event"]))


class PlotCanvas(FigureCanvasQTAgg):
    def __init__(self, parent=None):
        with plt.rc_context(WILEY):
            self.fig, self.ax = plt.subplots()
        super().__init__(self.fig)
        self.setParent(parent)
        self.fig.patch.set_facecolor("white")

    def redraw(self, datasets, options):
        self.ax.clear()
        x_unit = options["x_unit"]          # "min" or "s"
        show_events = options["show_events"]
        smooth = options["smooth"]           # rolling window, 1 = off
        baseline = options["baseline"]       # subtract first N seconds mean

        for i, (label, df) in enumerate(datasets):
            col = PALETTE[i % len(PALETTE)]
            x = df["elapsed_min"] if x_unit == "min" else df["elapsed_s"]

            y = df["co2_ppm"].copy()
            if baseline > 0:
                mask = df["elapsed_s"] <= baseline
                if mask.any():
                    y = y - y[mask].mean()
            if smooth > 1:
                y = y.rolling(smooth, center=True, min_periods=1).mean()

            self.ax.plot(x, y, color=col, label=label, lw=0.9)

            if show_events:
                for t_min, ev_label in get_light_events(df):
                    t_plot = t_min if x_unit == "min" else t_min * 60
                    self.ax.axvline(t_plot, color=col, ls="--", lw=0.7, alpha=0.75)

        xlabel = "Time (min)" if x_unit == "min" else "Time (s)"
        ylabel = "ΔCO₂ (ppm)" if baseline > 0 else "CO₂ (ppm)"
        self.ax.set_xlabel(xlabel)
        self.ax.set_ylabel(ylabel)
        if datasets:
            self.ax.legend(loc="best")
        self.fig.tight_layout()
        self.draw()


class MainWindow(QMainWindow):
    def __init__(self, preloaded=None):
        super().__init__()
        self.setWindowTitle("CO₂ Trace Plotter")
        self.setMinimumSize(900, 520)

        self.files: dict[str, pd.DataFrame] = {}   # path → df

        # ── Central layout ──────────────────────────────────────────────────
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        root.addWidget(splitter)

        # ── Left panel ──────────────────────────────────────────────────────
        left = QWidget()
        left.setMaximumWidth(260)
        lv = QVBoxLayout(left)
        lv.setSpacing(6)

        lv.addWidget(QLabel("<b>Loaded files</b>"))
        self.file_list = QListWidget()
        self.file_list.setSelectionMode(QListWidget.SelectionMode.MultiSelection)
        self.file_list.setToolTip("Select files to plot (Ctrl+click for multi-select)")
        lv.addWidget(self.file_list)

        btn_add = QPushButton("➕  Add files…")
        btn_add.clicked.connect(self.add_files)
        btn_remove = QPushButton("✕  Remove selected")
        btn_remove.clicked.connect(self.remove_files)
        lv.addWidget(btn_add)
        lv.addWidget(btn_remove)

        lv.addWidget(self._hsep())

        # ── Options ─────────────────────────────────────────────────────────
        opt_box = QGroupBox("Plot options")
        ov = QVBoxLayout(opt_box)

        # x unit
        xu_row = QHBoxLayout()
        xu_row.addWidget(QLabel("X axis:"))
        self.x_unit = QComboBox()
        self.x_unit.addItems(["Minutes", "Seconds"])
        xu_row.addWidget(self.x_unit)
        ov.addLayout(xu_row)

        # smoothing
        sm_row = QHBoxLayout()
        sm_row.addWidget(QLabel("Smooth (pts):"))
        self.smooth = QSpinBox()
        self.smooth.setRange(1, 300)
        self.smooth.setValue(1)
        self.smooth.setToolTip("Rolling mean window; 1 = off")
        sm_row.addWidget(self.smooth)
        ov.addLayout(sm_row)

        # baseline subtraction
        bl_row = QHBoxLayout()
        bl_row.addWidget(QLabel("Baseline (s):"))
        self.baseline = QSpinBox()
        self.baseline.setRange(0, 600)
        self.baseline.setValue(0)
        self.baseline.setToolTip("Subtract mean of first N seconds (0 = off)")
        bl_row.addWidget(self.baseline)
        ov.addLayout(bl_row)

        # light events
        self.show_events = QCheckBox("Show light events")
        self.show_events.setChecked(True)
        ov.addWidget(self.show_events)

        lv.addWidget(opt_box)
        lv.addWidget(self._hsep())

        btn_plot = QPushButton("▶  Plot selected")
        btn_plot.setFont(QFont("Arial", 9, QFont.Weight.Bold))
        btn_plot.clicked.connect(self.plot)
        lv.addWidget(btn_plot)

        btn_save = QPushButton("💾  Export figure…")
        btn_save.clicked.connect(self.export)
        lv.addWidget(btn_save)

        lv.addStretch()
        splitter.addWidget(left)

        # ── Right panel (canvas) ─────────────────────────────────────────────
        right = QWidget()
        rv = QVBoxLayout(right)
        self.canvas = PlotCanvas(right)
        toolbar = NavigationToolbar2QT(self.canvas, right)
        rv.addWidget(toolbar)
        rv.addWidget(self.canvas)
        splitter.addWidget(right)
        splitter.setStretchFactor(1, 3)

        # ── Pre-load files passed on CLI ─────────────────────────────────────
        if preloaded:
            self._load_paths(preloaded)

    # ── helpers ─────────────────────────────────────────────────────────────

    def _hsep(self):
        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        return line

    def _load_paths(self, paths):
        for p in paths:
            if p in self.files:
                continue
            try:
                df = load_csv(p)
                self.files[p] = df
                label = os.path.basename(p)
                item = QListWidgetItem(label)
                item.setData(Qt.ItemDataRole.UserRole, p)
                item.setSelected(True)
                self.file_list.addItem(item)
            except Exception as e:
                QMessageBox.warning(self, "Load error", f"{p}:\n{e}")

    # ── slots ────────────────────────────────────────────────────────────────

    def add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Open CO₂ CSV files", "", "CSV files (*.csv);;All files (*)"
        )
        self._load_paths(paths)

    def remove_files(self):
        for item in self.file_list.selectedItems():
            path = item.data(Qt.ItemDataRole.UserRole)
            self.files.pop(path, None)
            self.file_list.takeItem(self.file_list.row(item))

    def _get_options(self):
        return {
            "x_unit":      "min" if self.x_unit.currentIndex() == 0 else "s",
            "show_events": self.show_events.isChecked(),
            "smooth":      self.smooth.value(),
            "baseline":    self.baseline.value(),
        }

    def plot(self):
        selected = self.file_list.selectedItems()
        if not selected:
            QMessageBox.information(self, "Nothing selected", "Select at least one file.")
            return
        datasets = []
        for item in selected:
            path = item.data(Qt.ItemDataRole.UserRole)
            datasets.append((item.text(), self.files[path]))
        self.canvas.redraw(datasets, self._get_options())

    def export(self):
        path, filt = QFileDialog.getSaveFileName(
            self, "Save figure", "co2_traces.png",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)"
        )
        if path:
            with plt.rc_context(WILEY):
                self.canvas.fig.savefig(path)
            QMessageBox.information(self, "Saved", f"Figure saved to:\n{path}")


# ── Entry point ──────────────────────────────────────────────────────────────

def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    preloaded = sys.argv[1:] if len(sys.argv) > 1 else []
    win = MainWindow(preloaded=preloaded)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()