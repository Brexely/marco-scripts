"""
BET Plotter — Micromeritics XLS Reader
=======================================
Reads Micromeritics MicroActive .XLS export files directly.
Produces Wiley-style figures:
  - N2 adsorption/desorption isotherm
  - NLDFT pore size distribution (dV/dW or dV/dlog(W))
  - BET summary values extracted automatically

Usage: python bet_plotter.py
Then add files via the GUI.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QGroupBox, QMessageBox,
    QFileDialog, QListWidget, QLabel, QAbstractItemView,
    QCheckBox, QComboBox
)


# ─────────────────────────────────────────────
# WILEY STYLE
# ─────────────────────────────────────────────

COLORS = [
    "#003DA5",  # blue  (adsorption)
    "#C8102E",  # red   (desorption)
    "#007A53",  # green
    "#F28C00",  # orange
    "#6E2585",  # purple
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
# XLS PARSER
# ─────────────────────────────────────────────

def _find_data_start(df: pd.DataFrame, keyword: str) -> Optional[int]:
    """Find row index where a column header keyword first appears."""
    for i, row in df.iterrows():
        for val in row.values:
            if isinstance(val, str) and keyword.lower() in val.lower():
                return i
    return None


def parse_micromeritics_xls(filepath: str) -> dict:
    """
    Parse a Micromeritics MicroActive .XLS export.
    Returns dict with keys:
      - sample_name
      - bet_ssa       (m²/g)
      - bet_c
      - bet_rsq
      - ads_pressure  (array, relative P/P0)
      - ads_loading   (array, mmol/g)
      - des_pressure  (array, relative P/P0, may be empty)
      - des_loading   (array, mmol/g, may be empty)
      - psd_width     (array, Å)
      - psd_dvdw      (array, dV/dW cm³/g·Å)
      - psd_dvdlogw   (array, dV/dlog(W) cm³/g)
      - psd_cumvol    (array, cm³/g)
    """
    result = {
        "sample_name": Path(filepath).stem,
        "bet_ssa": None, "bet_c": None, "bet_rsq": None,
        "ads_pressure": np.array([]), "ads_loading": np.array([]),
        "des_pressure": np.array([]), "des_loading": np.array([]),
        "psd_width": np.array([]), "psd_dvdw": np.array([]),
        "psd_dvdlogw": np.array([]), "psd_cumvol": np.array([]),
    }

    xl = pd.ExcelFile(filepath, engine="xlrd")

    # ── BET AutoFit Summary ──────────────────
    if "BET AutoFit - Summary" in xl.sheet_names:
        df = pd.read_excel(filepath, engine="xlrd",
                           sheet_name="BET AutoFit - Summary", header=None)
        for i, row in df.iterrows():
            v0 = str(row.iloc[0]).strip()
            v1 = row.iloc[1]
            if "Surface Area" in v0:
                try:
                    result["bet_ssa"] = float(str(v1).replace(",", "."))
                except:
                    pass
            elif v0 == "C":
                try:
                    result["bet_c"] = float(str(v1).replace(",", "."))
                except:
                    pass
            elif v0 == "Rsq":
                try:
                    result["bet_rsq"] = float(str(v1).replace(",", "."))
                except:
                    pass

    # Fallback to BET Tabular Report
    if result["bet_ssa"] is None and "BET Tabular Report" in xl.sheet_names:
        df = pd.read_excel(filepath, engine="xlrd",
                           sheet_name="BET Tabular Report", header=None)
        for i, row in df.iterrows():
            v0 = str(row.iloc[0]).strip()
            if "BET surface area" in v0:
                try:
                    val_str = str(row.iloc[1]).split("±")[0].strip()
                    result["bet_ssa"] = float(val_str.replace(",", "."))
                except:
                    pass

    # ── Isotherm ─────────────────────────────
    iso_sheet = "Isotherm Linear Plot"
    if iso_sheet in xl.sheet_names:
        df = pd.read_excel(filepath, engine="xlrd",
                           sheet_name=iso_sheet, header=None)
        hdr = _find_data_start(df, "Relative Pressure")
        if hdr is not None:
            data = pd.read_excel(filepath, engine="xlrd",
                                 sheet_name=iso_sheet, header=hdr)
            data = data.apply(pd.to_numeric, errors="coerce")
            cols = data.columns.tolist()

            # Adsorption = first two columns
            if len(cols) >= 2:
                ads = data.iloc[:, :2].dropna()
                result["ads_pressure"] = ads.iloc[:, 0].values
                result["ads_loading"]  = ads.iloc[:, 1].values

            # Desorption = columns 2 and 3 if present
            if len(cols) >= 4:
                des = data.iloc[:, 2:4].dropna()
                result["des_pressure"] = des.iloc[:, 0].values
                result["des_loading"]  = des.iloc[:, 1].values

    # ── PSD from DFT Pore Size Pore Table ────
    if "DFT Pore Size Pore Table" in xl.sheet_names:
        df = pd.read_excel(filepath, engine="xlrd",
                           sheet_name="DFT Pore Size Pore Table", header=None)
        hdr = _find_data_start(df, "Pore Width")
        if hdr is not None:
            data = pd.read_excel(filepath, engine="xlrd",
                                 sheet_name="DFT Pore Size Pore Table", header=hdr)
            data = data.apply(pd.to_numeric, errors="coerce").dropna()
            # Columns: Pore Width | Cumulative Pore Volume | Incremental Pore Volume | ...
            if len(data.columns) >= 3:
                w    = data.iloc[:, 0].values  # Pore Width (Å)
                vcum = data.iloc[:, 1].values  # Cumulative Pore Volume (cm³/g)
                vinc = data.iloc[:, 2].values  # Incremental Pore Volume (cm³/g)

                result["psd_width"]  = w
                result["psd_cumvol"] = vcum

                # Compute dV/dW from incremental volume / bin width
                dw = np.diff(w, prepend=w[0])
                dw[dw == 0] = np.nan
                result["psd_dvdw"] = vinc / dw

                # Compute dV/dlog(W): dV / d(log10(W)) = dV/dW * W * ln(10)
                result["psd_dvdlogw"] = vinc / np.where(dw != 0, dw, np.nan) * w * np.log(10)

    return result


# ─────────────────────────────────────────────
# MAIN WINDOW
# ─────────────────────────────────────────────

class BETPlotter(QWidget):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("BET Plotter — Micromeritics XLS")
        self.file_list   = []
        self.parsed_data = []
        self.current_figure = None
        self._build_ui()

    def _build_ui(self):
        main = QVBoxLayout(self)

        # Files
        fg = QGroupBox("Files (.XLS from MicroActive)")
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

        # Plot options
        og = QGroupBox("Plot Options")
        ol = QVBoxLayout(og)

        self.show_isotherm_cb = QCheckBox("Show Isotherm")
        self.show_isotherm_cb.setChecked(True)
        self.show_psd_cb = QCheckBox("Show Pore Size Distribution")
        self.show_psd_cb.setChecked(True)
        self.show_desorption_cb = QCheckBox("Show Desorption Branch")
        self.show_desorption_cb.setChecked(True)

        ol.addWidget(self.show_isotherm_cb)
        ol.addWidget(self.show_psd_cb)
        ol.addWidget(self.show_desorption_cb)

        self.psd_mode = QComboBox()
        self.psd_mode.addItems(["dV/dW (incremental)", "dV/dlog(W)"])
        ol.addWidget(QLabel("PSD mode:"))
        ol.addWidget(self.psd_mode)

        self.double_x_cb = QCheckBox("x2 pore axis (radius to diameter)")
        self.double_x_cb.setChecked(True)
        ol.addWidget(self.double_x_cb)

        from PyQt6.QtWidgets import QLineEdit
        self.psd_xmax_input = QLineEdit("50")
        ol.addWidget(QLabel("PSD x-axis max (Å):"))
        ol.addWidget(self.psd_xmax_input)

        main.addWidget(og)

        # BET summary display
        self.summary_label = QLabel("BET summary will appear here after loading files.")
        self.summary_label.setWordWrap(True)
        main.addWidget(self.summary_label)

        # Buttons
        br2 = QHBoxLayout()
        plot_btn   = QPushButton("Plot")
        export_btn = QPushButton("Export")
        plot_btn.clicked.connect(self._plot)
        export_btn.clicked.connect(self._export)
        br2.addWidget(plot_btn)
        br2.addWidget(export_btn)
        main.addLayout(br2)

    def _add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Micromeritics XLS Files", "",
            "Excel Files (*.xls *.XLS);;All Files (*)"
        )
        for p in paths:
            data = parse_micromeritics_xls(p)
            self.file_list.append(p)
            self.parsed_data.append(data)
            label = f"{data['sample_name']}"
            if data["bet_ssa"]:
                label += f"  |  BET SSA: {data['bet_ssa']:.1f} m²/g"
            self.list_widget.addItem(label)

        self._update_summary()

    def _remove_files(self):
        for item in self.list_widget.selectedItems():
            row = self.list_widget.row(item)
            self.list_widget.takeItem(row)
            self.file_list.pop(row)
            self.parsed_data.pop(row)
        self._update_summary()

    def _update_summary(self):
        if not self.parsed_data:
            self.summary_label.setText("No files loaded.")
            return
        lines = []
        for d in self.parsed_data:
            line = f"<b>{d['sample_name']}</b>"
            if d["bet_ssa"]:
                line += f" — BET SSA: {d['bet_ssa']:.1f} m²/g"
            if d["bet_c"]:
                line += f", C: {d['bet_c']:.0f}"
            if d["bet_rsq"]:
                line += f", R²: {d['bet_rsq']:.5f}"
            lines.append(line)
        self.summary_label.setText("<br>".join(lines))

    def _plot(self):
        if not self.parsed_data:
            QMessageBox.warning(self, "No data", "Please add XLS files first.")
            return

        if self.current_figure:
            plt.close(self.current_figure)

        show_iso = self.show_isotherm_cb.isChecked()
        show_psd = self.show_psd_cb.isChecked()
        show_des = self.show_desorption_cb.isChecked()
        use_logw  = self.psd_mode.currentIndex() == 1
        double_x  = self.double_x_cb.isChecked()
        try:
            psd_xmax = float(self.psd_xmax_input.text().strip())
        except ValueError:
            psd_xmax = 50.0

        n_panels = int(show_iso) + int(show_psd)
        if n_panels == 0:
            return

        # 180x90 mm converted to inches (1 inch = 25.4 mm)
        fig, axes = plt.subplots(1, n_panels, figsize=(180/25.4, 90/25.4))
        if n_panels == 1:
            axes = [axes]

        self.current_figure = fig
        panel = 0

        # ── Isotherm panel ────────────────────
        if show_iso:
            ax = axes[panel]
            for i, d in enumerate(self.parsed_data):
                c_ads = COLORS[i * 2 % len(COLORS)]
                c_des = COLORS[(i * 2 + 1) % len(COLORS)]

                if len(d["ads_pressure"]) > 0:
                    ax.plot(d["ads_pressure"], d["ads_loading"],
                            "o", ms=2.5, color=c_ads,
                            label=f"{d['sample_name']} ads")

                if show_des and len(d["des_pressure"]) > 0:
                    ax.plot(d["des_pressure"], d["des_loading"],
                            "s", ms=2.5, color=c_des, fillstyle="none",
                            label=f"{d['sample_name']} des")

            style_axes(ax,
                       "Relative Pressure ($p/p_0$)",
                       "Quantity Adsorbed (mmol g$^{-1}$)")
            ax.legend(frameon=False, loc="lower right")
            panel += 1

        # ── PSD panel ─────────────────────────
        if show_psd:
            ax = axes[panel]
            for i, d in enumerate(self.parsed_data):
                c = COLORS[i * 2 % len(COLORS)]
                w = d["psd_width"] * (2 if double_x else 1)

                if use_logw:
                    y = d["psd_dvdlogw"]
                    ylabel = "d$V$/d log($W$) (cm³ g$^{-1}$)"
                else:
                    y = d["psd_dvdw"]
                    ylabel = "d$V$/d$W$ (cm³ g$^{-1}$ Å$^{-1}$)"

                if len(w) > 0 and len(y) > 0:
                    ax.plot(w, y, "-", color=c,
                            label=d["sample_name"])

            style_axes(ax, "Pore Width (Å)", ylabel)
            ax.set_xlim(0, psd_xmax * (2 if double_x else 1))
            ax.legend(frameon=False)
            panel += 1

        fig.tight_layout()
        plt.show()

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
    win = BETPlotter()
    win.show()
    sys.exit(app.exec())