"""
XRD Data Plotter — with Auto-Normalization
-----------------------------------------------------------------
- All patterns normalized to [0, 1] by highest intensity peak
- Simulated pattern auto-detected by filename keyword
- Stacked or overlap mode
- Baseline correction: None / Flat / ALS, plus optional Savitzky-Golay
- Wiley-style export
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.linalg import solveh_banded, LinAlgError
from scipy.signal import savgol_filter
from PyQt6.QtWidgets import (
    QApplication, QWidget, QFileDialog, QGroupBox, QCheckBox,
    QLineEdit, QPushButton, QHBoxLayout, QVBoxLayout,
    QRadioButton, QListWidget, QLabel, QMessageBox, QAbstractItemView,
    QButtonGroup,
)


# ─────────────────────────────────────────────
# WILEY STYLE
# ─────────────────────────────────────────────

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
# PROCESSING
# ─────────────────────────────────────────────

def _second_diff_banded(L, lam):
    """lam * D D^T (second-difference penalty) in upper banded form for solveh_banded."""
    ab = np.zeros((3, L))
    ab[2] = 6.0
    ab[2, [0, -1]] = 1.0
    ab[2, [1, -2]] = 5.0
    ab[1, 1:] = -4.0
    ab[1, [1, -1]] = -2.0
    ab[0, 2:] = 1.0
    return lam * ab


def _als_step(ab_penalty, w, y):
    """Solve (W + lam D D^T) z = W y. Pentadiagonal, so O(n) with a banded solver."""
    ab = ab_penalty.copy()
    ab[2] += w
    try:
        return solveh_banded(ab, w * y, check_finite=False)
    except LinAlgError:          # not positive definite (e.g. all weights zero)
        L = len(y)
        D = sparse.diags([1, -2, 1], [0, -1, -2], shape=(L, L - 2))
        lam_DDt = ab_penalty[0, 2] * D.dot(D.T) if L > 2 else 0
        return spsolve((sparse.diags(w, 0) + lam_DDt).tocsc(), w * y)


def als_baseline(intensity, lam=1e6, p=0.001, n_iter=10):
    """Asymmetric Least Squares baseline-corrected signal (returns y - baseline)."""
    y = np.asarray(intensity, dtype=np.float64)
    L = len(y)
    if L < 4:
        return np.zeros_like(y)
    pen = _second_diff_banded(L, lam)
    w = np.ones(L)
    baseline = y.copy()
    for _ in range(n_iter):
        baseline = _als_step(pen, w, y)
        w = p * (y > baseline) + (1 - p) * (y <= baseline)
    return y - baseline


def flat_baseline(intensity, percentile=5.0):
    """
    Simple constant-offset baseline correction: subtracts a single flat
    value estimated as a low percentile of the intensity (default: 5th
    percentile, i.e. close to the minimum but robust to a few
    anomalously low/negative noise points). Use percentile=0 for a pure
    min-subtraction.

    Unlike ALS, this does not track slow drift across the pattern -- it
    just shifts the whole trace down by one constant so the background
    sits near zero. Use this when ALS is over-correcting (e.g. eating
    into broad/real features it mistakes for drift).
    """
    y = np.asarray(intensity, dtype=np.float64)
    base_value = np.percentile(y, percentile)
    return y - base_value


def apply_savgol(intensity, wl=11, po=3):
    if wl % 2 == 0:
        wl += 1
    return savgol_filter(intensity, wl, po)


def normalize(intensity):
    """Normalize intensity to [0, 1] by the highest peak."""
    mx = intensity.max()
    if mx == 0:
        return intensity
    return intensity / mx


def parse_xrd_file(filename):
    ext = Path(filename).suffix.lower()

    with open(filename, encoding="utf-8", errors="ignore") as fh:
        lines = fh.readlines()

    # STOE .asc with [Scan points] header
    scan_start = next(
        (i + 1 for i, l in enumerate(lines) if "[Scan points]" in l), None
    )

    if scan_start is not None:
        rows = []
        for line in lines[scan_start:]:
            parts = line.strip().split(",")
            if len(parts) >= 3:
                try:
                    rows.append((float(parts[0]), float(parts[2])))
                except ValueError:
                    pass
        data = pd.DataFrame(rows, columns=["Angle", "Intensity"])

    else:
        # Generic whitespace / tab / comma separated
        sep = "\t" if ext == ".tsv" else r"\s+"
        data = pd.read_csv(filename, sep=sep, header=None, comment="#")
        data = data.iloc[:, :2]
        data.columns = ["Angle", "Intensity"]

    data = data.apply(pd.to_numeric, errors="coerce").dropna()
    return data


# ─────────────────────────────────────────────
# MAIN WINDOW
# ─────────────────────────────────────────────

class XRDPlotter(QWidget):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("XRD Plotter — Normalized")
        self.file_list = []       # list of {"path": ..., "label": ...}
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
        self.radio_stack   = QRadioButton("Stacked")
        self.radio_overlap = QRadioButton("Overlap")
        self.radio_stack.setChecked(True)
        ml.addWidget(self.radio_stack)
        ml.addWidget(self.radio_overlap)
        main.addWidget(mode_grp)

        # Parameters
        param_grp = QGroupBox("Parameters")
        pl = QVBoxLayout(param_grp)

        self.offset_input = QLineEdit()
        self.offset_input.setPlaceholderText("Stack offset (default 1.1)")

        self.cutoff_lo = QLineEdit()
        self.cutoff_lo.setPlaceholderText("Min 2θ (default: 3.0)")

        self.cutoff_hi = QLineEdit()
        self.cutoff_hi.setPlaceholderText("Max 2θ (default: data max)")

        pl.addWidget(QLabel("Stack offset:"))
        pl.addWidget(self.offset_input)
        pl.addWidget(QLabel("Min 2θ:"))
        pl.addWidget(self.cutoff_lo)
        pl.addWidget(QLabel("Max 2θ:"))
        pl.addWidget(self.cutoff_hi)
        main.addWidget(param_grp)

        # Processing
        proc_grp = QGroupBox("Processing")
        prl = QVBoxLayout(proc_grp)

        prl.addWidget(QLabel("Baseline correction:"))
        baseline_row = QHBoxLayout()
        self.radio_baseline_none = QRadioButton("None")
        self.radio_baseline_flat = QRadioButton("Flat")
        self.radio_baseline_als  = QRadioButton("ALS")
        self.radio_baseline_none.setChecked(True)
        self.baseline_group = QButtonGroup(self)
        for rb in (self.radio_baseline_none, self.radio_baseline_flat, self.radio_baseline_als):
            self.baseline_group.addButton(rb)
            baseline_row.addWidget(rb)
        prl.addLayout(baseline_row)

        self.flat_percentile_input = QLineEdit()
        self.flat_percentile_input.setPlaceholderText("Flat baseline percentile (default 5.0)")
        prl.addWidget(self.flat_percentile_input)

        self.sg_cb = QCheckBox("Savitzky-Golay Smoothing")
        prl.addWidget(self.sg_cb)

        main.addWidget(proc_grp)

        # Simulated pattern note
        note = QLabel(
            "Tip: label any file containing 'sim', 'simul', or 'calc' in its\n"
            "filename to auto-style it as a dashed simulated pattern."
        )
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
            self, "Select XRD Files", "",
            "XRD Files (*.csv *.txt *.xy *.dat *.tsv *.asc);;All Files (*)"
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

    # ── HELPERS ───────────────────────────────

    def _get_float(self, field, default=None):
        try:
            t = field.text().strip()
            return float(t) if t else default
        except ValueError:
            return default

    def _is_simulated(self, label: str) -> bool:
        return any(k in label.lower() for k in ("sim", "simul", "calc", "mercury"))

    # ── PROCESSING ────────────────────────────

    def _process(self, path):
        df = parse_xrd_file(path)

        lo = self._get_float(self.cutoff_lo, default=3.0)
        hi = self._get_float(self.cutoff_hi)

        if lo is not None:
            df = df[df["Angle"] >= lo]
        if hi is not None:
            df = df[df["Angle"] <= hi]

        angles    = df["Angle"].values
        intensity = df["Intensity"].values.copy()

        if self.radio_baseline_flat.isChecked():
            pct = self._get_float(self.flat_percentile_input, default=5.0)
            intensity = flat_baseline(intensity, percentile=pct)
            intensity = np.clip(intensity, 0, None)
        elif self.radio_baseline_als.isChecked():
            intensity = als_baseline(intensity)
            intensity = np.clip(intensity, 0, None)
        # "None" -> leave intensity untouched, no clipping

        if self.sg_cb.isChecked() and len(intensity) > 11:
            intensity = apply_savgol(intensity)

        # Normalize to [0, 1] by the highest intensity peak
        intensity = normalize(intensity)

        return angles, intensity

    # ── PLOT ──────────────────────────────────

    def _plot(self):
        if not self.file_list:
            QMessageBox.warning(self, "No files", "Please add XRD files first.")
            return

        if self.current_figure:
            plt.close(self.current_figure)

        fig, ax = plt.subplots(figsize=(3.1, 3.1))
        self.current_figure = fig

        offset     = self._get_float(self.offset_input, 1.1)
        stacked    = self.radio_stack.isChecked()
        curr_off   = 0.0

        for fi in self.file_list:
            x, y = self._process(fi["path"])
            if len(x) == 0:
                continue

            is_sim = self._is_simulated(fi["label"])

            ax.plot(
                x, y + curr_off,
                linewidth = 0.75,
                linestyle = "--" if is_sim else "-",
                label     = fi["label"],
                zorder    = 1 if is_sim else 2,
            )

            if stacked:
                curr_off += offset

        # Enforce x-axis limits explicitly so the cutoff is always respected
        lo = self._get_float(self.cutoff_lo, default=3.0)
        hi = self._get_float(self.cutoff_hi)
        ax.set_xlim(
            left  = lo if lo is not None else ax.get_xlim()[0],
            right = hi if hi is not None else ax.get_xlim()[1],
        )

        style_axes(ax, "2θ (°)", "Normalized Intensity (a.u.)")

        # Hide y-ticks — normalized stacked patterns don't need them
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
    win = XRDPlotter()
    win.show()
    sys.exit(app.exec())