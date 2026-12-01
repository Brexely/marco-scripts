#!/usr/bin/env python3
"""
Electrochemical CV + Capacitance Plotter GUI
Supports: CV overlay, Differential Capacitance, Double-Layer Capacitance (Cdl vs scan rate)
"""

import sys
import re
import numpy as np
import matplotlib
matplotlib.use('QtAgg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qtagg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure
from pathlib import Path

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QListWidget, QListWidgetItem, QFileDialog,
    QGroupBox, QComboBox, QSplitter, QTabWidget, QCheckBox,
    QDoubleSpinBox, QSpinBox, QGridLayout, QAbstractItemView,
    QMessageBox, QLineEdit, QScrollArea, QFrame, QRadioButton,
    QButtonGroup, QSizePolicy
)
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QFont, QColor

# ─────────────────────────────────────────────
# WILEY rcParams (85 mm column, Arial 7–8 pt)
# ─────────────────────────────────────────────
WILEY_RC = {
    'font.family': 'Arial',
    'font.size': 8,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'xtick.labelsize': 11,
    'ytick.labelsize': 11,
    'legend.fontsize': 11,
    'lines.linewidth': 1.0,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.8,
    'ytick.major.width': 0.8,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'axes.spines.top': False,
    'axes.spines.right': False,
    'figure.dpi': 100,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
}


# ─────────────────────────────────────────────
# DATA READING
# ─────────────────────────────────────────────
def read_palmsense_csv(filepath):
    """
    Read a PalmSens multi-experiment CSV (UTF-16).
    Auto-detects header layout — handles both:
      • Old format: separate group-name row (line 2) + scan-name row (line 3)
      • New format: single row with names like "Carbon Paper N2: CV i vs E Scan 1"
    """
    with open(filepath, 'r', encoding='utf-16') as f:
        lines = [line.rstrip('\r\n') for line in f.readlines()]

    # ── Find the scan-name row (first line containing "Scan") ──
    scan_row_idx = None
    for i, line in enumerate(lines):
        if re.search(r'\bScan\b', line, re.IGNORECASE):
            scan_row_idx = i
            break

    if scan_row_idx is None:
        raise ValueError("Could not find a row containing 'Scan' in the CSV header.")

    scan_row  = lines[scan_row_idx].split(',')

    # ── Find the units row ("V" and "µA"/"mA"/"A") ──
    units_row_idx = None
    for i in range(scan_row_idx + 1, min(scan_row_idx + 10, len(lines))):
        parts = lines[i].split(',')
        if any(p.strip() == 'V' for p in parts) and \
           any(p.strip() in ('µA', 'mA', 'A', '\u03bcA') for p in parts):
            units_row_idx = i
            break

    data_start = (units_row_idx + 1) if units_row_idx is not None else (scan_row_idx + 4)
    data_rows  = [line.split(',') for line in lines[data_start:] if line.strip()]

    # ── Check whether there is a separate group-name row above scan_row ──
    # Old format: lines[scan_row_idx - 1] has non-empty group names
    group_row = None
    if scan_row_idx > 0:
        candidate = lines[scan_row_idx - 1].split(',')
        if any(c.strip() for c in candidate):
            group_row = candidate

    experiments = {}

    for col_idx, cell in enumerate(scan_row):
        cell = cell.strip()
        if not cell or 'Scan' not in cell:
            continue

        m = re.search(r'Scan\s*(\d+)', cell, re.IGNORECASE)
        scan_num = int(m.group(1)) if m else 1

        # ── Determine group name ──
        if group_row:
            # Old format: walk back to find last non-empty group cell
            grp = ''
            for back in range(col_idx, -1, -1):
                if back < len(group_row) and group_row[back].strip():
                    grp = group_row[back].strip()
                    break
        else:
            # New format: strip "Scan N" suffix from the cell itself
            grp = re.sub(r':?\s*CV\s+i\s+vs\s+E\s+Scan\s*\d+\s*$', '',
                         cell, flags=re.IGNORECASE).strip()
            # fallback: just strip trailing "Scan N"
            if not grp:
                grp = re.sub(r'\s*Scan\s*\d+\s*$', '', cell).strip()

        grp = grp.rstrip('|').strip()
        grp = re.sub(r'TAPzT', 'TAPyT', grp)   # fix known typo

        # ── Read voltage / current columns ──
        voltage, current = [], []
        for row in data_rows:
            try:
                v = float(row[col_idx])
                i = float(row[col_idx + 1])
                voltage.append(v)
                current.append(i)
            except (IndexError, ValueError):
                continue

        if not voltage:
            continue

        if grp not in experiments:
            experiments[grp] = []
        experiments[grp].append({
            'voltage': np.array(voltage),
            'current': np.array(current),
            'scan':    scan_num
        })

    for key in experiments:
        experiments[key].sort(key=lambda x: x['scan'])

    return experiments


def parse_scan_rate(exp_name):
    """Extract scan rate in mV/s from experiment name."""
    m = re.search(r'(\d+)\s*mV/s', exp_name, re.IGNORECASE)
    if m:
        return float(m.group(1))
    return None


def _split_sweeps(voltage, current):
    """
    Split a PalmSens CV into half-sweeps using sign changes in dV.

    Trace structure: 0 → V_min → V_max → 0
      seg1: 0 → V_min          (cathodic, negative window)
      seg2: V_min → V_max      (anodic, spans both windows)
      seg3: V_max → 0          (cathodic return, positive window)

    Returns for the NEGATIVE window:
        v_cat_neg, i_cat_neg  (seg1, ascending)
        v_ano_neg, i_ano_neg  (seg2 ≤ 0, ascending)

    Returns for the POSITIVE window:
        v_ano_pos, i_ano_pos  (seg2 ≥ 0, ascending)
        v_cat_pos, i_cat_pos  (seg3, ascending)

    All arrays sorted ascending in V for np.interp.
    Returns (v_cat_neg, i_cat_neg, v_ano_neg, i_ano_neg,
             v_ano_pos, i_ano_pos, v_cat_pos, i_cat_pos)
    Any window with < 3 points returns None arrays for that window.
    """
    dv = np.diff(voltage)
    sc = np.where(np.diff(np.sign(dv)))[0]

    if len(sc) >= 2:
        t1, t2 = sc[0] + 1, sc[1] + 1
        seg1_v, seg1_i = voltage[:t1],  current[:t1]
        seg2_v, seg2_i = voltage[t1:t2], current[t1:t2]
        seg3_v, seg3_i = voltage[t2:],   current[t2:]

        neg_mask = seg2_v <= seg1_v[0]   # seg2 part in negative window
        pos_mask = seg2_v >= seg1_v[0]   # seg2 part in positive window

        v_cat_neg = seg1_v;             i_cat_neg = seg1_i
        v_ano_neg = seg2_v[neg_mask];   i_ano_neg = seg2_i[neg_mask]
        v_ano_pos = seg2_v[pos_mask];   i_ano_pos = seg2_i[pos_mask]
        v_cat_pos = seg3_v;             i_cat_pos = seg3_i
    else:
        # Fallback: simple split
        half = len(voltage) // 2
        v_cat_neg, i_cat_neg = voltage[:half], current[:half]
        v_ano_neg, i_ano_neg = voltage[half:], current[half:]
        v_ano_pos = np.array([]); i_ano_pos = np.array([])
        v_cat_pos = np.array([]); i_cat_pos = np.array([])

    def _sort(v, i):
        if len(v) < 3:
            return None, None
        s = np.argsort(v)
        return v[s], i[s]

    v_cat_neg, i_cat_neg = _sort(v_cat_neg, i_cat_neg)
    v_ano_neg, i_ano_neg = _sort(v_ano_neg, i_ano_neg)
    v_ano_pos, i_ano_pos = _sort(v_ano_pos, i_ano_pos)
    v_cat_pos, i_cat_pos = _sort(v_cat_pos, i_cat_pos)

    return (v_cat_neg, i_cat_neg, v_ano_neg, i_ano_neg,
            v_ano_pos, i_ano_pos, v_cat_pos, i_cat_pos)


def compute_differential_capacitance(voltage, current, scan_rate_mV_s, area_cm2=1.0):
    """
    Cdiff(V) = |I_ano - I_cat| / (2 * nu * A)
    Computed over the full voltage window (negative + positive).
    Returns (V_common, C_diff [F/cm²])
    """
    (v_cat_neg, i_cat_neg, v_ano_neg, i_ano_neg,
     v_ano_pos, i_ano_pos, v_cat_pos, i_cat_pos) = _split_sweeps(voltage, current)

    nu = scan_rate_mV_s * 1e-3   # V/s
    segments = []

    # Negative window: cathodic (seg1) vs anodic-neg (seg2 ≤ 0)
    if v_cat_neg is not None and v_ano_neg is not None:
        v_lo = max(v_cat_neg.min(), v_ano_neg.min())
        v_hi = min(v_cat_neg.max(), v_ano_neg.max())
        if v_lo < v_hi:
            vc = np.linspace(v_lo, v_hi, 300)
            ic = np.interp(vc, v_cat_neg, i_cat_neg)
            ia = np.interp(vc, v_ano_neg, i_ano_neg)
            C  = np.abs(ia - ic) * 1e-6 / (2.0 * nu * area_cm2)
            segments.append((vc, C))

    # Positive window: anodic-pos (seg2 ≥ 0) vs cathodic-return (seg3)
    if v_ano_pos is not None and v_cat_pos is not None:
        v_lo = max(v_ano_pos.min(), v_cat_pos.min())
        v_hi = min(v_ano_pos.max(), v_cat_pos.max())
        if v_lo < v_hi:
            vc = np.linspace(v_lo, v_hi, 300)
            ia = np.interp(vc, v_ano_pos, i_ano_pos)
            ic = np.interp(vc, v_cat_pos, i_cat_pos)
            C  = np.abs(ia - ic) * 1e-6 / (2.0 * nu * area_cm2)
            segments.append((vc, C))

    if not segments:
        return None, None

    v_all = np.concatenate([s[0] for s in segments])
    C_all = np.concatenate([s[1] for s in segments])
    order = np.argsort(v_all)
    return v_all[order], C_all[order]


def compute_cdl_series(group_exps, area_cm2, scan_key, scale, v_eval=None):
    """
    Cdl from the SLOPE of i_cap vs scan rate.
    i_cap = (|I_anodic| + |I_cathodic|) / 2  at v_eval  [µA]
    If v_eval is None or outside the voltage window, midpoint is used.
    Returns (scan_rates_array, i_cap_array [µA], Cdl_slope [F/cm²])
    """
    scan_rates = []
    i_cap_list = []

    for ename, scans in sorted(group_exps, key=lambda x: parse_scan_rate(x[0]) or 0):
        sr = parse_scan_rate(ename)
        if sr is None:
            continue
        scan = _pick_scan(scans, scan_key)
        v = scan['voltage']
        i = scan['current'] * scale

        (v_cat_neg, i_cat_neg, v_ano_neg, i_ano_neg,
         v_ano_pos, i_ano_pos, v_cat_pos, i_cat_pos) = _split_sweeps(v, i)

        if v_cat_neg is None and v_ano_pos is None:
            continue

        # Use whichever window contains v_mid
        # Prefer negative window; fall back to positive
        v_lo = v_hi = None
        v_cat_use = i_cat_use = v_ano_use = i_ano_use = None

        if v_cat_neg is not None and v_ano_neg is not None:
            v_lo_n = max(v_cat_neg.min(), v_ano_neg.min())
            v_hi_n = min(v_cat_neg.max(), v_ano_neg.max())
            if v_lo_n < v_hi_n:
                v_lo, v_hi = v_lo_n, v_hi_n
                v_cat_use, i_cat_use = v_cat_neg, i_cat_neg
                v_ano_use, i_ano_use = v_ano_neg, i_ano_neg

        if (v_eval is not None and
                (v_lo is None or not (v_lo <= v_eval <= v_hi)) and
                v_ano_pos is not None and v_cat_pos is not None):
            v_lo_p = max(v_ano_pos.min(), v_cat_pos.min())
            v_hi_p = min(v_ano_pos.max(), v_cat_pos.max())
            if v_lo_p < v_hi_p:
                v_lo, v_hi = v_lo_p, v_hi_p
                v_cat_use, i_cat_use = v_cat_pos, i_cat_pos
                v_ano_use, i_ano_use = v_ano_pos, i_ano_pos

        if v_cat_use is None:
            continue

        # Use user-specified potential if within window, else midpoint
        if v_eval is not None and v_lo <= v_eval <= v_hi:
            v_mid = v_eval
        else:
            v_mid = (v_lo + v_hi) / 2.0

        i_c = float(np.interp(v_mid, v_cat_use, i_cat_use))   # negative (cathodic)
        i_a = float(np.interp(v_mid, v_ano_use, i_ano_use))   # positive (anodic)

        # Standard formula: i_cap = (I_a + |I_c|) / 2
        i_cap = (abs(i_a) + abs(i_c)) / 2.0   # µA

        scan_rates.append(sr)
        i_cap_list.append(i_cap)

    if len(scan_rates) < 2:
        return None, None, None

    sr_arr   = np.array(scan_rates, dtype=float)
    icap_arr = np.array(i_cap_list, dtype=float)

    # Cdl = slope of i_cap [µA] vs ν [mV/s], unit conversion:
    # [µA / (mV/s)] = [1e-6 A / (1e-3 V/s)] = 1e-3 F  → divide by area [cm²]
    coeffs = np.polyfit(sr_arr, icap_arr, 1)
    cdl    = coeffs[0] * 1e-6 / (1e-3 * area_cm2)   # F/cm²

    return sr_arr, icap_arr, cdl


def _pick_scan(scans, mode='last'):
    if mode == 'first':
        return scans[0]
    elif mode == 'last':
        return scans[-1]
    elif mode == 'avg':
        v_common = scans[0]['voltage']
        currents = [np.interp(v_common, s['voltage'], s['current']) for s in scans]
        return {'voltage': v_common, 'current': np.mean(currents, axis=0)}
    return scans[-1]


# ─────────────────────────────────────────────
# MATPLOTLIB CANVAS
# ─────────────────────────────────────────────
class MplCanvas(FigureCanvas):
    def __init__(self, parent=None, width=7, height=5):
        with plt.rc_context(WILEY_RC):
            self.fig = Figure(figsize=(width, height), tight_layout=True)
        self.axes = self.fig.add_subplot(111)
        super().__init__(self.fig)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def clear(self):
        self.fig.clear()
        self.axes = self.fig.add_subplot(111)
        self.draw()


# ─────────────────────────────────────────────
# MAIN WINDOW
# ─────────────────────────────────────────────
class CVApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Electrochemical CV & Capacitance Plotter")
        self.resize(1300, 820)

        self.all_data = {}   # {exp_name: [scans]}
        self.filepath = None
        self._cdl_vline = None   # draggable line handle for potential picker

        self._build_ui()

    # ── UI Construction ──────────────────────
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setSpacing(6)

        # ── Left panel ──
        left = QWidget()
        left.setFixedWidth(330)
        left_layout = QVBoxLayout(left)
        left_layout.setSpacing(4)

        # File load
        file_box = QGroupBox("Data File")
        fb_layout = QVBoxLayout(file_box)
        self.lbl_file = QLabel("No file loaded")
        self.lbl_file.setWordWrap(True)
        btn_load = QPushButton("📂  Load CSV")
        btn_load.clicked.connect(self.load_file)
        fb_layout.addWidget(btn_load)
        fb_layout.addWidget(self.lbl_file)
        left_layout.addWidget(file_box)

        # Experiment list
        exp_box = QGroupBox("Experiments  (multi-select)")
        eb_layout = QVBoxLayout(exp_box)

        # Filter
        self.filter_edit = QLineEdit()
        self.filter_edit.setPlaceholderText("Filter by name…")
        self.filter_edit.textChanged.connect(self._filter_list)
        eb_layout.addWidget(self.filter_edit)

        self.exp_list = QListWidget()
        self.exp_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.exp_list.setAlternatingRowColors(True)
        eb_layout.addWidget(self.exp_list)

        # Select helpers
        btn_row = QHBoxLayout()
        btn_all = QPushButton("All")
        btn_all.clicked.connect(self.exp_list.selectAll)
        btn_none = QPushButton("None")
        btn_none.clicked.connect(self.exp_list.clearSelection)
        btn_row.addWidget(btn_all)
        btn_row.addWidget(btn_none)
        eb_layout.addLayout(btn_row)
        left_layout.addWidget(exp_box)

        # Scan selection
        scan_box = QGroupBox("Scan to use")
        sb_layout = QHBoxLayout(scan_box)
        self.scan_bg = QButtonGroup()
        for idx, label in enumerate(["First", "Last", "Average"]):
            rb = QRadioButton(label)
            if idx == 1:
                rb.setChecked(True)
            self.scan_bg.addButton(rb, idx)
            sb_layout.addWidget(rb)
        left_layout.addWidget(scan_box)

        # Parameters
        param_box = QGroupBox("Parameters")
        pg = QGridLayout(param_box)
        pg.addWidget(QLabel("Electrode area (cm²):"), 0, 0)
        self.spin_area = QDoubleSpinBox()
        self.spin_area.setRange(0.001, 100.0)
        self.spin_area.setValue(1.0)
        self.spin_area.setDecimals(4)
        self.spin_area.setSingleStep(0.01)
        pg.addWidget(self.spin_area, 0, 1)

        pg.addWidget(QLabel("Current unit in file:"), 1, 0)
        self.combo_unit = QComboBox()
        self.combo_unit.addItems(["µA", "mA", "A"])
        pg.addWidget(self.combo_unit, 1, 1)

        # Cdl potential selector
        pg.addWidget(QLabel("Cdl eval. potential (V):"), 2, 0)
        self.spin_vcdl = QDoubleSpinBox()
        self.spin_vcdl.setRange(-5.0, 5.0)
        self.spin_vcdl.setValue(-0.40)
        self.spin_vcdl.setDecimals(3)
        self.spin_vcdl.setSingleStep(0.01)
        self.spin_vcdl.setToolTip(
            "Potential used to read i_cap for Cdl calculation.\n"
            "Choose a flat, non-faradaic region of the CV.\n"
            "Use 'Pick V from CV' to set it interactively."
        )
        pg.addWidget(self.spin_vcdl, 2, 1)

        btn_pick_v = QPushButton("🖱  Pick V from CV")
        btn_pick_v.setToolTip("Plots CV overlay with a draggable line — click to set the potential")
        btn_pick_v.clicked.connect(self.pick_cdl_potential)
        pg.addWidget(btn_pick_v, 3, 0, 1, 2)

        left_layout.addWidget(param_box)

        # Plot buttons
        plot_box = QGroupBox("Plot")
        pb_layout = QVBoxLayout(plot_box)

        btn_cv = QPushButton("📈  Plot CV Overlay")
        btn_cv.setStyleSheet("background:#4C72B0;color:white;font-weight:bold;padding:6px")
        btn_cv.clicked.connect(self.plot_cv)

        btn_cdiff = QPushButton("📊  Plot Differential Capacitance")
        btn_cdiff.setStyleSheet("background:#DD8452;color:white;font-weight:bold;padding:6px")
        btn_cdiff.clicked.connect(self.plot_cdiff)

        btn_cdl = QPushButton("📉  Plot Cdl vs Scan Rate")
        btn_cdl.setStyleSheet("background:#55A868;color:white;font-weight:bold;padding:6px")
        btn_cdl.clicked.connect(self.plot_cdl)

        btn_save = QPushButton("💾  Save Figure (300 dpi)")
        btn_save.clicked.connect(self.save_figure)

        pb_layout.addWidget(btn_cv)
        pb_layout.addWidget(btn_cdiff)
        pb_layout.addWidget(btn_cdl)
        pb_layout.addWidget(btn_save)
        left_layout.addWidget(plot_box)

        left_layout.addStretch()
        main_layout.addWidget(left)

        # ── Right panel: canvas ──
        right = QWidget()
        right_layout = QVBoxLayout(right)

        self.canvas = MplCanvas(self, width=9, height=6)
        self.toolbar = NavigationToolbar(self.canvas, self)
        right_layout.addWidget(self.toolbar)
        right_layout.addWidget(self.canvas)

        self.status_lbl = QLabel("Load a file, select experiments, then choose a plot type.")
        self.status_lbl.setStyleSheet("color: #666; padding: 2px 4px;")
        right_layout.addWidget(self.status_lbl)

        main_layout.addWidget(right, stretch=1)

    # ── File Loading ─────────────────────────
    def load_file(self):
        fp, _ = QFileDialog.getOpenFileName(
            self, "Open PalmSens CSV", "", "CSV files (*.csv);;All files (*.*)"
        )
        if not fp:
            return

        try:
            self.all_data = read_palmsense_csv(fp)
            self.filepath = fp
            self.lbl_file.setText(Path(fp).name)
            self._populate_list()
            self.status_lbl.setText(f"Loaded {len(self.all_data)} experiments from {Path(fp).name}")
        except Exception as e:
            QMessageBox.critical(self, "Load Error", str(e))

    def _populate_list(self, filter_text=''):
        self.exp_list.clear()
        for name in sorted(self.all_data.keys()):
            if filter_text.lower() in name.lower():
                item = QListWidgetItem(name)
                sr = parse_scan_rate(name)
                if sr:
                    item.setToolTip(f"Scan rate: {sr} mV/s  |  {len(self.all_data[name])} scans")
                self.exp_list.addItem(item)

    def _filter_list(self, text):
        self._populate_list(filter_text=text)

    # ── Helpers ──────────────────────────────
    def _get_selected(self):
        items = self.exp_list.selectedItems()
        if not items:
            QMessageBox.warning(self, "No Selection", "Please select at least one experiment.")
            return []
        return [(it.text(), self.all_data[it.text()]) for it in items]

    def _scan_mode(self):
        idx = self.scan_bg.checkedId()
        return ['first', 'last', 'avg'][idx]

    def _current_scale(self):
        """Scale factor to convert stored current to µA."""
        unit = self.combo_unit.currentText()
        return {'µA': 1.0, 'mA': 1e3, 'A': 1e6}[unit]

    def _area(self):
        return self.spin_area.value()

    # ── Pick Cdl potential interactively ─────
    def pick_cdl_potential(self):
        """
        Plot a CV overlay with a draggable vertical line.
        Clicking anywhere on the plot moves the line and updates the spinbox.
        The chosen potential is then used for all subsequent Cdl calculations.
        """
        selected = self._get_selected()
        if not selected:
            return

        mode  = self._scan_mode()
        scale = self._current_scale()

        with plt.rc_context(WILEY_RC):
            self.canvas.fig.clear()
            ax = self.canvas.fig.add_subplot(111)

            colors = plt.cm.tab20(np.linspace(0, 1, len(selected)))
            for (name, scans), color in zip(selected, colors):
                scan  = _pick_scan(scans, mode)
                label = name.replace('Carbon Paper ', '')
                ax.plot(scan['voltage'], scan['current'] * scale,
                        color=color, linewidth=1.0, label=label, alpha=0.7)

            ax.set_xlabel("Potential (V)")
            ax.set_ylabel("Current ($\\mu$A)")
            ax.axhline(0, color='r', linewidth=0.4, linestyle='--')
            ax.legend(fontsize=8, ncol=2, loc='best', framealpha=0.6)

            # Draw initial vertical line at current spinbox value
            v0 = self.spin_vcdl.value()
            self._cdl_vline = ax.axvline(v0, color='#e74c3c', linewidth=1.5,
                                          linestyle='--', zorder=10,
                                          label=f'V$_{{cdl}}$ = {v0:.3f} V')

            # Annotation showing current value
            self._cdl_annot = ax.text(
                v0, ax.get_ylim()[1] if ax.get_ylim()[1] != 1.0 else 0,
                f' {v0:.3f} V', color='#e74c3c', fontsize=8,
                va='top', ha='left', zorder=11
            )

            ax.set_title("Click anywhere to set Cdl evaluation potential  "
                         "(red dashed line)", fontsize=7, color='#c0392b')

            self.canvas.fig.tight_layout()
            self.canvas.draw()

        # Connect click event
        def _on_click(event):
            if event.inaxes is None or event.button != 1:
                return
            v = event.xdata
            if v is None:
                return

            # Move the line
            self._cdl_vline.set_xdata([v, v])

            # Update annotation — reposition to current ylim
            ylim = event.inaxes.get_ylim()
            y_top = ylim[1] - (ylim[1] - ylim[0]) * 0.03
            self._cdl_annot.set_position((v, y_top))
            self._cdl_annot.set_text(f' {v:.3f} V')

            self.canvas.draw_idle()

            # Update spinbox
            self.spin_vcdl.setValue(round(v, 3))
            self.status_lbl.setText(
                f"Cdl potential set to {v:.3f} V  —  now click 'Plot Cdl vs Scan Rate'"
            )

        # Disconnect any previous picker to avoid stacking
        if hasattr(self, '_pick_cid') and self._pick_cid is not None:
            self.canvas.mpl_disconnect(self._pick_cid)
        self._pick_cid = self.canvas.mpl_connect('button_press_event', _on_click)

        self.status_lbl.setText(
            "Click on the CV at the flattest non-faradaic region to set the Cdl potential."
        )

    # ── Plot: CV Overlay ─────────────────────
    def plot_cv(self):
        if hasattr(self, '_pick_cid') and self._pick_cid is not None:
            self.canvas.mpl_disconnect(self._pick_cid)
            self._pick_cid = None
        selected = self._get_selected()
        if not selected:
            return

        mode = self._scan_mode()
        scale = self._current_scale()

        with plt.rc_context(WILEY_RC):
            self.canvas.fig.clear()
            ax = self.canvas.fig.add_subplot(111)

            colors = plt.cm.tab20(np.linspace(0, 1, len(selected)))

            for (name, scans), color in zip(selected, colors):
                scan = _pick_scan(scans, mode)
                label = name.replace('Carbon Paper ', '')
                ax.plot(scan['voltage'], scan['current'] * scale,
                        label=label, color=color, linewidth=1.2)

            ax.set_xlabel("Potential (V)")
            ax.set_ylabel("Current (µA)")
            ax.set_title(f"CV Overlay — {mode} scan")
            ax.axhline(0, color='k', linewidth=0.5, linestyle='--')
            ax.legend(fontsize=8, ncol=1, loc='best',
                      framealpha=0.7, edgecolor='#ccc')
            self.canvas.fig.tight_layout()
            self.canvas.draw()

        self.status_lbl.setText(f"CV overlay: {len(selected)} experiments, {mode} scan.")

    # ── Plot: Differential Capacitance ───────
    def plot_cdiff(self):
        if hasattr(self, '_pick_cid') and self._pick_cid is not None:
            self.canvas.mpl_disconnect(self._pick_cid)
            self._pick_cid = None

        selected = self._get_selected()
        if not selected:
            return

        mode = self._scan_mode()
        area = self._area()
        scale = self._current_scale()

        def parse_gas(n):
            if re.search(r'co2', n, re.IGNORECASE):    return 'CO2'
            if re.search(r'\bn2\b', n, re.IGNORECASE): return 'N2'
            return 'other'

        from collections import defaultdict

        # Group: {(sr, gas): [(name, scans), ...]}
        cells = defaultdict(list)
        for name, scans in selected:
            sr  = parse_scan_rate(name)
            gas = parse_gas(name)
            cells[(sr, gas)].append((name, scans))

        # Determine unique scan rates → rows, gases fixed to N2/CO2 → cols
        unique_rates = sorted({k[0] for k in cells if k[0] is not None})
        if not unique_rates:
            QMessageBox.warning(self, "No Data", "No experiments with recognised scan rates.")
            return

        # Colour palette: one colour per material (strip scan rate + gas)
        def mat_name(n):
            s = n.replace('Carbon Paper ', '')
            s = re.sub(r'\d+\s*mV/s\s*', '', s)
            s = re.sub(r'(CO2|co2|N2|n2)\s*$', '', s, flags=re.IGNORECASE)
            return s.strip()

        all_mats = sorted({mat_name(name) for name, _ in selected})
        _ls_cycle = ['-', '--', ':', '-.', (0, (3, 1, 1, 1))]
        mat_ls   = {m: _ls_cycle[i % len(_ls_cycle)] for i, m in enumerate(all_mats)}

        gas_colors = {'N2': '#2166ac', 'CO2': '#d6604d', 'other': '#888888'}

        n_rows = len(unique_rates)

        with plt.rc_context(WILEY_RC):
            self.canvas.fig.clear()
            fig = self.canvas.fig
            fig.set_size_inches(6, 2.8 * n_rows)

            for row_idx, sr in enumerate(unique_rates):
                ax = fig.add_subplot(n_rows, 1, row_idx + 1)
                plotted = 0

                for gas in ['N2', 'CO2', 'other']:
                    entries = cells.get((sr, gas), [])
                    color = gas_colors[gas]

                    for name, scans in entries:
                        scan  = _pick_scan(scans, mode)
                        v_arr = scan['voltage']
                        i_arr = scan['current'] * scale
                        sr_val = parse_scan_rate(name) or sr

                        v_c, c_diff = compute_differential_capacitance(
                            v_arr, i_arr, sr_val, area
                        )
                        if v_c is None:
                            continue

                        mat   = mat_name(name)
                        ls    = mat_ls[mat]
                        label = f"{mat} ({gas})"
                        ax.plot(v_c, c_diff, linestyle=ls, color=color,
                                linewidth=1.2, label=label)
                        plotted += 1

                if plotted == 0:
                    ax.text(0.5, 0.5, 'insufficient data',
                            transform=ax.transAxes,
                            ha='center', va='center', fontsize=8)
                    continue

                ax.set_xlabel("Applied potential (V)")
                ax.set_ylabel("Differential capacitance\n(F cm$^{-2}$)")
                ax.set_title(f"{sr:.0f} mV/s", fontsize=8, pad=3)
                ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
                ax.set_ylim(bottom=0)
                ax.legend(fontsize=8, loc='best', framealpha=0.7, ncol=2)

            # Gas colour legend
            from matplotlib.patches import Patch
            legend_els = [
                Patch(facecolor='#2166ac', label='N₂'),
                Patch(facecolor='#d6604d', label='CO₂'),
            ]
            fig.legend(handles=legend_els, loc='upper right', fontsize=8,
                       framealpha=0.8, title='Gas')

            fig.suptitle("Differential Capacitance — N₂ vs CO₂", fontsize=8)
            fig.tight_layout()
            self.canvas.draw()

        self.status_lbl.setText(
            f"Differential capacitance: {n_rows} scan rates, N₂ (blue) vs CO₂ (red), "
            f"area = {area} cm²."
        )



    # ── Plot: Cdl vs Scan Rate ────────────────
    def plot_cdl(self):
        # Disconnect potential picker if active
        if hasattr(self, '_pick_cid') and self._pick_cid is not None:
            self.canvas.mpl_disconnect(self._pick_cid)
            self._pick_cid = None

        selected = self._get_selected()
        if not selected:
            return

        mode   = self._scan_mode()
        area   = self._area()
        scale  = self._current_scale()
        v_eval = self.spin_vcdl.value()

        # Group by base name (strip scan rate token)
        def base_name(n):
            return re.sub(r'\d+\s*mV/s\s*', '', n).strip()

        groups = {}
        for name, scans in selected:
            bn = base_name(name)
            groups.setdefault(bn, []).append((name, scans))

        if not groups:
            QMessageBox.warning(self, "No Data", "Could not group experiments.")
            return

        with plt.rc_context(WILEY_RC):
            self.canvas.fig.clear()
            # Two panels side-by-side: scatter+fit  |  bar chart
            ax_sc = self.canvas.fig.add_subplot(1, 2, 1)
            ax_bar = self.canvas.fig.add_subplot(1, 2, 2)

            colors = plt.cm.tab10(np.linspace(0, 1, len(groups)))

            plotted_any = False
            skipped = []

            # Collect all results first, then sort for bar chart
            results = []   # (gname, label, gas, cdl_uF, sr_arr, di_arr, color)

            for (gname, group_exps), color in zip(groups.items(), colors):
                sr_arr, di_arr, cdl = compute_cdl_series(
                    group_exps, area, mode, scale, v_eval=v_eval
                )
                if sr_arr is None:
                    skipped.append(gname)
                    continue

                label   = gname.replace('Carbon Paper ', '')
                cdl_uF  = cdl * 1e6
                gas     = 'CO2' if re.search(r'co2', gname, re.IGNORECASE) else \
                          'N2'  if re.search(r'\bn2\b', gname, re.IGNORECASE) else 'other'
                results.append((gname, label, gas, cdl_uF, sr_arr, di_arr, color))
                plotted_any = True

            if not plotted_any:
                for ax in (ax_sc, ax_bar):
                    ax.text(0.5, 0.5,
                            "Select ≥2 scan rates\nfrom the same series",
                            transform=ax.transAxes, ha='center', va='center',
                            fontsize=8, color='#c0392b',
                            bbox=dict(boxstyle='round,pad=0.5',
                                      facecolor='#fdecea', alpha=0.9))
            else:
                # ── scatter + linear fit ──
                for (gname, label, gas, cdl_uF, sr_arr, di_arr, color) in results:
                    ax_sc.plot(sr_arr, di_arr, 's', color=color,
                               markersize=5, zorder=3,
                               label=f'{label}  ({cdl_uF:.1f} µF cm$^{{-2}}$)')
                    coeffs = np.polyfit(sr_arr, di_arr, 1)
                    x_fit  = np.linspace(0, sr_arr.max() * 1.08, 100)
                    ax_sc.plot(x_fit, np.polyval(coeffs, x_fit), '-',
                               color=color, linewidth=1.0, alpha=0.7)

                ax_sc.set_xlabel("Scan rate (mV s$^{-1}$)")
                ax_sc.set_ylabel("$i_{cap}$ = $(|i_a| + |i_c|)\\,/\\,2$ ($\\mu$A)")
                ax_sc.set_title(f"Capacitive current vs scan rate  "
                                f"(evaluated at {v_eval:.3f} V)")
                ax_sc.legend(fontsize=8, loc='upper left', framealpha=0.7)
                ax_sc.set_xlim(left=0)
                ax_sc.set_ylim(bottom=0)

                # ── bar chart: group by base material, N2 left / CO2 right ──
                # Strip gas token to get material base name
                def mat_name(lbl):
                    return re.sub(r'\s*(CO2|co2|N2|n2)\s*$', '', lbl).strip()

                # Build {material: {'N2': cdl, 'CO2': cdl}} dict,
                # preserving insertion order of materials
                mat_dict = {}
                for (_, label, gas, cdl_uF, *_rest) in results:
                    mn = mat_name(label)
                    mat_dict.setdefault(mn, {})
                    mat_dict[mn][gas] = cdl_uF

                materials  = list(mat_dict.keys())
                n_mat      = len(materials)
                bar_w      = 0.35
                gap        = 0.1          # gap between N2 and CO2 within a group
                group_w    = 2 * bar_w + gap
                x_centers  = np.arange(n_mat) * (group_w + 0.3)

                gas_fc  = {'N2': '#4393c3', 'CO2': '#d6604d', 'other': '#888888'}
                gas_ec  = {'N2': '#2166ac', 'CO2': '#b2182b', 'other': '#444444'}

                for i, (mn, gas_vals) in enumerate(mat_dict.items()):
                    xc = x_centers[i]
                    x_n2  = xc - bar_w / 2 - gap / 2
                    x_co2 = xc + bar_w / 2 + gap / 2

                    for gas, x_bar in [('N2', x_n2), ('CO2', x_co2)]:
                        val = gas_vals.get(gas)
                        if val is None:
                            continue
                        bar = ax_bar.bar(x_bar, val, width=bar_w,
                                         color=gas_fc[gas],
                                         edgecolor=gas_ec[gas],
                                         linewidth=0.7, zorder=3,
                                         label=gas if i == 0 else '_nolegend_')
                        ax_bar.text(x_bar, val * 1.02, f'{val:.1f}',
                                    ha='center', va='bottom', fontsize=8)

                # x-axis: material names centred on group
                ax_bar.set_xticks(x_centers)
                ax_bar.set_xticklabels(materials, rotation=35,
                                        ha='right', fontsize=8)

                # N2 / CO2 sub-labels below each pair
                for xc in x_centers:
                    ax_bar.text(xc - bar_w/2 - gap/2, -ax_bar.get_ylim()[1]*0.04,
                                'N₂', ha='center', va='top',
                                fontsize=8, color=gas_ec['N2'], fontweight='bold')
                    ax_bar.text(xc + bar_w/2 + gap/2, -ax_bar.get_ylim()[1]*0.04,
                                'CO₂', ha='center', va='top',
                                fontsize=8, color=gas_ec['CO2'], fontweight='bold')

                ax_bar.set_ylabel("$C_{dl}$ ($\\mu$F cm$^{-2}$)")
                ax_bar.set_title("$C_{dl}$ — N₂ vs CO₂")
                ax_bar.set_ylim(bottom=0,
                                top=max(v for d in mat_dict.values()
                                        for v in d.values()) * 1.25)
                ax_bar.yaxis.grid(True, linewidth=0.4, alpha=0.5)
                ax_bar.set_axisbelow(True)

                # Legend with gas colour patches
                from matplotlib.patches import Patch
                legend_els = [Patch(facecolor=gas_fc['N2'],  edgecolor=gas_ec['N2'],  label='N₂'),
                              Patch(facecolor=gas_fc['CO2'], edgecolor=gas_ec['CO2'], label='CO₂')]
                ax_bar.legend(handles=legend_els, fontsize=8,
                              loc='upper right', framealpha=0.7)

                msg = f"Cdl plot: {len(results)} series, area = {area} cm²."
                if skipped:
                    msg += f"  Skipped: {', '.join(skipped)}"
                self.status_lbl.setText(msg)

            self.canvas.fig.tight_layout(w_pad=3)
            self.canvas.draw()

    # ── Save ─────────────────────────────────
    def save_figure(self):
        fp, _ = QFileDialog.getSaveFileName(
            self, "Save Figure", "figure.png",
            "PNG (*.png);;PDF (*.pdf);;SVG (*.svg)"
        )
        if fp:
            self.canvas.fig.savefig(fp, dpi=300, bbox_inches='tight')
            self.status_lbl.setText(f"Saved: {fp}")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────
def main():
    app = QApplication(sys.argv)
    app.setStyle('Fusion')
    font = QFont("Arial", 9)
    app.setFont(font)
    win = CVApp()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()