"""
TGA Data Plotter — Wiley Style (TRIOS / flat-export edition)
================================================
- Parses TWO TGA .txt export formats automatically:
    1. TA Instruments TRIOS LIMS export: "[Step]" sections with
       "Step name / Variables / Units / Data point" prefixed lines.
    2. New flat TGA export: lowercase "[step]" marker, step name on
       its own line, then a bare header row, a bare units row, and
       raw tab-separated data rows (no "Data point" prefix). Header
       metadata uses keys like "Filename", "Instrument name",
       "Operator", "rundate", "Sample name", "proceduresegments".
  Both use tab separation and comma decimals ('42,596' -> 42.596).
  Falls back to a plain two-column CSV/whitespace parser otherwise.
- PyQt6 GUI with embedded matplotlib canvas (interactive).
- X-axis: Time (min) or Temperature (°C).
- Y-axis: Weight (%) (TRIOS-normalized), Weight (mg),
  or re-normalized to 100% at a user-defined x-position.
- TOOL 1: "Δ weight in region" — drag a span on the plot,
  weight change across that region is annotated.
- TOOL 2: "Onset / knee in region" — drag a span around a step,
  onset is found by tangent intersection (baseline ∩ steepest slope)
  and annotated (degradation temperature if x = Temperature).
- TOOL 3: "Invert Y" — negates the y-data of the selected trace
  (corrects sign errors in TRIOS exports).
- Export to PDF/PNG/SVG/TIFF.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("QtAgg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavigationToolbar,
)
from matplotlib.figure import Figure
from matplotlib.widgets import SpanSelector
from PyQt6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QComboBox, QFileDialog,
    QGroupBox, QHBoxLayout, QLabel, QLineEdit, QListWidget,
    QMessageBox, QPushButton, QTextEdit, QVBoxLayout, QWidget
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
        "figure.dpi":        120,   # screen; export forces 300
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

def _num(s: str) -> float:
    """Convert a TGA-export number ('42,596' or '2,4E-05') to float."""
    s = s.strip()
    if not s:
        return np.nan
    try:
        return float(s.replace(",", "."))
    except ValueError:
        return np.nan


def _match_columns(names, units):
    """
    Given parallel lists of column names and units (both possibly with
    surrounding whitespace), return (col_time, col_temp, col_wmg, col_wpct)
    indices, using the first match found for each.
    """
    col_time = col_temp = col_wmg = col_wpct = None
    for i, (n, u) in enumerate(zip(names, units)):
        n, u = n.strip(), u.strip()
        if n == "Time" and u == "min" and col_time is None:
            col_time = i
        elif n == "Temperature" and u == "°C" and col_temp is None:
            col_temp = i
        elif n == "Weight" and u == "mg" and col_wmg is None:
            col_wmg = i
        elif n == "Weight" and u == "%" and col_wpct is None:
            col_wpct = i
    return col_time, col_temp, col_wmg, col_wpct


def parse_trios_lims_txt(filepath: str) -> dict:
    """
    Parse a TA Instruments TRIOS LIMS export (.txt), the "old" format:
        Sample Name\t...
        [Procedure: Segments]
        Segment 1\t...
        [Step]
        Step name\t...
        Variables\tTime\tTemperature\t...
        Units\tmin\t°C\t...
        Data point\t0.00\t25.6\t...

    Returns dict with concatenated arrays across all [Step] blocks:
        time, temp, w_mg, w_pct, steps, sample, meta, segments
    """
    time, temp, w_mg, w_pct = [], [], [], []
    steps = []
    sample = Path(filepath).stem
    meta = {}            # Run date, Initial Weight, Pan Type, Operator
    segments = []        # procedure segment descriptions
    in_segments = False

    in_step = False
    names: list = []
    col_time = col_temp = col_wmg = col_wpct = None
    step_name, step_start = "", 0

    with open(filepath, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.rstrip("\r\n")

            if line.startswith("Sample Name\t"):
                sample = line.split("\t", 1)[1].strip() or sample
                continue

            if not in_step:
                if line.startswith("[Procedure: Segments]"):
                    in_segments = True
                    continue
                if in_segments:
                    if line.startswith("["):
                        in_segments = False
                    elif line.startswith("Segment") and "\t" in line:
                        segments.append(line.split("\t", 1)[1].strip())
                for key in ("Run date", "Initial Weight",
                            "Pan Type", "Operator"):
                    if line.startswith(key + "\t") and key not in meta:
                        meta[key] = line.split("\t", 1)[1].strip()

            if line.startswith("[Step]"):
                if in_step and len(time) > step_start:
                    steps.append((step_name, step_start, len(time)))
                in_step = True
                step_name, step_start = "", len(time)
                col_time = col_temp = col_wmg = col_wpct = None
                continue

            if not in_step:
                continue

            if line.startswith("Step name\t"):
                step_name = line.split("\t", 1)[1].strip()

            elif line.startswith("Variables\t"):
                names = line.split("\t")[1:]
                col_time = col_temp = col_wmg = col_wpct = None

            elif line.startswith("Units\t"):
                units = line.split("\t")[1:]
                col_time, col_temp, col_wmg, col_wpct = _match_columns(names, units)

            elif line.startswith("Data point\t"):
                vals = line.split("\t")[1:]
                try:
                    t  = _num(vals[col_time]) if col_time is not None else np.nan
                    T  = _num(vals[col_temp]) if col_temp is not None else np.nan
                    wm = _num(vals[col_wmg])  if col_wmg  is not None else np.nan
                    wp = _num(vals[col_wpct]) if col_wpct is not None else np.nan
                except (IndexError, TypeError):
                    continue
                time.append(t)
                temp.append(T)
                w_mg.append(wm)
                w_pct.append(wp)

    if in_step and len(time) > step_start:
        steps.append((step_name, step_start, len(time)))

    return {
        "time":  np.asarray(time),
        "temp":  np.asarray(temp),
        "w_mg":  np.asarray(w_mg),
        "w_pct": np.asarray(w_pct),
        "steps": steps,
        "sample": sample,
        "meta": meta,
        "segments": segments,
    }


def parse_flat_tga_txt(filepath: str) -> dict:
    """
    Parse the "new" flat TGA export (.txt):
        Filename\tC10 Azo Decomp CO2
        Instrument name\t0550-1979 (192.168.1.11)
        Operator\tMarco
        rundate\t03-08-2026
        Sample name\tC10 Azo Decomp CO2
        proceduresegments\tBlend Channel B (CO2) at 100% ...; Ramp ...; Mark End of Cycle
        [step]
        Ramp 10,00 °C/min to 400,00 °C
        Time\tTemperature\tWeight\tWeight\tDeriv. Weight\t...
        min\t°C\tmg\t%\t% / °C\t...
        0,00\t25,64\t0,947\t99,877\t1,35114\t...
        ...
        [step]
        <next step, if present>
        ...

    Unlike the LIMS format, header/units/data rows are bare (no leading
    "Variables"/"Units"/"Data point" tag) and the step name is simply the
    line right after "[step]". Multiple [step] blocks are concatenated,
    matching the LIMS parser's behavior.

    Returns dict with the same shape as parse_trios_lims_txt.
    """
    time, temp, w_mg, w_pct = [], [], [], []
    steps = []
    sample = Path(filepath).stem
    meta = {}
    segments = []

    in_step = False
    state = None   # "name" -> "header" -> "units" -> "data"
    names: list = []
    col_time = col_temp = col_wmg = col_wpct = None
    step_name, step_start = "", 0

    META_KEYS = {
        "filename":           "Filename",
        "instrument name":    "Instrument",
        "operator":           "Operator",
        "rundate":            "Run date",
        "sample name":        "Sample name",
    }

    with open(filepath, encoding="utf-8", errors="ignore") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\r\n")

            if not in_step:
                if line.strip().lower() == "[step]":
                    in_step = True
                    state = "name"
                    step_name, step_start = "", len(time)
                    col_time = col_temp = col_wmg = col_wpct = None
                    continue

                if "\t" in line:
                    key, _, val = line.partition("\t")
                    key_l = key.strip().lower()
                    if key_l == "sample name":
                        sample = val.strip() or sample
                        meta["Sample name"] = val.strip()
                    elif key_l == "proceduresegments":
                        segments = [s.strip() for s in val.split(";") if s.strip()]
                    elif key_l in META_KEYS:
                        meta[META_KEYS[key_l]] = val.strip()
                continue

            # in_step is True
            if line.strip().lower() == "[step]":
                if len(time) > step_start:
                    steps.append((step_name, step_start, len(time)))
                state = "name"
                step_name, step_start = "", len(time)
                col_time = col_temp = col_wmg = col_wpct = None
                continue

            if state == "name":
                step_name = line.strip()
                state = "header"
                continue

            if state == "header":
                names = line.split("\t")
                state = "units"
                continue

            if state == "units":
                units = line.split("\t")
                col_time, col_temp, col_wmg, col_wpct = _match_columns(names, units)
                state = "data"
                continue

            if state == "data":
                if not line.strip():
                    continue
                vals = line.split("\t")
                try:
                    t  = _num(vals[col_time]) if col_time is not None else np.nan
                    T  = _num(vals[col_temp]) if col_temp is not None else np.nan
                    wm = _num(vals[col_wmg])  if col_wmg  is not None else np.nan
                    wp = _num(vals[col_wpct]) if col_wpct is not None else np.nan
                except (IndexError, TypeError):
                    continue
                time.append(t)
                temp.append(T)
                w_mg.append(wm)
                w_pct.append(wp)

    if in_step and len(time) > step_start:
        steps.append((step_name, step_start, len(time)))

    return {
        "time":  np.asarray(time),
        "temp":  np.asarray(temp),
        "w_mg":  np.asarray(w_mg),
        "w_pct": np.asarray(w_pct),
        "steps": steps,
        "sample": sample,
        "meta": meta,
        "segments": segments,
    }


def parse_simple_csv(filepath: str) -> dict:
    """Fallback: two-column (temp, weight) CSV/whitespace file."""
    temp, w = [], []
    with open(filepath, encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            parts = line.replace(";", ",").replace("\t", ",").split(",")
            if len(parts) < 2:
                continue
            a, b = _num(parts[0]), _num(parts[1])
            if np.isfinite(a) and np.isfinite(b):
                temp.append(a)
                w.append(b)
    temp = np.asarray(temp)
    w = np.asarray(w)
    return {
        "time":  np.full_like(temp, np.nan),
        "temp":  temp,
        "w_mg":  w,
        "w_pct": np.full_like(temp, np.nan),
        "steps": [],
        "sample": Path(filepath).stem,
        "meta": {},
        "segments": [],
    }


def load_tga(filepath: str) -> dict:
    """
    Auto-detect the TGA export format and dispatch to the right parser:
      - TRIOS LIMS export  ("[Version]" header or "TA Instruments" banner,
        capitalized "[Step]" / "Sample Name" / "Data point" tags)
      - Flat TGA export    (lowercase "[step]" marker, "rundate" /
        "proceduresegments" metadata keys, bare header/units/data rows)
      - Plain two-column CSV/whitespace fallback
    """
    with open(filepath, encoding="utf-8", errors="ignore") as fh:
        head = fh.read(2000)

    if "[Version]" in head or "TA Instruments" in head or "[Step]" in head:
        return parse_trios_lims_txt(filepath)

    head_lower = head.lower()
    if "[step]" in head_lower or "rundate" in head_lower or "proceduresegments" in head_lower:
        return parse_flat_tga_txt(filepath)

    return parse_simple_csv(filepath)


# ─────────────────────────────────────────────
# ANALYSIS HELPERS
# ─────────────────────────────────────────────

def _smooth(y: np.ndarray, n: int = 15) -> np.ndarray:
    if len(y) < n * 2:
        return y
    k = np.ones(n) / n
    return np.convolve(y, k, mode="same")


def region_delta(x, y, x1, x2, navg=8):
    """Signed weight change y(x2) − y(x1), averaged over navg points."""
    m = (x >= x1) & (x <= x2) & np.isfinite(y)
    xi, yi = x[m], y[m]
    if len(xi) < 2 * navg:
        navg = max(1, len(xi) // 4)
    if len(xi) < 2:
        return None
    y1 = float(np.nanmean(yi[:navg]))
    y2 = float(np.nanmean(yi[-navg:]))
    return xi[0], xi[-1], y1, y2, y2 - y1


def onset_in_region(x, y, x1, x2, baseline_frac=0.15):
    """
    Classic TGA onset by tangent intersection inside [x1, x2]:
    baseline fit over the first `baseline_frac` of the region,
    tangent at the steepest (max |dy/dx|) point, intersection = onset.

    Returns (x_onset, y_onset, x_steep, y_steep, slope, baseline) or None.
    """
    m = (x >= x1) & (x <= x2) & np.isfinite(y) & np.isfinite(x)
    xi, yi = x[m], y[m]
    if len(xi) < 20:
        return None

    ys = _smooth(yi)
    with np.errstate(divide="ignore", invalid="ignore"):
        dy = np.gradient(ys, xi)
    dy[~np.isfinite(dy)] = 0.0

    nb = max(5, int(len(xi) * baseline_frac))
    i_steep = nb + int(np.nanargmax(np.abs(dy[nb:])))
    slope = dy[i_steep]
    if slope == 0:
        return None

    b1, b0 = np.polyfit(xi[:nb], yi[:nb], 1)
    t1 = slope
    t0 = ys[i_steep] - t1 * xi[i_steep]

    if t1 == b1:
        return None
    x_on = (b0 - t0) / (t1 - b1)
    y_on = b1 * x_on + b0
    return x_on, y_on, xi[i_steep], ys[i_steep], (t0, t1), (b0, b1)


# ─────────────────────────────────────────────
# MAIN WINDOW
# ─────────────────────────────────────────────

class TGAPlotter(QWidget):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("TGA Plotter — Wiley Style")
        self.resize(1100, 650)
        self.file_list = []        # [{"path", "label", "data", "inverted"}]
        self.annotations = []      # persistent analysis annotations
        self.span = None
        self._span_mode = None     # "delta" | "onset" | None
        self._build_ui()

    # ── UI ────────────────────────────────────

    def _build_ui(self):
        root = QHBoxLayout(self)

        # Left panel ───────────────
        left = QVBoxLayout()
        root.addLayout(left, 0)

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
        left.addWidget(fg)

        og = QGroupBox("Axes")
        ol = QVBoxLayout(og)

        xr = QHBoxLayout()
        xr.addWidget(QLabel("X axis:"))
        self.x_combo = QComboBox()
        self.x_combo.addItems(["Time (min)", "Temperature (°C)"])
        xr.addWidget(self.x_combo)
        ol.addLayout(xr)

        yr = QHBoxLayout()
        yr.addWidget(QLabel("Y axis:"))
        self.y_combo = QComboBox()
        self.y_combo.addItems(["Weight (%)", "Weight (mg)",
                               "Normalize to x₀ (%)"])
        yr.addWidget(self.y_combo)
        ol.addLayout(yr)

        nr = QHBoxLayout()
        nr.addWidget(QLabel("x₀ trace:"))
        self.x0_trace_combo = QComboBox()
        self.x0_trace_combo.setMinimumWidth(80)
        nr.addWidget(self.x0_trace_combo)
        nr.addWidget(QLabel("x₀:"))
        self.x0_input = QLineEdit("100")
        self.x0_input.setFixedWidth(55)
        set_x0_btn = QPushButton("Set")
        set_x0_btn.setFixedWidth(36)
        set_x0_btn.clicked.connect(self._set_trace_x0)
        nr.addWidget(self.x0_input)
        nr.addWidget(set_x0_btn)
        ol.addLayout(nr)

        rr = QHBoxLayout()
        self.xmin_input = QLineEdit("")
        self.xmax_input = QLineEdit("")
        rr.addWidget(QLabel("x min:"))
        rr.addWidget(self.xmin_input)
        rr.addWidget(QLabel("x max:"))
        rr.addWidget(self.xmax_input)
        ol.addLayout(rr)

        self.legend_cb = QCheckBox("Show legend")
        self.legend_cb.setChecked(True)
        ol.addWidget(self.legend_cb)

        self.steps_cb = QCheckBox("Mark step boundaries")
        self.steps_cb.setChecked(False)
        ol.addWidget(self.steps_cb)

        left.addWidget(og)

        ag = QGroupBox("Analysis (drag a region on the plot)")
        al = QVBoxLayout(ag)

        tr = QHBoxLayout()
        tr.addWidget(QLabel("Analyze trace:"))
        self.trace_combo = QComboBox()
        tr.addWidget(self.trace_combo)
        al.addLayout(tr)

        self.all_traces_cb = QCheckBox("Apply to all loaded traces")
        al.addWidget(self.all_traces_cb)

        self.delta_btn = QPushButton("Δ weight in region")
        self.delta_btn.setCheckable(True)
        self.delta_btn.clicked.connect(lambda: self._arm_span("delta"))
        al.addWidget(self.delta_btn)

        self.onset_btn = QPushButton("Onset / knee in region")
        self.onset_btn.setCheckable(True)
        self.onset_btn.clicked.connect(lambda: self._arm_span("onset"))
        al.addWidget(self.onset_btn)

        # ── Invert Y button ──────────────────
        self.invert_btn = QPushButton("Invert Y (selected trace)")
        self.invert_btn.setToolTip(
            "Negate the Y-data of the currently selected trace.\n"
            "Useful when the export has weight with an incorrect sign.\n"
            "Click again to undo."
        )
        self.invert_btn.clicked.connect(self._toggle_invert)
        al.addWidget(self.invert_btn)
        # ─────────────────────────────────────

        clear_btn = QPushButton("Clear annotations")
        clear_btn.clicked.connect(self._clear_annotations)
        al.addWidget(clear_btn)

        left.addWidget(ag)

        br2 = QHBoxLayout()
        plot_btn   = QPushButton("Plot")
        export_btn = QPushButton("Export")
        plot_btn.clicked.connect(self._plot)
        export_btn.clicked.connect(self._export)
        br2.addWidget(plot_btn)
        br2.addWidget(export_btn)
        left.addLayout(br2)
        left.addStretch(1)

        # Right panel: canvas ─────
        right = QVBoxLayout()
        root.addLayout(right, 1)
        self.fig = Figure(figsize=(90 / 25.4, 90 / 25.4))
        self.canvas = FigureCanvas(self.fig)
        self.toolbar = NavigationToolbar(self.canvas, self)
        right.addWidget(self.toolbar)
        right.addWidget(self.canvas, 1)
        self.ax = self.fig.add_subplot(111)

        # Far right: program summary ─────
        sg = QGroupBox("Program summary")
        sl = QVBoxLayout(sg)
        self.summary_text = QTextEdit()
        self.summary_text.setReadOnly(True)
        self.summary_text.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        sl.addWidget(self.summary_text)
        sg.setFixedWidth(280)
        root.addWidget(sg, 0)

        self.trace_combo.currentIndexChanged.connect(self._update_summary)
        self.trace_combo.currentIndexChanged.connect(self._update_invert_btn)
        self.x0_trace_combo.currentIndexChanged.connect(self._on_x0_trace_changed)
        self.list_widget.currentRowChanged.connect(
            lambda r: self.trace_combo.setCurrentIndex(r) if r >= 0 else None)

    # ── FILE MANAGEMENT ───────────────────────

    def _add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select TGA Files", "",
            "TGA Files (*.txt *.csv *.dat);;All Files (*)"
        )
        for p in paths:
            try:
                data = load_tga(p)
            except Exception as e:
                QMessageBox.warning(self, "Parse error",
                                    f"Could not read {Path(p).name}:\n{e}")
                continue
            if len(data["time"]) == 0 and len(data["temp"]) == 0:
                QMessageBox.warning(
                    self, "No data parsed",
                    f"{Path(p).name} was read but no data rows were "
                    "recognized. The file format may differ from what "
                    "this parser expects.")
            label = data["sample"] or Path(p).stem
            self.file_list.append({
                "path": p,
                "label": label,
                "data": data,
                "inverted": False,   # inversion state per trace
                "x0": 100.0,         # per-trace normalization reference point
            })
            self.list_widget.addItem(label)
            self.trace_combo.addItem(label)
            self.x0_trace_combo.addItem(label)
        self._update_summary()

    def _remove_files(self):
        for item in sorted(self.list_widget.selectedItems(),
                           key=self.list_widget.row, reverse=True):
            row = self.list_widget.row(item)
            self.list_widget.takeItem(row)
            self.file_list.pop(row)
            self.trace_combo.removeItem(row)
            self.x0_trace_combo.removeItem(row)

    def _get_float(self, field, default=None):
        try:
            return float(field.text().strip().replace(",", "."))
        except ValueError:
            return default

    def _on_x0_trace_changed(self, idx):
        """Update the x₀ field to show the stored value for the newly selected trace."""
        if 0 <= idx < len(self.file_list):
            self.x0_input.setText(str(self.file_list[idx]["x0"]))

    def _set_trace_x0(self):
        """Store the x₀ value in the field into the selected trace and replot."""
        idx = self.x0_trace_combo.currentIndex()
        if idx < 0 or idx >= len(self.file_list):
            return
        val = self._get_float(self.x0_input, None)
        if val is None:
            QMessageBox.warning(self, "Invalid x₀", "Enter a valid number for x₀.")
            return
        self.file_list[idx]["x0"] = val
        self._clear_annotations()

    # ── INVERT Y ──────────────────────────────

    def _toggle_invert(self):
        """Flip the inversion flag for the currently selected trace and replot."""
        sel = self._current_trace()
        if sel is None:
            QMessageBox.warning(self, "No trace", "Select a trace first.")
            return
        _idx, fi = sel
        fi["inverted"] = not fi["inverted"]
        self._update_invert_btn()
        self._clear_annotations()   # annotations are no longer valid after inversion

    def _update_invert_btn(self, *_):
        """Keep button label in sync with current inversion state."""
        sel = self._current_trace()
        if sel is None:
            self.invert_btn.setText("Invert Y (selected trace)")
            return
        _idx, fi = sel
        if fi["inverted"]:
            self.invert_btn.setText("Invert Y ✓ (click to undo)")
            self.invert_btn.setStyleSheet("color: #C8102E; font-weight: bold;")
        else:
            self.invert_btn.setText("Invert Y (selected trace)")
            self.invert_btn.setStyleSheet("")

    # ── PROGRAM SUMMARY ───────────────────────

    def _update_summary(self, *_):
        sel = self._current_trace()
        if sel is None:
            self.summary_text.clear()
            return
        _idx, fi = sel
        d = fi["data"]
        lines = [f"<b>{d['sample']}</b>"]

        if fi["inverted"]:
            lines.append("<span style='color:#C8102E'>"
                         "⚠ Y-axis inverted</span>")

        meta = d.get("meta", {})
        for key in ("Run date", "Operator", "Instrument",
                    "Pan Type", "Initial Weight", "Filename"):
            if key in meta:
                lines.append(f"{key}: {meta[key]}")

        segs = d.get("segments", [])
        if segs:
            lines.append("<br><b>Procedure</b>")
            for i, s in enumerate(segs, 1):
                lines.append(f"&nbsp;{i}. {s}")

        steps = d.get("steps", [])
        t = d["time"]
        if steps and len(t):
            lines.append("<br><b>Measured steps</b>")
            for name, s, e in steps:
                t0, t1 = t[s], t[e - 1]
                if np.isfinite(t0) and np.isfinite(t1):
                    span = f"{t0:.1f}–{t1:.1f} min"
                else:
                    span = f"{e - s} pts"
                lines.append(f"&nbsp;• {name} ({span}, {e - s} pts)")
            lines.append(f"<br>Total: {len(t)} points, "
                         f"{t[-1]:.1f} min, "
                         f"T = {np.nanmin(d['temp']):.1f}–"
                         f"{np.nanmax(d['temp']):.1f} °C")
        elif len(t) == 0:
            lines.append("<br><i>No data points parsed.</i>")
        else:
            lines.append("<br><i>No step structure "
                         "(plain CSV file).</i>")

        self.summary_text.setHtml("<br>".join(lines))

    # ── DATA SELECTION ────────────────────────

    def _xy(self, fi: dict):
        """
        Return (x, y, xlabel, ylabel) for a file-entry dict.
        Applies Y-inversion if fi["inverted"] is True.
        """
        data = fi["data"]
        if self.x_combo.currentIndex() == 0:
            x, xlabel = data["time"], "Time (min)"
        else:
            x, xlabel = data["temp"], "Temperature (°C)"

        w_mg = data["w_mg"].copy()
        if fi.get("inverted", False):
            w_mg = w_mg * -1

        ymode = self.y_combo.currentIndex()
        if ymode == 1:
            y, ylabel = w_mg, "Weight (mg)"
        else:
            y = data["w_pct"].copy()
            if not np.any(np.isfinite(y)):       # no % column → derive from mg
                y = w_mg / np.nanmax(w_mg) * 100.0 if np.any(np.isfinite(w_mg)) else w_mg.copy()
            ylabel = "Weight (%)"
            if ymode == 2:                        # re-normalize at per-trace x₀
                x0 = fi.get("x0", 100.0)
                fin = np.isfinite(x) & np.isfinite(y)
                if np.any(fin):
                    idx = np.nanargmin(np.abs(x[fin] - x0))
                    ref = y[fin][idx]
                    if ref:
                        y = y / ref * 100.0

        return x, y, xlabel, ylabel

    # ── PLOT ──────────────────────────────────

    def _plot(self, keep_annotations=True):
        if not self.file_list:
            QMessageBox.warning(self, "No files", "Please add TGA files first.")
            return

        self.ax.clear()
        xlabel = ylabel = ""

        for i, fi in enumerate(self.file_list):
            color = COLORS[i % len(COLORS)]
            x, y, xlabel, ylabel = self._xy(fi)
            m = np.isfinite(x) & np.isfinite(y)
            if not np.any(m):
                continue
            lbl = fi["label"]
            if fi.get("inverted", False):
                lbl += " [inv]"
            self.ax.plot(x[m], y[m], color=color, linewidth=0.75, label=lbl)

            if self.steps_cb.isChecked():
                for (_, s, _e) in fi["data"]["steps"][1:]:
                    if s < len(x) and np.isfinite(x[s]):
                        self.ax.axvline(x[s], color=color, lw=0.4,
                                        ls=":", alpha=0.4)

        style_axes(self.ax, xlabel, ylabel)

        xmin = self._get_float(self.xmin_input)
        xmax = self._get_float(self.xmax_input)
        if xmin is not None or xmax is not None:
            self.ax.set_xlim(left=xmin, right=xmax)

        if self.legend_cb.isChecked():
            self.ax.legend(frameon=False, loc="best")

        if keep_annotations:
            for ann in self.annotations:
                ann["draw"](self.ax)

        self.fig.tight_layout()
        self.canvas.draw_idle()

    # ── SPAN-SELECTOR TOOLS ───────────────────

    def _arm_span(self, mode):
        if self._span_mode == mode:
            self._disarm_span()
            return
        self._span_mode = mode
        self.delta_btn.setChecked(mode == "delta")
        self.onset_btn.setChecked(mode == "onset")
        if self.span:
            self.span.disconnect_events()
        self.span = SpanSelector(
            self.ax, self._on_span, "horizontal",
            useblit=True, interactive=False,
            props=dict(alpha=0.15, facecolor="grey"),
        )
        self.canvas.setFocus()

    def _disarm_span(self):
        self._span_mode = None
        self.delta_btn.setChecked(False)
        self.onset_btn.setChecked(False)
        if self.span:
            self.span.disconnect_events()
            self.span = None

    def _current_trace(self):
        i = self.trace_combo.currentIndex()
        if i < 0 or i >= len(self.file_list):
            return None
        return i, self.file_list[i]

    def _on_span(self, x1, x2):
        if x1 == x2 or self._span_mode is None:
            return
        if not self.file_list:
            QMessageBox.warning(self, "No trace", "Add a file first.")
            return
        mode = self._span_mode
        self._disarm_span()
        xa_sel, xb_sel = min(x1, x2), max(x1, x2)

        if self.all_traces_cb.isChecked():
            targets = list(enumerate(self.file_list))
        else:
            sel = self._current_trace()
            if sel is None:
                return
            targets = [sel]

        failed = []

        if mode == "delta":
            def draw_span(ax, xa=xa_sel, xb=xb_sel):
                ax.axvspan(xa, xb, color="grey", alpha=0.06, lw=0)
            self.annotations.append({"draw": draw_span})

        for k, (idx, fi) in enumerate(targets):
            color = COLORS[idx % len(COLORS)]
            x, y, xlabel, _ = self._xy(fi)

            if mode == "delta":
                res = region_delta(x, y, xa_sel, xb_sel)
                if res is None:
                    failed.append(fi["label"])
                    continue
                xa, xb, ya, yb, d = res
                unit = "%" if self.y_combo.currentIndex() != 1 else "mg"
                x_arr = xb - k * 0.03 * (xb - xa)

                def draw(ax, xa=xa, xb=xb, ya=ya, yb=yb, d=d,
                         x_arr=x_arr, color=color, unit=unit):
                    ax.hlines([ya, yb], xa, xb, colors=color,
                              lw=0.5, ls="--")
                    ax.annotate(
                        "", xy=(x_arr, yb), xytext=(x_arr, ya),
                        arrowprops=dict(arrowstyle="<->",
                                        color=color, lw=0.75),
                    )
                    ax.annotate(
                        f"Δ = {d:+.2f} {unit}",
                        xy=(x_arr, (ya + yb) / 2), xytext=(4, 0),
                        textcoords="offset points",
                        fontsize=6, color=color, va="center",
                    )

                self.annotations.append({"draw": draw})

            elif mode == "onset":
                res = onset_in_region(x, y, xa_sel, xb_sel)
                if res is None:
                    failed.append(fi["label"])
                    continue
                x_on, y_on, x_st, y_st, (t0, t1), (b0, b1) = res
                is_temp = "Temperature" in xlabel
                lab = (f"T$_{{onset}}$ = {x_on:.1f} °C" if is_temp
                       else f"t$_{{onset}}$ = {x_on:.1f} min")

                def draw(ax, x_on=x_on, y_on=y_on, t0=t0, t1=t1,
                         b0=b0, b1=b1, x1=xa_sel, x2=xb_sel,
                         color=color, lab=lab):
                    xs = np.linspace(x1, x2, 50)
                    ax.plot(xs, b1 * xs + b0, color=color, lw=0.5, ls=":")
                    ax.plot(xs, t1 * xs + t0, color=color, lw=0.5, ls=":")
                    ax.plot([x_on], [y_on], marker="o", ms=3,
                            mfc="white", mec=color, mew=0.75)
                    ax.axvline(x_on, color=color, lw=0.5, ls="--",
                               alpha=0.6)
                    ax.annotate(
                        lab, xy=(x_on, y_on), xytext=(6, 8),
                        textcoords="offset points",
                        fontsize=6, color=color,
                    )

                self.annotations.append({"draw": draw})

        if failed:
            QMessageBox.warning(
                self, "Analysis",
                "Could not analyze region for:\n" + "\n".join(failed))

        self._plot()

    def _clear_annotations(self):
        self.annotations.clear()
        self._plot()

    # ── EXPORT ────────────────────────────────

    def _export(self):
        if not self.file_list:
            return
        self._plot()
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Figure", "",
            "PDF (*.pdf);;PNG 300 dpi (*.png);;SVG (*.svg);;TIFF (*.tiff)"
        )
        if path:
            self.fig.savefig(path, dpi=300, bbox_inches="tight")
            QMessageBox.information(self, "Saved", f"Saved to:\n{path}")


# ─────────────────────────────────────────────

if __name__ == "__main__":
    apply_wiley_style()
    app = QApplication(sys.argv)
    win = TGAPlotter()
    win.show()
    sys.exit(app.exec())