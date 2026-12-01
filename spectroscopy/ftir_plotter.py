"""
FTIR Data Plotter
=================
Optimized for Wiley Small Graphic Style with full box frame.

Features:
- Full rectangular frame on all plots
- Y-axis numbers hidden for "Intensity (a.u.)" labels
- Standard legend support
- Support for OPUS binary files and text formats
- Data point table export (CSV / tab-delimited TXT / XLSX)
"""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))  # shared Wiley helpers

import csv
import sys
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use('QtAgg')
import matplotlib.pyplot as plt
from PyQt6.QtWidgets import (
    QApplication, QWidget, QVBoxLayout, QPushButton, QCheckBox,
    QGroupBox, QMessageBox, QFileDialog, QListWidget, QLabel,
    QHBoxLayout, QAbstractItemView, QInputDialog, QColorDialog
)
from PyQt6.QtCore import Qt

# ──────────────────────────────────────────────────────────────────────────────
# WILEY STYLE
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


def apply_wiley_style():
    """Apply Wiley-compliant rcParams."""
    matplotlib.rcParams.update({
        "font.family":        "Arial",
        "font.size":          7,
        "axes.labelsize":     8,
        "xtick.labelsize":    6,
        "ytick.labelsize":    6,
        "legend.fontsize":    6,
        "lines.linewidth":    0.75,
        "axes.linewidth":     0.75,
        "xtick.major.width":  0.5,
        "ytick.major.width":  0.5,
        "xtick.direction":    "in",
        "ytick.direction":    "in",
        "axes.spines.top":    True,
        "axes.spines.right":  True,
        "xtick.top":          True,
        "ytick.right":        True,
        "figure.dpi":         150,
        "savefig.dpi":        600,
        "axes.grid":          False,
    })


def style_axes(ax, xlabel, ylabel):
    """Apply consistent axis styling with full box."""
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    for spine in ax.spines.values():
        spine.set_linewidth(0.75)
    ax.tick_params(which="both", direction="in", width=0.5)

    # Remove y-axis tick labels for arbitrary units
    if "a.u." in ylabel.lower():
        ax.set_yticklabels([])


def get_color(index: int) -> str:
    """Get color from palette by index."""
    return UNIWIEN_COLORS[index % len(UNIWIEN_COLORS)]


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


# ──────────────────────────────────────────────────────────────────────────────
# DATA PARSING
# ──────────────────────────────────────────────────────────────────────────────

def parse_data_file(filename: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Read FTIR data from OPUS binary or plain two-column text/CSV.

    Args:
        filename: Path to data file

    Returns:
        Tuple of (x_data, y_data) or (None, None) on error
    """
    try:
        if filename.lower().endswith((".0", ".spc")):
            import opusFC
            dbs = opusFC.listContents(filename)
            if not dbs:
                print(f"  No blocks in OPUS file: {filename}")
                return None, None
            data = opusFC.getOpusData(filename, dbs[0])
            return data.x, data.y

        # Plain text two-column
        x, y = [], []
        with open(filename, encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        x.append(float(parts[0]))
                        y.append(float(parts[1]))
                    except ValueError:
                        continue

        if not x:
            print(f"  No valid data in: {filename}")
            return None, None

        return np.array(x), np.array(y)

    except Exception as exc:
        print(f"  Error reading {filename}: {exc}")
        return None, None


# ──────────────────────────────────────────────────────────────────────────────
# MAIN WINDOW
# ──────────────────────────────────────────────────────────────────────────────

class FTIRPlotter(QWidget):

    def __init__(self):
        super().__init__()
        self.setWindowTitle("FTIR Data Plotter")
        self.file_list = []  # list of {"path": ..., "color": ..., "label": ..., "raw_label": ...}
        self.current_figure = None
        self._build_ui()

    # ── UI ────────────────────────────────────────────────────────────────────

    def _build_ui(self):
        main = QVBoxLayout(self)

        # File controls
        file_grp = QGroupBox("Files")
        fl = QVBoxLayout(file_grp)

        self.list_widget = QListWidget()
        self.list_widget.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.list_widget.setDragDropMode(QListWidget.DragDropMode.InternalMove)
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

        # File editing
        edit_grp = QGroupBox("Edit")
        el = QVBoxLayout(edit_grp)
        edit_label_btn = QPushButton("Edit Label")
        edit_label_btn.clicked.connect(self._edit_label)
        color_btn = QPushButton("Change Color")
        color_btn.clicked.connect(self._change_color)
        el.addWidget(edit_label_btn)
        el.addWidget(color_btn)
        main.addWidget(edit_grp)

        # Options
        opt_grp = QGroupBox("Options")
        og_lay = QVBoxLayout(opt_grp)

        self.no_yticks_cb = QCheckBox("Hide Y-Axis Labels")
        og_lay.addWidget(self.no_yticks_cb)

        main.addWidget(opt_grp)

        # Action buttons
        btn_row2 = QHBoxLayout()
        plot_btn = QPushButton("Plot")
        export_btn = QPushButton("Export")
        table_btn = QPushButton("Export Data Table")
        plot_btn.clicked.connect(self._plot)
        export_btn.clicked.connect(self._export)
        table_btn.clicked.connect(self._export_table)
        btn_row2.addWidget(plot_btn)
        btn_row2.addWidget(export_btn)
        btn_row2.addWidget(table_btn)
        main.addLayout(btn_row2)

    # ── FILE MANAGEMENT ──────────────────────────────────────────────────────

    def _add_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select FTIR Files", "",
            "FTIR Files (*.0 *.spc *.txt *.dat *.csv);;All Files (*)"
        )
        for p in paths:
            default = Path(p).stem
            label, ok = QInputDialog.getText(
                self, "Legend Label", f"Label for:\n{default}",
            )
            label = label.strip() if (ok and label.strip()) else default
            formatted = format_chemical_formula(label)
            color = get_color(len(self.file_list))

            self.file_list.append({
                "path": p,
                "color": color,
                "label": formatted,
                "raw_label": label,
            })
            self.list_widget.addItem(f"{label}  [{color}]")

    def _remove_files(self):
        for item in reversed(self.list_widget.selectedItems()):
            idx = self.list_widget.row(item)
            self.list_widget.takeItem(idx)
            self.file_list.pop(idx)

    def _edit_label(self):
        idx = self._selected_idx()
        if idx is None:
            return
        new, ok = QInputDialog.getText(
            self, "Edit Label", "New label:",
            text=self.file_list[idx]["raw_label"]
        )
        if ok and new.strip():
            self.file_list[idx]["label"] = format_chemical_formula(new.strip())
            self.file_list[idx]["raw_label"] = new.strip()
            self._refresh_item(idx)

    def _change_color(self):
        idx = self._selected_idx()
        if idx is None:
            return
        color = QColorDialog.getColor()
        if color.isValid():
            self.file_list[idx]["color"] = color.name()
            self._refresh_item(idx)

    def _refresh_item(self, idx: int):
        fi = self.file_list[idx]
        self.list_widget.item(idx).setText(f"{fi['raw_label']}  [{fi['color']}]")

    def _selected_idx(self) -> Optional[int]:
        items = self.list_widget.selectedItems()
        return self.list_widget.row(items[0]) if items else None

    # ── PLOT ──────────────────────────────────────────────────────────────────

    def _plot(self):
        if not self.file_list:
            QMessageBox.warning(self, "No files", "Please add FTIR files first.")
            return

        if self.current_figure:
            plt.close(self.current_figure)

        fig, ax = plt.subplots(figsize=(3.1, 3.1))
        self.current_figure = fig

        traces = []

        for fi in self.file_list:
            x, y = parse_data_file(fi["path"])
            if x is None:
                continue
            ax.plot(x, y, color=fi["color"], linewidth=0.75, label=fi["label"])
            traces.append((x, y, fi["label"], fi["color"]))

        # Apply Wiley styling with full box
        style_axes(ax, "Wavenumber (cm$^{-1}$)", "Intensity (a.u.)")

        # FTIR convention: high to low wavenumber
        ax.set_xlim(4000, 400)

        # Optionally hide y-tick labels completely
        if self.no_yticks_cb and self.no_yticks_cb.isChecked():
            ax.set_yticks([])

        # Add standard legend
        ax.legend(frameon=False, loc="best", fontsize=6)

        fig.tight_layout()
        plt.show()

    # ── DATA TABLE EXPORT ─────────────────────────────────────────────────────

    def _collect_traces(self):
        """Parse all loaded files. Returns list of (raw_label, x, y)."""
        traces = []
        for fi in self.file_list:
            x, y = parse_data_file(fi["path"])
            if x is None:
                QMessageBox.warning(self, "Parse error",
                                    f"Skipped (unreadable):\n{fi['path']}")
                continue
            traces.append((fi["raw_label"], x, y))
        return traces

    def _export_table(self):
        """
        Export all data points of the loaded traces as a table.

        Wide format with one column pair per trace:
            <label> Wavenumber (cm-1) | <label> Intensity | ...
        Traces with different lengths/grids are padded with blanks.
        Formats: CSV, tab-delimited TXT, XLSX (requires openpyxl).
        """
        if not self.file_list:
            QMessageBox.warning(self, "No files", "Please add FTIR files first.")
            return

        traces = self._collect_traces()
        if not traces:
            return

        path, selected = QFileDialog.getSaveFileName(
            self, "Export Data Table", "ftir_data.csv",
            "CSV (*.csv);;Tab-delimited TXT (*.txt);;Excel (*.xlsx)"
        )
        if not path:
            return

        # Build header and padded rows
        header = []
        for label, _x, _y in traces:
            header += [f"{label} — Wavenumber (cm-1)", f"{label} — Intensity"]

        n_rows = max(len(x) for _l, x, _y in traces)
        rows = []
        for i in range(n_rows):
            row = []
            for _l, x, y in traces:
                if i < len(x):
                    row += [float(x[i]), float(y[i])]
                else:
                    row += ["", ""]
            rows.append(row)

        try:
            if path.lower().endswith(".xlsx") or "xlsx" in selected.lower():
                if not path.lower().endswith(".xlsx"):
                    path += ".xlsx"
                try:
                    from openpyxl import Workbook
                except ImportError:
                    QMessageBox.warning(
                        self, "openpyxl missing",
                        "XLSX export requires openpyxl\n"
                        "(pip install openpyxl).\n\n"
                        "Exporting as CSV instead."
                    )
                    path = str(Path(path).with_suffix(".csv"))
                    self._write_delimited(path, header, rows, ",")
                else:
                    wb = Workbook()
                    ws = wb.active
                    ws.title = "FTIR data"
                    ws.append(header)
                    for row in rows:
                        ws.append([v if v != "" else None for v in row])
                    wb.save(path)
            elif path.lower().endswith(".txt"):
                self._write_delimited(path, header, rows, "\t")
            else:
                if not path.lower().endswith(".csv"):
                    path += ".csv"
                self._write_delimited(path, header, rows, ",")
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
            return

        QMessageBox.information(
            self, "Saved",
            f"Exported {len(traces)} trace(s), {n_rows} rows:\n{path}"
        )

    @staticmethod
    def _write_delimited(path, header, rows, delim):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh, delimiter=delim)
            writer.writerow(header)
            writer.writerows(rows)

    # ── EXPORT ────────────────────────────────────────────────────────────────

    def _export(self):
        self._plot()
        if not self.current_figure:
            return

        fig_num, ok = QInputDialog.getText(
            self, "Figure Number",
            "Figure number (e.g., 1 → Figure1.pdf):",
        )
        if not ok or not fig_num.strip():
            return

        col_reply = QMessageBox.question(
            self, "Column Width",
            "Single-column (85 mm)?\n\nNo → double-column (170 mm)",
        )
        column = "single" if col_reply == QMessageBox.StandardButton.Yes else "double"

        dpi_reply = QMessageBox.question(
            self, "Resolution",
            "Draft quality (300 dpi)?\n\nNo → final submission (600 dpi)",
        )
        dpi = 300 if dpi_reply == QMessageBox.StandardButton.Yes else 600

        out_dir = QFileDialog.getExistingDirectory(self, "Choose export folder")
        if not out_dir:
            return

        # Export
        from wiley_export import save_figure
        saved = save_figure(
            self.current_figure,
            fig_num.strip(),
            out_dir=out_dir,
            dpi=dpi,
            column=column,
        )
        if saved:
            QMessageBox.information(
                self, "Exported",
                "Saved:\n" + "\n".join(str(p) for p in saved)
            )


# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    apply_wiley_style()
    app = QApplication(sys.argv)
    win = FTIRPlotter()
    win.show()
    sys.exit(app.exec())