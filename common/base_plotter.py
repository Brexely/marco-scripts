"""
Base Spectroscopy Plotter — Shared PyQt6 Framework
===================================================
Provides common functionality for spectroscopy analysis tools:
- File list management with drag-drop reordering
- Color cycling from UNIWIEN palette
- Label editing and color picking
- Export functionality with Wiley compliance
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple, Callable
import numpy as np

import matplotlib.pyplot as plt
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QFileDialog, QListWidget,
    QVBoxLayout, QPushButton, QWidget, QHBoxLayout,
    QInputDialog, QMessageBox, QGroupBox, QColorDialog,
)
from PyQt6.QtCore import Qt

from wiley_export import (
    apply_wiley_style, save_figure, export_dialog_qt,
    UNIWIEN_COLORS, get_color, format_chemical_formula,
    make_preview_fig, style_axes, add_standard_legend,
    show_figure,
)


class BaseSpectroscopyPlotter(QMainWindow):
    """
    Base class for spectroscopy analysis tools.

    Subclasses must implement:
    - parse_data_file(path) -> (x_data, y_data) or (None, None)
    - get_xlabel() -> str
    - get_ylabel() -> str
    - get_file_filter() -> str (e.g., "CSV Files (*.csv)")
    """

    def __init__(self, title: str = "Spectroscopy Plotter") -> None:
        super().__init__()
        self.setWindowTitle(title)
        self.file_list: List[Dict] = []  # {path, color, label, raw_label}
        self.current_figure: Optional[plt.Figure] = None
        self._build_ui()

    # ──────────────────────────────────────────────────────────────────────────
    # Abstract methods (subclasses must override)
    # ──────────────────────────────────────────────────────────────────────────

    def parse_data_file(self, path: str) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Parse data file. Return (x, y) or (None, None) on error."""
        raise NotImplementedError("Subclasses must implement parse_data_file()")

    def get_xlabel(self) -> str:
        """Return x-axis label."""
        raise NotImplementedError("Subclasses must implement get_xlabel()")

    def get_ylabel(self) -> str:
        """Return y-axis label."""
        raise NotImplementedError("Subclasses must implement get_ylabel()")

    def get_file_filter(self) -> str:
        """Return file dialog filter string."""
        return "Data Files (*.csv *.txt *.dat);;All Files (*)"

    def get_reverse_x(self) -> bool:
        """Return True if x-axis should be reversed (high to low)."""
        return False

    def get_xlim(self) -> Optional[Tuple[float, float]]:
        """Return fixed x-axis limits or None for auto."""
        return None

    # ──────────────────────────────────────────────────────────────────────────
    # UI Construction
    # ──────────────────────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        """Build the standard UI."""
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)

        # File list with drag-drop
        self.list_widget = QListWidget()
        self.list_widget.setDragDropMode(QListWidget.DragDropMode.InternalMove)
        self.list_widget.model().rowsMoved.connect(self._reorder_files)
        root.addWidget(self.list_widget)

        # File controls
        file_grp = QGroupBox("Files")
        fg_lay = QVBoxLayout(file_grp)
        for label, slot in [
            ("Add Files", self._add_files),
            ("Remove Selected", self._remove_files),
            ("Edit Label", self._edit_label),
            ("Change Color", self._change_color),
        ]:
            btn = QPushButton(label)
            btn.clicked.connect(slot)
            fg_lay.addWidget(btn)
        root.addWidget(file_grp)

        # Additional options (subclasses can extend)
        self._build_options(root)

        # Action buttons
        act_grp = QGroupBox("Actions")
        ag_lay = QVBoxLayout(act_grp)
        for label, slot, tip in [
            ("Plot", self._plot, "Preview figure"),
            ("Export Figure", self._export, "Save PDF + TIFF"),
        ]:
            btn = QPushButton(label)
            btn.setToolTip(tip)
            btn.clicked.connect(slot)
            ag_lay.addWidget(btn)
        root.addWidget(act_grp)

    def _build_options(self, layout) -> None:
        """Override to add custom options."""
        pass

    # ──────────────────────────────────────────────────────────────────────────
    # File Management
    # ──────────────────────────────────────────────────────────────────────────

    def _add_files(self) -> None:
        """Add data files with color cycling and custom labels."""
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select Data Files", "", self.get_file_filter()
        )
        for path in paths:
            default = Path(path).stem
            label, ok = QInputDialog.getText(
                self, "Legend Label", f"Label for:\n{default}",
            )
            label = label.strip() if (ok and label.strip()) else default
            formatted = format_chemical_formula(label)
            color = get_color(len(self.file_list))

            self.file_list.append({
                "path": path,
                "color": color,
                "label": formatted,
                "raw_label": label,
            })
            self.list_widget.addItem(f"{label}  [{color}]")

    def _remove_files(self) -> None:
        """Remove selected files from list."""
        for item in reversed(self.list_widget.selectedItems()):
            idx = self.list_widget.row(item)
            self.list_widget.takeItem(idx)
            self.file_list.pop(idx)

    def _edit_label(self) -> None:
        """Edit label of selected file."""
        idx = self._selected_idx()
        if idx is None:
            return
        new, ok = QInputDialog.getText(
            self, "Edit Label", "New label:",
            text=self.file_list[idx]["label"]
        )
        if ok and new.strip():
            self.file_list[idx]["label"] = format_chemical_formula(new.strip())
            self.file_list[idx]["raw_label"] = new.strip()
            self._refresh_item(idx)

    def _change_color(self) -> None:
        """Change color of selected file."""
        idx = self._selected_idx()
        if idx is None:
            return
        color = QColorDialog.getColor()
        if color.isValid():
            self.file_list[idx]["color"] = color.name()
            self._refresh_item(idx)

    def _reorder_files(self) -> None:
        """Handle drag-drop reordering."""
        new_list = []
        for i in range(self.list_widget.count()):
            raw = self.list_widget.item(i).text()
            label = raw.split("  [")[0]
            match = next((f for f in self.file_list if f["raw_label"] == label), None)
            if match:
                new_list.append(match)
        self.file_list = new_list

    def _refresh_item(self, idx: int) -> None:
        """Refresh list widget display for item at index."""
        fi = self.file_list[idx]
        self.list_widget.item(idx).setText(f"{fi['raw_label']}  [{fi['color']}]")

    def _selected_idx(self) -> Optional[int]:
        """Get index of selected item or None."""
        items = self.list_widget.selectedItems()
        return self.list_widget.row(items[0]) if items else None

    # ──────────────────────────────────────────────────────────────────────────
    # Plotting
    # ──────────────────────────────────────────────────────────────────────────

    def _plot(self) -> None:
        """Generate plot with a standard legend."""
        if not self.file_list:
            return

        fig, ax = make_preview_fig()
        self.current_figure = fig

        for fi in self.file_list:
            x, y = self.parse_data_file(fi["path"])
            if x is None:
                continue
            # Pass label to ax.plot for the legend to grab
            ax.plot(x, y, color=fi["color"], linewidth=0.75, label=fi["label"])

        # Axis configuration
        xlabel = self.get_xlabel()
        ylabel = self.get_ylabel()
        style_axes(ax, xlabel, ylabel, full_box=True)

        # Fixed limits or auto-reverse
        xlim = self.get_xlim()
        if xlim:
            ax.set_xlim(xlim)
        elif self.get_reverse_x():
            ax.invert_xaxis()

        # Add the wiley-styled standard legend
        add_standard_legend(ax)

        fig.tight_layout()
        show_figure(fig)  # Non-blocking when in Qt app

    def _export(self) -> None:
        """Export current figure."""
        if self.current_figure is None:
            QMessageBox.warning(self, "No figure", "Generate a plot first.")
            return
        saved = export_dialog_qt(self.current_figure)
        if saved:
            QMessageBox.information(
                self, "Exported",
                "Saved:\n" + "\n".join(str(p) for p in saved)
            )


class StackedPlotter(BaseSpectroscopyPlotter):
    """
    Base class for tools that support stacked traces (XRD-style).
    """

    def __init__(self, title: str = "Stacked Plotter") -> None:
        super().__init__(title)
        self.stack_offset: float = 0.0

    def _build_options(self, layout) -> None:
        """Add stack offset option."""
        from PyQt6.QtWidgets import QLineEdit, QLabel

        grp = QGroupBox("Stack Options")
        grp_layout = QVBoxLayout(grp)

        offset_layout = QHBoxLayout()
        offset_layout.addWidget(QLabel("Stack offset:"))
        self.offset_input = QLineEdit()
        self.offset_input.setPlaceholderText("e.g., 1000")
        offset_layout.addWidget(self.offset_input)
        grp_layout.addLayout(offset_layout)

        layout.addWidget(grp)

    def _get_stack_offset(self) -> float:
        """Parse stack offset from input."""
        try:
            return float(self.offset_input.text())
        except (ValueError, AttributeError):
            return 0.0

    def _plot_stacked(self) -> None:
        """Plot with vertical stacking."""
        if not self.file_list:
            return

        fig, ax = make_preview_fig()
        self.current_figure = fig

        offset = 0.0
        step = self._get_stack_offset()

        for fi in self.file_list:
            x, y = self.parse_data_file(fi["path"])
            if x is None:
                continue

            y_plot = y + offset
            # Pass label to ax.plot for the legend to grab
            ax.plot(x, y_plot, color=fi["color"], linewidth=0.75, label=fi["label"])
            offset += step

        style_axes(ax, self.get_xlabel(), self.get_ylabel(), full_box=True)
        xlim = self.get_xlim()
        if xlim:
            ax.set_xlim(xlim)

        # Add the wiley-styled standard legend
        add_standard_legend(ax)

        fig.tight_layout()
        show_figure(fig)