"""
UV-Vis / Reflectance Converter — Refactored with Shared Modules
============================================================
Wiley-compliant with full rectangular frame.

Features:
- Full box on all four sides
- Y-axis tick labels hidden for arbitrary units
- Inline text labels on the right side
- Kubelka-Munk conversions
- AQE overlay on secondary axis
"""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))  # shared Wiley helpers

import sys
from pathlib import Path
from typing import List, Tuple, Optional, Dict

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import shared modules
from wiley_export import (
    apply_wiley_style, export_dialog_tk,
    UNIWIEN_COLORS, QY_COLOR, get_color,
    style_axes, add_inline_labels, show_figure
)

import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox, colorchooser

EPS = 1e-12

# Reading configurations for various CSV formats
_READ_ATTEMPTS = [
    {"sep": ";", "encoding": "latin1", "skiprows": 19, "decimal": ","},
    {"sep": ";", "encoding": "latin1", "decimal": ","},
    {"sep": "\t", "encoding": "utf-8"},
    {"sep": ",", "encoding": "utf-8"},
    {"sep": None, "engine": "python"},
]


def parse_csv_file(filename: str) -> pd.DataFrame:
    """Try multiple CSV dialects; return clean (Wavelength, Absorbance) frame."""
    for params in _READ_ATTEMPTS:
        try:
            df = pd.read_csv(filename, **params)
            if df.shape[1] < 2:
                continue
            df = df.iloc[:, :2].copy()
            df.columns = ["Wavelength", "Absorbance"]
            for col in ("Wavelength", "Absorbance"):
                df[col] = pd.to_numeric(
                    df[col].astype(str).str.replace(",", ".", regex=False),
                    errors="coerce",
                )
            return df.dropna()
        except Exception:
            continue
    print(f"  Could not read '{filename}' — unknown format.")
    return pd.DataFrame(columns=["Wavelength", "Absorbance"])


def convert_spectrum(df: pd.DataFrame, mode: str) -> Tuple[pd.DataFrame, str, np.ndarray]:
    """
    Apply spectral conversion.

    Args:
        df: Input DataFrame with Wavelength and Absorbance columns
        mode: Conversion mode

    Returns:
        Tuple of (df_out, y_label, y_values)
    """
    df = df.copy()
    raw = df["Absorbance"].astype(float).values

    if mode == "none":
        return df, "Absorbance", raw

    if mode == "absorbance_to_reflectance_km":
        R = np.clip(10.0 ** (-raw), EPS, 1 - EPS)
        FR = (1 - R) ** 2 / (2 * R)
        df["F(R)"] = FR
        return df, "F(R) Kubelka-Munk", FR

    # Reflectance-based modes
    R_raw = raw
    R = R_raw / 100.0 if np.nanmax(R_raw) > 1.0 + 1e-6 else R_raw.copy()
    R = np.clip(R, EPS, 1 - EPS)
    FR = (1 - R) ** 2 / (2 * R)
    df["Reflectance"] = R
    df["F(R)"] = FR

    if mode == "reflectance_to_fr":
        return df, "F(R) Kubelka-Munk", FR

    if mode == "reflectance_to_absorbance":
        A = -np.log10(R)
        df["Absorbance_converted"] = A
        return df, "Absorbance", A

    if mode == "reflectance_to_absorbance_km":
        A_km = np.log10(1 + FR)
        df["Absorbance_KM"] = A_km
        return df, "Absorbance (pseudo, KM)", A_km

    return df, "Absorbance", raw


class UVConverterGUI:
    """Tkinter-based UV-Vis/DRS converter with Wiley styling."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("UV-Vis / Reflectance Converter")
        root.geometry("960x580")

        self.files: List[str] = []
        self.labels: List[str] = []
        self.colors: List[str] = []
        self.qy_inputs: List[List[Tuple]] = []
        self.out_dir: str = str(Path.cwd())

        self._build_ui()

    def _build_ui(self) -> None:
        # Top: file buttons
        top = tk.Frame(self.root)
        top.pack(fill="x", padx=10, pady=6)

        for text, cmd, w in [
            ("Select Files", self.select_files, 14),
            ("Remove Selected", self.remove_selected, 14),
            ("Clear All", self.clear_all, 10),
            ("Rename Selected", self.rename_selected, 14),
            ("Change Color", self.change_color, 14),
        ]:
            tk.Button(top, text=text, width=w, command=cmd).pack(side="left", padx=4)

        # Middle: listbox + options
        mid = tk.Frame(self.root)
        mid.pack(fill="both", expand=True, padx=10, pady=4)

        lb_frame = tk.Frame(mid)
        lb_frame.pack(side="left", fill="both", expand=True)
        tk.Label(lb_frame, text="Selected files:").pack(anchor="w")
        self.listbox = tk.Listbox(lb_frame, selectmode=tk.MULTIPLE)
        self.listbox.pack(fill="both", expand=True, padx=2, pady=2)

        opt = tk.Frame(mid)
        opt.pack(side="right", fill="y", padx=10)

        # Conversion options
        tk.Label(opt, text="Conversion:", anchor="w").pack(anchor="w")
        self.conversion_var = tk.StringVar(value="none")

        conversions = [
            ("None", "none"),
            ("R → A (−log₁₀ R)", "reflectance_to_absorbance"),
            ("R → A (KM pseudo)", "reflectance_to_absorbance_km"),
            ("R → F(R) KM", "reflectance_to_fr"),
            ("A → F(R)", "absorbance_to_reflectance_km"),
        ]

        for text, val in conversions:
            tk.Radiobutton(opt, text=text, variable=self.conversion_var,
                          value=val, anchor="w", justify="left").pack(anchor="w")

        # AQE / QY
        tk.Label(opt, text="AQE / QY:", anchor="w").pack(anchor="w", pady=(8, 0))
        self.qy_var = tk.IntVar(value=0)
        tk.Checkbutton(opt, text="Show AQE", variable=self.qy_var).pack(anchor="w")
        tk.Button(opt, text="Enter AQE", command=self.enter_qy).pack(fill="x", pady=(4, 0))

        # Export options
        tk.Label(opt, text="Export:", anchor="w").pack(anchor="w", pady=(10, 0))
        self.save_fig_var = tk.IntVar(value=0)
        self.save_csv_var = tk.IntVar(value=0)
        tk.Checkbutton(opt, text="Save figure (PDF + TIFF)",
                      variable=self.save_fig_var).pack(anchor="w")
        tk.Checkbutton(opt, text="Save converted CSV", variable=self.save_csv_var).pack(anchor="w")
        tk.Button(opt, text="Output folder", command=self.choose_output_dir).pack(fill="x", pady=(4, 0))
        self.out_dir_label = tk.Label(opt, text=f"Out: {self.out_dir}",
                                     wraplength=200, justify="left", fg="grey")
        self.out_dir_label.pack(anchor="w")

        # Bottom: actions
        bottom = tk.Frame(self.root)
        bottom.pack(fill="x", padx=10, pady=8)
        tk.Button(bottom, text="Plot", width=12, command=self.action_plot).pack(side="left", padx=4)
        tk.Button(bottom, text="Save", width=14, command=self.action_save).pack(side="left", padx=4)
        tk.Button(bottom, text="Quit", width=10, command=self.root.quit).pack(side="right", padx=4)

    def select_files(self) -> None:
        fns = filedialog.askopenfilenames(filetypes=[("CSV / TXT", "*.csv *.txt"), ("All", "*.*")])
        for fn in fns:
            if fn in self.files:
                continue
            self.files.append(fn)
            label = Path(fn).stem
            color = get_color(len(self.files))
            self.labels.append(label)
            self.colors.append(color)
            self.qy_inputs.append([])
            self.listbox.insert("end", f"{label}  [{color}]")

    def remove_selected(self) -> None:
        for i in reversed(self.listbox.curselection()):
            self.listbox.delete(i)
            del self.files[i], self.labels[i], self.colors[i], self.qy_inputs[i]

    def clear_all(self) -> None:
        self.listbox.delete(0, "end")
        self.files.clear()
        self.labels.clear()
        self.colors.clear()
        self.qy_inputs.clear()

    def rename_selected(self) -> None:
        for i in self.listbox.curselection():
            new = simpledialog.askstring("Rename", f"New label for '{self.labels[i]}':",
                                        initialvalue=self.labels[i])
            if new:
                self.labels[i] = new
                self.listbox.delete(i)
                self.listbox.insert(i, f"{new}  [{self.colors[i]}]")

    def change_color(self) -> None:
        sel = list(self.listbox.curselection())
        if not sel:
            messagebox.showinfo("No selection", "Select a file first.")
            return
        for i in sel:
            color = colorchooser.askcolor(color=self.colors[i],
                                         title=f"Color for '{self.labels[i]}'")[1]
            if color:
                self.colors[i] = color
                self.listbox.delete(i)
                self.listbox.insert(i, f"{self.labels[i]}  [{color}]")

    def enter_qy(self) -> None:
        if not self.files:
            messagebox.showinfo("No files", "Select files first.")
            return
        for i, lbl in enumerate(self.labels):
            q_list = []
            while True:
                val = simpledialog.askstring("AQE", f"AQE for '{lbl}' in % (blank to finish):",
                                           initialvalue="")
                if not val or not val.strip():
                    break
                try:
                    v = float(val)
                    if not 0 <= v <= 100:
                        raise ValueError
                except ValueError:
                    messagebox.showwarning("Invalid", f"'{val}' is not a valid %.")
                    continue
                wl = simpledialog.askfloat("Wavelength", f"Wavelength (nm) for AQE = {v:.1f}%:",
                                          minvalue=0)
                q_list.append((v / 100.0, wl))
            self.qy_inputs[i] = q_list

    def choose_output_dir(self) -> None:
        d = filedialog.askdirectory(initialdir=self.out_dir)
        if d:
            self.out_dir = d
            self.out_dir_label.config(text=f"Out: {self.out_dir}")

    def _get_wl_range(self) -> Tuple[Optional[float], Optional[float]]:
        if messagebox.askyesno("Wavelength", "Restrict wavelength range?"):
            mn = simpledialog.askfloat("Min", "Minimum wavelength (nm):", minvalue=0)
            mx = simpledialog.askfloat("Max", "Maximum wavelength (nm):", minvalue=mn or 0)
            return mn, mx
        return None, None

    def action_plot(self) -> None:
        if not self.files:
            messagebox.showinfo("No files", "No files selected.")
            return

        min_wl, max_wl = self._get_wl_range()
        conv = self.conversion_var.get()
        show_qy = bool(self.qy_var.get())

        # Create figure
        fig, ax1 = plt.subplots(figsize=(3.1, 3.1))

        # Secondary axis for QY
        ax2 = None
        if show_qy:
            ax2 = ax1.twinx()
            ax2.set_ylabel("AQE (%)", fontsize=8, color=QY_COLOR)
            ax2.tick_params(axis="y", colors=QY_COLOR, labelsize=6, width=0.5, direction="in")
            ax2.spines["right"].set_linewidth(0.5)
            ax2.spines["right"].set_color(QY_COLOR)

        traces = []
        y_label = "Absorbance"

        for idx, (fn, label) in enumerate(zip(self.files, self.labels)):
            df = parse_csv_file(fn)
            if df.empty:
                continue

            if min_wl is not None and max_wl is not None:
                df = df[(df["Wavelength"] >= min_wl) & (df["Wavelength"] <= max_wl)]
                if df.empty:
                    continue

            df_conv, y_label, y_vals = convert_spectrum(df, conv)
            x = df_conv["Wavelength"].values
            color = self.colors[idx]

            ax1.plot(x, y_vals, label=label, color=color, linewidth=0.75)
            traces.append((x, y_vals, label, color))

            # AQE markers
            if ax2 and self.qy_inputs and idx < len(self.qy_inputs):
                for q_val, wl in self.qy_inputs[idx]:
                    pct = q_val * 100
                    if wl is None:
                        ax2.axhline(pct, color=QY_COLOR, linestyle="--",
                                   linewidth=0.75, label=f"{label}: {pct:.1f}%")
                    else:
                        ax2.plot(wl, pct, "X", color=QY_COLOR, markersize=4,
                                label=f"{label}: {pct:.1f}% @ {wl:.0f}nm")

        # Full box styling with a.u. (y-ticks hidden)
        style_axes(ax1, "Wavelength (nm)", y_label, full_box=True)

        # Inline labels
        add_inline_labels(ax1, traces, x_pos="right")

        if ax2:
            ax2.legend(fontsize=6, loc="upper right")

        fig.tight_layout()
        show_figure(fig)

    def action_save(self) -> None:
        if not self.files:
            messagebox.showinfo("No files", "No files selected.")
            return

        # Save CSVs
        if self.save_csv_var.get():
            for fn in self.files:
                df = parse_csv_file(fn)
                if df.empty:
                    continue
                df_conv, _, _ = convert_spectrum(df, self.conversion_var.get())
                out_name = Path(self.out_dir) / f"{Path(fn).stem}_converted.csv"
                df_conv.to_csv(out_name, index=False)

        messagebox.showinfo("Saved", "Files saved successfully.")


# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    apply_wiley_style(full_box=True)
    root = tk.Tk()
    app = UVConverterGUI(root)
    root.mainloop()
