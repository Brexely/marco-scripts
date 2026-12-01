"""
UV-Vis / DRS Plotter — Refactored with Shared Modules
=====================================================
Wiley-compliant with full rectangular frame and inline labels.

Features:
- Full box on all four sides
- Y-axis tick labels hidden for arbitrary units
- Inline text labels on the right side
- Kubelka-Munk conversions
- Quantum yield overlay on secondary axis
"""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))  # shared Wiley helpers

import sys
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Import shared modules
from wiley_export import (
    apply_wiley_style, export_dialog_tk,
    UNIWIEN_COLORS, get_color, style_axes, add_inline_labels,
    show_figure
)

import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox

# Uni Wien Colors
UNI_WIEN_COLORS = [
    "#002147", "#666666", "#11897A", "#DD4814",
    "#A71C49", "#F6A800", "#94C154"
]

EPS = 1e-12


def parse_csv_file(filename: str) -> pd.DataFrame:
    """
    Parse CSV with multiple dialect attempts.

    Returns DataFrame with Wavelength and Absorbance columns.
    """
    read_attempts = [
        {"sep": ";", "encoding": "latin1", "skiprows": 19, "decimal": ","},
        {"sep": ";", "encoding": "latin1", "decimal": ","},
        {"sep": "\t", "encoding": "utf-8"},
        {"sep": ",", "encoding": "utf-8"},
        {"sep": None, "engine": "python"},
    ]
    for params in read_attempts:
        try:
            df = pd.read_csv(filename, **params)
            if df.shape[1] >= 2:
                df = df.iloc[:, :2].copy()
                df.columns = ["Wavelength", "Absorbance"]
                df["Wavelength"] = pd.to_numeric(
                    df["Wavelength"].astype(str).str.replace(",", "."), errors="coerce"
                )
                df["Absorbance"] = pd.to_numeric(
                    df["Absorbance"].astype(str).str.replace(",", "."), errors="coerce"
                )
                return df.dropna(subset=["Wavelength"])
        except Exception:
            continue
    print(f"Error reading file {filename}: unknown format.")
    return pd.DataFrame(columns=["Wavelength", "Absorbance"])


def convert_absorbance_reflectance_km(data: pd.DataFrame, conversion_type: str) -> Tuple[pd.DataFrame, str, np.ndarray]:
    """
    Apply spectral conversion.

    Returns:
        Tuple of (df_out, y_label, y_values)
    """
    data = data.copy()
    if conversion_type == "none":
        return data, "Absorbance", data["Absorbance"].values

    if conversion_type == "absorbance_to_reflectance_km":
        R_inf = 10 ** (-data["Absorbance"].astype(float))
        R_inf = np.clip(R_inf, EPS, 1 - EPS)
        F_R = (1 - R_inf) ** 2 / (2 * R_inf)
        data["F(R)"] = F_R
        return data, "F(R) Kubelka-Munk", F_R

    # Reflectance modes
    R_raw = data["Absorbance"].astype(float).values
    if np.nanmax(R_raw) > 1.0 + 1e-6:
        R = R_raw / 100.0
    else:
        R = R_raw.copy()
    R_clipped = np.clip(R, EPS, 1 - EPS)
    F_R = (1 - R_clipped) ** 2 / (2 * R_clipped)
    data["Reflectance"] = R_clipped
    data["F(R)"] = F_R

    if conversion_type == "reflectance_to_fr":
        return data, "F(R) Kubelka-Munk", F_R
    if conversion_type == "reflectance_to_absorbance_km":
        data["Absorbance_KM"] = np.log10(1 + F_R)
        return data, "Absorbance (pseudo, from KM)", data["Absorbance_KM"].values
    if conversion_type == "reflectance_to_absorbance":
        with np.errstate(divide='ignore', invalid='ignore'):
            absorbance = -np.log10(R_clipped)
        data["Absorbance_converted"] = absorbance
        return data, "Absorbance (A = -log10 R)", absorbance

    return data, "Absorbance", data["Absorbance"].values


def plot_data(filenames: List[str], labels: List[str], conversion_type: str = "none",
              min_wl: Optional[float] = None, max_wl: Optional[float] = None,
              show_qy: bool = False, qy_inputs: Optional[List[List[Tuple]]] = None) -> None:
    """Plot DRS data with Wiley styling."""
    fig, ax1 = plt.subplots(figsize=(3.35, 2.5))

    # Secondary axis for QY
    ax2 = None
    if show_qy:
        ax2 = ax1.twinx()
        ax2.set_ylabel("Quantum Yield / AQE (%)", fontsize=8, color="red")
        ax2.tick_params(axis="y", colors="red", labelsize=6)
        ax2.set_ylim(0, 1.1)

    traces = []
    y_label = "Absorbance"

    for idx, (fn, label) in enumerate(zip(filenames, labels)):
        df = parse_csv_file(fn)
        if df.empty:
            continue

        if min_wl is not None and max_wl is not None:
            df = df[(df["Wavelength"] >= min_wl) & (df["Wavelength"] <= max_wl)]
            if df.empty:
                continue

        df_conv, y_label, y_vals = convert_absorbance_reflectance_km(df, conversion_type)
        x = df_conv["Wavelength"].values
        y_plot = np.asarray(y_vals)
        color = UNI_WIEN_COLORS[idx % len(UNI_WIEN_COLORS)]

        ax1.plot(x, y_plot, label=label, color=color, linewidth=2)
        traces.append((x, y_plot, label, color))

        # QY bars
        if ax2 and qy_inputs and idx < len(qy_inputs):
            q_list = qy_inputs[idx]
            for j, (q_val, wl) in enumerate(q_list):
                if wl is not None:
                    bar_width = 5
                    ax2.bar(wl, q_val, width=bar_width, color="red", alpha=0.7,
                           edgecolor='red', linewidth=0.5)

    # Full box styling with a.u. (y-ticks hidden)
    style_axes(ax1, "Wavelength (nm)", y_label, full_box=True)

    # Inline labels
    add_inline_labels(ax1, traces, x_pos="right")

    if ax2:
        ax2.legend(fontsize=6, loc="upper right")

    fig.tight_layout()
    show_figure(fig)


def save_converted_files(filenames: List[str], conversion_type: str, out_dir: str) -> List[str]:
    """Save converted data to CSV."""
    saved = []
    for fn in filenames:
        df = parse_csv_file(fn)
        if df.empty:
            continue
        df_conv, _, _ = convert_absorbance_reflectance_km(df, conversion_type)
        base = Path(fn).name
        name, _ = base.rsplit(".", 1)
        out_name = Path(out_dir) / f"{name}_converted.csv"
        df_conv.to_csv(out_name, index=False)
        saved.append(str(out_name))
    return saved


class ConverterGUI:
    """Tkinter GUI for DRS converter."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("UV-Vis / Reflectance Converter")
        root.geometry("950x600")

        self.files: List[str] = []
        self.labels: List[str] = []
        self.qy_inputs: List[List[Tuple]] = []
        self.out_dir = str(Path.cwd())

        # Top frame: file controls
        top = tk.Frame(root)
        top.pack(fill="x", padx=10, pady=6)
        tk.Button(top, text="Select Files", width=14, command=self.select_files).pack(side="left", padx=6)
        tk.Button(top, text="Remove Selected", width=14, command=self.remove_selected).pack(side="left", padx=6)
        tk.Button(top, text="Clear All", width=10, command=self.clear_all).pack(side="left", padx=6)
        tk.Button(top, text="Rename Selected", width=14, command=self.rename_selected).pack(side="left", padx=6)

        # Middle frame: listbox + options
        mid = tk.Frame(root)
        mid.pack(fill="both", expand=True, padx=10, pady=6)

        lb_frame = tk.Frame(mid)
        lb_frame.pack(side="left", fill="both", expand=True)
        tk.Label(lb_frame, text="Selected files:").pack(anchor="w")
        self.listbox = tk.Listbox(lb_frame, selectmode=tk.MULTIPLE)
        self.listbox.pack(fill="both", expand=True, padx=2, pady=2)

        opt_frame = tk.Frame(mid)
        opt_frame.pack(side="right", fill="y", padx=8)

        tk.Label(opt_frame, text="Conversion:").pack(anchor="w")
        self.conversion_var = tk.StringVar(value="none")
        options = [
            ("None", "none"),
            ("Reflectance → Absorbance (A = -log10 R)", "reflectance_to_absorbance"),
            ("Reflectance → Absorbance (KM pseudo)", "reflectance_to_absorbance_km"),
            ("Reflectance → F(R) Kubelka-Munk", "reflectance_to_fr"),
            ("Absorbance → F(R) (estimate)", "absorbance_to_reflectance_km"),
        ]
        for text, val in options:
            tk.Radiobutton(opt_frame, text=text, variable=self.conversion_var,
                          value=val, anchor="w", justify="left").pack(anchor="w")

        tk.Label(opt_frame, text="AQE / QY per sample:").pack(anchor="w", pady=(8, 0))
        self.qy_var = tk.IntVar(value=0)
        tk.Checkbutton(opt_frame, text="Show AQE", variable=self.qy_var).pack(anchor="w")
        tk.Button(opt_frame, text="Enter AQE per sample", command=self.enter_qy).pack(fill="x", pady=(4, 0))

        tk.Label(opt_frame, text="Export:").pack(anchor="w", pady=(10, 0))
        self.save_var = tk.IntVar(value=0)
        tk.Checkbutton(opt_frame, text="Save converted CSVs", variable=self.save_var).pack(anchor="w")
        tk.Button(opt_frame, text="Choose output folder", command=self.choose_output_dir).pack(fill="x", pady=(4, 0))
        self.out_dir_label = tk.Label(opt_frame, text=f"Out: {self.out_dir}", wraplength=180, justify="left")
        self.out_dir_label.pack(anchor="w")

        # Bottom frame: actions
        bottom = tk.Frame(root)
        bottom.pack(fill="x", padx=10, pady=8)
        tk.Button(bottom, text="Plot", width=12, command=self.action_plot).pack(side="left", padx=6)
        tk.Button(bottom, text="Save Converted", width=14, command=self.action_save_converted).pack(side="left", padx=6)
        tk.Button(bottom, text="Quit", width=10, command=root.quit).pack(side="right", padx=6)

    def select_files(self) -> None:
        fns = filedialog.askopenfilenames(filetypes=[("CSV Files", "*.csv *.txt"), ("All files", "*.*")])
        if not fns:
            return
        for fn in fns:
            if fn not in self.files:
                self.files.append(fn)
                default_name = Path(fn).name.rsplit(".", 1)[0]
                self.labels.append(default_name)
                self.qy_inputs.append([])
                self.listbox.insert("end", default_name)

    def remove_selected(self) -> None:
        sel = list(self.listbox.curselection())
        if not sel:
            return
        for i in reversed(sel):
            self.listbox.delete(i)
            del self.files[i], self.labels[i], self.qy_inputs[i]

    def clear_all(self) -> None:
        self.listbox.delete(0, "end")
        self.files = []
        self.labels = []
        self.qy_inputs = []

    def rename_selected(self) -> None:
        sel = list(self.listbox.curselection())
        if not sel:
            messagebox.showinfo("Rename", "No file selected.")
            return
        for i in sel:
            new_name = simpledialog.askstring("Rename Sample", f"New name for '{self.labels[i]}':",
                                            initialvalue=self.labels[i])
            if new_name:
                self.labels[i] = new_name
                self.listbox.delete(i)
                self.listbox.insert(i, new_name)

    def enter_qy(self) -> None:
        if not self.files:
            messagebox.showinfo("No files", "No files selected.")
            return
        for i, lbl in enumerate(self.labels):
            q_list = []
            while True:
                val = simpledialog.askstring("AQE / QY", f"Enter AQE for '{lbl}' in % (0-100) or leave blank to finish:",
                                           initialvalue="")
                if val is None or val.strip() == "":
                    break
                try:
                    v = float(val)
                    if not 0 <= v <= 100:
                        raise ValueError
                except ValueError:
                    messagebox.showwarning("Invalid", f"Invalid value '{val}', try again.")
                    continue
                wl = simpledialog.askfloat("Wavelength", f"Enter corresponding wavelength (nm) for AQE {v:.1f}%:",
                                          minvalue=0)
                q_list.append((v, wl))
            self.qy_inputs[i] = q_list

    def choose_output_dir(self) -> None:
        d = filedialog.askdirectory(initialdir=self.out_dir)
        if d:
            self.out_dir = d
            self.out_dir_label.config(text=f"Out: {self.out_dir}")

    def action_plot(self) -> None:
        if not self.files:
            messagebox.showinfo("No files", "No files selected.")
            return
        if messagebox.askyesno("Wavelength range", "Restrict wavelength range?"):
            min_w = simpledialog.askfloat("Min wavelength", "Minimum wavelength (nm):", minvalue=0)
            max_w = simpledialog.askfloat("Max wavelength", "Maximum wavelength (nm):", minvalue=min_w if min_w else 0)
        else:
            min_w = max_w = None

        conv = self.conversion_var.get()
        show_qy = bool(self.qy_var.get())

        plot_data(self.files, self.labels, conversion_type=conv, min_wl=min_w, max_wl=max_w,
                  show_qy=show_qy, qy_inputs=self.qy_inputs)

    def action_save_converted(self) -> None:
        if not self.files:
            messagebox.showinfo("No files", "No files selected.")
            return
        conv = self.conversion_var.get()
        saved = save_converted_files(self.files, conv, out_dir=self.out_dir)
        if saved:
            messagebox.showinfo("Saved", f"Saved {len(saved)} files:\n" + "\n".join(saved))
        else:
            messagebox.showinfo("Saved", "No files were saved.")


# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    apply_wiley_style(full_box=True)
    root = tk.Tk()
    app = ConverterGUI(root)
    root.mainloop()
