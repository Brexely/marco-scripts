import tkinter as tk
from tkinter import filedialog, messagebox
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from scipy.signal import savgol_filter
from scipy.stats import linregress


def read_uvvis_file(file_path):
    df = pd.read_csv(file_path, skiprows=33, delimiter=';', encoding='latin1')
    df = df[df.columns[:2]]
    df = df[df[df.columns[0]].str.match(r'^\d')]
    df.columns = ['Wavelength_nm', 'Absorbance_percent']
    df['Wavelength_nm'] = df['Wavelength_nm'].str.replace(',', '.').astype(float)
    df['Absorbance_percent'] = df['Absorbance_percent'].str.replace(',', '.').astype(float)
    df['Energy_eV'] = 1239.7 / df['Wavelength_nm']
    df['Absorbance'] = -np.log10(df['Absorbance_percent'] / 100)
    df = df.sort_values(by='Energy_eV').reset_index(drop=True)
    return df


def tauc_transform(df, transition_type):
    n = 2 if transition_type == "direct" else 0.5
    tauc = (df['Absorbance'] * df['Energy_eV']) ** n
    return tauc


def calculate_bandgap(df, tauc_y, fit_range=None):
    x = df['Energy_eV'].to_numpy()
    y = tauc_y.to_numpy()
    y_smooth = savgol_filter(y, 51, 3)

    if fit_range is None:
        dy = np.diff(y_smooth)
        dx = np.diff(x)
        derivative = dy / dx
        try:
            max_index = np.argmax(savgol_filter(derivative, 101, 3))
            fit_range = (max_index - 10, max_index + 10)
        except Exception:
            return None, x, y, [], []

    try:
        start, end = fit_range
        x_linear = x[start:end]
        y_linear = y_smooth[start:end]
        a, b, *_ = linregress(x_linear, y_linear)
        bandgap = -b / a
        fit_x = np.linspace(bandgap, x[end], 100)
        fit_y = a * fit_x + b
        return bandgap, x, y, fit_x, fit_y
    except Exception:
        return None, x, y, [], []


def get_tauc_label(transition_type):
    return "(αhv)²" if transition_type == "direct" else "(αhv)½"


def plot_tauc(x, y, fit_x, fit_y, bandgap, ax, transition_type):
    ax.clear()
    ax.set_xlabel("Photon energy (eV)")
    ax.set_ylabel(get_tauc_label(transition_type))
    ax.set_title(f"Band gap ≈ {bandgap:.2f} eV" if bandgap else "Fit failed")
    ax.plot(x, y, label='Tauc')
    if bandgap:
        ax.plot(fit_x, fit_y, 'r--', label='Linear Fit')
        ax.axvline(bandgap, color='k', linestyle=':', label=f'Band gap: {bandgap:.2f} eV')
    ax.legend()


class TaucApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Tauc Plot Band Gap Estimator")
        self.geometry("1000x650")

        self.df = None
        self.fig, self.ax = plt.subplots(figsize=(7, 4.5))
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=1)

        self.controls = tk.Frame(self)
        self.controls.pack(side=tk.BOTTOM, fill=tk.X)

        self.load_btn = tk.Button(self.controls, text="Load CSV", command=self.load_file)
        self.load_btn.pack(side=tk.LEFT)

        self.transition_var = tk.StringVar(value="direct")
        tk.Radiobutton(self.controls, text="Direct", variable=self.transition_var, value="direct").pack(side=tk.LEFT)
        tk.Radiobutton(self.controls, text="Indirect", variable=self.transition_var, value="indirect").pack(side=tk.LEFT)

        self.plot_btn = tk.Button(self.controls, text="Plot Tauc", command=self.plot_bandgap)
        self.plot_btn.pack(side=tk.LEFT)

        self.export_btn = tk.Button(self.controls, text="Export Tauc CSV", command=self.export_csv)
        self.export_btn.pack(side=tk.LEFT)

        self.save_img_btn = tk.Button(self.controls, text="Save Image", command=self.save_plot_image)
        self.save_img_btn.pack(side=tk.LEFT)

        # Manual eV input
        self.range_frame = tk.Frame(self.controls)
        self.range_frame.pack(side=tk.LEFT, padx=10)

        tk.Label(self.range_frame, text="Start (eV):").pack(side=tk.LEFT)
        self.start_ev = tk.Entry(self.range_frame, width=6)
        self.start_ev.insert(0, "1.9")
        self.start_ev.pack(side=tk.LEFT)

        tk.Label(self.range_frame, text="End (eV):").pack(side=tk.LEFT)
        self.end_ev = tk.Entry(self.range_frame, width=6)
        self.end_ev.insert(0, "2.3")
        self.end_ev.pack(side=tk.LEFT)

        self.retry_btn = tk.Button(self.range_frame, text="Retry Fit", command=self.retry_fit_ev)
        self.retry_btn.pack(side=tk.LEFT, padx=5)

    def load_file(self):
        file_path = filedialog.askopenfilename(filetypes=[("CSV files", "*.csv")])
        if file_path:
            try:
                self.df = read_uvvis_file(file_path)
                messagebox.showinfo("Success", "File loaded successfully.")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load file:\n{e}")

    def plot_bandgap(self):
        if self.df is None:
            messagebox.showwarning("No Data", "Please load a CSV file first.")
            return
        ttype = self.transition_var.get()
        tauc_y = tauc_transform(self.df, ttype)
        self.df[f'Tauc_{ttype}'] = tauc_y
        bandgap, x, y, fit_x, fit_y = calculate_bandgap(self.df, tauc_y)
        plot_tauc(x, y, fit_x, fit_y, bandgap, self.ax, ttype)
        self.canvas.draw()

    def retry_fit_ev(self):
        if self.df is None:
            messagebox.showwarning("No Data", "Please load a CSV file first.")
            return

        try:
            start_ev = float(self.start_ev.get())
            end_ev = float(self.end_ev.get())
        except ValueError:
            messagebox.showerror("Input Error", "Please enter valid numeric values for start and end photon energy.")
            return

        if end_ev <= start_ev:
            messagebox.showwarning("Invalid Range", "End energy must be greater than start energy.")
            return

        energy = self.df['Energy_eV'].to_numpy()
        start_idx = np.searchsorted(energy, start_ev)
        end_idx = np.searchsorted(energy, end_ev)

        if end_idx - start_idx < 5:
            messagebox.showwarning("Range too narrow", "Please select a wider energy range.")
            return

        ttype = self.transition_var.get()
        tauc_y = self.df[f'Tauc_{ttype}'] if f'Tauc_{ttype}' in self.df else tauc_transform(self.df, ttype)
        self.df[f'Tauc_{ttype}'] = tauc_y

        bandgap, x, y, fit_x, fit_y = calculate_bandgap(self.df, tauc_y, (start_idx, end_idx))
        plot_tauc(x, y, fit_x, fit_y, bandgap, self.ax, ttype)
        self.canvas.draw()

    def export_csv(self):
        if self.df is None:
            messagebox.showwarning("No Data", "Load data before exporting.")
            return
        file_path = filedialog.asksaveasfilename(defaultextension=".csv")
        if file_path:
            try:
                self.df.to_csv(file_path, index=False)
                messagebox.showinfo("Exported", "Tauc data exported successfully.")
            except Exception as e:
                messagebox.showerror("Export failed", str(e))

    def save_plot_image(self):
        if self.df is None:
            messagebox.showwarning("No Plot", "Please plot the data first.")
            return
        file_path = filedialog.asksaveasfilename(defaultextension=".png",
                                                 filetypes=[("PNG Image", "*.png"), ("All Files", "*.*")])
        if file_path:
            try:
                self.fig.savefig(file_path, dpi=300, bbox_inches='tight')
                messagebox.showinfo("Saved", f"Plot saved to:\n{file_path}")
            except Exception as e:
                messagebox.showerror("Save Failed", str(e))


if __name__ == "__main__":
    app = TaucApp()
    app.mainloop()
