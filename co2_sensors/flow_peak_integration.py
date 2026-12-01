import tkinter as tk
from tkinter import filedialog, simpledialog, messagebox
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import itertools
from scipy.signal import find_peaks

# --- FIX FOR NUMPY 2.0 COMPATIBILITY ---
if not hasattr(np, 'trapezoid'):
    np.trapezoid = np.trapz
# ---------------------------------------

class PeakBoundaryEditor:
    def __init__(self, df, ax, color, label):
        self.df = df
        self.ax = ax
        self.color = color
        self.label = label
        self.peaks = []
        self.boundaries = []
        self.peak_info = []
        self.current_peak = 0
        self.fig = ax.figure
        self.cid_click = None
        self.cid_key = None
        
        self.x = self.df["Time_h"].values
        self.y = self.df["Ch3_umol_per_h"].values
        
    def find_nearest_peak(self, x_click):
        if not len(self.peaks): return -1
        peak_times = self.x[self.peaks]
        distances = np.abs(peak_times - x_click)
        return np.argmin(distances)
    
    def on_click(self, event):
        if event.inaxes != self.ax: return
        nearest_peak_idx = self.find_nearest_peak(event.xdata)
        if nearest_peak_idx != -1:
            self.current_peak = nearest_peak_idx
            self.plot_current_peak()
    
    def find_initial_peaks(self):
        height_threshold = np.percentile(self.y, 60) if len(self.y) > 0 else 0
        min_distance = max(2, len(self.y) // 50)
        self.peaks, _ = find_peaks(self.y, height=height_threshold, distance=min_distance, prominence=np.std(self.y) * 0.15)
        
        self.boundaries = []
        for peak_idx in self.peaks:
            search = min(20, len(self.y) // 10)
            l_idx = max(0, peak_idx - search + np.argmin(self.y[max(0, peak_idx-search):peak_idx])) if peak_idx > 0 else 0
            r_idx = peak_idx + np.argmin(self.y[peak_idx:min(len(self.y), peak_idx+search)])
            self.boundaries.append((l_idx, peak_idx, r_idx))
        return len(self.peaks)
    
    def calculate_sloping_baseline(self, x_seg, y_seg):
        """Calculates a linear interpolation between endpoints to prevent over-correction."""
        if len(y_seg) < 2: return np.full_like(y_seg, y_seg[0])
        slope = (y_seg[-1] - y_seg[0]) / (x_seg[-1] - x_seg[0])
        return y_seg[0] + slope * (x_seg - x_seg[0])
    
    def integrate_peak(self, left_idx, peak_idx, right_idx):
        peak_x = self.x[left_idx:right_idx+1]
        peak_y = self.y[left_idx:right_idx+1]
        baseline = self.calculate_sloping_baseline(peak_x, peak_y)
        corrected_y = np.maximum(peak_y - baseline, 0)
        peak_auc = np.trapezoid(corrected_y, peak_x)
        return peak_auc, baseline, peak_x, peak_y
    
    def plot_current_peak(self):
        self.ax.clear()
        self.ax.plot(self.x, self.y, marker='o', markersize=2, color=self.color, alpha=0.4, label=self.label)
        
        # Plot already accepted peaks
        for i, info in enumerate(self.peak_info):
            l, p, r = info['boundaries']
            bx = self.x[l:r+1]
            self.ax.fill_between(bx, self.y[l:r+1], info['baseline_array'], alpha=0.3, color='green')
            self.ax.annotate(f"{info['integration']:.2f}", (self.x[p], self.y[p]), fontsize=8)

        # Plot current editing peak
        if self.current_peak < len(self.boundaries):
            l, p, r = self.boundaries[self.current_peak]
            auc, base_arr, px, py = self.integrate_peak(l, p, r)
            self.ax.fill_between(px, py, base_arr, alpha=0.5, color='red')
            self.ax.axvline(self.x[l], color='blue', ls='--')
            self.ax.axvline(self.x[r], color='purple', ls='--')
            self.ax.set_title(f"Peak {self.current_peak+1}: {auc:.3f} µmol")

        self.ax.set_ylabel("H$_2$ (µmol h$^{-1}$)")
        self.ax.grid(True, alpha=0.2)
        self.fig.canvas.draw()
    
    def on_key_press(self, event):
        if not len(self.peaks): return
        l, p, r = self.boundaries[self.current_peak]
        if event.key == 'left': l = max(0, l-1)
        elif event.key == 'right': l = min(p-1, l+1)
        elif event.key == 'up': r = min(len(self.x)-1, r+1)
        elif event.key == 'down': r = max(p+1, r-1)
        elif event.key == 'enter':
            auc, base_arr, _, _ = self.integrate_peak(l, p, r)
            self.peak_info.append({'boundaries':(l,p,r), 'integration':auc, 'baseline_array':base_arr, 'time':self.x[p]})
        elif event.key == 'n': self.current_peak = min(self.current_peak + 1, len(self.peaks) - 1)
        elif event.key == 'p': self.current_peak = max(self.current_peak - 1, 0)
        elif event.key == 'escape': plt.close()
        
        self.boundaries[self.current_peak] = (l, p, r)
        self.plot_current_peak()

    def start_editing(self):
        self.find_initial_peaks()
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key_press)
        self.plot_current_peak()
        return self.peak_info

def process_file(file_path, skip_min, flow_rate):
    df = pd.read_csv(file_path, sep="\t", skiprows=8, header=None, engine="python",
                     names=["Date", "Time", "C1", "S1", "C2", "S2", "Ch3_ppm", "S3", "C4", "S4"])
    df = df[pd.to_numeric(df["Ch3_ppm"], errors="coerce").notnull()].copy()
    df["Ch3_ppm"] = df["Ch3_ppm"].astype(float)
    df["Timestamp"] = pd.to_datetime(df["Date"] + " " + df["Time"])
    df["Time_h"] = (df["Timestamp"] - df["Timestamp"].iloc[0]).dt.total_seconds() / 3600
    df = df[df["Time_h"] >= (skip_min/60)].reset_index(drop=True)
    df["Ch3_umol_per_h"] = (df["Ch3_ppm"] * flow_rate) / 407.5
    df.attrs["total_auc"] = np.trapezoid(df["Ch3_umol_per_h"], df["Time_h"])
    return df

def run():
    file_paths = filedialog.askopenfilenames()
    if not file_paths: return
    flow = simpledialog.askfloat("Flow", "Flow rate (mL/min):", initialvalue=30.0)
    skip = simpledialog.askfloat("Skip", "Minutes to skip:", initialvalue=40.0)
    
    for fp in file_paths:
        df = process_file(fp, skip, flow)
        fig, ax = plt.subplots(figsize=(10, 6))
        editor = PeakBoundaryEditor(df, ax, 'blue', fp.split('/')[-1])
        results = editor.start_editing()
        plt.show()
        
        print(f"\nResults for {fp.split('/')[-1]}:")
        print(f"Total AUC: {df.attrs['total_auc']:.2f} µmol")
        for i, r in enumerate(results):
            print(f"  Peak {i+1}: {r['integration']:.2f} µmol at {r['time']:.2f}h")

if __name__ == "__main__":
    root = tk.Tk(); root.withdraw()
    run()