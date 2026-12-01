import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import tkinter as tk
from tkinter import filedialog, Button, Label, Checkbutton, IntVar, Scale, HORIZONTAL, Frame, Entry, DoubleVar
import numpy as np
import os

class PDFPlotter:
    def __init__(self, master):
        self.master = master
        master.title("dPDF Subtraction Tool")

        self.sample_data = None
        self.ref_data = None
        self.pom_data = None
        
        # Track filenames for the legend
        self.filenames = {"sample": "Sample", "ref": "Reference", "pom": "POM"}
        
        # Customizable Colors
        self.colors = {
            "sample": "#1f77b4",  # Muted Blue
            "ref": "#ff7f0e",     # Safety Orange
            "diff": "#d62728",    # Brick Red
            "pom": "#2ca02c"      # Cooked Asparagus Green
        }

        self.scale_var = DoubleVar(value=1.0)
        self.normalize = IntVar(value=1)
        self.amp_factor = 1.0

        # --- UI LAYOUT ---
        controls_frame = Frame(master)
        controls_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=5)

        # 1. File Loading
        load_frame = Frame(controls_frame)
        load_frame.pack(side=tk.LEFT, padx=10)
        Label(load_frame, text="1. Data Loading", font=('Arial', 10, 'bold')).pack()
        Button(load_frame, text="Load Sample", command=lambda: self.load_file("sample"), width=18, fg=self.colors["sample"]).pack(pady=2)
        Button(load_frame, text="Load Reference", command=lambda: self.load_file("ref"), width=18, fg=self.colors["ref"]).pack(pady=2)
        Button(load_frame, text="Load POM", command=lambda: self.load_file("pom"), width=18, fg=self.colors["pom"]).pack(pady=2)

        # 2. Scaling Section
        scale_frame = Frame(controls_frame)
        scale_frame.pack(side=tk.LEFT, padx=20)
        Label(scale_frame, text="2. Subtraction Scaling", font=('Arial', 10, 'bold')).pack()
        self.scale_slider = Scale(scale_frame, from_=0.0, to=2.0, resolution=0.001, 
                                  orient=HORIZONTAL, variable=self.scale_var, 
                                  command=self.on_scale_move, length=200)
        self.scale_slider.pack()

        entry_frame = Frame(scale_frame)
        entry_frame.pack()
        Label(entry_frame, text="Scale Value:").pack(side=tk.LEFT)
        self.scale_entry = Entry(entry_frame, width=10)
        self.scale_entry.insert(0, "1.0")
        self.scale_entry.pack(side=tk.LEFT, padx=5)
        self.scale_entry.bind("<Return>", self.on_entry_confirm)

        # 3. View Options Section
        view_frame = Frame(controls_frame)
        view_frame.pack(side=tk.LEFT, padx=10)
        Label(view_frame, text="3. View Options", font=('Arial', 10, 'bold')).pack()
        Checkbutton(view_frame, text="Normalize PDFs", variable=self.normalize, command=self.update_plot).pack()
        Label(view_frame, text="Diff Amp:").pack()
        self.amp_slider = Scale(view_frame, from_=1, to=50, orient=HORIZONTAL, command=self.change_amp)
        self.amp_slider.set(1)
        self.amp_slider.pack()

        # Plot Area
        plot_frame = Frame(master)
        plot_frame.pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Enable the standard matplotlib figure options
        plt.rcParams['toolbar'] = 'toolbar2'
        self.fig, self.ax = plt.subplots(figsize=(9, 6), constrained_layout=True)
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.toolbar = NavigationToolbar2Tk(self.canvas, plot_frame)
        self.toolbar.update()

        # Bottom Buttons
        btn_frame = Frame(master)
        btn_frame.pack(side=tk.BOTTOM, pady=10)
        Button(btn_frame, text="Overlay Diff + POM", command=self.plot_diff_pom, bg="#e1f5fe", font=('Arial', 9, 'bold')).pack(side="left", padx=10)
        Button(btn_frame, text="Save Difference (.gr)", command=self.save_difference, bg="#eeeeee").pack(side="left", padx=5)

        self.status = Label(master, text="Ready", bd=1, relief=tk.SUNKEN, anchor=tk.W)
        self.status.pack(side=tk.BOTTOM, fill=tk.X)

    # ----------------------------
    # DATA LOADING & LOGIC
    # ----------------------------
    def load_file(self, data_type):
        path = filedialog.askopenfilename()
        if path:
            fname = os.path.basename(path)
            self.filenames[data_type] = fname
            data = self.load_xy(path)
            
            if data_type == "sample": self.sample_data = data
            elif data_type == "ref": self.ref_data = data
            elif data_type == "pom": self.pom_data = data
            
            self.status.config(text=f"Loaded {fname}")
            self.update_plot()

    def load_xy(self, file):
        x, y = [], []
        with open(file, 'r') as f:
            for line in f:
                if line.startswith(("#", "=", "[")) or not line.strip():
                    continue
                parts = line.split()
                try:
                    xv, yv = float(parts[0]), float(parts[1])
                    if xv <= 10: # Standard PDF range limit
                        x.append(xv)
                        y.append(yv)
                except: continue
        return np.array(x), np.array(y)

    def get_processed_data(self):
        x_s, y_s = self.sample_data
        x_r, y_r = self.ref_data
        
        # Local copies so we don't overwrite original data
        y_s_proc = y_s.copy()
        y_r_proc = y_r.copy()

        if self.normalize.get():
            y_s_proc /= np.max(np.abs(y_s_proc))
            y_r_proc /= np.max(np.abs(y_r_proc))

        y_r_interp = np.interp(x_s, x_r, y_r_proc)
        y_diff = (y_s_proc - self.scale_var.get() * y_r_interp)
        return x_s, y_s_proc, y_r_interp, y_diff

    # ----------------------------
    # PLOTTING
    # ----------------------------
    def update_plot(self):
        if self.sample_data is None or self.ref_data is None:
            return

        self.ax.clear()
        x_s, y_s, y_r_int, y_diff = self.get_processed_data()
        scale_val = self.scale_var.get()

        # Main Plots
        self.ax.plot(x_s, y_s, label=self.filenames["sample"], color=self.colors["sample"], alpha=0.6)
        self.ax.plot(x_s, scale_val * y_r_int, label=f"Ref: {self.filenames['ref']} (x{scale_val:.3f})", color=self.colors["ref"])
        self.ax.plot(x_s, y_diff * self.amp_factor, label=f"Diff (x{self.amp_factor:.0f})", color=self.colors["diff"], linewidth=1.5)

        self.style_plot("Sample vs Subtraction")
        self.canvas.draw()

    def plot_diff_pom(self):
        if any(v is None for v in [self.sample_data, self.ref_data, self.pom_data]):
            self.status.config(text="Error: Load Sample, Ref, and POM first!")
            return
        
        self.ax.clear()
        x_s, _, _, y_diff = self.get_processed_data()
        x_p, y_p = self.pom_data
        
        y_p_proc = y_p.copy()
        if self.normalize.get():
            y_p_proc /= np.max(np.abs(y_p_proc))
        
        y_p_interp = np.interp(x_s, x_p, y_p_proc)

        self.ax.plot(x_s, y_diff * self.amp_factor, label="Difference (scaled)", color=self.colors["diff"])
        self.ax.plot(x_s, y_p_interp, label=f"POM: {self.filenames['pom']}", color=self.colors["pom"], linestyle="--")
        
        self.style_plot("Difference vs POM Model")
        self.canvas.draw()

    def style_plot(self, title):
        self.ax.axhline(0, color="black", linestyle="-", linewidth=0.5, alpha=0.3)
        self.ax.set_title(title)
        self.ax.set_xlabel("r (Å)")
        self.ax.set_ylabel("G(r)")
        self.ax.legend(loc='upper right', fontsize='small', framealpha=0.5)
        self.ax.grid(True, linestyle=':', alpha=0.6)

    # ----------------------------
    # EVENT HANDLERS
    # ----------------------------
    def on_scale_move(self, val):
        self.scale_entry.delete(0, tk.END)
        self.scale_entry.insert(0, f"{float(val):.4f}")
        self.update_plot()

    def on_entry_confirm(self, event):
        try:
            val = float(self.scale_entry.get())
            self.scale_var.set(val)
            self.update_plot()
        except ValueError:
            self.status.config(text="Invalid scale number")

    def change_amp(self, val):
        self.amp_factor = float(val)
        self.update_plot()

    def save_difference(self):
        if self.sample_data is None or self.ref_data is None: return
        x_s, _, _, y_diff = self.get_processed_data()
        
        f = filedialog.asksaveasfilename(defaultextension=".gr", initialfile="difference.gr")
        if f:
            with open(f, 'w') as file:
                file.write(f"# Original Sample: {self.filenames['sample']}\n")
                file.write(f"# Reference: {self.filenames['ref']} | Scale: {self.scale_var.get():.4f}\n")
                for x, y in zip(x_s, y_diff):
                    file.write(f"{x:.6f}   {y:.6f}\n")
            self.status.config(text=f"Saved: {os.path.basename(f)}")

if __name__ == "__main__":
    root = tk.Tk()
    app = PDFPlotter(root)
    root.mainloop()