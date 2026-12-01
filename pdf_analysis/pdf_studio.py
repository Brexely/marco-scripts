import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
import tkinter as tk
from tkinter import filedialog, Button, Label, Checkbutton, IntVar, Scale, HORIZONTAL, Frame, Entry, DoubleVar, colorchooser
import numpy as np
import os

class PDFStudio:
    def __init__(self, master):
        self.master = master
        master.title("Atomic PDF Studio - Difference Amplification")
        master.geometry("1300x950")
        master.configure(bg="#f4f4f9")

        # --- Data State ---
        self.data = {"pris": None, "doped": None, "pom": None}
        self.names = {"pris": tk.StringVar(value="Pristine"), 
                      "doped": tk.StringVar(value="Doped"), 
                      "pom": tk.StringVar(value="POM Model")}
        
        # --- Styling & Manipulation Vars ---
        self.colors = {"pris": "#1f77b4", "doped": "#ff7f0e", "diff": "#2ca02c"}
        self.line_width = DoubleVar(value=1.5)
        self.show_diff = IntVar(value=1)
        self.normalize = IntVar(value=1)
        self.scale_var = DoubleVar(value=1.0)
        self.rmax_var = DoubleVar(value=30.0)
        self.amp_var = DoubleVar(value=1.0)  # New Amp Variable

        self._setup_ui()

    def _setup_ui(self):
        sidebar = Frame(self.master, width=300, bg="#ffffff", relief=tk.RIDGE, borderwidth=1)
        sidebar.pack(side=tk.LEFT, fill=tk.Y, padx=10, pady=10)

        Label(sidebar, text="1. Data Loading", font=('Arial', 10, 'bold'), bg="white").pack(pady=(10, 5))
        for key, label in [("pris", "Pristine"), ("doped", "Doped"), ("pom", "POM")]:
            f = Frame(sidebar, bg="white")
            f.pack(fill=tk.X, padx=10, pady=2)
            Button(f, text=f"Load {label}", command=lambda k=key: self.load_file(k), width=12).pack(side=tk.LEFT)
            Entry(f, textvariable=self.names[key], width=15).pack(side=tk.RIGHT)

        Label(sidebar, text="2. Live Manipulation", font=('Arial', 10, 'bold'), bg="white").pack(pady=(20, 5))
        
        # R-Max
        Label(sidebar, text="Max r Range (Å):", bg="white").pack()
        Scale(sidebar, from_=2.0, to=30.0, resolution=0.1, orient=HORIZONTAL, 
              variable=self.rmax_var, command=lambda x: self.update_plot(), bg="white", length=220).pack()
        
        # Subtraction Scale
        Label(sidebar, text="Pristine Scale Factor:", bg="white").pack(pady=(10, 0))
        Scale(sidebar, from_=0.0, to=5.0, resolution=0.001, orient=HORIZONTAL, 
              variable=self.scale_var, command=lambda x: self.update_plot(), bg="white", length=220).pack()

        # --- NEW: Difference Amplification ---
        Label(sidebar, text="Difference Amp (Gain):", font=('Arial', 9, 'bold'), bg="white", fg="#d32f2f").pack(pady=(15, 0))
        Scale(sidebar, from_=1.0, to=50.0, resolution=0.5, orient=HORIZONTAL, 
              variable=self.amp_var, command=lambda x: self.update_plot(), bg="white", length=220, fg="#d32f2f").pack()

        Label(sidebar, text="3. Visual Editing", font=('Arial', 10, 'bold'), bg="white").pack(pady=(20, 5))
        btn_f = Frame(sidebar, bg="white")
        btn_f.pack()
        Button(btn_f, text="Pristine Color", command=lambda: self.pick_color("pris")).grid(row=0, column=0, pady=2, padx=2)
        Button(btn_f, text="Doped Color", command=lambda: self.pick_color("doped")).grid(row=0, column=1, pady=2, padx=2)
        
        Label(sidebar, text="Line Weight:", bg="white").pack(pady=(10, 0))
        Scale(sidebar, from_=0.1, to=5.0, resolution=0.1, orient=HORIZONTAL, 
              variable=self.line_width, command=lambda x: self.update_plot(), bg="white", length=200).pack()

        Checkbutton(sidebar, text="Show Difference Plot", variable=self.show_diff, command=self.update_plot, bg="white").pack(anchor=tk.W, padx=20)
        Checkbutton(sidebar, text="Normalize Intensity", variable=self.normalize, command=self.update_plot, bg="white").pack(anchor=tk.W, padx=20)

        self.status = Label(sidebar, text="Ready", bg="white", fg="blue", wraplength=250, font=('Arial', 9))
        self.status.pack(pady=20)

        # --- Main Plot ---
        self.plot_frame = Frame(self.master, bg="white")
        self.plot_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10, pady=10)

        self.fig, self.axs = plt.subplots(2, 1, figsize=(3.1, 3.1), sharex=True, gridspec_kw={'height_ratios': [2, 1]})
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.plot_frame)

    def load_file(self, target):
        path = filedialog.askopenfilename()
        if not path: return
        x_vals, y_vals = [], []
        try:
            with open(path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 2: continue
                    try:
                        x_vals.append(float(parts[0]))
                        y_vals.append(float(parts[1]))
                    except ValueError: continue
            
            if len(x_vals) == 0: raise ValueError("No numeric data found.")
            self.data[target] = (np.array(x_vals), np.array(y_vals))
            self.status.config(text=f"Success: {os.path.basename(path)}", fg="green")
            self.update_plot()
        except Exception as e:
            self.status.config(text=f"Error: {str(e)}", fg="red")

    def pick_color(self, target):
        color = colorchooser.askcolor()[1]
        if color:
            self.colors[target] = color
            self.update_plot()

    def update_plot(self, *args):
        if self.data["pris"] is None or self.data["doped"] is None:
            return

        for ax in self.axs: ax.clear()
        
        r_max = self.rmax_var.get()
        scale = self.scale_var.get()
        lw = self.line_width.get()
        amp = self.amp_var.get()
        
        x_p, y_p = self.data["pris"]
        x_d, y_d = self.data["doped"]
        
        # Norm logic
        y_p_n = y_p / np.max(np.abs(y_p)) if self.normalize.get() else y_p
        y_d_n = y_d / np.max(np.abs(y_d)) if self.normalize.get() else y_d
        
        # Math
        y_d_interp = np.interp(x_p, x_d, y_d_n)
        y_p_scaled = y_p_n * scale
        diff = (y_d_interp - y_p_scaled) * amp # AMP APPLIED HERE

        # Plot 1: Overlay
        self.axs[0].plot(x_p, y_p_scaled, label=self.names["pris"].get(), color=self.colors["pris"], lw=lw)
        self.axs[0].plot(x_p, y_d_interp, label=self.names["doped"].get(), color=self.colors["doped"], lw=lw)
        self.axs[0].set_ylabel("$G(r)$")
        self.axs[0].legend(loc='upper right', framealpha=0.8)
        self.axs[0].set_title(f"PDF Comparison (Scaling: {scale:.3f})", fontweight='bold')

        # Plot 2: Difference
        if self.show_diff.get():
            self.axs[1].set_visible(True)
            diff_label = "Difference (D-P)" if amp == 1 else f"Difference (x{amp:.1f})"
            self.axs[1].plot(x_p, diff, color=self.colors["diff"], lw=lw, label=diff_label)
            
            if self.data["pom"] is not None:
                x_m, y_m = self.data["pom"]
                y_m_n = y_m / np.max(np.abs(y_m)) if self.normalize.get() else y_m
                self.axs[1].plot(x_m, y_m_n, color='black', ls='--', lw=1, label=self.names["pom"].get())
            
            self.axs[1].axhline(0, color='black', lw=0.8, alpha=0.4)
            self.axs[1].set_ylabel(rf"$\Delta G(r)$ (x{amp:.0f})")
            self.axs[1].legend(loc='upper right')
        else:
            self.axs[1].set_visible(False)

        for ax in self.axs:
            ax.set_xlim(0, r_max)
            ax.grid(True, linestyle=':', alpha=0.6)
        
        self.axs[1].set_xlabel(r"$r$ ($\AA$)")
        self.canvas.draw()

if __name__ == "__main__":
    root = tk.Tk()
    app = PDFStudio(root)
    root.mainloop()