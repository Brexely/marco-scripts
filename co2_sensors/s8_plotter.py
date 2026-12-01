import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.widgets import SpanSelector
import tkinter as tk
from tkinter import filedialog, messagebox, colorchooser
import tkinter.simpledialog
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.linalg import solveh_banded, LinAlgError

# np.trapz was renamed to np.trapezoid in newer NumPy; support both.
_trapz = np.trapezoid

UNIWIEN_COLORS = [
    "#002147", "#005F83", "#4E7AB1", "#8FB339",
    "#FFCC00", "#6D6E70", "#FF9D00", "#D71920",
]
MM_TO_IN = 1 / 25.4
SINGLE_W_MM, DOUBLE_W_MM, DEFAULT_H_MM = 85, 170, 65

# Column to actually plot as CO2 ppm. Preference order handled in _load():
#   1. "co2_ppm_corrected" (explicitly corrected files)
#   2. "raw_uint16"        (the S88 already outputs true ppm here — no rescale needed)
#   3. "co2_ppm"           (legacy fallback only, mis-scaled with old 65535->5000 defaults)
PPM_COL = "co2_ppm_plot"


def _second_diff_banded(L, lam):
    """lam * D D^T (second-difference penalty) in upper banded form for solveh_banded."""
    ab = np.zeros((3, L))
    ab[2] = 6.0
    ab[2, [0, -1]] = 1.0
    ab[2, [1, -2]] = 5.0
    ab[1, 1:] = -4.0
    ab[1, [1, -1]] = -2.0
    ab[0, 2:] = 1.0
    return lam * ab


def _als_step(ab_penalty, w, y):
    """Solve (W + lam D D^T) z = W y. Pentadiagonal, so O(n) with a banded solver."""
    ab = ab_penalty.copy()
    ab[2] += w
    try:
        return solveh_banded(ab, w * y, check_finite=False)
    except LinAlgError:          # not positive definite (e.g. all weights zero)
        L = len(y)
        D = sparse.diags([1, -2, 1], [0, -1, -2], shape=(L, L - 2))
        lam_DDt = ab_penalty[0, 2] * D.dot(D.T) if L > 2 else 0
        return spsolve((sparse.diags(w, 0) + lam_DDt).tocsc(), w * y)


# ── baseline correction ──────────────────────────────────────────────────
def als_baseline(y, lam=1e5, p=0.01, niter=10):
    """
    Asymmetric Least Squares baseline (Eilers & Boelens, 2005).
    Tracks slow drift across the whole trace -- can over-correct broad,
    real features (e.g. a slow decay tail) if it mistakes them for
    background drift.
    """
    y = np.asarray(y, dtype=float)
    L = len(y)
    if L < 4:
        return y.copy()
    pen = _second_diff_banded(L, lam)
    w = np.ones(L)
    z = y.copy()
    for _ in range(niter):
        z = _als_step(pen, w, y)
        w = p * (y > z) + (1 - p) * (y < z)
    return z


def flat_baseline_value(y, percentile=5.0):
    """
    Single constant background level, estimated as a low percentile of
    the signal (default: 5th percentile -- close to the minimum but
    robust to a few anomalously low noise points). Doesn't track drift;
    just shifts the whole trace down by one number. Use this when ALS
    over-corrects.
    """
    y = np.asarray(y, dtype=float)
    return float(np.percentile(y, percentile))


def apply_wiley_style(ax, xlabel="Time (min)", ylabel="CO2 (ppm)"):
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.5)
    ax.tick_params(
        axis="both", which="both",
        top=False, right=False,
        width=0.5, length=3,
        labelsize=7,
    )
    ax.set_xlabel(xlabel, fontsize=8, fontfamily="Arial")
    ax.set_ylabel(ylabel, fontsize=8, fontfamily="Arial")
    ax.grid(False)


def save_figure(fig, parent):
    num = tkinter.simpledialog.askstring("Figure number", "Enter figure number:", parent=parent)
    if not num:
        return
    double = messagebox.askyesno("Column width", "Double-column width?\n(No = single 85 mm)", parent=parent)
    w_mm = DOUBLE_W_MM if double else SINGLE_W_MM
    draft = messagebox.askyesno("Quality", "Draft quality 300 DPI?\n(No = final 600 DPI)", parent=parent)
    dpi = 300 if draft else 600
    out_dir = filedialog.askdirectory(title="Select output folder", parent=parent)
    if not out_dir:
        return
    fig.set_size_inches(w_mm * MM_TO_IN, DEFAULT_H_MM * MM_TO_IN)
    base = os.path.join(out_dir, f"Figure{num}")
    fig.savefig(base + ".pdf", dpi=dpi, bbox_inches="tight")
    fig.savefig(base + ".tiff", dpi=dpi, bbox_inches="tight", compression="tiff_lzw")
    messagebox.showinfo("Saved", f"Saved Figure{num}.pdf/.tiff\nin {out_dir}", parent=parent)


class PlotterS8(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("CO2 Plotter S8 — baseline + integration")
        self.resizable(True, True)
        self.files = []
        self._span_selector = None
        self._build_ui()

    def _build_ui(self):
        ctrl = tk.Frame(self, padx=8, pady=8)
        ctrl.pack(side=tk.LEFT, fill=tk.Y)

        tk.Label(ctrl, text="Files", font=("Arial", 8, "bold")).pack(anchor="w")

        list_outer = tk.Frame(ctrl, bd=1, relief=tk.SUNKEN)
        list_outer.pack(fill=tk.BOTH, expand=True)

        scrollbar = tk.Scrollbar(list_outer)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.list_canvas = tk.Canvas(list_outer, width=240, height=150,
                                     yscrollcommand=scrollbar.set, bg="white")
        self.list_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.config(command=self.list_canvas.yview)

        self.list_frame = tk.Frame(self.list_canvas, bg="white")
        self.list_canvas.create_window((0, 0), window=self.list_frame, anchor="nw")
        self.list_frame.bind("<Configure>", lambda e: self.list_canvas.configure(
            scrollregion=self.list_canvas.bbox("all")))

        btn_frame = tk.Frame(ctrl)
        btn_frame.pack(fill=tk.X, pady=2)
        tk.Button(btn_frame, text="Add files", font=("Arial", 8),
                  command=self._add_files).pack(side=tk.LEFT, expand=True, fill=tk.X)
        tk.Button(btn_frame, text="Remove", font=("Arial", 8),
                  command=self._remove_selected).pack(side=tk.LEFT, expand=True, fill=tk.X)
        tk.Button(btn_frame, text="Clear", font=("Arial", 8),
                  command=self._clear_files).pack(side=tk.LEFT, expand=True, fill=tk.X)

        tk.Frame(ctrl, height=6).pack()
        tk.Label(ctrl, text="Options", font=("Arial", 8, "bold")).pack(anchor="w")

        self.var_overlap = tk.BooleanVar(value=True)
        tk.Checkbutton(ctrl, text="Overlap all on one chart",
                       variable=self.var_overlap, font=("Arial", 8)).pack(anchor="w")

        self.var_light = tk.BooleanVar(value=True)
        tk.Checkbutton(ctrl, text="Show light on/off events",
                       variable=self.var_light, font=("Arial", 8)).pack(anchor="w")

        tk.Frame(ctrl, height=4).pack()
        tk.Label(ctrl, text="Baseline correction", font=("Arial", 8, "bold")).pack(anchor="w")
        # Flat is the default -- ALS was found to over-correct slow decay
        # tails on this kind of light-on/off release curve.
        self.var_baseline_mode = tk.StringVar(value="flat")
        bmode_frame = tk.Frame(ctrl)
        bmode_frame.pack(fill=tk.X)
        tk.Radiobutton(bmode_frame, text="None", variable=self.var_baseline_mode,
                       value="none", font=("Arial", 7)).pack(side=tk.LEFT)
        tk.Radiobutton(bmode_frame, text="Flat", variable=self.var_baseline_mode,
                       value="flat", font=("Arial", 7)).pack(side=tk.LEFT)
        tk.Radiobutton(bmode_frame, text="ALS", variable=self.var_baseline_mode,
                       value="als", font=("Arial", 7)).pack(side=tk.LEFT)

        self.var_show_baseline = tk.BooleanVar(value=False)
        tk.Checkbutton(ctrl, text="Show baseline curve",
                       variable=self.var_show_baseline, font=("Arial", 8)).pack(anchor="w")

        bl_frame = tk.Frame(ctrl)
        bl_frame.pack(fill=tk.X, pady=(2, 0))
        tk.Label(bl_frame, text="Flat: pre-light pctl", font=("Arial", 7)).grid(row=0, column=0, sticky="w")
        self.var_flat_pctl = tk.StringVar(value="5")
        tk.Entry(bl_frame, textvariable=self.var_flat_pctl, width=6, font=("Arial", 7)).grid(row=0, column=1)
        tk.Label(bl_frame, text="ALS lambda", font=("Arial", 7)).grid(row=1, column=0, sticky="w")
        self.var_lam = tk.StringVar(value="1e5")
        tk.Entry(bl_frame, textvariable=self.var_lam, width=6, font=("Arial", 7)).grid(row=1, column=1)
        tk.Label(bl_frame, text="ALS p", font=("Arial", 7)).grid(row=2, column=0, sticky="w")
        self.var_p = tk.StringVar(value="0.01")
        tk.Entry(bl_frame, textvariable=self.var_p, width=6, font=("Arial", 7)).grid(row=2, column=1)

        tk.Frame(ctrl, height=6).pack()
        tk.Label(ctrl, text="Integration", font=("Arial", 8, "bold")).pack(anchor="w")
        int_frame = tk.Frame(ctrl)
        int_frame.pack(fill=tk.X)
        tk.Label(int_frame, text="Flow (mL/min)", font=("Arial", 7)).grid(row=0, column=0, sticky="w")
        self.var_flow = tk.StringVar(value="")
        tk.Entry(int_frame, textvariable=self.var_flow, width=8, font=("Arial", 7)).grid(row=0, column=1)
        tk.Label(int_frame, text="Vm (mL/mol)", font=("Arial", 7)).grid(row=1, column=0, sticky="w")
        self.var_vm = tk.StringVar(value="24465")
        tk.Entry(int_frame, textvariable=self.var_vm, width=8, font=("Arial", 7)).grid(row=1, column=1)
        tk.Label(int_frame, text="Sample mass (mg)", font=("Arial", 7)).grid(row=2, column=0, sticky="w")
        self.var_mass = tk.StringVar(value="")
        tk.Entry(int_frame, textvariable=self.var_mass, width=8, font=("Arial", 7)).grid(row=2, column=1)

        tk.Frame(ctrl, height=4).pack()
        tk.Label(ctrl, text="Integration window (min)", font=("Arial", 7, "bold")).pack(anchor="w")
        tk.Label(ctrl, text="Drag on the plot, or type below.\nBlank = full trace.",
                 font=("Arial", 6), justify="left", fg="#555555").pack(anchor="w")
        win_frame = tk.Frame(ctrl)
        win_frame.pack(fill=tk.X, pady=(2, 0))
        tk.Label(win_frame, text="Start", font=("Arial", 7)).grid(row=0, column=0, sticky="w")
        self.var_win_start = tk.StringVar(value="")
        tk.Entry(win_frame, textvariable=self.var_win_start, width=8, font=("Arial", 7)).grid(row=0, column=1)
        tk.Label(win_frame, text="End", font=("Arial", 7)).grid(row=1, column=0, sticky="w")
        self.var_win_end = tk.StringVar(value="")
        tk.Entry(win_frame, textvariable=self.var_win_end, width=8, font=("Arial", 7)).grid(row=1, column=1)
        tk.Button(ctrl, text="Clear window", font=("Arial", 7),
                  command=self._clear_window).pack(fill=tk.X, pady=(2, 0))

        tk.Frame(ctrl, height=6).pack()
        tk.Button(ctrl, text="Plot", font=("Arial", 8, "bold"),
                  bg="#002147", fg="white", command=self._plot).pack(fill=tk.X, pady=2)
        tk.Button(ctrl, text="Integrate (quantify capture)", font=("Arial", 8, "bold"),
                  bg="#8FB339", fg="white", command=self._integrate).pack(fill=tk.X, pady=2)
        tk.Button(ctrl, text="Export figure", font=("Arial", 8),
                  command=self._export).pack(fill=tk.X)

        plot_frame = tk.Frame(self)
        plot_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.fig, self.ax = plt.subplots(
            figsize=(DOUBLE_W_MM * MM_TO_IN, DEFAULT_H_MM * MM_TO_IN), dpi=150)
        self.fig.subplots_adjust(left=0.1, right=0.97, top=0.95, bottom=0.15)
        apply_wiley_style(self.ax)

        self.canvas = FigureCanvasTkAgg(self.fig, master=plot_frame)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        NavigationToolbar2Tk(self.canvas, plot_frame).update()

    # ── file list management ────────────────────────────────────────────
    def _add_file_row(self, entry):
        row = tk.Frame(self.list_frame, bg="white")
        row.pack(fill=tk.X, pady=1, padx=2)
        entry["row"] = row
        entry["selected"] = False

        swatch = tk.Canvas(row, width=14, height=14, bg=entry["color"],
                           bd=1, relief=tk.RAISED, cursor="hand2")
        swatch.pack(side=tk.LEFT, padx=(0, 4))
        swatch.bind("<Button-1>", lambda e, ent=entry: self._pick_color(ent))
        entry["swatch"] = swatch

        lbl = tk.Label(row, text=entry["label"], font=("Arial", 8),
                       bg="white", anchor="w", cursor="hand2")
        lbl.pack(side=tk.LEFT, fill=tk.X, expand=True)
        lbl.bind("<Button-1>", lambda e, ent=entry: self._select_row(ent))
        row.bind("<Button-1>", lambda e, ent=entry: self._select_row(ent))
        entry["label_widget"] = lbl

    def _select_row(self, entry):
        for f in self.files:
            f["selected"] = False
            f["row"].config(bg="white")
            f["label_widget"].config(bg="white")
        entry["selected"] = True
        entry["row"].config(bg="#cce0ff")
        entry["label_widget"].config(bg="#cce0ff")

    def _pick_color(self, entry):
        result = colorchooser.askcolor(color=entry["color"], title="Pick color", parent=self)
        if result and result[1]:
            entry["color"] = result[1]
            entry["swatch"].config(bg=result[1])

    def _rebuild_list(self):
        for widget in self.list_frame.winfo_children():
            widget.destroy()
        for f in self.files:
            self._add_file_row(f)

    def _add_files(self):
        paths = filedialog.askopenfilenames(
            title="Select CO2 CSV files",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        for p in paths:
            if any(f["path"] == p for f in self.files):
                continue
            name = os.path.basename(p)
            label = "Photoswitch" if "just azo" in name.lower() else name
            color = UNIWIEN_COLORS[len(self.files) % len(UNIWIEN_COLORS)]
            entry = {"path": p, "label": label, "color": color}
            self.files.append(entry)
            self._add_file_row(entry)

    def _remove_selected(self):
        self.files = [f for f in self.files if not f.get("selected")]
        self._rebuild_list()

    def _clear_files(self):
        self.files.clear()
        self._rebuild_list()

    # ── data loading ─────────────────────────────────────────────────────
    def _read_raw(self, path):
        """Parse a logger CSV once; re-read only if the file changed on disk."""
        cache = self.__dict__.setdefault("_raw_cache", {})
        mtime = os.path.getmtime(path)
        hit = cache.get(path)
        if hit is not None and hit[0] == mtime:
            return hit[1].copy()
        with open(path, encoding="utf-8", errors="ignore") as fh:
            has_header_comments = fh.read(1) == "#"
        # CO2METER MX200 logs start with "# ..." lines and call the column time_iso
        df = pd.read_csv(path, comment="#" if has_header_comments else None)
        if "timestamp" not in df.columns and "time_iso" in df.columns:
            df = df.rename(columns={"time_iso": "timestamp"})
        df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601")
        df["elapsed_min"] = (df["timestamp"] - df["timestamp"].iloc[0]).dt.total_seconds() / 60.0
        cache[path] = (mtime, df)
        return df.copy()

    def _load(self, entry):
        df = self._read_raw(entry["path"])

        # --- Pick the correct ppm column -----------------------------------
        # The S88 already outputs true ppm over serial; "raw_uint16" in the
        # CSV IS the real ppm value. The old "co2_ppm" column was computed
        # with the plotter's *default* raw/ppm range (0-65535 -> 0-5000),
        # which does not apply to the S88 and under-reports by ~13x.
        if "co2_ppm" not in df.columns:
            raise ValueError("Column 'co2_ppm' not found")

        df[PPM_COL] = pd.to_numeric(df["co2_ppm"], errors="coerce")

        # --- Baseline correction --------------------------------------------
        mode = self.var_baseline_mode.get()
        y = df[PPM_COL].astype(float).values
        if mode == "flat":
            pctl = float(self.var_flat_pctl.get())
            # Estimate the flat background from the pre-"light on" region if
            # available (a real steady-state reading), else fall back to a
            # low percentile of the whole trace.
            if "light_event" in df.columns and (df["light_event"] == "on").any():
                on_idx = df.index[df["light_event"] == "on"][0]
                pre = y[: on_idx if on_idx > 0 else len(y)]
                base_val = float(np.percentile(pre, pctl)) if len(pre) > 0 else flat_baseline_value(y, pctl)
            else:
                base_val = flat_baseline_value(y, pctl)
            df["baseline"] = base_val
            df["ppm_corrected"] = y - base_val
        elif mode == "als":
            lam = float(self.var_lam.get())
            p = float(self.var_p.get())
            df["baseline"] = als_baseline(y, lam=lam, p=p)
            df["ppm_corrected"] = y - df["baseline"]
        else:
            df["baseline"] = 0.0
            df["ppm_corrected"] = y

        return df

    # ── plotting ─────────────────────────────────────────────────────────
    def _plot(self):
        if not self.files:
            messagebox.showwarning("No files", "Add CSV files first.", parent=self)
            return
        for f in self.files:
            f.pop("_scale_warning", None)
        try:
            if self.var_overlap.get():
                self._plot_overlap()
            else:
                self._plot_subplots()
        except Exception as e:
            messagebox.showerror("Error", str(e), parent=self)
            return
        warned = [f["label"] for f in self.files if f.get("_scale_warning")]
        if warned:
            messagebox.showwarning(
                "Uncorrected file(s)",
                "These files have no 'raw_uint16' or 'co2_ppm_corrected' "
                "column, so the old (likely wrong) 'co2_ppm' values were "
                "plotted as-is:\n\n" + "\n".join(warned),
                parent=self,
            )

    def _plot_series(self, ax, df, entry, show_light):
        mode = self.var_baseline_mode.get()
        if mode != "none":
            # Cap the baseline-corrected curve at 0 for display -- any dips
            # below background are clipped rather than shown as negative ppm.
            y = df["ppm_corrected"].clip(lower=0)
        else:
            y = df["ppm_corrected"]
        ax.plot(df["elapsed_min"], y,
                label=entry["label"], color=entry["color"], linewidth=0.75)
        if mode != "none" and self.var_show_baseline.get():
            ax.plot(df["elapsed_min"], df["baseline"],
                    color=entry["color"], linewidth=0.6, linestyle=":",
                    alpha=0.7)
        if show_light and "light_event" in df.columns:
            events = df[df["light_event"].notna()]
            y_ev = y.loc[events.index]
            ax.scatter(events["elapsed_min"], y_ev,
                       color=entry["color"], edgecolors="#D71920",
                       marker="v", s=30, zorder=5, linewidths=0.5)

    def _plot_overlap(self):
        show_light = self.var_light.get()
        self.fig.clear()
        ax = self.fig.add_subplot(111)
        apply_wiley_style(ax)
        for entry in self.files:
            df = self._load(entry)
            self._plot_series(ax, df, entry, show_light)
        self._shade_window(ax)
        ax.legend(frameon=False, fontsize=7)
        self.canvas.draw()

        # Drag on the plot to set the integration window (only meaningful
        # with a single shared x-axis, i.e. overlap mode).
        self._span_selector = SpanSelector(
            ax, self._on_span_select, "horizontal",
            useblit=True, interactive=True,
            props=dict(alpha=0.15, facecolor="#8FB339"),
        )

    def _plot_subplots(self):
        show_light = self.var_light.get()
        n = len(self.files)
        self.fig.clear()
        h_in = max(DEFAULT_H_MM * MM_TO_IN, n * 50 * MM_TO_IN)
        self.fig.set_size_inches(DOUBLE_W_MM * MM_TO_IN, h_in)
        axes = self.fig.subplots(n, 1, sharex=False)
        if n == 1:
            axes = [axes]
        for entry, ax in zip(self.files, axes):
            df = self._load(entry)
            self._plot_series(ax, df, entry, show_light)
            ax.set_title(entry["label"], fontsize=7, fontfamily="Arial", pad=3)
            apply_wiley_style(ax)
            self._shade_window(ax)
        self.fig.tight_layout()
        self.canvas.draw()
        self._span_selector = None  # dragging isn't wired up across multiple axes

    # ── manual integration window ───────────────────────────────────────
    def _clear_window(self):
        self.var_win_start.set("")
        self.var_win_end.set("")
        self._plot()

    def _get_window(self):
        """Returns (start, end) in elapsed minutes, either of which may be
        None if left blank (meaning: extend to the edge of the data)."""
        def parse(s):
            s = s.strip()
            return float(s) if s else None
        try:
            start = parse(self.var_win_start.get())
            end = parse(self.var_win_end.get())
        except ValueError:
            messagebox.showerror("Error", "Window start/end must be numeric (minutes).", parent=self)
            return None, None
        if start is not None and end is not None and start > end:
            start, end = end, start
        return start, end

    def _on_span_select(self, xmin, xmax):
        self.var_win_start.set(f"{xmin:.3f}")
        self.var_win_end.set(f"{xmax:.3f}")
        self._plot()

    def _shade_window(self, ax):
        start, end = self._get_window()
        if start is None and end is None:
            return
        xlo, xhi = ax.get_xlim()
        ax.axvspan(start if start is not None else xlo,
                   end if end is not None else xhi,
                   color="#8FB339", alpha=0.12, zorder=0)

    # ── integration: quantify amount of CO2 captured/released ─────────────
    def _integrate(self):
        if not self.files:
            messagebox.showwarning("No files", "Add CSV files first.", parent=self)
            return
        try:
            flow_str = self.var_flow.get().strip()
            flow = float(flow_str) if flow_str else None
            vm = float(self.var_vm.get())
            mass_str = self.var_mass.get().strip()
            mass_mg = float(mass_str) if mass_str else None
        except ValueError:
            messagebox.showerror("Error", "Flow, Vm, and mass must be numeric.", parent=self)
            return

        win_start, win_end = self._get_window()
        if win_start is None and win_end is None:
            window_note = "full trace"
        else:
            window_note = (f"{win_start if win_start is not None else 'start'} to "
                           f"{win_end if win_end is not None else 'end'} min")

        lines = []
        for entry in self.files:
            try:
                df = self._load(entry)
            except Exception as e:
                lines.append(f"{entry['label']}: ERROR ({e})")
                continue

            t_min = df["elapsed_min"].values
            y = df["ppm_corrected"].values

            mask = np.ones_like(t_min, dtype=bool)
            if win_start is not None:
                mask &= t_min >= win_start
            if win_end is not None:
                mask &= t_min <= win_end
            if mask.sum() < 2:
                lines.append(f"{entry['label']}: window contains <2 points, skipped")
                continue
            t_win, y_win = t_min[mask], y[mask]

            # Only integrate the positive part -- i.e. ppm above background --
            # since that's the portion attributable to CO2 released/captured,
            # not noise sitting below the baseline.
            y_pos = np.clip(y_win, 0, None)
            area_ppm_min = float(_trapz(y_pos, t_win))  # ppm * min

            line = f"{entry['label']}: {area_ppm_min:,.1f} ppm·min"

            if flow is not None:
                # volume of CO2 (mL) = integral(ppm * 1e-6) * flow(mL/min) dt(min)
                vol_co2_mL = area_ppm_min * 1e-6 * flow
                moles = vol_co2_mL / vm  # mol
                umol = moles * 1e6
                mg = moles * 44.01 * 1e3  # CO2 molar mass 44.01 g/mol -> mg
                line += f"  ->  {umol:,.2f} µmol  ({mg:,.3f} mg CO2)"
                if mass_mg is not None and mass_mg > 0:
                    wt_pct = mg / mass_mg * 100
                    line += f"  =  {wt_pct:,.2f} wt%"

            lines.append(line)

        header = f"Baseline mode: {self.var_baseline_mode.get()}.\n"
        header += "Integration = area above baseline (positive part only).\n"
        header += f"Window: {window_note}.\n"
        if flow is not None:
            header += f"Flow = {flow} mL/min, Vm = {vm} mL/mol.\n"
            if mass_mg is None:
                header += "Enter sample mass (mg) to also get wt%.\n"
        else:
            header += "Enter a flow rate (mL/min) to also get µmol / mg / wt%.\n"

        messagebox.showinfo("Integrated CO2 amount", header + "\n" + "\n".join(lines), parent=self)

    def _export(self):
        save_figure(self.fig, self)


if __name__ == "__main__":
    app = PlotterS8()
    app.mainloop()