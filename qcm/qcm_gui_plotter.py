"""

qcm_gui_plotter.py

------------------

Tkinter GUI for plotting QCM sorption traces (Date, Time, Relative_time,

Temperature, Resonance_Frequency, Dissipation) in Wiley journal style.

Workflow

    1. "Add files..."      -> multi-select CSVs

    2. click a trace       -> rename it, pick a colour, set a time offset

    3. choose panel layout -> Delta-f, Delta-D, stacked, or twin axes

    4. "Save figure..."    -> PNG / PDF / SVG at 600 dpi

Requires wiley_style.py in the same folder (falls back to built-in defaults).

Run:  python qcm_gui_plotter.py

"""

from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parent.parent / "common"))  # shared Wiley helpers

import os
from pathlib import Path

import tkinter as tk

from dataclasses import dataclass, field

from tkinter import colorchooser, filedialog, messagebox, ttk

import matplotlib

import numpy as np

import pandas as pd

matplotlib.use("TkAgg")

import matplotlib.pyplot as plt  # noqa: E402

from matplotlib.backends.backend_tkagg import (  # noqa: E402

    FigureCanvasTkAgg,

    NavigationToolbar2Tk,

)

# --------------------------------------------------------------------------

# style module

# --------------------------------------------------------------------------

try:

    from wiley_style import (

        COLOR_CYCLE,

        COLORS,

        FIG_HEIGHT_DEFAULT,

        FIG_WIDTH_1COL,

        FIG_WIDTH_2COL,

        apply_wiley_style,

        style_axes,

    )

except ImportError:  # minimal fallback so the tool still runs standalone

    FIG_WIDTH_1COL, FIG_WIDTH_2COL, FIG_HEIGHT_DEFAULT = 3.34, 7.00, 2.6

    COLORS = {"blue": "#1f77b4", "red": "#d62728", "green": "#2ca02c",

              "orange": "#ff7f0e", "purple": "#9467bd", "gray": "#7f7f7f",

              "black": "#000000", "teal": "#17becf"}

    COLOR_CYCLE = list(COLORS.values())

    def apply_wiley_style():

        matplotlib.rcParams.update({"font.size": 8, "savefig.dpi": 600})

    def style_axes(ax):

        return ax

# --------------------------------------------------------------------------

# constants

# --------------------------------------------------------------------------

TIME_UNITS = {"s": 1.0, "min": 60.0, "h": 3600.0}

SAUERBREY_C = 17.7          # ng cm^-2 Hz^-1 for a 5 MHz AT-cut quartz crystal

LAYOUTS = ["Δf only", "ΔD only", "Δf + ΔD stacked", "Δf + ΔD twin axes"]

BASELINES = [
    "none (raw)",
    "first point",
    "mean of first N s",
    "mean of last N s",
    "linear fit of first N s",
    "linear fit of last N s",
]



# --------------------------------------------------------------------------

# data model

# --------------------------------------------------------------------------

@dataclass

class Trace:

    path: str

    label: str

    color: str

    time_offset_s: float = 0.0    # stored in seconds; display unit may change

    visible: bool = True

    linestyle: str = "-"

    df: pd.DataFrame = field(default_factory=pd.DataFrame, repr=False)

    @classmethod

    def from_csv(cls, path: str, color: str) -> "Trace":

        d = pd.read_csv(path, skipinitialspace=True)

        d.columns = [str(c).strip() for c in d.columns]

        needed = {"Relative_time", "Resonance_Frequency", "Dissipation"}

        missing = needed - set(d.columns)

        if missing:

            raise ValueError(f"{os.path.basename(path)} is missing: {sorted(missing)}")

        numeric = ["Relative_time", "Resonance_Frequency", "Dissipation"]

        for column in numeric:

            d[column] = pd.to_numeric(d[column], errors="coerce")

        d = (d.replace([np.inf, -np.inf], np.nan)

               .dropna(subset=numeric)

               .sort_values("Relative_time", kind="stable")

               .drop_duplicates("Relative_time", keep="first")

               .reset_index(drop=True))

        if len(d) < 2:

            raise ValueError("fewer than two valid QCM observations remain after cleaning")

        label = os.path.splitext(os.path.basename(path))[0].replace("_", " ")

        return cls(path=path, label=label, color=color, df=d)



def _baseline_curve(t: np.ndarray, y: np.ndarray, mode: str, window: float) -> np.ndarray:
    """Return the baseline to subtract from *y* at every time point.

    Constant modes only shift the trace vertically.  The linear-fit modes
    remove a linear drift by fitting the selected baseline window and
    extrapolating that line across the complete trace.
    """
    if len(y) == 0:
        return np.asarray(y, dtype=float)

    if not np.isfinite(window) or window <= 0:
        raise ValueError("Baseline window must be a positive number of seconds.")

    if mode == "none (raw)":
        return np.zeros_like(y, dtype=float)

    if mode == "first point":
        return np.full_like(y, float(y[0]), dtype=float)

    if mode == "mean of first N s":
        m = t <= t[0] + window
        value = float(np.mean(y[m])) if m.any() else float(y[0])
        return np.full_like(y, value, dtype=float)

    if mode == "mean of last N s":
        m = t >= t[-1] - window
        value = float(np.mean(y[m])) if m.any() else float(y[-1])
        return np.full_like(y, value, dtype=float)

    if mode in ("linear fit of first N s", "linear fit of last N s"):
        if mode == "linear fit of first N s":
            m = t <= t[0] + window
        else:
            m = t >= t[-1] - window

        # A line needs at least two finite points. Fall back to a constant
        # baseline if the selected window is too short.
        m = m & np.isfinite(t) & np.isfinite(y)
        if np.count_nonzero(m) < 2:
            value = float(y[0] if mode == "linear fit of first N s" else y[-1])
            return np.full_like(y, value, dtype=float)

        slope, intercept = np.polyfit(t[m], y[m], 1)
        return slope * t + intercept

    return np.zeros_like(y, dtype=float)


def prepare(trace: Trace, opts: dict):

    """Return (time, delta_f [Hz], delta_D [1e-6]) with baseline/offset applied."""

    d = trace.df

    t_raw = d["Relative_time"].to_numpy(dtype=float)

    f = d["Resonance_Frequency"].to_numpy(dtype=float)

    diss = d["Dissipation"].to_numpy(dtype=float)

    f_baseline = _baseline_curve(t_raw, f, opts["baseline"], opts["window"])

    d_baseline = _baseline_curve(t_raw, diss, opts["baseline"], opts["window"])

    unit_scale = TIME_UNITS[opts["time_unit"]]

    t = (t_raw + trace.time_offset_s) / unit_scale

    return (
        t,
        (f - f_baseline) / opts["overtone"],
        (diss - d_baseline) * 1e6,
    )



# --------------------------------------------------------------------------

# figure builder (GUI-independent, so it can be scripted/tested)

# --------------------------------------------------------------------------

def build_figure(traces, opts):

    apply_wiley_style()

    width = FIG_WIDTH_2COL if opts["two_column"] else FIG_WIDTH_1COL

    height = opts["height"]

    layout = opts["layout"]

    stacked = layout == "Δf + ΔD stacked"

    if stacked:

        fig, axes = plt.subplots(2, 1, figsize=(width, height * 2),

                                 sharex=True, constrained_layout=True)

        ax_f, ax_d = axes

    else:

        fig, ax_f = plt.subplots(figsize=(width, height), constrained_layout=True)

        ax_d = ax_f.twinx() if layout == "Δf + ΔD twin axes" else None

        if layout == "ΔD only":

            ax_d, ax_f = ax_f, None

    tunit = opts["time_unit"]

    visible_traces = [tr for tr in traces if tr.visible]

    for tr in visible_traces:

        t, dfreq, ddiss = prepare(tr, opts)

        if ax_f is not None:

            ax_f.plot(t, dfreq, color=tr.color, ls=tr.linestyle, label=tr.label)

        if ax_d is not None:

            ls = ":" if layout in ("Δf + ΔD twin axes",) else tr.linestyle

            ax_d.plot(t, ddiss, color=tr.color, ls=ls,

                      label=tr.label if ax_f is None else None)

    n = opts["overtone"]

    flabel = r"$\Delta f$ (Hz)" if n == 1 else rf"$\Delta f/{n}$ (Hz)"

    if ax_f is not None:

        ax_f.set_ylabel(opts["ylabel_f"] or flabel)

        style_axes(ax_f)

        if opts["sauerbrey"]:

            sec = ax_f.secondary_yaxis(

                "right",

                functions=(lambda v: -SAUERBREY_C * v, lambda m: -m / SAUERBREY_C),

            )

            sec.set_ylabel(r"$\Delta m$ (ng cm$^{-2}$)")

            ax_f.tick_params(right=False)

    if ax_d is not None:

        ax_d.set_ylabel(opts["ylabel_d"] or r"$\Delta D$ ($\times 10^{-6}$)")

        if not stacked and ax_f is not None:

            ax_d.tick_params(which="both", direction="in")

            ax_f.tick_params(right=False)

        else:

            style_axes(ax_d)

    bottom = ax_d if (layout == "ΔD only" or stacked) else ax_f

    bottom.set_xlabel(opts["xlabel"] or f"Time ({tunit})")

    if opts["xmin"] is not None or opts["xmax"] is not None:

        bottom.set_xlim(opts["xmin"], opts["xmax"])

    if opts["title"]:

        fig.suptitle(opts["title"], fontsize=8)

    if opts["legend"] and visible_traces:

        target = ax_f if ax_f is not None else ax_d

        target.legend(loc=opts["legend_loc"], handlelength=1.6, borderpad=0.2,

                      labelspacing=0.3)

    return fig



# --------------------------------------------------------------------------

# GUI

# --------------------------------------------------------------------------

class QCMPlotterApp(tk.Tk):

    def __init__(self):

        super().__init__()

        self.title("QCM plotter — Wiley style")

        self.geometry("1280x760")

        self.traces: list[Trace] = []

        self._fig = None

        self._refresh_job = None

        self._build_controls()

        self._build_canvas()

        self.refresh()

    # ---------------- layout ----------------

    def _build_controls(self):

        left = ttk.Frame(self, padding=6)

        left.pack(side="left", fill="y")

        # --- file list ---

        ttk.Label(left, text="Traces", font=("", 10, "bold")).pack(anchor="w")

        self.listbox = tk.Listbox(left, width=34, height=9, exportselection=False,

                                  activestyle="none")

        self.listbox.pack(fill="x")

        self.listbox.bind("<<ListboxSelect>>", self._on_select)

        row = ttk.Frame(left); row.pack(fill="x", pady=3)

        ttk.Button(row, text="Add files…", command=self.add_files).pack(side="left")

        ttk.Button(row, text="Remove", command=self.remove_trace).pack(side="left", padx=2)

        ttk.Button(row, text="▲", width=3, command=lambda: self.move(-1)).pack(side="left")

        ttk.Button(row, text="▼", width=3, command=lambda: self.move(+1)).pack(side="left")

        # --- per-trace editor ---

        box = ttk.LabelFrame(left, text="Selected trace", padding=6)

        box.pack(fill="x", pady=6)

        ttk.Label(box, text="Legend label").grid(row=0, column=0, sticky="w")

        self.var_label = tk.StringVar()

        e = ttk.Entry(box, textvariable=self.var_label, width=24)

        e.grid(row=0, column=1, columnspan=2, sticky="ew", pady=1)

        e.bind("<KeyRelease>", lambda *_: self._apply_label())

        ttk.Label(box, text="Colour").grid(row=1, column=0, sticky="w")

        self.var_color = tk.StringVar(value="blue")

        cb = ttk.Combobox(box, textvariable=self.var_color, values=list(COLORS),

                          width=10, state="readonly")

        cb.grid(row=1, column=1, sticky="w", pady=1)

        cb.bind("<<ComboboxSelected>>", lambda *_: self._apply_color(COLORS[self.var_color.get()]))

        ttk.Button(box, text="Custom…", width=8,

                   command=self._pick_color).grid(row=1, column=2, sticky="w")

        ttk.Label(box, text="Line style").grid(row=2, column=0, sticky="w")

        self.var_ls = tk.StringVar(value="-")

        cbs = ttk.Combobox(box, textvariable=self.var_ls, values=["-", "--", "-.", ":"],

                           width=10, state="readonly")

        cbs.grid(row=2, column=1, sticky="w", pady=1)

        cbs.bind("<<ComboboxSelected>>", lambda *_: self._apply_ls())

        ttk.Label(box, text="Time offset").grid(row=3, column=0, sticky="w")

        self.var_offset = tk.StringVar(value="0")

        eo = ttk.Entry(box, textvariable=self.var_offset, width=10)

        eo.grid(row=3, column=1, sticky="w", pady=1)

        eo.bind("<Return>", lambda *_: self._apply_offset())

        eo.bind("<FocusOut>", lambda *_: self._apply_offset())

        self.var_visible = tk.BooleanVar(value=True)

        ttk.Checkbutton(box, text="show in plot", variable=self.var_visible,

                        command=self._apply_visible).grid(row=4, column=0,

                                                          columnspan=2, sticky="w")

        box.columnconfigure(1, weight=1)

        # --- global options ---

        opt = ttk.LabelFrame(left, text="Figure options", padding=6)

        opt.pack(fill="x")

        def combo(r, text, var, values, width=18):

            ttk.Label(opt, text=text).grid(row=r, column=0, sticky="w")

            c = ttk.Combobox(opt, textvariable=var, values=values, width=width,

                             state="readonly")

            c.grid(row=r, column=1, sticky="ew", pady=1)

            c.bind("<<ComboboxSelected>>", lambda *_: self.refresh())

            return c

        def entry(r, text, var, width=20):

            ttk.Label(opt, text=text).grid(row=r, column=0, sticky="w")

            e = ttk.Entry(opt, textvariable=var, width=width)

            e.grid(row=r, column=1, sticky="ew", pady=1)

            e.bind("<Return>", lambda *_: self.refresh())

            e.bind("<FocusOut>", lambda *_: self.refresh())

            return e

        self.var_layout = tk.StringVar(value=LAYOUTS[0])

        combo(0, "Panels", self.var_layout, LAYOUTS)

        self.var_baseline = tk.StringVar(value="mean of first N s")

        combo(1, "Baseline correction", self.var_baseline, BASELINES)

        self.var_window = tk.StringVar(value="30")

        entry(2, "Baseline window N (s)", self.var_window)

        self.var_tunit = tk.StringVar(value="min")

        tunit_combo = combo(3, "Time unit", self.var_tunit, list(TIME_UNITS))

        tunit_combo.bind("<<ComboboxSelected>>", self._on_time_unit_changed)

        self.var_overtone = tk.StringVar(value="1")

        combo(4, "Overtone n", self.var_overtone, ["1", "3", "5", "7", "9", "11", "13"])

        self.var_title = tk.StringVar()

        entry(5, "Title", self.var_title)

        self.var_xlabel = tk.StringVar()

        entry(6, "x label", self.var_xlabel)

        self.var_ylabel_f = tk.StringVar()

        entry(7, "y label (Δf)", self.var_ylabel_f)

        self.var_ylabel_d = tk.StringVar()

        entry(8, "y label (ΔD)", self.var_ylabel_d)

        self.var_xmin = tk.StringVar()

        entry(9, "x min", self.var_xmin)

        self.var_xmax = tk.StringVar()

        entry(10, "x max", self.var_xmax)

        self.var_height = tk.StringVar(value=str(FIG_HEIGHT_DEFAULT))

        entry(11, "Panel height (in)", self.var_height)

        self.var_2col = tk.BooleanVar(value=False)

        ttk.Checkbutton(opt, text="double column (7.0 in)", variable=self.var_2col,

                        command=self.refresh).grid(row=12, column=0, columnspan=2, sticky="w")

        self.var_sauerbrey = tk.BooleanVar(value=False)

        ttk.Checkbutton(opt, text="Sauerbrey mass axis (5 MHz)",

                        variable=self.var_sauerbrey,

                        command=self.refresh).grid(row=13, column=0, columnspan=2, sticky="w")

        self.var_legend = tk.BooleanVar(value=True)

        ttk.Checkbutton(opt, text="legend", variable=self.var_legend,

                        command=self.refresh).grid(row=14, column=0, sticky="w")

        self.var_legend_loc = tk.StringVar(value="best")

        combo(15, "Legend position", self.var_legend_loc,

              ["best", "upper right", "upper left", "lower left", "lower right",

               "center right", "center left"])

        opt.columnconfigure(1, weight=1)

        bar = ttk.Frame(left); bar.pack(fill="x", pady=8)

        ttk.Button(bar, text="Redraw", command=self.refresh).pack(side="left")

        ttk.Button(bar, text="Save figure…", command=self.save_figure).pack(side="left", padx=4)

        ttk.Button(bar, text="Export data…", command=self.export_data).pack(side="left")

    def _build_canvas(self):

        right = ttk.Frame(self)

        right.pack(side="right", fill="both", expand=True)

        self._canvas_frame = right

    # ---------------- trace handling ----------------

    def add_files(self):

        paths = filedialog.askopenfilenames(

            title="Select QCM CSV files",

            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])

        for p in paths:

            try:

                color = COLOR_CYCLE[len(self.traces) % len(COLOR_CYCLE)]

                self.traces.append(Trace.from_csv(p, color))

            except Exception as exc:

                messagebox.showerror("Could not load file", f"{p}\n\n{exc}")

        self._sync_list()

        if self.traces and not self.listbox.curselection():

            self.listbox.selection_set(0)

            self._on_select()

        self.refresh()

    def remove_trace(self):

        i = self._index()

        if i is None:

            return

        self.traces.pop(i)

        self._sync_list()

        self.refresh()

    def move(self, step):

        i = self._index()

        if i is None:

            return

        j = i + step

        if not 0 <= j < len(self.traces):

            return

        self.traces[i], self.traces[j] = self.traces[j], self.traces[i]

        self._sync_list()

        self.listbox.selection_set(j)

        self.refresh()

    def _index(self):

        sel = self.listbox.curselection()

        return sel[0] if sel else None

    def _sync_list(self):

        keep = self._index()

        self.listbox.delete(0, "end")

        for tr in self.traces:

            mark = " " if tr.visible else "×"

            self.listbox.insert("end", f"{mark} {tr.label}")

        if keep is not None and keep < len(self.traces):

            self.listbox.selection_set(keep)

    def _on_select(self, *_):

        i = self._index()

        if i is None:

            return

        tr = self.traces[i]

        self.var_label.set(tr.label)

        self.var_ls.set(tr.linestyle)

        offset = tr.time_offset_s / TIME_UNITS[self.var_tunit.get()]

        self.var_offset.set(f"{offset:g}")

        self.var_visible.set(tr.visible)

        name = next((k for k, v in COLORS.items() if v.lower() == tr.color.lower()), tr.color)

        self.var_color.set(name)

    def _apply_label(self):

        i = self._index()

        if i is None:

            return

        self.traces[i].label = self.var_label.get()

        self._sync_list()

        self.listbox.selection_set(i)

        self.request_refresh()

    def _apply_color(self, hexcolor):

        i = self._index()

        if i is None:

            return

        self.traces[i].color = hexcolor

        self.refresh()

    def _pick_color(self):

        i = self._index()

        if i is None:

            return

        rgb, hexcolor = colorchooser.askcolor(color=self.traces[i].color)

        if hexcolor:

            self.var_color.set(hexcolor)

            self._apply_color(hexcolor)

    def _apply_ls(self):

        i = self._index()

        if i is None:

            return

        self.traces[i].linestyle = self.var_ls.get()

        self.refresh()

    def _apply_offset(self):

        i = self._index()

        if i is None:

            return

        try:

            shown_offset = float(self.var_offset.get())

            self.traces[i].time_offset_s = shown_offset * TIME_UNITS[self.var_tunit.get()]

        except ValueError:

            offset = self.traces[i].time_offset_s / TIME_UNITS[self.var_tunit.get()]

            self.var_offset.set(f"{offset:g}")

            return

        self.refresh()

    def _on_time_unit_changed(self, *_):

        """Preserve physical offsets while changing their displayed unit."""

        self._on_select()

        self.request_refresh()

    def _apply_visible(self):

        i = self._index()

        if i is None:

            return

        self.traces[i].visible = self.var_visible.get()

        self._sync_list()

        self.listbox.selection_set(i)

        self.refresh()

    # ---------------- plotting ----------------

    def _opts(self):

        def num(var, default=None):

            try:

                return float(var.get())

            except (ValueError, AttributeError):

                return default

        window = num(self.var_window, 30.0)

        height = num(self.var_height, FIG_HEIGHT_DEFAULT)

        return {

            "layout": self.var_layout.get(),

            "baseline": self.var_baseline.get(),

            "window": window if window is not None and window > 0 else 30.0,

            "time_unit": self.var_tunit.get(),

            "overtone": int(self.var_overtone.get()),

            "title": self.var_title.get().strip(),

            "xlabel": self.var_xlabel.get().strip(),

            "ylabel_f": self.var_ylabel_f.get().strip(),

            "ylabel_d": self.var_ylabel_d.get().strip(),

            "xmin": num(self.var_xmin),

            "xmax": num(self.var_xmax),

            "height": height if height is not None and height > 0 else FIG_HEIGHT_DEFAULT,

            "two_column": self.var_2col.get(),

            "sauerbrey": self.var_sauerbrey.get(),

            "legend": self.var_legend.get(),

            "legend_loc": self.var_legend_loc.get(),

        }

    def request_refresh(self, delay_ms=120):

        """Coalesce rapid UI changes into one redraw."""

        if self._refresh_job is not None:

            self.after_cancel(self._refresh_job)

        self._refresh_job = self.after(delay_ms, self.refresh)

    def refresh(self):

        self._refresh_job = None

        for w in self._canvas_frame.winfo_children():

            w.destroy()

        if self._fig is not None:

            plt.close(self._fig)

        try:

            self._fig = build_figure(self.traces, self._opts())

        except Exception as exc:

            messagebox.showerror("Plot error", str(exc))

            return

        canvas = FigureCanvasTkAgg(self._fig, master=self._canvas_frame)

        canvas.draw()

        NavigationToolbar2Tk(canvas, self._canvas_frame).update()

        canvas.get_tk_widget().pack(fill="both", expand=True)

    def save_figure(self):

        if self._fig is None:

            return

        path = filedialog.asksaveasfilename(

            defaultextension=".png",

            filetypes=[("PNG", "*.png"), ("PDF", "*.pdf"), ("SVG", "*.svg"),

                       ("TIFF", "*.tif")])

        if path:

            suffix = Path(path).suffix.lower()

            save_kwargs = {"bbox_inches": "tight"}

            if suffix in {".png", ".tif", ".tiff"}:

                save_kwargs["dpi"] = 600

            self._fig.savefig(path, **save_kwargs)

            messagebox.showinfo("Saved", path)

    def export_data(self):

        """Write the processed (baseline-corrected) curves to one tidy CSV."""

        if not self.traces:

            return

        path = filedialog.asksaveasfilename(defaultextension=".csv",

                                            filetypes=[("CSV", "*.csv")])

        if not path:

            return

        opts = self._opts()

        frames = []

        for tr in self.traces:

            if not tr.visible:

                continue

            t, dfreq, ddiss = prepare(tr, opts)

            frames.append(pd.DataFrame({

                "trace": tr.label,

                f"time_{opts['time_unit']}": t,

                "delta_f_Hz": dfreq,

                "delta_D_1e-6": ddiss,

            }))

        if not frames:

            messagebox.showwarning("Nothing to export", "No visible traces are selected.")

            return

        pd.concat(frames, ignore_index=True).to_csv(path, index=False)

        messagebox.showinfo("Saved", path)



if __name__ == "__main__":

    QCMPlotterApp().mainloop()
