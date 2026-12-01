from __future__ import annotations

"""
Zeta Potential Quick Plotter — Optimized with Wiley Small Graphic Style
========================================================================
Adapted to parse the multi-sample Zetasizer export format produced by
zeta.txt (one file containing several measurement blocks, both
tab-separated and space-separated rows).

Wiley figure checklist compliance (inlined utilities below):
  • Width  : 85 mm single-column for export
  • Preview: 3.1 × 3.1 in square
  • Fonts  : Arial, 7–8 pt
  • Lines  : 0.75 pt traces, 0.5 pt spines
  • DPI    : 600 TIFF + PDF for submission
"""

import tkinter as tk
from tkinter import filedialog, messagebox
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ── Wiley export utilities (inlined) ──────────────────────────────────────────

SINGLE_W_MM  = 85
DOUBLE_W_MM  = 170
DEFAULT_H_MM = 65

SINGLE_W_IN  = SINGLE_W_MM  / 25.4
DOUBLE_W_IN  = DOUBLE_W_MM  / 25.4
DEFAULT_H_IN = DEFAULT_H_MM / 25.4

_PREVIEW_IN  = 3.1   # square preview window


def apply_wiley_style() -> None:
    matplotlib.rcParams.update({
        "font.family":           "Arial",
        "font.size":             7,
        "axes.labelsize":        8,
        "axes.titlesize":        8,
        "xtick.labelsize":       6,
        "ytick.labelsize":       6,
        "legend.fontsize":       6,
        "legend.title_fontsize": 6,
        "legend.frameon":        False,
        "lines.linewidth":       0.75,
        "lines.markersize":      2,
        "axes.linewidth":        0.5,
        "xtick.major.width":     0.5,
        "ytick.major.width":     0.5,
        "xtick.minor.width":     0.4,
        "ytick.minor.width":     0.4,
        "xtick.direction":       "in",
        "ytick.direction":       "in",
        "axes.grid":             False,
        "axes.spines.top":       False,
        "axes.spines.right":     False,
        "figure.facecolor":      "white",
        "axes.facecolor":        "white",
        "figure.dpi":            150,
        "savefig.dpi":           600,
    })


def save_figure(
    fig:        plt.Figure,
    fig_number: int | str,
    out_dir:    str | Path = ".",
    dpi:        int        = 600,
    column:     str        = "single",
    height_mm:  float      = DEFAULT_H_MM,
) -> list[Path]:
    if dpi not in (300, 600):
        raise ValueError(f"dpi must be 300 or 600, got {dpi}.")
    if column not in ("single", "double"):
        raise ValueError(f"column must be 'single' or 'double', got '{column}'.")

    w_in    = SINGLE_W_IN if column == "single" else DOUBLE_W_IN
    h_in    = height_mm / 25.4
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    orig = fig.get_size_inches()
    fig.set_size_inches(w_in, h_in)

    saved: list[Path] = []
    stem        = f"Figure{fig_number}"
    save_kwargs = dict(dpi=dpi, bbox_inches="tight", facecolor="white")

    pdf_path = out_dir / f"{stem}.pdf"
    fig.savefig(pdf_path, format="pdf", **save_kwargs)
    saved.append(pdf_path)
    print(f"  Saved: {pdf_path}  ({pdf_path.stat().st_size / 1024:.0f} KB)")

    tiff_path = out_dir / f"{stem}.tiff"
    fig.savefig(tiff_path, format="tiff",
                pil_kwargs={"compression": "tiff_lzw"}, **save_kwargs)
    saved.append(tiff_path)
    size_kb = tiff_path.stat().st_size / 1024
    flag = "  ⚠ >10 MB" if size_kb > 10_000 else ""
    print(f"  Saved: {tiff_path}  ({size_kb:.0f} KB){flag}")

    fig.set_size_inches(*orig)
    return saved


def export_dialog_tk(fig: plt.Figure) -> list[Path] | None:
    from tkinter import simpledialog

    root = tk._default_root or tk.Tk()

    fig_num = simpledialog.askstring(
        "Figure Number",
        "Figure number (e.g. 1 → Figure1.pdf / Figure1.tiff):",
        parent=root,
    )
    if not fig_num or not fig_num.strip():
        return None

    col = messagebox.askyesno("Column Width",
                              "Single-column (85 mm)?\n\nNo → double-column (170 mm)",
                              parent=root)
    column = "single" if col else "double"

    draft = messagebox.askyesno("Resolution",
                                "Draft quality (300 dpi)?\n\nNo → final submission (600 dpi)",
                                parent=root)
    dpi = 300 if draft else 600

    out_dir = filedialog.askdirectory(title="Choose export folder", parent=root)
    if not out_dir:
        return None

    return save_figure(fig, fig_num.strip(), out_dir=out_dir, dpi=dpi, column=column)

# ── End Wiley utilities ────────────────────────────────────────────────────────

# CMYK-safe Uni Wien palette
UNIWIEN_COLORS = [
    "#002147",  # dark navy
    "#005F83",  # teal
    "#4E7AB1",  # mid-blue
    "#8FB339",  # olive-green
    "#FFCC00",  # yellow
    "#6D6E70",  # mid-grey
    "#FF9D00",  # amber
    "#D71920",  # red
]

# Line styles cycled per trace so overlapping samples stay distinguishable in B&W
_LINE_STYLES = ["-", "--", ":", "-."]


# ──────────────────────────────────────────────────────────────────────────────
# Data parsing
# ──────────────────────────────────────────────────────────────────────────────

def _floats_from_tokens(tokens: list[str]) -> list[float]:
    """Convert a list of string tokens to floats, silently skipping non-numeric ones."""
    out = []
    for t in tokens:
        try:
            out.append(float(t.strip('"').strip(",")))
        except ValueError:
            pass
    return out


def _extract_ints_zeta(nums: list[float]) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Given a flat list of floats parsed from a Zetasizer row, extract the
    91-point intensity and zeta-potential vectors.

    The row format is:
        [ignored_prefix…]  intensity×91  zeta_potential×91  mobility×91
    Total numeric payload = 273.  The prefix (sample name tokens, date tokens)
    can vary in length, so we anchor to the tail.
    """
    if len(nums) < 273:
        return None
    offset   = len(nums) - 273
    intensities = np.array(nums[offset       : offset + 91])
    zeta        = np.array(nums[offset + 91  : offset + 182])
    return zeta, intensities


def parse_zeta_file(path: str | Path) -> list[tuple[str, np.ndarray, np.ndarray]]:
    """
    Parse a multi-sample Zetasizer export (the mixed tab / space-separated
    format produced when measurements are copied from the Zetasizer software
    into a single text file).

    Returns
    -------
    List of (sample_name, zeta_mV, intensity) tuples, one per measurement
    row found in the file.  Intensity is raw (not normalised).
    """
    path = Path(path)
    for enc in ("utf-8", "latin-1"):
        try:
            raw_lines = path.read_text(encoding=enc).splitlines()
            break
        except UnicodeDecodeError:
            continue

    records: list[tuple[str, np.ndarray, np.ndarray]] = []

    for line in raw_lines:
        # ── Tab-separated rows ─────────────────────────────────────────────
        # A valid data row has ≥ 275 tab-separated fields:
        #   col 0 : sample name
        #   col 1 : date/time
        #   cols 2-92  : 91 intensities
        #   cols 93-183: 91 zeta potentials
        #   cols 184-274: 91 mobilities
        tab_cols = line.split("\t")
        if len(tab_cols) >= 275:
            name = tab_cols[0].strip()
            # Skip header rows
            if name.lower() in ("sample name", ""):
                continue
            try:
                nums       = [float(c) for c in tab_cols[2:275]]
                intensities = np.array(nums[0:91])
                zeta        = np.array(nums[91:182])
                records.append((name, zeta, intensities))
                continue
            except ValueError:
                pass  # fall through to space-sep parser

        # ── Space-separated rows (some blocks use spaces instead of tabs) ──
        # These rows contain the sample name and date as text tokens mixed
        # with the 273 numeric values.  We collect all parseable floats and
        # anchor to the 273-value tail.
        tokens = line.strip().split()
        if len(tokens) < 20:
            continue
        nums = _floats_from_tokens(tokens)
        result = _extract_ints_zeta(nums)
        if result is None:
            continue
        zeta, intensities = result

        # Derive a sample name from the leading non-numeric tokens
        name_tokens = []
        for t in tokens:
            try:
                float(t.strip('"').strip(","))
                break          # first numeric token → stop collecting name
            except ValueError:
                clean = t.strip('"').strip(",")
                if clean:
                    name_tokens.append(clean)
        name = " ".join(name_tokens[:3]).strip() or "unknown"

        # Only accept rows whose zeta range looks physically reasonable
        if np.nanmax(np.abs(zeta)) > 300:
            continue

        records.append((name, zeta, intensities))

    # De-duplicate: keep last occurrence of each unique name (most recent run)
    seen: dict[str, tuple[str, np.ndarray, np.ndarray]] = {}
    for rec in records:
        seen[rec[0].lower()] = rec
    return list(seen.values())


# ──────────────────────────────────────────────────────────────────────────────
# GUI
# ──────────────────────────────────────────────────────────────────────────────

class ZetaPlotter:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("Zeta Potential Quick Plotter")
        root.geometry("520x320")

        self.file_data:   list[tuple[np.ndarray, np.ndarray]] = []
        self.names:       list[str]                           = []
        self.current_fig: plt.Figure | None                   = None

        self._build_ui()

    def _build_ui(self) -> None:
        tk.Label(self.root, text="Zeta Potential Plotter",
                 font=("Arial", 12, "bold")).pack(pady=8)

        tk.Button(self.root, text="Select Files", width=16,
                  command=self._select_files).pack(pady=4)

        self._listbox = tk.Listbox(self.root, height=6, selectmode=tk.SINGLE, width=60)
        self._listbox.pack(pady=4)
        self._listbox.bind("<<ListboxSelect>>", self._on_select)

        name_row = tk.Frame(self.root)
        name_row.pack(pady=4)
        tk.Label(name_row, text="Label:", font=("Arial", 8)).pack(side=tk.LEFT)
        self._name_entry = tk.Entry(name_row, width=30, font=("Arial", 8))
        self._name_entry.pack(side=tk.LEFT, padx=4)
        tk.Button(name_row, text="Update", font=("Arial", 8),
                  command=self._update_name).pack(side=tk.LEFT)

        btn_row = tk.Frame(self.root)
        btn_row.pack(pady=8)
        for text, cmd in [
            ("Plot",          self._plot),
            ("Export Figure", self._export),
        ]:
            tk.Button(btn_row, text=text, width=14, font=("Arial", 8),
                      command=cmd).pack(side=tk.LEFT, padx=6)

    # ── File management ───────────────────────────────────────────────────────

    def _select_files(self) -> None:
        paths = filedialog.askopenfilenames(
            title="Select Zeta Potential Files",
            filetypes=[("Text files", "*.txt"), ("All files", "*.*")],
        )
        if not paths:
            return

        self.file_data.clear()
        self.names.clear()
        self._listbox.delete(0, tk.END)

        for p in paths:
            try:
                records = parse_zeta_file(p)
                if not records:
                    print(f"  No valid records found in {p}")
                    continue
                for name, zeta, intensity in records:
                    self.file_data.append((zeta, intensity))
                    self.names.append(name)
                    self._listbox.insert(tk.END, name)
                print(f"  Loaded {len(records)} sample(s) from {Path(p).name}")
            except Exception as exc:
                print(f"  Skipped {p}: {exc}")

        if self.names:
            self._listbox.selection_set(0)
            self._name_entry.delete(0, tk.END)
            self._name_entry.insert(0, self.names[0])

    def _on_select(self, _event=None) -> None:
        sel = self._listbox.curselection()
        if sel:
            self._name_entry.delete(0, tk.END)
            self._name_entry.insert(0, self.names[sel[0]])

    def _update_name(self) -> None:
        sel = self._listbox.curselection()
        if not sel:
            return
        new = self._name_entry.get().strip()
        if new:
            idx = sel[0]
            self.names[idx] = new
            self._listbox.delete(idx)
            self._listbox.insert(idx, new)
            self._listbox.selection_set(idx)

    # ── Plotting ──────────────────────────────────────────────────────────────

    def _plot(self) -> None:
        if not self.file_data:
            return

        fig, ax = plt.subplots(figsize=(_PREVIEW_IN, _PREVIEW_IN))
        self.current_fig = fig

        for i, ((zeta, intensity), name) in enumerate(zip(self.file_data, self.names)):
            # normalise to peak = 1 so traces with very different raw counts
            # are still readable on the same axes
            peak = np.nanmax(intensity)
            y    = intensity / peak if peak > 0 else intensity

            ax.plot(zeta, y,
                    color=UNIWIEN_COLORS[i % len(UNIWIEN_COLORS)],
                    linestyle=_LINE_STYLES[i % len(_LINE_STYLES)],
                    label=name)

        ax.axvline(0, color="0.6", linestyle=":", linewidth=0.5)
        ax.set_xlabel("Zeta Potential (mV)")
        ax.set_ylabel("Normalised intensity (a.u.)")
        ax.set_yticks([])
        ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
        ax.legend()
        fig.tight_layout()
        plt.show()

    # ── Export ────────────────────────────────────────────────────────────────

    def _export(self) -> None:
        if self.current_fig is None:
            messagebox.showwarning("No figure", "Generate a plot first.")
            return
        export_dialog_tk(self.current_fig)


# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    apply_wiley_style()
    root = tk.Tk()
    ZetaPlotter(root)
    root.mainloop()