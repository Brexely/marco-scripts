# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a scientific data analysis and visualization codebase for materials science research (Master's thesis). It contains interactive GUI applications for analyzing and plotting spectroscopy data (FTIR, XRD, UV-Vis, PL, PDF) and experimental data (CO2 capture, H2 photocatalysis).

## Architecture

### Core Pattern
Each analysis tool follows a consistent architecture:
- **GUI Framework**: PyQt5 (`QMainWindow`) or tkinter (`Tk`/`Toplevel`)
- **Plotting**: Matplotlib with embedded canvas (`FigureCanvasTkAgg` for tkinter, native `plt.subplots` for PyQt5)
- **Data Processing**: Pandas for CSV parsing, NumPy for numerical operations, SciPy for signal processing
- **Export**: Wiley-compliant figure export (600 DPI, single/double column, PDF+TIFF)

### Shared Conventions

**University of Vienna Color Palette** (CMYK-safe, colorblind-accessible):
```python
UNIWIEN_COLORS = [
    "#002147",  # dark navy
    "#005F83",  # teal
    "#4E7AB1",  # mid-blue
    "#8FB339",  # olive-green
    "#FFCC00",  # yellow
    "#6D6E70",  # mid-grey
    "#FF9D00",  # amber
    "#D71920",  # red (reserved for QY/AQE secondary axis)
]
```

**Wiley Export Constants** (required for all figure exports):
```python
SINGLE_W_MM = 85   # 85 mm single-column
DOUBLE_W_MM = 170  # 170 mm double-column
DEFAULT_H_MM = 65  # 65 mm default height
```

**Matplotlib Style** (`apply_wiley_style()` in most files):
- Font: Arial, 7-8 pt
- Lines: 0.75 pt traces, 0.5 pt spines
- DPI: 150 (preview), 600 (export)
- Grid: disabled
- Spines: top/right usually hidden (except XRD which uses full box)

### File Organization

| File | Technique | Framework | Key Features |
|------|-----------|-----------|--------------|
| `converter.py` | FTIR | PyQt5 | OPUS binary support, chemical formula subscripting |
| `XRD Plotter` | XRD | PyQt5 | ALS baseline, Savitzky-Golay, 3D plots, stacked/overlap modes |
| `UV` | UV-Vis/DRS | tkinter | Kubelka-Munk conversions, AQE overlay on secondary axis |
| `DRS plot` | UV-Vis/DRS | tkinter | Same as UV but tkinter-based (legacy) |
| `PL Plot` | Photoluminescence | PyQt5 | Wavelength auto-conversion (m→nm) |
| `Tauc` | Band gap analysis | tkinter | Tauc plot fitting (direct/indirect), manual fit range |
| `PDF Plotter.py` | Pair distribution | tkinter | Pristine/doped subtraction, difference amplification |
| `Flow` | Photocatalysis H2 | tkinter | Peak integration with interactive baseline correction |
| `Scripts for CO2/ESP32.py` | CO2 sensor | matplotlib | Real-time HTTP polling from ESP32, event marking |

### Data Format Handling

**FTIR** (`converter.py`):
- OPUS binary files (`.0`, `.spc`) via `opusFC` library
- Plain text two-column files (wavenumber vs intensity)
- Convention: x-axis displayed high→low (reversed)

**XRD** (`XRD Plotter`):
- Rigaku `.csv` with `[Scan points]` header section
- `.xy`, `.xye`, `.dat`, `.txt` (whitespace-separated)
- `.tsv` (tab-separated)

**UV-Vis/DRS** (`UV`, `DRS plot`):
- CSV with various delimiters (`;`, `\t`, `,`)
- Common format: skip 19 header rows, semicolon delimiter, comma decimal separator
- Auto-detection of reflectance vs absorbance mode

**Conversions Available** (UV-Vis/DRS tools):
- `none`: raw absorbance
- `reflectance_to_absorbance`: A = -log₁₀(R)
- `reflectance_to_fr`: Kubelka-Munk F(R) = (1-R)²/(2R)
- `reflectance_to_absorbance_km`: pseudo-absorbance from KM
- `absorbance_to_reflectance_km`: estimate F(R) from absorbance

### Signal Processing

**ALS Baseline Correction** (XRD):
```python
from scipy import sparse
from scipy.sparse.linalg import spsolve
def als_baseline(intensity, lam=1e5, p=0.01, n_iter=10)
```

**Savitzky-Golay Smoothing** (XRD, Tauc):
```python
from scipy.signal import savgol_filter
savgol_filter(intensity, window_length=wl, polyorder=po)
```

**Peak Detection** (`Flow`):
```python
from scipy.signal import find_peaks
find_peaks(y, height=threshold, distance=min_distance, prominence=prominence)
```

### GUI Patterns

**PyQt5 Pattern** (converter.py, XRD Plotter, PL Plot):
```python
class Plotter(QMainWindow):
    def __init__(self):
        super().__init__()
        self.file_list: list[dict] = []  # path, color, label
        self._build_ui()
    
    def _build_ui(self):
        # QVBoxLayout central widget
        # QListWidget for file management
        # QGroupBox for control sections
```

**Tkinter Pattern** (Flow, Tauc, PDF Plotter):
```python
class App(tk.Tk):  # or Toplevel
    def __init__(self):
        super().__init__()
        self.fig, self.ax = plt.subplots()
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack()
```

### Key Interactions

**File List Management** (all PyQt5 tools):
- Drag-drop reordering: `list_widget.setDragDropMode(QListWidget.InternalMove)`
- Color assignment: cycles through `UNIWIEN_COLORS`
- Label editing: `QInputDialog.getText()` for custom legend entries

**Interactive Peak Editing** (`Flow`):
- Arrow keys: adjust peak boundaries (←→ left, ↑→ right)
- Enter: confirm peak and calculate integration
- n/p: next/previous peak
- Esc: close plot

**Export Dialog** (most tools):
1. Prompt for figure number → `Figure{n}.pdf` / `Figure{n}.tiff`
2. Single (85mm) vs double (170mm) column width
3. Draft (300 DPI) vs final (600 DPI)
4. Output directory selection

## Running the Applications

All scripts are standalone executables. No build step required.

```bash
# FTIR plotter
python converter.py

# XRD plotter
python "XRD Plotter"

# UV-Vis/DRS (tkinter version)
python UV

# Photoluminescence
python "PL Plot"

# Band gap analysis
python Tauc

# PDF analysis
python "PDF Plotter.py"

# Photocatalysis flow analysis
python Flow

# CO2 monitor (requires ESP32 on network)
python "Scripts for CO2/ESP32.py"
```

### Building Executables

PyInstaller spec files provided for some tools (e.g., `ESP32.spec`):

```bash
# One-file executable (keep console for logs)
pyinstaller --onefile "Scripts for CO2/ESP32.py"

# Or using spec file
pyinstaller ESP32.spec
```

## Dependencies

Core stack:
```
numpy, pandas, matplotlib, scipy
PyQt5 (for newer tools)
tkinter (usually built-in)
opusFC (for FTIR OPUS files)
requests (for ESP32 CO2 monitor)
```

Optional:
```
pyinstaller (for building .exe)
```

## Common Tasks

### Adding a New Spectroscopy Tool

1. Copy `converter.py` (PyQt5) or `UV` (tkinter) as template
2. Update `parse_data_file()` for your file format
3. Keep `apply_wiley_style()` and `save_figure()` for export compliance
4. Use `UNIWIEN_COLORS` for color cycling
5. Implement drag-drop file reordering if using PyQt5

### Adding New Data Format Support

Update `parse_data_file()` or equivalent to handle:
- File extension detection (`.xy`, `.dat`, etc.)
- Delimiter guessing (try `\t`, `;`, `,`, whitespace)
- Encoding handling (`utf-8`, `latin1`)
- Header skip logic (some instruments add metadata rows)

### Export Compliance Checklist

For publication-ready figures:
- Call `save_figure()` with `dpi=600`
- Single column: 85mm width; Double column: 170mm width
- Fonts must be embedded (Arial)
- TIFF with LZW compression keeps files under 10MB

## Notes

- This is research code, not production software. Each tool evolved independently.
- Some duplicate code exists between files (Wiley export utils are inlined in each file rather than shared module).
- CO2 monitor (`ESP32.py`) requires connection to ESP32 WiFi network (192.168.4.x) and polls HTTP endpoint at `192.168.4.1/json`.
- `Flow` and `Flow Long term` include interactive peak integration with keyboard controls documented in the code.
