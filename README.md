# Lab data analysis & plotting scripts

Python tools for plotting and analysing materials-chemistry lab data: spectroscopy,
pair distribution functions, electrochemistry, CO₂ sensor logging, QCM, microscopy
and other characterisation. Most tools are small GUIs (PyQt6 or tkinter) that export
figures in Wiley journal format (85 / 170 mm wide, 600 dpi, PDF + TIFF).

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (source .venv/bin/activate on macOS/Linux)
pip install -r requirements.txt
```

Run any tool directly, e.g. `python spectroscopy/xrd_plotter.py`.

## Contents

| Folder | Script | What it does |
|---|---|---|
| `common/` | `wiley_export.py`, `wiley_style.py` | Shared Wiley figure style and export dialogs |
| | `base_plotter.py` | Base PyQt window used by the newer plotters |
| `spectroscopy/` | `ftir_plotter.py`, `ftir_plotter_breezebox.py` | FTIR (OPUS binary or text), stacked/overlay |
| | `xrd_plotter.py` | XRD with ALS baseline, smoothing, normalisation |
| | `uv_vis_converter.py`, `drs_plotter.py` | UV-Vis / DRS with Kubelka–Munk conversions |
| | `tauc_plotter.py` | Tauc band-gap fits |
| | `pl_plotter.py` | Photoluminescence emission |
| | `xps_plotter.py` | XPS spectra |
| `pdf_analysis/` | `pdf_studio.py` | PDF comparison with difference amplification |
| | `dpdf_subtraction.py` | Differential PDF subtraction |
| | `xyz_to_cif.py` | Convert XYZ structures to CIF |
| `electrochemistry/` | `cv_plotter.py` | Multi-file CV overlays |
| | `palmsense_cv_capacitance_gui.py` | CV and differential capacitance GUI for PalmSens exports |
| | `palmsense_cv_extract.py` | Extract currents at a set potential from PalmSens CSVs |
| | `cdl_calc.py` | Double-layer capacitance (Cdl) from Δi/2 vs scan rate, BET-normalised |
| `co2_sensors/` | `senseair_logger.py` | Modbus logger for Senseair S8/S88 sensors |
| | `k33_logger.py`, `k33_live_plotter.py` | Live CO₂ logging for a Senseair K33 on an Arduino Due |
| | `s8_plotter.py` | CO₂ trace analysis and desorption integration |
| | `esp32_s8_plotter.py` (+ `.spec`) | Live CO₂ from an ESP32/ESPEasy over Wi-Fi, with light events |
| | `co2_trace_plotter.py` | Overlay several CO₂ logger CSVs |
| | `flow_peak_integration.py`, `flow_long_term.py` | Flow-cell traces: interactive peak integration, long runs |
| | `serial_sniffer.py` | Dump raw bytes from a serial port |
| `qcm/` | `qcm_plotter.py`, `qcm_gui_plotter.py` | QCM sorption traces |
| `microscopy/` | `sem_montage.py` | Publication SEM montages from Zeiss TIFFs |
| | `sem_edx_grids.py` | EDX map panels from Word reports into a grid |
| | `sem_batch_process.py`, `sem_scalebar.py` | Batch crop / scale-bar processing |
| `characterisation/` | `bet_plotter.py` | BET isotherms from Micromeritics .xls |
| | `tga_plotter.py`, `tga_plotter_breezebox.py` | TGA, normalised to 100 °C |
| | `dls_plotter.py`, `zeta_plotter.py` | DLS and zeta potential |
| `plots/` | `quick_plot.py`, `h2_barplot.py`, `cycling_capacity_barplot.py` | One-off figures |

Measurement data is not part of this repository.
