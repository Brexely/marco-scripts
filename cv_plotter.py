#!/usr/bin/env python3
"""
Electrochemical CV Data Plotter (Multi-file + Multi-overlay)
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import tkinter as tk
from tkinter import filedialog


# =========================
# FILE READING
# =========================
def read_cv_data(filepath):
    with open(filepath, 'r', encoding='utf-16') as f:
        lines = [line.rstrip('\r\n') for line in f.readlines()]
    
    exp_names = [x.strip() for x in lines[3].split(',')]
    data_rows = [line.split(',') for line in lines[6:] if line.strip()]
    
    experiments = {}

    for i, name in enumerate(exp_names):
        if name and 'Scan' in name:
            base = name.rsplit('Scan', 1)[0].strip()
            
            if base not in experiments:
                experiments[base] = []

            voltage, current = [], []

            for row in data_rows:
                try:
                    v = float(row[i])
                    i_val = float(row[i + 1])
                    voltage.append(v)
                    current.append(i_val)
                except:
                    continue

            if voltage:
                experiments[base].append({
                    'voltage': np.array(voltage),
                    'current': np.array(current),
                    'scan': len(experiments[base]) + 1
                })

    return experiments


# =========================
# FILE SELECTION
# =========================
def select_files():
    root = tk.Tk()
    root.withdraw()

    filepaths = filedialog.askopenfilenames(
        title="Select CV CSV files",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
    )

    return list(filepaths)


# =========================
# LOAD ALL DATA
# =========================
def load_all_experiments(filepaths):
    all_data = {}

    for filepath in filepaths:
        try:
            exp_dict = read_cv_data(filepath)
            fname = Path(filepath).name
            print(f"\nLoaded: {fname}")

            for exp_name, scans in exp_dict.items():
                full_name = f"{exp_name} ({fname})"
                all_data[full_name] = scans

        except Exception as e:
            print(f"Error reading {filepath}: {e}")

    return all_data


# =========================
# LIST EXPERIMENTS
# =========================
def list_experiments(all_data):
    print("\n" + "="*70)
    print("AVAILABLE EXPERIMENTS")
    print("="*70)

    for i, (name, scans) in enumerate(all_data.items(), 1):
        print(f"{i:2d}. {name:<60} ({len(scans)} scans)")


# =========================
# SCAN SELECTION LOGIC
# =========================
def get_scan(scans, mode="first"):
    if mode == "first":
        return scans[0]
    elif mode == "last":
        return scans[-2]
    elif mode == "average":
        # Interpolate to common grid
        v_common = scans[0]['voltage']
        currents = []

        for s in scans:
            i_interp = np.interp(v_common, s['voltage'], s['current'])
            currents.append(i_interp)

        avg_current = np.mean(currents, axis=0)

        return {
            'voltage': v_common,
            'current': avg_current
        }


# =========================
# MULTI OVERLAY PLOT
# =========================
def plot_multiple(selected_experiments, scan_mode="first"):
    fig, ax = plt.subplots(figsize=(10, 6))

    colors = plt.cm.tab10(np.linspace(0, 1, len(selected_experiments)))

    for i, (exp_name, scans) in enumerate(selected_experiments):
        scan = get_scan(scans, scan_mode)

        ax.plot(scan['voltage'], scan['current'],
                label=exp_name,
                linewidth=2,
                color=colors[i])

    ax.set_xlabel("Potential (V)")
    ax.set_ylabel("Current (µA)")
    ax.set_title(f"Overlay ({scan_mode} scan)")
    ax.legend()
    ax.grid(True)

    return fig


# =========================
# MAIN
# =========================
def main():
    print("\nSelect your CV files...")
    
    filepaths = select_files()

    if not filepaths:
        print("No files selected.")
        return

    all_data = load_all_experiments(filepaths)

    if not all_data:
        print("No experiments found.")
        return

    while True:
        list_experiments(all_data)

        choice = input("\nSelect experiments (e.g. 1,3,5 or 0 to exit): ").strip()

        if choice == '0':
            break

        try:
            indices = [int(x.strip()) - 1 for x in choice.split(',')]
            keys = list(all_data.keys())
            selected = [(keys[i], all_data[keys[i]]) for i in indices]
        except:
            print("Invalid selection.")
            continue

        print("\nScan mode:")
        print("1. First scan (recommended for CO2 vs N2)")
        print("2. Last scan")
        print("3. Average of all scans")

        mode_choice = input("Select (1-3, default 1): ").strip() or "1"
        scan_mode = {"1": "first", "2": "last", "3": "average"}.get(mode_choice, "first")

        fig = plot_multiple(selected, scan_mode)

        save = input("Save figure? (y/n): ").strip().lower()
        if save == 'y':
            filename = "cv_overlay.png"
            plt.savefig(filename, dpi=300, bbox_inches='tight')
            print(f"Saved: {filename}")

        plt.show()


if __name__ == "__main__":
    main()