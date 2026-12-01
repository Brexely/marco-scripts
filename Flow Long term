import tkinter as tk
from tkinter import filedialog
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# 1. Select the data file
root = tk.Tk()
root.withdraw()

file_path = filedialog.askopenfilename(
    title="Select Emerson data file",
    filetypes=[
        ("Log files", "*.LOG *.log"),
        ("Text files", "*.txt"),
        ("All files", "*.*"),
    ],
)

root.destroy()

if not file_path:
    raise SystemExit("No file selected.")

file_path = Path(file_path)

# 2. Load data
cols = [
    "Date", "Time", "Ch1_ppm", "Status1", "Ch2_ppm", "Status2",
    "Ch3_ppm", "Status3", "Ch4_ppm", "Status4",
]

df = pd.read_csv(
    file_path,
    sep="\t",
    names=cols,
    comment="#",
    skip_blank_lines=True,
)

# 3. Process timestamps and calculate hours from start
df["Timestamp"] = pd.to_datetime(
    df["Date"] + " " + df["Time"],
    format="%m/%d/%Y %H:%M:%S",
)
df = df.sort_values("Timestamp").reset_index(drop=True)

start_time = df["Timestamp"].iloc[0]
df["Time_h"] = (
    df["Timestamp"] - start_time
).dt.total_seconds() / 3600.0

# 4. Baseline correction: centered rolling minimum
df["Ch3_ppm"] = pd.to_numeric(df["Ch3_ppm"], errors="coerce")
df["Baseline"] = df["Ch3_ppm"].rolling(
    window=1000,
    center=True,
    min_periods=1,
).min()

# 5. Calculate H2 production
flow_rate = 100  # mL/min

df["Ch3_ppm_corrected"] = (
    df["Ch3_ppm"] - df["Baseline"]
).clip(lower=0)

df["H2_umol_per_h"] = (
    df["Ch3_ppm_corrected"] * flow_rate
) / 407.5

# 6. Save processed data beside the input file
output_path = file_path.with_name(
    f"{file_path.stem}_H2_production_processed.csv"
)
df.to_csv(output_path, index=False)
print(f"Saved: {output_path}")

# 7. Plot
fig, ax = plt.subplots(figsize=(12, 8))

ax.plot(
    df["Time_h"],
    df["H2_umol_per_h"],
    color="green",
    label=r"$H_2$ Production",
)
ax.set_xlabel("Time (hours)", fontsize=12)
ax.set_ylabel(r"$H_2$ ($\mu$mol/h)", fontsize=12)
ax.set_title(
    r"$H_2$ Production Over Time (Baseline Corrected)",
    fontsize=14,
)
ax.legend()
ax.grid(True, which="both", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()