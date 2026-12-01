import sys
import numpy as np
import pandas as pd
from pathlib import Path

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout,
    QPushButton, QFileDialog, QListWidget, QListWidgetItem,
    QHBoxLayout, QLabel
)

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


# ─────────────────────────────────────────────
# DATA FUNCTIONS
# ─────────────────────────────────────────────
def load_data(path):
    import numpy as np
    import pandas as pd

    # --- Read file ---
    df = pd.read_csv(path, header=None)

    # First row = header
    df.columns = df.iloc[0]
    df = df.drop(0).reset_index(drop=True)

    df.columns = [str(c).strip() for c in df.columns]

    # --- Convert ---
    df["Relative_time"] = pd.to_numeric(df["Relative_time"], errors="coerce")
    df["Resonance_Frequency"] = pd.to_numeric(df["Resonance_Frequency"], errors="coerce")
    df["Dissipation"] = pd.to_numeric(df["Dissipation"], errors="coerce")

    df = df.dropna(subset=["Relative_time", "Resonance_Frequency"]).reset_index(drop=True)

    if df.empty:
        raise ValueError(f"{path} has no valid data")

    # ─────────────────────────────
    # 🔥 SEGMENT DETECTION
    # ─────────────────────────────
    t = df["Relative_time"].values

    segments = np.zeros(len(t), dtype=int)
    seg_id = 0

    for i in range(1, len(t)):
        if t[i] < t[i - 1]:  # time reset detected
            seg_id += 1
        segments[i] = seg_id

    df["segment"] = segments

    # ─────────────────────────────
    # 🔥 BUILD CONTINUOUS TIME
    # ─────────────────────────────
    continuous_time = np.zeros(len(df))
    offset = 0

    for seg in np.unique(segments):
        mask = segments == seg
        t_seg = df.loc[mask, "Relative_time"].values

        t_shifted = t_seg - t_seg[0] + offset
        continuous_time[mask] = t_shifted

        offset = t_shifted[-1]  # continue from last point

    df["time_cont"] = continuous_time

    # ─────────────────────────────
    # 🔥 Δf + ΔD PER SEGMENT
    # ─────────────────────────────
    df["delta_f"] = 0.0
    df["delta_d"] = 0.0

    for seg in np.unique(segments):
        mask = segments == seg

        f0 = df.loc[mask, "Resonance_Frequency"].iloc[0]
        df.loc[mask, "delta_f"] = df.loc[mask, "Resonance_Frequency"] - f0

        d0 = df.loc[mask, "Dissipation"].iloc[0]
        df.loc[mask, "delta_d"] = df.loc[mask, "Dissipation"] - d0

    return df, "time_cont", "Resonance_Frequency", "Dissipation"
def detect_segments(df, time_col, threshold=1.0):
    t = df[time_col].values
    dt = np.diff(t, prepend=t[0])
    return np.cumsum(dt < -threshold)


# ─────────────────────────────────────────────
# MAIN GUI
# ─────────────────────────────────────────────
class QCMViewer(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("QCM Plotter (PalmSens Style)")
        self.resize(1100, 600)

        self.datasets = []  # store multiple files

        # Layout
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)

        # ── LEFT PANEL ──
        left_panel = QVBoxLayout()

        self.load_btn = QPushButton("Load CSV(s)")
        self.load_btn.clicked.connect(self.load_files)

        self.file_list = QListWidget()
        self.file_list.itemChanged.connect(self.update_plot)

        left_panel.addWidget(self.load_btn)
        left_panel.addWidget(QLabel("Datasets"))
        left_panel.addWidget(self.file_list)

        # ── PLOT AREA ──
        self.figure = Figure()
        self.canvas = FigureCanvas(self.figure)

        layout.addLayout(left_panel, 1)
        layout.addWidget(self.canvas, 3)

    # ─────────────────────────────
    def load_files(self):
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Select CSV files", "", "CSV Files (*.csv)"
        )

        if not paths:
            return

        for path in paths:
            try:
                df, time_col, freq_col, diss_col = load_data(path)

                seg_ids = detect_segments(df, time_col)

                self.datasets.append({
                    "name": Path(path).name,
                    "df": df,
                    "time": time_col,
                    "freq": freq_col,
                    "diss": diss_col,
                    "segments": seg_ids
                })

                item = QListWidgetItem(Path(path).name)
                item.setCheckState(2)
                self.file_list.addItem(item)

            except Exception as e:
                print(f"Error loading {path}: {e}")

        self.update_plot()

    # ─────────────────────────────
    def update_plot(self):
        self.figure.clear()

        ax1 = self.figure.add_subplot(111)
        ax2 = ax1.twinx()

        for i in range(self.file_list.count()):
            item = self.file_list.item(i)

            if item.checkState() == 0:
                continue

            data = self.datasets[i]
            df = data["df"]

            t = df[data["time"]]
            dfreq = df["delta_f"]

            # Plot Δf
            ax1.plot(t, dfreq, label=f"{data['name']} Δf")

            # Plot ΔD if exists
            if data["diss"]:
                ddiss = df["delta_d"]
                ax2.plot(t, ddiss, linestyle="--", label=f"{data['name']} ΔD")

        # Labels
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Δf (Hz)")
        ax2.set_ylabel("ΔD")

        # Style (PalmSens-like)
        ax1.grid(True)
        ax1.legend(loc="upper left")
        ax2.legend(loc="upper right")

        self.canvas.draw()


# ─────────────────────────────────────────────
# RUN APP
# ─────────────────────────────────────────────
if __name__ == "__main__":
    app = QApplication(sys.argv)

    window = QCMViewer()
    window.show()

    sys.exit(app.exec_())