"""
CO2 Live Plotter - Arduino Due (Senseair K33 ICB, sketch k33_due.ino)
=====================================================================
Same tool as the S8 version, for the K33 on the Due. The Due sketch prints one
raw CO2 value per line; this script multiplies it by --scale to get ppm.
Check the scale once in room air (raw ~420 -> --scale 1, raw ~42 -> --scale 10).

Reads CO2 values from the Arduino over serial, logs them to CSV and plots
them live. Events are free-text marks, so the same tool works for voltage
steps, light switching, bypass tests, sham runs, etc.

What you can do on the figure
-----------------------------
  Preset buttons   one click marks an event with that label
  Label box + Mark type any label, press Enter or click Mark
  Undo             removes the last mark (misclicks)
  Baseline         sets the baseline to the mean of the last N seconds
  Zero (N2)        while flowing pure N2: takes the mean raw reading of the
                   last N seconds as the sensor offset, so N2 reads 0 ppm.
                   Software only, applied from that moment on. Click again
                   to re-zero. Refused if the reading is clearly not N2.
  Calibrate        sends CAL to the Arduino and logs that it happened
                   (clears the software zero, since the raw reading moves)
  Save             saves the figure (PDF + PNG) without the buttons

Files written
-------------
  <name>.csv          timestamp, co2_ppm, event, co2_raw_ppm  (one row per sample)
                      co2_ppm = raw - zero offset; equal to raw until you zero
  <name>_events.csv   one row per mark, with the exact click time, the
                      segment duration and the CO2 taken up in that segment

Uptake is integrated against the baseline:
  uptake = -integral(ppm - baseline) dt * flow / Vm      (positive = captured)

Usage
-----
    python co2_live_plotter_k33.py                 (finds the Due, asks for a run name)
    python co2_live_plotter_k33.py --scale 10      (if the K33 reports in 10-ppm steps)
    python co2_live_plotter_k33.py --port COM3 --flow 20 --note "pyridine cloth, 420 ppm mix"
    python co2_live_plotter_k33.py --presets="-0.5 V,+0.5 V,0 V,OCP"
    python co2_live_plotter_k33.py --demo          (no Arduino, simulated data)

Note: write presets that start with a minus sign as --presets="..." (with
the equals sign), otherwise the shell hands them to argparse as an option.
"""

import sys
import csv
import time
import random
import argparse
import threading
from datetime import datetime
from pathlib import Path
from collections import deque

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, TextBox
import matplotlib.animation as animation

# -- Journal style -------------------------------------------------------------
matplotlib.rcParams.update({
    "font.family":        "sans-serif",
    "font.sans-serif":    ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size":          8,
    "axes.labelsize":     8,
    "axes.titlesize":     8,
    "xtick.labelsize":    7,
    "ytick.labelsize":    7,
    "legend.fontsize":    7,
    "axes.linewidth":     0.75,
    "xtick.major.width":  0.75,
    "ytick.major.width":  0.75,
    "xtick.major.size":   3.0,
    "ytick.major.size":   3.0,
    "xtick.direction":    "in",
    "ytick.direction":    "in",
    "lines.linewidth":    1.0,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
    "figure.dpi":         150,
    "savefig.dpi":        300,
    "savefig.bbox":       "tight",
    "savefig.pad_inches": 0.02,
    "axes.grid":          False,
})

CO2_MIN_PPM   = -32768.0         # log everything the sensor can report; clip to 0 later in analysis
CO2_MAX_PPM   = 300000.0         # K33 ICB measures up to 30 %vol
ZERO_MAX_PPM  = 300.0            # refuse to zero if any raw reading in the window is above this
MAX_POINTS    = 50000            # about 14 h at 1 Hz
MOLAR_VOLUME  = 24.47            # L/mol at 25 C, 1 atm
LINE_COLOR    = "#1a7a3f"
PALETTE       = ["#1f77b4", "#d62728", "#9467bd", "#ff7f0e",
                 "#17becf", "#8c564b", "#e377c2", "#7f7f7f"]
# Labels that mean "nothing applied": marked with a line but not shaded.
NEUTRAL       = {"off", "ocp", "open", "open circuit", "stop", "end"}

_trapz = np.trapezoid


def fmt_ppm(x):
    """420.0 -> '420', 12.30 -> '12.3' (keeps the CSV identical until you zero)."""
    return f"{x:.1f}".rstrip("0").rstrip(".")


# -- Serial helpers ------------------------------------------------------------
def find_due_port():
    """Prefer the Due's native USB port (the sketch talks there), then any Arduino."""
    import serial.tools.list_ports
    ports = list(serial.tools.list_ports.comports())

    def score(port):
        desc = f"{port.description or ''} {port.manufacturer or ''}".lower()
        if port.vid in (0x2341, 0x2A03) and port.pid == 0x003E:
            return 3                     # Due native USB port
        if port.vid in (0x2341, 0x2A03):
            return 2
        if "arduino" in desc or "due" in desc or "acm" in port.device.lower():
            return 1
        return 0

    ranked = sorted(ports, key=score, reverse=True)
    if not ranked or score(ranked[0]) == 0:
        return None
    best = ranked[0]
    if best.pid == 0x003D:
        print("[logger] Note: found the Due's PROGRAMMING port; the K33 sketch "
              "sends its data on the NATIVE USB port.")
    return best.device


class DemoSerial:
    """Stand-in for the Arduino so the interface can be tried without hardware.
    Starts in 'N2' (around 15 ppm) for 60 s, then steps to 420 ppm, so the
    Zero button can be tried in the first minute."""

    def __init__(self, rate_hz=1.0):
        self.dt = 1.0 / rate_hz
        self.level = 15.0
        self.t_start = time.time()

    def readline(self):
        time.sleep(self.dt)
        target = 15.0 if time.time() - self.t_start < 60 else 420.0
        self.level += 0.2 * (target - self.level) + random.uniform(-0.6, 0.6)
        return f"{int(round(self.level))}\n".encode()

    def write(self, _):
        self.level = 400.0

    def flush(self):
        pass

    def close(self):
        pass


# -- Application ---------------------------------------------------------------
class Plotter:
    def __init__(self, ser, outfile, flow_ml_min, baseline_window, note="", scale=1.0):
        self.ser = ser
        self.scale = scale
        self.outfile = Path(outfile)
        self.events_file = self.outfile.with_name(self.outfile.stem + "_events.csv")
        self.flow = flow_ml_min
        self.baseline_window = baseline_window
        self.note = note

        self.lock = threading.RLock()
        self.t = deque(maxlen=MAX_POINTS)
        self.ppm = deque(maxlen=MAX_POINTS)      # corrected (raw - offset)
        self.raw = deque(maxlen=MAX_POINTS)      # as reported by the sensor
        self.offset = 0.0                        # software zero, ppm
        self.marks = []          # dicts: time, elapsed, ppm, label
        self.system = []         # same shape, for CAL / BASELINE / ZERO / START
        self.queue = []          # labels waiting for the next sample row
        self.baselines = []      # (elapsed, ppm or None); None after CAL / ZERO
        self.t0 = None
        self.n_rows = 0
        self.stop = False
        self._line = None        # persistent trace, updated with set_data
        self._deco = []          # marks / baselines, rebuilt every frame

        self.csv_file = open(self.outfile, "w", newline="")
        self.writer = csv.writer(self.csv_file)
        self.writer.writerow(["timestamp", "co2_ppm", "event", "co2_raw_ppm"])

        # nmol of CO2 per ppm*s at this flow
        self.k_nmol = self.flow / 60.0 * 1e-6 / (MOLAR_VOLUME * 1000.0) * 1e9

    # ---- baseline bookkeeping ------------------------------------------------
    @property
    def baseline(self):
        return self.baselines[-1][1] if self.baselines else None

    def baseline_at(self, t):
        """Baseline in effect at time t (the first one set, if t is earlier)."""
        if not self.baselines:
            return None
        value = self.baselines[0][1]
        for when, v in self.baselines:
            if when <= t:
                value = v
        return value

    # ---- data in -------------------------------------------------------------
    def handle_sample(self, raw):
        now = datetime.now()
        with self.lock:
            first = self.t0 is None
            if first:
                self.t0 = now
            secs = (now - self.t0).total_seconds()
            ppm = round(raw - self.offset, 1)
            self.t.append(secs)
            self.ppm.append(ppm)
            self.raw.append(raw)
            label = " | ".join(self.queue)
            self.queue.clear()
            self.writer.writerow([now.strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                                  fmt_ppm(ppm), label, raw])
            self.csv_file.flush()
            self.n_rows += 1
            if first:
                self.system.append(dict(time=now, elapsed=0.0, ppm=ppm, label="START"))
            zeroed = self.offset != 0.0
        if first:
            self.write_events()
        flag = f"  <- {label}" if label else ""
        rawtxt = f"  (raw {raw})" if zeroed else ""
        print(f"  t={secs:8.1f}s  CO2={ppm:8.1f} ppm{rawtxt}{flag}")

    def serial_loop(self):
        while not self.stop:
            try:
                line = self.ser.readline().decode("utf-8", errors="ignore").strip()
            except Exception:
                break
            if not line:
                continue
            try:
                ppm = int(line) * self.scale
            except ValueError:
                if line.startswith("[arduino]"):
                    line = line[len("[arduino]"):].strip()
                print(f"  [arduino] {line}")
                continue
            if ppm == int(ppm):
                ppm = int(ppm)
            if CO2_MIN_PPM <= ppm <= CO2_MAX_PPM:
                self.handle_sample(ppm)

    # ---- events --------------------------------------------------------------
    def _stamp(self, label):
        """Event record at the moment of the click, not at the next sample."""
        now = datetime.now()
        if self.t0 is None:
            return None
        return dict(time=now, elapsed=(now - self.t0).total_seconds(),
                    ppm=self.ppm[-1] if self.ppm else None, label=label)

    def mark(self, label):
        label = (label or "").strip()
        if not label:
            return
        with self.lock:
            ev = self._stamp(label)
            if ev is None:
                print("  [event] No data yet, mark ignored")
                return
            previous = self.marks[-1] if self.marks else None
            self.marks.append(ev)
            self.queue.append(label)
        if previous is not None:
            up = self.uptake_umol(previous["elapsed"], ev["elapsed"])
            extra = "" if up is None else f", uptake {up:+.3f} umol"
            print(f"  [segment] '{previous['label']}' lasted "
                  f"{ev['elapsed'] - previous['elapsed']:.0f} s{extra}")
        print(f"  [event] '{label}' at t={ev['elapsed']:.1f} s")
        self.write_events()

    def undo(self):
        with self.lock:
            if not self.marks:
                return
            ev = self.marks.pop()
            self.queue.append(f"UNDO {ev['label']}")
        print(f"  [event] Removed '{ev['label']}' (t={ev['elapsed']:.1f} s)")
        self.write_events()

    def set_baseline(self):
        with self.lock:
            if not self.t:
                return
            t = np.asarray(self.t)
            c = np.asarray(self.ppm, dtype=float)
            sel = t >= t[-1] - self.baseline_window
            value = float(c[sel].mean())
            spread = float(c[sel].max() - c[sel].min())
            ev = self._stamp(f"BASELINE {value:.1f} ppm")
            self.baselines.append((ev["elapsed"], value))
            self.system.append(ev)
            self.queue.append(ev["label"])
        print(f"  [baseline] {self.baseline:.1f} ppm from the last "
              f"{self.baseline_window:.0f} s (spread {spread:.0f} ppm)")
        self.write_events()

    def zero(self):
        """Software zero under pure N2: offset = mean raw reading of the window."""
        with self.lock:
            if not self.t:
                print("  [zero] No data yet")
                return
            t = np.asarray(self.t)
            r = np.asarray(self.raw, dtype=float)
            sel = t >= t[-1] - self.baseline_window
            value = round(float(r[sel].mean()), 1)
            spread = float(r[sel].max() - r[sel].min())
            n = int(sel.sum())
            if r[sel].max() > ZERO_MAX_PPM:
                print(f"  [zero] Refused: raw reading up to {r[sel].max():.0f} ppm in the last "
                      f"{self.baseline_window:.0f} s (limit {ZERO_MAX_PPM:.0f}). "
                      f"Is the line really on pure N2 and flushed?")
                return
            old = self.offset
            self.offset = value
            ev = self._stamp(f"ZERO offset {value:+.1f} ppm (N2)")
            self.system.append(ev)
            self.queue.append(ev["label"])
            # any baseline set before was in the old frame
            self.baselines.append((ev["elapsed"], None))
        print(f"  [zero] Offset {old:+.1f} -> {value:+.1f} ppm from {n} samples "
              f"(spread {spread:.0f} ppm). Applies from now on; set the baseline again.")
        if spread > 20:
            print("  [zero] Spread is large, the reading may not have settled yet.")
        self.write_events()

    def calibrate(self):
        try:
            self.ser.write(b"CAL\n")
            self.ser.flush()
        except Exception as e:
            print(f"  [error] Failed to send calibration command: {e}")
            return
        with self.lock:
            had_zero = self.offset != 0.0
            self.offset = 0.0
            ev = self._stamp("CAL sent")
            if ev is not None:
                self.system.append(ev)
                self.queue.append("CAL sent" + (" | ZERO cleared" if had_zero else ""))
                self.baselines.append((ev["elapsed"], None))
        extra = " Software zero cleared." if had_zero else ""
        print(f"  [action] CAL sent. The reading shifts, so set the baseline again.{extra}")
        self.write_events()

    # ---- numbers -------------------------------------------------------------
    def uptake_umol(self, t_start, t_end):
        """CO2 taken up between two times, in umol (positive = captured)."""
        with self.lock:
            base = self.baseline_at(t_start)
            if base is None or len(self.t) < 2:
                return None
            t = np.asarray(self.t)
            c = np.asarray(self.ppm, dtype=float)
        sel = (t >= t_start) & (t <= t_end)
        if sel.sum() < 2:
            return 0.0
        return float(-_trapz(c[sel] - base, t[sel]) * self.k_nmol / 1000.0) + 0.0

    def write_events(self):
        """Rewrite the events file. It is small, and this keeps Undo honest."""
        with self.lock:
            marks = list(self.marks)
            system = list(self.system)
            t_last = self.t[-1] if self.t else 0.0
        rows = []
        for ev in system:
            rows.append((ev["elapsed"], [ev["time"].strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                         f"{ev['elapsed']:.3f}", ev["ppm"], "system", ev["label"],
                         "", "", "", ""]))
        for i, ev in enumerate(marks):
            end = marks[i + 1]["elapsed"] if i + 1 < len(marks) else t_last
            up = self.uptake_umol(ev["elapsed"], end)
            baseline = self.baseline_at(ev["elapsed"])
            rows.append((ev["elapsed"], [ev["time"].strftime("%Y-%m-%d %H:%M:%S.%f")[:-3],
                         f"{ev['elapsed']:.3f}", ev["ppm"], "mark", ev["label"],
                         f"{max(end - ev['elapsed'], 0.0):.1f}",
                         "" if up is None else f"{up:.4f}",
                         "" if baseline is None else f"{baseline:.1f}", ""]))
        rows.sort(key=lambda r: r[0])
        with open(self.events_file, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["timestamp", "elapsed_s", "co2_ppm", "kind", "label",
                        "segment_s", "uptake_umol", "baseline_ppm", "note"])
            if not any(r[1][4] == "START" for r in rows):
                w.writerow(["", "", "", "system", "INFO", "", "", "",
                            f"flow {self.flow} mL/min; {self.note}"])
            for _, r in rows:
                if r[4] == "START":
                    r[8] = f"flow {self.flow} mL/min; {self.note}"
                w.writerow(r)

    # ---- drawing -------------------------------------------------------------
    def status_text(self):
        if not self.t:
            return "Waiting for data..."
        parts = [f"{fmt_ppm(self.ppm[-1])} ppm"]
        if self.offset != 0.0:
            parts.append(f"zero {self.offset:+.1f} (raw {self.raw[-1]})")
        if self.baseline is None:
            parts.append("no baseline set")
        else:
            parts.append(f"baseline {self.baseline:.1f}")
            parts.append(f"\u0394 {self.ppm[-1] - self.baseline:+.0f} ppm")
            if self.marks:
                ev = self.marks[-1]
                up = self.uptake_umol(ev["elapsed"], self.t[-1])
                if up is not None:
                    parts.append(f"since '{ev['label']}' ({self.t[-1] - ev['elapsed']:.0f} s): "
                                 f"uptake {up:+.3f} \u00b5mol")
        return "   |   ".join(parts)

    def draw(self, ax, status=None):
        with self.lock:
            xs = list(self.t)
            ys = list(self.ppm)
            marks = list(self.marks)
            baselines = list(self.baselines)
            text = self.status_text()
        if status is not None:
            status.set_text(text)
        if len(xs) < 2:
            return

        # Keep the axes and the (up to 50k-point) trace between frames; only the
        # few decoration artists are recreated. Much cheaper than ax.cla().
        if self._line is None or self._line.axes is not ax:
            ax.cla()
            ax.set_ylabel("CO$_2$ concentration (ppm)", labelpad=4)
            ax.set_xlabel("Time (s)", labelpad=4)
            ax.tick_params(which="both", top=False, right=False)
            (self._line,) = ax.plot([], [], color=LINE_COLOR, linewidth=1.0, zorder=3)
            self._deco = []
        self._line.set_data(xs, ys)
        for artist in self._deco:
            artist.remove()
        deco = self._deco = []

        for i, (when, value) in enumerate(baselines):
            if value is None:
                continue
            start = xs[0] if i == 0 else when
            end = baselines[i + 1][0] if i + 1 < len(baselines) else xs[-1]
            deco.append(ax.hlines(value, start, end, color="#555555", linewidth=0.7,
                                  linestyle=":", zorder=2))

        colors = {}
        for ev in marks:
            colors.setdefault(ev["label"], PALETTE[len(colors) % len(PALETTE)])

        trans = ax.get_xaxis_transform()     # x in data units, y in axes units
        for i, ev in enumerate(marks):
            col = colors[ev["label"]]
            end = marks[i + 1]["elapsed"] if i + 1 < len(marks) else xs[-1]
            deco.append(ax.axvline(ev["elapsed"], color=col, linewidth=0.8,
                                   linestyle="--", alpha=0.8, zorder=4))
            if ev["label"].lower() not in NEUTRAL and end > ev["elapsed"]:
                deco.append(ax.axvspan(ev["elapsed"], end, color=col, alpha=0.08,
                                       zorder=1))
            deco.append(ax.text(ev["elapsed"], 0.99, f" {ev['label']}", transform=trans,
                                rotation=90, va="top", ha="left", fontsize=6.5,
                                color=col, zorder=5, clip_on=True))
            if ev["ppm"] is not None:
                deco.extend(ax.plot(ev["elapsed"], ev["ppm"], marker="o", color=col,
                                    markersize=3.5, zorder=6))
        ax.relim()
        ax.autoscale_view()

    # ---- shutdown ------------------------------------------------------------
    def close(self):
        self.stop = True
        self.write_events()
        try:
            self.ser.close()
        except Exception:
            pass
        self.csv_file.close()
        print(f"\n[logger] Saved {self.n_rows} samples -> {self.outfile.resolve()}")
        print(f"[logger] Events            -> {self.events_file.resolve()}")


# -- Figure and controls -------------------------------------------------------
def build_figure(app, presets, interval_ms):
    fig = plt.figure(figsize=(8.5, 5.0))
    fig.patch.set_facecolor("white")
    ax = fig.add_axes([0.09, 0.36, 0.88, 0.55])
    status = fig.text(0.09, 0.955, "Waiting for data...", fontsize=7.5,
                      ha="left", va="center", color="#222222")

    controls = []
    keep = []          # widgets must stay referenced or they stop responding

    # Row 1: preset marks
    presets = [p for p in presets if p][:8]
    if presets:
        left, right, gap = 0.09, 0.97, 0.01
        width = (right - left - gap * (len(presets) - 1)) / len(presets)
        for i, label in enumerate(presets):
            a = fig.add_axes([left + i * (width + gap), 0.165, width, 0.075])
            b = Button(a, label, color="#eef2f7", hovercolor="#cfdcec")
            b.label.set_fontsize(7.5)
            b.on_clicked(lambda _evt, lab=label: app.mark(lab))
            controls.append(a)
            keep.append(b)

    # Row 2: free label, mark, undo, baseline, zero, calibrate, save
    a_txt = fig.add_axes([0.15, 0.05, 0.18, 0.075])
    box = TextBox(a_txt, "Label ", initial="")
    box.label.set_fontsize(7.5)

    def submit(text):
        if text.strip():
            app.mark(text)
            box.set_val("")

    box.on_submit(submit)
    controls.append(a_txt)
    keep.append(box)

    def add_button(rect, text, callback, color, hover):
        a = fig.add_axes(rect)
        b = Button(a, text, color=color, hovercolor=hover)
        b.label.set_fontsize(7.5)
        b.on_clicked(callback)
        controls.append(a)
        keep.append(b)

    def save(_evt):
        for a in controls:
            a.set_visible(False)
        status.set_visible(False)
        app.draw(ax)
        fig.canvas.draw()
        stem = app.outfile.with_suffix("")
        fig.savefig(f"{stem}.pdf", format="pdf")
        fig.savefig(f"{stem}.png", format="png", dpi=300)
        print(f"[fig] Saved -> {Path(str(stem) + '.pdf').resolve()}")
        print(f"[fig] Saved -> {Path(str(stem) + '.png').resolve()}")
        for a in controls:
            a.set_visible(True)
        status.set_visible(True)
        fig.canvas.draw_idle()

    add_button([0.34, 0.05, 0.07, 0.075], "Mark", lambda _e: submit(box.text),
               "#d5f0e0", "#a8dbb9")
    add_button([0.42, 0.05, 0.07, 0.075], "Undo", lambda _e: app.undo(),
               "#fadadd", "#f5a8ae")
    add_button([0.50, 0.05, 0.12, 0.075], f"Baseline ({app.baseline_window:.0f} s)",
               lambda _e: app.set_baseline(), "#fff3cd", "#ffe08a")
    add_button([0.63, 0.05, 0.10, 0.075], "Zero (N$_2$)", lambda _e: app.zero(),
               "#e6e0f5", "#c9bdec")
    add_button([0.74, 0.05, 0.11, 0.075], "Calibrate", lambda _e: app.calibrate(),
               "#d9e6f2", "#adcde8")
    add_button([0.86, 0.05, 0.11, 0.075], "Save", save, "#e8e8e8", "#cccccc")

    ani = animation.FuncAnimation(fig, lambda _frame: app.draw(ax, status),
                                  interval=interval_ms, cache_frame_data=False)
    keep.append(ani)
    fig._keep = keep
    return fig, ax, status


# -- Run name ------------------------------------------------------------------
def unique_path(path):
    """Never overwrite an earlier run: add _2, _3, ... if the name is taken."""
    path = Path(path)
    events = lambda p: p.with_name(p.stem + "_events.csv")
    candidate, n = path, 2
    while candidate.exists() or events(candidate).exists():
        candidate = path.with_name(f"{path.stem}_{n}{path.suffix}")
        n += 1
    return candidate


def ask_run_name():
    """Ask for the run name in the terminal. Empty input falls back to a timestamp."""
    fallback = f"co2_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    try:
        name = input("Run name (Enter for a timestamp name): ").strip()
    except EOFError:
        name = ""
    name = "".join("_" if ch in '<>:"/\\|?*' else ch for ch in name).strip(" .")
    if name.lower().endswith(".csv"):
        name = name[:-4]
    path = unique_path(Path(f"{name or fallback}.csv"))
    if name and path.stem != name:
        print(f"[logger] '{name}.csv' already exists, using '{path.name}'")
    return path


# -- Main ----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description="CO2 live plotter for Arduino Due + Senseair K33")
    parser.add_argument("--port", default=None)
    parser.add_argument("--baud", default=9600, type=int)
    parser.add_argument("--output", default=None,
                        help="Output CSV. If omitted, the script asks for a run name")
    parser.add_argument("--interval", default=500, type=int,
                        help="Plot refresh interval in ms (default 500)")
    parser.add_argument("--presets", default="-0.5 V,+0.5 V,0 V,OCP,bypass,sham",
                        help="Comma-separated labels for the quick-mark buttons")
    parser.add_argument("--flow", default=20.0, type=float,
                        help="Gas flow in mL/min, used for the uptake numbers (default 20)")
    parser.add_argument("--baseline-window", default=60.0, type=float,
                        help="Seconds averaged by the Baseline and Zero buttons (default 60)")
    parser.add_argument("--note", default="",
                        help="Free text stored with the run, e.g. cell and gas")
    parser.add_argument("--scale", default=1.0, type=float,
                        help="ppm per raw count from the K33 (default 1; use 10 if room air reads ~42)")
    parser.add_argument("--demo", action="store_true",
                        help="Run with simulated data instead of the Arduino")
    args = parser.parse_args()

    if args.demo:
        ser, port = DemoSerial(), "demo"
    else:
        try:
            import serial
            import serial.tools.list_ports
        except ImportError:
            print("pyserial not found. Run:   pip install pyserial")
            sys.exit(1)
        port = args.port or find_due_port()
        if not port:
            print("Could not auto-detect Arduino Due. Available ports:")
            for p in serial.tools.list_ports.comports():
                print(f"  {p.device}  --  {p.description}")
            print("Re-run with:   python co2_live_plotter_k33.py --port <port>")
            sys.exit(1)
        try:
            ser = serial.Serial(port, baudrate=args.baud, timeout=2)
        except serial.SerialException as e:
            print(f"Could not open {port}: {e}")
            sys.exit(1)

    outfile = Path(args.output) if args.output else ask_run_name()

    print(f"[logger] Port    : {port}  @  {args.baud} baud")
    print(f"[logger] Output  : {outfile}")
    print(f"[logger] Flow    : {args.flow} mL/min")
    print(f"[logger] Scale   : {args.scale:g} ppm per raw count")
    print(f"[logger] Refresh : {args.interval} ms\n")

    if args.demo:
        args.scale = 1.0
    app = Plotter(ser, outfile, args.flow, args.baseline_window, args.note, args.scale)
    threading.Thread(target=app.serial_loop, daemon=True).start()

    fig, _ax, _status = build_figure(app, args.presets.split(","), args.interval)
    fig.canvas.mpl_connect("close_event", lambda _e: setattr(app, "stop", True))

    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        app.close()


if __name__ == "__main__":
    main()