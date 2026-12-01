"""
Senseair S8 — CO₂ Plotter for Photoswitching Desorption Experiments
=====================================================================
Polls http://192.168.4.1/json  (ESPEasy structured JSON endpoint)
Reads:  Sensors[0] -> TaskValues[0] -> Value

Your PC must be connected to the ESP32 WiFi network (192.168.4.x)

Underflow: values >= 60000 are uint16 wrap-around.
           Treated as negative ppm via val - 65536
           (e.g. 65099 → -437 ppm). Adjust baseline yourself.

Controls:
  [💡 Light ON]   — green ▲ marker + dashed line
  [🌑 Light OFF]  — red   ▼ marker + dashed line
  [💾 Save CSV]   — saves all data + events to co2_log.csv

Build to .exe (keep console for logs — drop --windowed):
  pip install pyinstaller requests matplotlib pandas
  pyinstaller --onefile co2_plotter.py
"""

import threading
import queue
import time
from datetime import datetime
from pathlib import Path

import requests
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.widgets import Button
from matplotlib.lines import Line2D

# ── Configuration ─────────────────────────────────────────────────────────────
ESP_JSON_URL  = "http://192.168.4.1/json"
POLL_INTERVAL = 1.0          # seconds between polls (matches TaskInterval)
UPDATE_MS     = 500          # plot refresh (ms)
MAX_POINTS    = 1200         # rolling window
UNDERFLOW_THR = 60000        # uint16 underflow threshold
OUTPUT_CSV    = "co2_log.csv"
# ─────────────────────────────────────────────────────────────────────────────


# ── HTTP polling thread ───────────────────────────────────────────────────────
class CO2Logger:
    def __init__(self):
        self.q: queue.Queue = queue.Queue()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self): self._thread.start()
    def stop(self):  self._stop.set()

    def _run(self):
        print(f"[http] Polling {ESP_JSON_URL}")
        consecutive_errors = 0
        while not self._stop.is_set():
            try:
                resp = requests.get(ESP_JSON_URL, timeout=3)
                resp.raise_for_status()
                data = resp.json()

                # Navigate: Sensors[0] -> TaskValues[0] -> Value
                val = int(data["Sensors"][0]["TaskValues"][0]["Value"])
                consecutive_errors = 0

                now = datetime.now()
                self.q.put({"raw": val, "_time": now})

                if val >= UNDERFLOW_THR:
                    ppm_display = val - 65536
                    print(f"[data] {now.strftime('%H:%M:%S')}  CO₂ = {ppm_display} ppm  (underflow, raw={val})")
                else:
                    print(f"[data] {now.strftime('%H:%M:%S')}  CO₂ = {val} ppm")

            except requests.exceptions.ConnectionError:
                consecutive_errors += 1
                if consecutive_errors <= 3:
                    print(f"[http] Cannot reach ESP32 at {ESP_JSON_URL}")
                    print("[http] Is your PC connected to the ESP32 WiFi network?")
            except requests.exceptions.Timeout:
                print("[http] Request timed out, retrying…")
            except (KeyError, IndexError, ValueError) as exc:
                print(f"[http] Unexpected JSON structure: {exc}")
            except Exception as exc:
                print(f"[http] Error: {exc}")

            time.sleep(POLL_INTERVAL)


# ── Data store ────────────────────────────────────────────────────────────────
timestamps:  list[datetime] = []
co2_values:  list[float]    = []   # converted ppm (negative if underflow)
raw_values:  list[int]      = []   # original uint16 from sensor
events:      list[dict]     = []


# ── Plot setup ────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 5.5))
fig.patch.set_facecolor("#0d1117")
plt.subplots_adjust(left=0.08, right=0.97, top=0.90, bottom=0.18)

ax.set_facecolor("#161b22")
for spine in ax.spines.values():
    spine.set_edgecolor("#30363d")
ax.tick_params(colors="#8b949e", labelsize=9)
ax.set_ylabel("CO₂  (ppm)", color="#2ecc71", fontsize=11, labelpad=8)
ax.yaxis.label.set_color("#2ecc71")
ax.grid(True, color="#21262d", linewidth=0.7, linestyle="--")
ax.axhline(0, color="#444466", linewidth=0.8, linestyle="-", zorder=1)  # zero line
ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S"))
ax.tick_params(axis="x", rotation=25)

(co2_line,) = ax.plot([], [], color="#2ecc71", linewidth=1.6, zorder=3)

fig.suptitle(
    "Senseair S8  •  CO₂ Capture / Photoswitching Desorption  •  192.168.4.1",
    color="white", fontsize=11, fontweight="bold", y=0.97,
)

legend_handles = [
    Line2D([0], [0], marker="^", color="none", markerfacecolor="#00ff88",
           markeredgecolor="#00ff88", markersize=10, label="Light ON  (370 nm)"),
    Line2D([0], [0], marker="v", color="none", markerfacecolor="#ff4455",
           markeredgecolor="#ff4455", markersize=10, label="Light OFF"),
]
ax.legend(handles=legend_handles, loc="upper right", fontsize=8,
          facecolor="#0d1117", edgecolor="#30363d", labelcolor="white")

status_text = ax.text(
    0.01, 0.97, "Connecting to ESP32…",
    transform=ax.transAxes, color="#8b949e", fontsize=9, va="top",
)


# ── Event helpers ─────────────────────────────────────────────────────────────
def add_light_event(kind: str):
    if not timestamps:
        print("[event] No data yet — wait for first sample.")
        return
    idx    = len(timestamps) - 1
    t      = timestamps[idx]
    y      = co2_values[idx]
    color  = "#00ff88" if kind == "on" else "#ff4455"
    marker = "^"       if kind == "on" else "v"

    ax.plot(t, y, marker=marker, color=color,
            markersize=13, zorder=6, clip_on=False)
    ax.axvline(t, color=color, linewidth=1.0, linestyle=":", alpha=0.55, zorder=2)
    events.append({"time": t, "kind": kind,
                   "sample_idx": idx, "co2_ppm": co2_values[idx],
                   "raw": raw_values[idx]})
    print(f"[event] Light {kind.upper()} @ {t.strftime('%H:%M:%S')}  "
          f"co2={co2_values[idx]:.0f} ppm  raw={raw_values[idx]}")
    fig.canvas.draw_idle()


# ── Buttons ───────────────────────────────────────────────────────────────────
btn_ax_on  = fig.add_axes([0.08, 0.03, 0.18, 0.07])
btn_ax_off = fig.add_axes([0.30, 0.03, 0.18, 0.07])
btn_ax_csv = fig.add_axes([0.74, 0.03, 0.18, 0.07])

_btn_on  = Button(btn_ax_on,  "💡 Light ON",  color="#0d2a1a", hovercolor="#1a4a2a")
_btn_off = Button(btn_ax_off, "🌑 Light OFF", color="#2a0d0d", hovercolor="#4a1a1a")
_btn_csv = Button(btn_ax_csv, "💾 Save CSV",  color="#0d0d2a", hovercolor="#1a1a4a")

for btn in (_btn_on, _btn_off, _btn_csv):
    btn.label.set_color("white")
    btn.label.set_fontsize(10)

def on_light_on(_):  add_light_event("on")
def on_light_off(_): add_light_event("off")

def on_save_csv(_):
    if not timestamps:
        print("[csv] Nothing to save yet.")
        return
    ev_map = {e["sample_idx"]: e["kind"] for e in events}
    df = pd.DataFrame({
        "timestamp":   timestamps,
        "co2_ppm":     co2_values,     # converted (negative if underflow)
        "raw_uint16":  raw_values,     # original sensor value
        "underflow":   [v >= UNDERFLOW_THR for v in raw_values],
        "light_event": [ev_map.get(i, "") for i in range(len(timestamps))],
    })
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"[csv] Saved {len(df)} rows → {Path(OUTPUT_CSV).resolve()}")

_btn_on.on_clicked(on_light_on)
_btn_off.on_clicked(on_light_off)
_btn_csv.on_clicked(on_save_csv)


# ── Update loop ───────────────────────────────────────────────────────────────
def update(_frame=None):
    changed = False
    while not logger.q.empty():
        s   = logger.q.get_nowait()
        t   = s["_time"]
        val = s["raw"]
        timestamps.append(t)
        raw_values.append(val)
        # Convert underflow to negative ppm
        ppm = float(val - 65536) if val >= UNDERFLOW_THR else float(val)
        co2_values.append(ppm)
        changed = True

    if not changed:
        return

    start = max(0, len(timestamps) - MAX_POINTS)
    co2_line.set_data(timestamps[start:], co2_values[start:])
    ax.relim()
    ax.autoscale_view()

    last_ppm = co2_values[-1]
    last_raw = raw_values[-1]
    if last_raw >= UNDERFLOW_THR:
        status_text.set_text(f"Latest: {last_ppm:.0f} ppm  (underflow)")
        status_text.set_color("#ff9900")
    else:
        status_text.set_text(f"Latest: {last_ppm:.0f} ppm")
        status_text.set_color("#2ecc71")

    fig.canvas.draw_idle()


timer = fig.canvas.new_timer(interval=UPDATE_MS)
timer.add_callback(update)


# ── Run ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("─" * 58)
    print("  Senseair S8 CO₂ plotter — photoswitching experiment")
    print(f"  Source:  {ESP_JSON_URL}")
    print("  ⚠  Make sure your PC is on the ESP32 WiFi network!")
    print("  [💡 Light ON]  [🌑 Light OFF]  [💾 Save CSV]")
    print("─" * 58)

    logger = CO2Logger()
    logger.start()
    timer.start()

    try:
        plt.show()
    finally:
        logger.stop()
        print("[info] Done.")