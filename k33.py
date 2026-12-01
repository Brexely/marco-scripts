"""
Live CO2 logger for the Senseair K33 on an Arduino Due (k33_due.ino).

The Due prints one CO2 value per line; lines starting with "[arduino]" are
status messages. This script plots the values live and writes a CSV with the
columns  timestamp, elapsed_s, co2_ppm, light_event.

light_event holds the current state you set with the number keys (focus on
the plot window), e.g. "off", "-0.5 V", "+0.5 V". Each change is also drawn
as a vertical line.

Examples
    python k33_live_logger.py                 # finds the Due automatically
    python k33_live_logger.py --port COM5
    python k33_live_logger.py --port COM5 --out run1.csv --keys "1=-0.5 V" "2=+0.5 V" "0=off"
    python k33_live_logger.py --port COM5 --scale 10      # if raw IR4 is ppm/10

Buttons in the plot window
    Background cal  -> sends CAL: the sensor sets the CURRENT gas to 400 ppm.
                       Only use it with fresh air / reference gas in the cell.
    Info            -> sends INFO: prints meter status and raw value.

Needs: pip install pyserial matplotlib
"""

from __future__ import annotations

import argparse
import csv
import queue
import sys
import threading
import time
from datetime import datetime

import matplotlib.pyplot as plt
import serial
from serial.tools import list_ports
from matplotlib.animation import FuncAnimation
from matplotlib.widgets import Button


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default=None,
                   help="Due native USB port, e.g. COM5 (default: find it automatically)")
    p.add_argument("--baud", type=int, default=115200)
    p.add_argument("--out", default=None, help="CSV file (default: co2_log_<date>_<time>.csv)")
    p.add_argument("--keys", nargs="*", default=["1=-0.5 V", "2=+0.5 V", "0=off"],
                   help='key=label pairs for light_event, e.g. "1=voltage on"')
    p.add_argument("--initial-event", default="off")
    p.add_argument("--scale", type=float, default=1.0,
                   help="multiply the Arduino value by this to get ppm")
    p.add_argument("--window", type=float, default=0,
                   help="show only the last N seconds (0 = everything)")
    return p.parse_args()


ARDUINO_VIDS = {0x2341, 0x2A03}          # Arduino LLC / Arduino SRL
DUE_NATIVE_PID = 0x003E                  # Due native USB port (0x003D = programming port)


def find_port() -> str:
    """Pick the Arduino Due automatically; ask if it is ambiguous."""
    ports = list(list_ports.comports())
    if not ports:
        sys.exit("No serial ports found. Is the Due plugged in (native USB port)?")

    def score(p):
        desc = f"{p.description} {p.manufacturer or ''}".lower()
        if p.vid in ARDUINO_VIDS and p.pid == DUE_NATIVE_PID:
            return 3
        if p.vid in ARDUINO_VIDS:
            return 2
        if "arduino" in desc or "due" in desc:
            return 1
        return 0

    ranked = sorted(ports, key=score, reverse=True)
    best = [p for p in ranked if score(p) == score(ranked[0])]
    if score(ranked[0]) > 0 and len(best) == 1:
        p = best[0]
        print(f"Using {p.device}  ({p.description})")
        if p.pid == 0x003D:
            print("  note: this is the Due's PROGRAMMING port; the sketch talks on the NATIVE port")
        return p.device
    if len(ports) == 1:
        print(f"Using {ports[0].device}  ({ports[0].description})")
        return ports[0].device

    print("Several serial ports found:")
    for i, p in enumerate(ranked):
        print(f"  [{i}] {p.device}  {p.description}")
    choice = input("Number of the port to use: ").strip()
    return ranked[int(choice)].device


def reader(ser: serial.Serial, q: queue.Queue, stop: threading.Event):
    while not stop.is_set():
        try:
            line = ser.readline().decode(errors="replace").strip()
        except serial.SerialException as e:
            q.put(("msg", f"[serial error] {e}"))
            break
        if not line:
            continue
        try:
            q.put(("val", float(line)))
        except ValueError:
            q.put(("msg", line))


def main():
    a = parse_args()
    keymap = {}
    for kv in a.keys:
        k, _, label = kv.partition("=")
        keymap[k.strip()] = label.strip()

    out = a.out or datetime.now().strftime("co2_log_%Y%m%d_%H%M%S.csv")
    port = a.port or find_port()
    ser = serial.Serial(port, a.baud, timeout=1)
    time.sleep(0.5)

    q: queue.Queue = queue.Queue()
    stop = threading.Event()
    threading.Thread(target=reader, args=(ser, q, stop), daemon=True).start()

    f = open(out, "w", newline="")
    w = csv.writer(f)
    w.writerow(["timestamp", "elapsed_s", "co2_ppm", "light_event"])

    t0 = None
    ts, ys = [], []
    state = {"event": a.initial_event}
    marks = []  # (elapsed, label)

    # free the number keys etc. from matplotlib's default shortcuts
    for k in list(plt.rcParams):
        if k.startswith("keymap."):
            plt.rcParams[k] = []

    fig, ax = plt.subplots(figsize=(10, 5))
    fig.subplots_adjust(bottom=0.18)
    (line,) = ax.plot([], [], lw=1.5, color="tab:blue")
    ax.set_xlabel("time / s")
    ax.set_ylabel("CO$_2$ / ppm")
    title = ax.set_title("")
    keys_txt = "   ".join(f"[{k}] {v}" for k, v in keymap.items())
    fig.text(0.01, 0.02, f"keys: {keys_txt}", fontsize=9)

    def send(cmd):
        ser.write((cmd + "\n").encode())
        print(f">> {cmd}")

    b_cal = Button(fig.add_axes([0.62, 0.02, 0.17, 0.06]), "Background cal")
    b_cal.on_clicked(lambda _e: send("CAL"))
    b_info = Button(fig.add_axes([0.81, 0.02, 0.1, 0.06]), "Info")
    b_info.on_clicked(lambda _e: send("INFO"))

    def on_key(ev):
        if ev.key in keymap:
            state["event"] = keymap[ev.key]
            el = ts[-1] if ts else 0.0
            marks.append((el, state["event"]))
            ax.axvline(el, color="0.4", ls="--", lw=0.8)
            ax.text(el, 1.0, f" {state['event']}", transform=ax.get_xaxis_transform(),
                    rotation=90, va="top", fontsize=8, color="0.3")
            print(f"[event] {el:.1f} s  {state['event']}")

    fig.canvas.mpl_connect("key_press_event", on_key)

    def update(_frame):
        nonlocal t0
        while True:
            try:
                kind, v = q.get_nowait()
            except queue.Empty:
                break
            if kind == "msg":
                print(v)
                continue
            now = time.time()
            if t0 is None:
                t0 = now
            el = now - t0
            ppm = v * a.scale
            ts.append(el)
            ys.append(ppm)
            w.writerow([datetime.now().isoformat(timespec="seconds"),
                        f"{el:.1f}", f"{ppm:g}", state["event"]])
            f.flush()
        if ts:
            line.set_data(ts, ys)
            lo = ts[-1] - a.window if a.window else 0
            ax.set_xlim(max(0, lo), max(ts[-1], 10))
            vis = [y for t, y in zip(ts, ys) if t >= lo] or ys
            pad = max(10, 0.05 * (max(vis) - min(vis)))
            ax.set_ylim(min(vis) - pad, max(vis) + pad)
            title.set_text(f"{ys[-1]:.0f} ppm   |   state: {state['event']}   |   {out}")
        return (line,)

    anim = FuncAnimation(fig, update, interval=250, cache_frame_data=False)  # noqa: F841
    try:
        plt.show()
    finally:
        stop.set()
        ser.close()
        f.close()
        print(f"saved {len(ts)} points to {out}")


if __name__ == "__main__":
    sys.exit(main())