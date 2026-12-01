#!/usr/bin/env python3
"""
senseair_logger.py - UIP5-free logger for Senseair CO2 sensors (S8 / S88 family
and other sensors with the standard Senseair Modbus register map).

Reads CO2 over Modbus RTU with the sensor's own USB cable, logs to CSV, shows a
live plot and lets you stamp events while it runs. Pure pyserial, no Modbus
library needed.

Registers used (Senseair Modbus map, as used by UIP5):
  IR1  meter status (error bits)        IR4  CO2 (raw counts)
  IR26/27 sensor type ID   IR28 memory map version   IR29 firmware
  IR30/31 sensor ID (serial)
  HR1  acknowledgement      HR2  special command      HR32 ABC period (h)
Serial: 9600 baud, 8N1. Address 0xFE = "whoever is connected" (default).

Install:  pip install pyserial matplotlib ftd2xx
Close UIP5 first - only one program can use the cable at a time.

Connection:
  --ftdi        SADK / Senseair FTDI cable that shows no COM port (talks to the
                FTDI driver directly, like UIP5). --list-ftdi shows the devices.
  --port COMx   any cable that does show up as a COM port.

Units: CO2 is stored as raw counts AND as ppm = counts x --scale.
  Check once with --info and compare with UIP5: e.g. UIP5 shows 14.92 % and
  the raw register reads 1492 -> 1 count = 0.01 % = 100 ppm -> --scale 100.

Event stamps (all at the same time):
  * plot window : type a label in the "Event" box + Enter, or click Stamp
  * plot window : hotkeys from --keys, e.g. --keys "1=-0.5 V" "2=+0.5 V" "3=off"
  * console     : type a label + Enter (use --quiet so readings don't scroll)
  Saved in the 'event' column of the CSV and with exact times in <out>_events.csv.

Examples:
  python senseair_logger.py --list-ftdi                     # which FTDI cables are there?
  python senseair_logger.py --ftdi --info                   # SADK cable, identify sensor
  python senseair_logger.py --ftdi 1 --out run1.csv         # pick FTDI device #1
  python senseair_logger.py --port COM7 --info              # identify + raw values
  python senseair_logger.py --port COM7 --out run1.csv --keys "1=-0.5 V" "2=+0.5 V"
  python senseair_logger.py --port COM7 --scale 100         # if 1 count = 0.01 %
  python senseair_logger.py --port COM7 --abc 0             # switch ABC off
  python senseair_logger.py --port COM7 --zero-cal          # in pure N2
  python senseair_logger.py --port COM7 --background-cal    # in 400 ppm (fresh air / cal gas)

Reading the files later:
  df = pandas.read_csv("run1.csv", comment="#");  ev = pandas.read_csv("run1_events.csv")
"""

from __future__ import annotations

import argparse
import csv
import math
import queue
import struct
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import serial
from serial.tools import list_ports

BAUD = 9600
ANY_ADDRESS = 0xFE

STATUS_BITS = {  # IR1 meter status
    0: "fatal error", 2: "algorithm error", 3: "output error",
    4: "self-diagnostic error", 5: "out of range", 6: "memory error",
}
MODBUS_EXC = {1: "illegal function", 2: "illegal data address", 3: "illegal data value",
              4: "slave device failure", 6: "device busy"}


class ModbusError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Minimal Modbus RTU
# ---------------------------------------------------------------------------
def crc16(data: bytes) -> int:
    crc = 0xFFFF
    for b in data:
        crc ^= b
        for _ in range(8):
            crc = (crc >> 1) ^ 0xA001 if crc & 1 else crc >> 1
    return crc


def frame(*payload: int) -> bytes:
    body = bytes(payload)
    return body + struct.pack("<H", crc16(body))


class Senseair:
    def __init__(self, ser, address: int = ANY_ADDRESS, scale: float = 1.0):
        self.ser = ser
        self.addr = address
        self.scale = scale

    def _transact(self, req: bytes, n_ok: int, retries: int = 3) -> bytes:
        last = "no reply"
        for _ in range(retries):
            self.ser.reset_input_buffer()
            self.ser.write(req)
            head = self.ser.read(2)
            if len(head) < 2:
                last = "timeout"
                time.sleep(0.1)
                continue
            if head[1] & 0x80:  # exception reply: addr, func|0x80, code, crc
                rest = self.ser.read(3)
                code = rest[0] if rest else -1
                raise ModbusError(f"Modbus exception {code} ({MODBUS_EXC.get(code, '?')}) "
                                  f"for function 0x{req[1]:02X}")
            resp = head + self.ser.read(n_ok - 2)
            if len(resp) == n_ok and crc16(resp[:-2]) == struct.unpack("<H", resp[-2:])[0]:
                return resp
            last = f"bad reply {resp.hex(' ')}"
            time.sleep(0.1)
        raise ModbusError(last)

    def read(self, func: int, reg: int, count: int = 1) -> list[int]:
        """func 0x04 = input registers, 0x03 = holding registers.
        `reg` is the 0-based address (IR4 -> 3)."""
        req = frame(self.addr, func, reg >> 8, reg & 0xFF, count >> 8, count & 0xFF)
        resp = self._transact(req, 5 + 2 * count)
        return list(struct.unpack(f">{count}H", resp[3:3 + 2 * count]))

    def write(self, reg: int, value: int) -> None:
        req = frame(self.addr, 0x06, reg >> 8, reg & 0xFF, value >> 8, value & 0xFF)
        self._transact(req, 8)

    # -- convenience ----------------------------------------------------------
    def identify(self) -> dict:
        v = self.read(0x04, 25, 7)  # IR26..IR32
        return {"type_id": (v[0] << 16) | v[1], "map_version": v[2],
                "firmware": v[3], "sensor_id": (v[4] << 16) | v[5]}

    def sample(self) -> dict:
        try:
            status, _, _, raw = self.read(0x04, 0, 4)  # IR1..IR4
        except ModbusError as exc:
            print(f"  ! read failed: {exc}", file=sys.stderr)
            return {"co2_ppm": math.nan, "co2_raw": math.nan, "status": math.nan}
        return {"co2_ppm": raw * self.scale, "co2_raw": raw, "status": status}

    def abc_period(self) -> int:
        return self.read(0x03, 31)[0]  # HR32

    def set_abc_period(self, hours: int) -> int:
        self.write(31, hours)
        time.sleep(0.2)
        return self.abc_period()

    def calibrate(self, command: int, ack_bit: int, wait_s: float = 6.0) -> bool:
        self.write(0, 0)            # clear acknowledgement register HR1
        self.write(1, command)      # HR2: 0x7C06 background, 0x7C07 zero
        time.sleep(wait_s)          # sensor needs a couple of measurement cycles
        return bool(self.read(0x03, 0)[0] & (1 << ack_bit))


# ---------------------------------------------------------------------------
# FTDI cable without a COM port (D2XX driver, as UIP5 uses it)
# ---------------------------------------------------------------------------
FTDI_TYPES = {0: "FT232BM", 1: "FT232AM", 2: "FT100AX", 4: "FT2232C", 5: "FT232R",
              6: "FT2232H", 7: "FT4232H", 8: "FT232H", 9: "FT-X"}


def _ftd2xx():
    try:
        import ftd2xx
        return ftd2xx
    except Exception as exc:  # missing package or missing FTDI DLL
        sys.exit(f"Cannot load ftd2xx ({exc}).\nInstall it with:  pip install ftd2xx\n"
                 "(the FTDI driver UIP5 uses must be installed - it already is if UIP5 works)")


def list_ftdi() -> list[dict]:
    ftd = _ftd2xx()
    n = ftd.createDeviceInfoList()
    devs = []
    for i in range(n):
        d = ftd.getDeviceInfoDetail(i)
        devs.append({"index": i,
                     "type": FTDI_TYPES.get(d["type"], f"type {d['type']}"),
                     "serial": d["serial"].decode(errors="replace"),
                     "description": d["description"].decode(errors="replace"),
                     "in_use": bool(d["flags"] & 0x01)})
    return devs


class FTDISerial:
    """Minimal pyserial-like wrapper (reset_input_buffer / write / read) around
    an FTDI device opened through the D2XX driver."""

    def __init__(self, selector: str, baud: int = BAUD, timeout_s: float = 0.5):
        ftd = _ftd2xx()
        self._ftd = ftd
        devs = list_ftdi()
        if not devs:
            sys.exit("No FTDI device found. Is the SADK cable plugged in?")
        if selector == "auto":
            if len(devs) > 1:
                print("Several FTDI devices found - pick the SADK cable with --ftdi INDEX:")
                print_ftdi(devs)
                sys.exit(1)
            dev = devs[0]
        else:
            dev = next((d for d in devs if selector in (str(d["index"]), d["serial"])), None)
            if dev is None:
                print_ftdi(devs)
                sys.exit(f"No FTDI device with index or serial {selector!r}.")
        try:
            self.d = ftd.open(dev["index"])
        except Exception as exc:
            sys.exit(f"Cannot open FTDI device {dev['index']} ({dev['description']}): {exc}\n"
                     "Is UIP5 still open? Only one program can use the cable.")
        self.d.setBaudRate(baud)
        self.d.setDataCharacteristics(8, 0, 0)   # 8 bits, 1 stop bit, no parity
        self.d.setFlowControl(0x0000, 0, 0)      # no flow control
        self.d.setLatencyTimer(2)
        self.d.setTimeouts(int(timeout_s * 1000), 500)
        self.d.purge(1 | 2)
        self.name = f"FTDI #{dev['index']} {dev['description']} (S/N {dev['serial']})"

    def reset_input_buffer(self) -> None:
        self.d.purge(1)

    def write(self, data: bytes) -> int:
        return self.d.write(bytes(data))

    def read(self, n: int) -> bytes:
        return self.d.read(n)  # returns fewer bytes on timeout

    def close(self) -> None:
        self.d.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def print_ftdi(devs: list[dict]) -> None:
    for d in devs:
        flag = "  (in use by another program)" if d["in_use"] else ""
        print(f"  {d['index']}: {d['type']:8s} {d['description']!r:28s} S/N {d['serial']}{flag}")


def describe_status(status) -> str:
    if isinstance(status, float) and math.isnan(status):
        return "no reply"
    bad = [txt for bit, txt in STATUS_BITS.items() if status & (1 << bit)]
    return ", ".join(bad) if bad else "OK"


# ---------------------------------------------------------------------------
# Event stamps
# ---------------------------------------------------------------------------
class EventLog:
    """Event stamps from the plot window and the console (thread-safe).
    The time is taken at the moment of the stamp."""

    def __init__(self, path: str):
        self.path = path
        self.t0 = time.monotonic()
        self.q: queue.Queue = queue.Queue()
        self.pending: list[str] = []
        self.all: list[tuple[float, str]] = []
        self.f = open(path, "w", newline="", encoding="utf-8")
        self.w = csv.writer(self.f)
        self.w.writerow(["time_iso", "elapsed_s", "label", "source"])
        self.f.flush()

    def stamp(self, label: str, source: str) -> None:
        label = label.strip()
        if label:
            self.q.put((time.monotonic(), datetime.now(), label, source))

    def drain(self) -> list[tuple[float, str]]:
        new = []
        while True:
            try:
                mono, wall, label, source = self.q.get_nowait()
            except queue.Empty:
                break
            elapsed = max(0.0, mono - self.t0)
            self.w.writerow([wall.isoformat(timespec="milliseconds"),
                             f"{elapsed:.2f}", label, source])
            self.pending.append(label)
            self.all.append((elapsed, label))
            new.append((elapsed, label))
        if new:
            self.f.flush()
        return new

    def take_pending(self) -> str:
        text = "; ".join(self.pending)
        self.pending.clear()
        return text

    def close(self) -> None:
        self.f.close()


def start_console_reader(stamp) -> None:
    def run():
        try:
            for line in sys.stdin:
                stamp(line, "console")
        except (OSError, ValueError):
            pass

    threading.Thread(target=run, daemon=True).start()


def parse_keys(items: list[str] | None) -> dict[str, str]:
    keys = {}
    for item in items or []:
        key, sep, label = item.partition("=")
        key, label = key.strip(), label.strip()
        if not sep or len(key) != 1 or not label:
            sys.exit(f"--keys entries look like 1=label, got {item!r}")
        keys[key] = label
    return keys


# ---------------------------------------------------------------------------
# Live plot
# ---------------------------------------------------------------------------
class LivePlot:
    EVENT_COLOR = "tab:red"

    def __init__(self, window_s: float | None, keys: dict[str, str], on_event, title: str):
        import matplotlib as mpl
        import matplotlib.pyplot as plt
        from matplotlib.widgets import Button, TextBox

        self.plt = plt
        self.window = window_s
        self.keys = keys
        self.on_event = on_event
        for name, val in mpl.rcParams.items():  # free hotkeys from matplotlib shortcuts
            if name.startswith("keymap.") and isinstance(val, list):
                mpl.rcParams[name] = [k for k in val if k not in keys]

        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(9, 5.5))
        (self.line,) = self.ax.plot([], [], lw=1.6, color="tab:blue")
        self.ax.set_ylabel("CO$_2$ (ppm)")
        self.ax.set_xlabel("Time (s)")
        self.ax.set_title(title, loc="left", fontsize=9, color="0.4")
        self.ax.set_title("waiting for data ...", loc="right", fontsize=10)
        self.fig.canvas.manager.set_window_title("Senseair CO2 logger")
        self.fig.tight_layout(rect=(0, 0.08, 1, 1))

        self.box = TextBox(self.fig.add_axes((0.10, 0.015, 0.50, 0.05)), "Event ",
                           textalignment="left")
        self.box.on_submit(self._submit_box)
        self.btn = Button(self.fig.add_axes((0.62, 0.015, 0.10, 0.05)), "Stamp")
        self.btn.on_clicked(lambda _: self._submit_box(self.box.text))
        if keys:
            hint = "   ".join(f"[{k}] {v}" for k, v in keys.items())
            self.fig.text(0.74, 0.04, hint, fontsize=8, va="center", color="0.3")
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)
        self.t, self.y = [], []
        self.fig.show()

    def _submit_box(self, text: str) -> None:
        if text.strip():
            self.on_event(text, "plot")
            self.box.set_val("")

    def _on_key(self, event) -> None:
        if self.box.capturekeystrokes:
            return
        if event.key in self.keys:
            self.on_event(self.keys[event.key], f"key {event.key}")

    def alive(self) -> bool:
        return self.plt.fignum_exists(self.fig.number)

    def mark(self, t: float, label: str) -> None:
        self.ax.axvline(t, color=self.EVENT_COLOR, ls="--", lw=0.9, alpha=0.8)
        self.ax.text(t, 0.98, f" {label}", transform=self.ax.get_xaxis_transform(),
                     rotation=90, va="top", ha="right", fontsize=8,
                     color=self.EVENT_COLOR, clip_on=True,
                     bbox=dict(facecolor="white", edgecolor="none", alpha=0.7, pad=1))
        self.fig.canvas.draw_idle()

    def update(self, t: float, r: dict) -> None:
        self.t.append(t)
        self.y.append(r["co2_ppm"])
        self.line.set_data(self.t, self.y)
        self.ax.relim()
        self.ax.autoscale_view()
        lo = max(0.0, t - self.window) if self.window else 0.0
        self.ax.set_xlim(lo, max(t, lo + 10))
        self.ax.set_title(f"{r['co2_ppm']:.0f} ppm   |   status: {describe_status(r['status'])}",
                          loc="right", fontsize=10)
        self.fig.canvas.draw_idle()

    def pause(self, seconds: float) -> None:
        self.plt.pause(seconds)


# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------
FIELDS = ["time_iso", "elapsed_s", "co2_ppm", "co2_raw", "status", "event"]


def log(sensor: Senseair, out_path: str, interval: float, plot: bool,
        window: float | None, duration: float | None, device: str,
        keys: dict[str, str] | None = None, quiet: bool = False,
        console_events: bool = True) -> None:
    keys = keys or {}
    out = Path(out_path)
    events = EventLog(str(out.with_name(out.stem + "_events.csv")))
    plotter = LivePlot(window, keys, events.stamp, device) if plot else None
    if console_events:
        start_console_reader(events.stamp)

    def handle_events() -> None:
        for t, label in events.drain():
            print(f"  >> event at {t:.1f} s: {label}")
            if plotter and plotter.alive():
                plotter.mark(t, label)

    with open(out, "w", newline="", encoding="utf-8") as f:
        f.write(f"# device: {device}\n")
        f.write(f"# scale: {sensor.scale:g} ppm per count\n")
        f.write(f"# started: {datetime.now().isoformat(timespec='seconds')}\n")
        writer = csv.writer(f)
        writer.writerow(FIELDS)

        print(f"Logging to {out} every {interval:g} s - Ctrl+C to stop.")
        print(f"Events go to {events.path}. Type a label + Enter here"
              + (", in the plot's Event box" if plotter else "")
              + (", or press " + ", ".join(f"'{k}' ({v})" for k, v in keys.items())
                 if plotter and keys else "") + ".\n")
        t0 = time.monotonic()
        events.t0 = t0
        next_t = t0
        last_status = 0
        try:
            while True:
                stamp = datetime.now().isoformat(timespec="milliseconds")
                elapsed = time.monotonic() - t0
                r = sensor.sample()
                handle_events()
                status = r["status"]
                writer.writerow([stamp, f"{elapsed:.2f}", f"{r['co2_ppm']:.1f}",
                                 r["co2_raw"], status, events.take_pending()])
                f.flush()
                if status != last_status and not (isinstance(status, float)):
                    print(f"  ! sensor status: {describe_status(status)}")
                    last_status = status
                if not quiet:
                    print(f"{elapsed:9.1f} s   CO2 {r['co2_ppm']:8.0f} ppm   "
                          f"(raw {r['co2_raw']})")

                if plotter:
                    if plotter.alive():
                        plotter.update(elapsed, r)
                    else:
                        print("Plot window closed - still logging (console events still work).")
                        plotter = None

                if duration and elapsed >= duration:
                    break
                next_t += interval
                if next_t <= time.monotonic():
                    next_t = time.monotonic()
                while (remaining := next_t - time.monotonic()) > 0:
                    step = min(0.1, remaining)
                    plotter.pause(step) if plotter else time.sleep(step)
                    handle_events()
        except KeyboardInterrupt:
            pass
        handle_events()
    events.close()

    print(f"\nStopped. Data in {out}")
    if events.all:
        print(f"{len(events.all)} event(s) in {events.path}:")
        for t, label in events.all:
            print(f"  {t:9.1f} s  {label}")
    if plotter and plotter.alive():
        print("Close the plot window to exit.")
        plotter.plt.ioff()
        plotter.plt.show()


def device_string(ident: dict) -> str:
    return (f"Senseair type 0x{ident['type_id']:06X} ({ident['type_id']}), "
            f"FW 0x{ident['firmware']:04X}, map v{ident['map_version']}, "
            f"S/N 0x{ident['sensor_id']:08X}")


def show_info(sensor: Senseair, ident: dict) -> None:
    print(f"Sensor ID (serial) : 0x{ident['sensor_id']:08X}")
    print(f"Type ID            : {ident['type_id']}  (0x{ident['type_id']:06X})")
    print(f"Memory map version : {ident['map_version']}")
    print(f"Firmware           : 0x{ident['firmware']:04X}")
    try:
        print(f"ABC period         : {sensor.abc_period()} h  (0 = off)")
    except ModbusError as exc:
        print(f"ABC period         : not readable ({exc})")
    r = sensor.sample()
    print(f"Status             : {describe_status(r['status'])} (raw {r['status']})")
    print(f"CO2 register (raw) : {r['co2_raw']}")
    print(f"CO2 with --scale {sensor.scale:g} : {r['co2_ppm']:.0f} ppm "
          f"= {r['co2_ppm'] / 1e4:.4g} %")
    print("\nCompare the raw value with UIP5 at the same moment to choose --scale:\n"
          "  UIP5 ppm value  / raw  -> scale (1 if they match)\n"
          "  UIP5 % value x 10000 / raw -> scale")


def run_calibration(sensor: Senseair, kind: str) -> None:
    if kind == "zero":
        cmd, bit, need = 0x7C07, 6, "pure N2 (0 ppm)"
    else:
        cmd, bit, need = 0x7C06, 5, "400 ppm (fresh outdoor air or 400 ppm cal gas)"
    print(f"{kind.upper()} CALIBRATION - the sensor must sit in {need}\n"
          "and the reading must have been stable for several minutes.")
    print(f"Current reading: {sensor.sample()['co2_ppm']:.0f} ppm")
    if input(f"Type {kind.upper()} to calibrate: ").strip() != kind.upper():
        print("Aborted, nothing changed.")
        return
    ok = sensor.calibrate(cmd, bit)
    print("Calibration acknowledged by the sensor." if ok else
          "Sensor did NOT acknowledge the calibration (command may be unsupported "
          "on this model, or the reading was unstable).")
    print(f"Reading now: {sensor.sample()['co2_ppm']:.0f} ppm")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def find_port(explicit: str | None) -> str:
    if explicit:
        return explicit
    ports = list(list_ports.comports())
    if len(ports) == 1:
        return ports[0].device
    print("Pick the Senseair cable with --port. Available ports:")
    for p in ports:
        print(f"  {p.device:8s} {p.description}")
    sys.exit("e.g.  python senseair_logger.py --port COM7 --info")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", help="serial port of the Senseair cable, e.g. COM7")
    ap.add_argument("--ftdi", nargs="?", const="auto", metavar="INDEX_OR_SERIAL",
                    help="talk to an FTDI cable directly (no COM port needed, like UIP5). "
                         "Give the index from --list-ftdi if several are connected.")
    ap.add_argument("--list-ftdi", action="store_true", help="list FTDI devices and exit")
    ap.add_argument("--address", type=lambda s: int(s, 0), default=ANY_ADDRESS,
                    help="Modbus address (default 0xFE = any single sensor; UIP5's "
                         "'Network Address' also works, e.g. 104)")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="ppm per raw count (default 1). Check with --info against UIP5.")
    ap.add_argument("--interval", type=float, default=2.0,
                    help="seconds between samples (default 2; the sensor updates every 1-2 s)")
    ap.add_argument("--out", help="CSV file (default: senseair_YYYYMMDD_HHMMSS.csv)")
    ap.add_argument("--duration", type=float, help="stop after this many seconds")
    ap.add_argument("--window", type=float, help="show only the last N seconds in the plot")
    ap.add_argument("--no-plot", action="store_true", help="console and CSV only")
    ap.add_argument("--keys", nargs="+", metavar="KEY=LABEL",
                    help='plot-window hotkeys for events, e.g. --keys "1=-0.5 V" "2=+0.5 V"')
    ap.add_argument("--quiet", action="store_true", help="don't print every reading")
    ap.add_argument("--info", action="store_true", help="identify sensor, show raw values, exit")
    ap.add_argument("--abc", type=int, metavar="HOURS",
                    help="set ABC period in hours (0 = off) and exit")
    ap.add_argument("--zero-cal", action="store_true", help="zero calibration in pure N2")
    ap.add_argument("--background-cal", action="store_true",
                    help="background calibration in 400 ppm")
    args = ap.parse_args()
    keys = parse_keys(args.keys)

    if args.list_ftdi:
        devs = list_ftdi()
        print("FTDI devices:" if devs else "No FTDI devices found.")
        print_ftdi(devs)
        return

    if args.ftdi:
        ser = FTDISerial(args.ftdi)
        port = ser.name
    else:
        port = find_port(args.port)
        try:
            ser = serial.Serial(port, BAUD, bytesize=8, parity="N", stopbits=1, timeout=0.5)
        except serial.SerialException as exc:
            sys.exit(f"Cannot open {port}: {exc}\nIs UIP5 still open? Only one program can use the port.")

    with ser:
        sensor = Senseair(ser, args.address, args.scale)
        try:
            ident = sensor.identify()
        except ModbusError as exc:
            sys.exit(f"No Senseair sensor answering on {port}: {exc}\n"
                     "If UIP5 shows 'Interface: I2C', the SADK talks I2C to this sensor, "
                     "not Modbus - run --list-ftdi and send the output.")
        device = device_string(ident)
        print(f"Connected on {port}: {device}")

        if args.info:
            show_info(sensor, ident)
        elif args.abc is not None:
            print(f"ABC period was {sensor.abc_period()} h, now {sensor.set_abc_period(args.abc)} h")
        elif args.zero_cal:
            run_calibration(sensor, "zero")
        elif args.background_cal:
            run_calibration(sensor, "background")
        else:
            out = args.out or datetime.now().strftime("senseair_%Y%m%d_%H%M%S.csv")
            log(sensor, out, args.interval, not args.no_plot, args.window,
                args.duration, device, keys, args.quiet)


if __name__ == "__main__":
    main()