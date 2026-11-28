"""
strategy_bridge.py - glue between the strategy and the teammates' code (standard library only).

    from strategy_bridge import LiveStrategy
    live = LiveStrategy()              # loads team_submission_tuned.py (or team_submission.py)
    cue = live.cue(row)                # row = one CSV row as a dict -> 0 or 1
    live.reset()                       # call when the playback restarts from the beginning

It builds exactly the two dicts that test.py hands to step(telemetry, track), so the live demo
runs the SAME step() that is submitted.  Call cue() once per row, in order (the strategy keeps
state between rows).

Command line (stream a CSV through the strategy):
    python strategy_bridge.py ../BC_Hacks_Lift_and_cost.csv
    python strategy_bridge.py hid_data/hid_test_2_low_soc_sag.csv --realtime
    python strategy_bridge.py ../BC_Hacks_Lift_and_cost.csv --realtime --serial COM3 --baud 115200
"""
import argparse
import csv
import importlib.util
import io
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import fastsim  # noqa: E402

TELEMETRY_KEYS = ("time_s", "lap", "lap_distance_m", "total_distance_m", "speed_kmh",
                  "throttle_pct", "brake_pct", "bus_voltage_v", "bus_current_a", "soc_pct",
                  "cum_energy_kwh", "g_lat", "g_long")
# Used when a column is missing or blank. Voltage/SoC defaults are "healthy" so a missing
# value never triggers the low-voltage guard by accident.
DEFAULTS = {"time_s": 0.0, "lap": 1, "lap_distance_m": 0.0, "total_distance_m": 0.0,
            "speed_kmh": 0.0, "throttle_pct": 0.0, "brake_pct": 0.0, "bus_voltage_v": 500.0,
            "bus_current_a": 0.0, "soc_pct": 50.0, "cum_energy_kwh": 0.0, "g_lat": 0.0,
            "g_long": 0.0}
TRACK_DEFAULT = {"sector": 1, "grade_pct": 0.0, "curvature_inv_m": 0.0, "corner_radius_m": 1000.0,
                 "ref_speed_kmh": 0.0, "braking_zone": 0, "dist_to_next_brake_m": 1000.0}


def _num(v, default):
    """float(v), or default if v is None / blank / not a finite number."""
    try:
        if v is None or (isinstance(v, str) and not v.strip()):
            return default
        x = float(v)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def default_strategy_file():
    tuned = os.path.join(HERE, "team_submission_tuned.py")
    return tuned if os.path.isfile(tuned) else os.path.join(HERE, "team_submission.py")


class LiveStrategy:
    def __init__(self, strategy_file=None, track_csv=None, total_laps=22):
        self.strategy_file = os.path.abspath(strategy_file) if strategy_file else default_strategy_file()
        self.track_csv = os.path.abspath(track_csv) if track_csv else os.path.join(REPO_ROOT, "track.csv")
        self.total_laps = int(total_laps)
        self.errors = 0          # number of times step() raised (cue is then 0)
        self.last_error = None
        self._track = self._load_track(self.track_csv)
        self._mod = None
        self.reset()

    @staticmethod
    def _load_track(path):
        cols = fastsim.load_clean_csv(path)
        names = ("sector", "grade_pct", "curvature_inv_m", "corner_radius_m", "ref_speed_kmh",
                 "braking_zone", "dist_to_next_brake_m")
        out = []
        for i in range(len(cols["lap_distance_m"])):
            d = {c: _num(cols[c][i], TRACK_DEFAULT[c]) for c in names}
            d["sector"] = int(d["sector"])
            d["braking_zone"] = int(d["braking_zone"])
            out.append(d)
        if not out:
            raise ValueError("track file has no rows: " + path)
        return out

    def reset(self):
        """Fresh strategy state (a fresh module load), like test.py does for every dataset."""
        spec = importlib.util.spec_from_file_location("live_strategy", self.strategy_file)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        if not callable(getattr(mod, "step", None)):
            raise AttributeError("%s has no step(telemetry, track) function" % self.strategy_file)
        self._mod = mod

    def make_inputs(self, row):
        """row: one CSV row as {column: value} -> (telemetry, track) exactly as test.py builds them."""
        tel = {k: _num(row.get(k), DEFAULTS[k]) for k in TELEMETRY_KEYS}
        tel["lap"] = int(tel["lap"])
        tel["total_laps"] = self.total_laps
        idx = int(min(max(round(tel["lap_distance_m"]), 0), len(self._track) - 1))
        return tel, dict(self._track[idx])

    def cue(self, row):
        """Run one step() on this row; returns 0 or 1. Never raises (errors count as 0)."""
        tel, trk = self.make_inputs(row)
        try:
            out = self._mod.step(tel, trk) or {}
            return 1 if int(out.get("lift_cue", 0)) > 0 else 0
        except Exception as e:  # keep the car/demo running; the error is kept for inspection
            self.errors += 1
            self.last_error = "%s: %s" % (type(e).__name__, e)
            return 0


def read_rows(path):
    """Every data row of a telemetry CSV as a dict (same preamble/header handling as fastsim)."""
    with open(path, "rb") as f:
        raw = f.read()
    idx = 0
    for marker in (b"time\\_s", b"time_s", b"lap\\_distance\\_m", b"lap_distance_m"):
        k = raw.find(marker)
        if k != -1:
            idx = k
            break
    text = raw[idx:].decode("utf-8", errors="ignore").replace("\\_", "_")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    reader = csv.reader(io.StringIO("\n".join(lines)))
    header = [h.strip() for h in next(reader)]
    for r in reader:
        if len(r) == len(header):
            yield dict(zip(header, r))


def main():
    ap = argparse.ArgumentParser(description="Stream a telemetry CSV through the strategy.")
    ap.add_argument("csv", help="telemetry CSV (e.g. ../BC_Hacks_Lift_and_cost.csv)")
    ap.add_argument("--strategy", default=None, help="strategy .py (default: tuned if it exists)")
    ap.add_argument("--track", default=None, help="track.csv (default: repo root)")
    ap.add_argument("--total-laps", type=int, default=22)
    ap.add_argument("--realtime", action="store_true", help="pace the stream at 10 Hz")
    ap.add_argument("--every", type=int, default=20, help="print every Nth row (default 20)")
    ap.add_argument("--serial", default=None, help="serial port to send '<cue>\\n' per row (e.g. COM3)")
    ap.add_argument("--baud", type=int, default=115200)
    a = ap.parse_args()

    live = LiveStrategy(a.strategy, a.track, a.total_laps)
    ser = None
    if a.serial:
        import serial  # pyserial, imported only when needed
        ser = serial.Serial(a.serial, a.baud, timeout=1)
        time.sleep(2)  # let the ESP32 reset after the port opens
    print("strategy: %s" % live.strategy_file)

    n = lifted = windows = bad = 0
    prev = 0
    t0 = time.time()
    try:
        for n, row in enumerate(read_rows(a.csv), 1):
            c = live.cue(row)
            if c and not prev:
                windows += 1
            prev = c
            lifted += c
            tel, trk = live.make_inputs(row)
            if c and (tel["brake_pct"] > 0 or trk["braking_zone"] == 1):
                bad += 1
            if ser is not None:
                ser.write(("%d\n" % c).encode("ascii"))
            if a.every > 0 and (n - 1) % a.every == 0:
                print("row %5d lap %2d dist %6.1f m  speed %5.1f  brake %4.1f  soc %6.3f  cue %d"
                      % (n, tel["lap"], tel["lap_distance_m"], tel["speed_kmh"],
                         tel["brake_pct"], tel["soc_pct"], c))
            if a.realtime:
                delay = t0 + n * 0.1 - time.time()
                if delay > 0:
                    time.sleep(delay)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    finally:
        if ser is not None:
            ser.close()
    print("rows: %d | lift windows: %d | rows lifted: %d (%.1f%%) | cue while braking: %d | "
          "step errors: %d" % (n, windows, lifted, 100.0 * lifted / max(1, n), bad, live.errors))
    if live.last_error:
        print("last error: " + live.last_error)


if __name__ == "__main__":
    main()
