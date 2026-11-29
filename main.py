"""
main.py - the whole demo in one command.

    python main.py                       # steering-wheel visualiser + ESP32 wheel, driven by the strategy
    python main.py --port COM3           # pick the ESP32's serial port (default: found automatically)
    python main.py --no-serial           # visualiser only
    python main.py --telemetry BC_Hacks_time_optimized.csv --speed 1
    python main.py optimize              # Monte Carlo optimizer (runs until Ctrl+C)
    python main.py score                 # score the strategy on every test

How the demo fits together
--------------------------
strategy/team_submission_tuned.py (the strategy the optimizer tuned) decides, row by row of a race
log, when the driver should lift and coast. visuals12.py plays that race log on screen; every time
it moves to a new row - or the wheel changes state, e.g. after [P] / [O] - the same row and the
wheel state go to the ESP32 over serial, so the screen and the physical wheel always match:

    POWER: blue LED on, red LED off, buzzer on (1050 Hz)
    COAST: blue LED off, red LED on, buzzer off

Line sent to the ESP32 (115200 baud, one line per update; the first four fields are the same as
streamer.py sends):

    lap,lap_distance_m,cum_energy_kwh,soc_pct,blue_led,red_led,buzzer_on,buzzer_freq_hz\\n
    e.g.  3,412.5,0.861,88.2,0,1,0,1050

firmware/wheel_receiver/wheel_receiver.ino is a reference ESP32 sketch that reads these lines.
Keys in the window: [P] force POWER, [O] force COAST, [C] back to the strategy, [SPACE] pause,
[ / ] slower / faster, [ESC] quit.
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
STRATEGY_DIR = os.path.join(ROOT, "strategy")
sys.path.insert(0, STRATEGY_DIR)
sys.path.insert(0, ROOT)

DEFAULT_TELEMETRY = os.path.join(ROOT, "BC_Hacks_unmanaged_energy.csv")
DEFAULT_TRACK = os.path.join(ROOT, "track.csv")

# USB vendor IDs of the ESP32's own USB port (Espressif) and of common USB-serial chips on ESP32 boards.
ESP32_VIDS = {0x303A: "Espressif", 0x10C4: "CP210x", 0x1A86: "CH340", 0x0403: "FTDI"}
KEEPALIVE_S = 0.5  # resend the current state this often when nothing changes (the firmware goes quiet after 2 s of silence)


# ---------------------------------------------------------------- ESP32 link
def find_esp32_port():
    """The serial port of a plugged-in ESP32, or None. Prefers Espressif's own USB port."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return None
    ports = [p for p in list_ports.comports() if p.vid in ESP32_VIDS]
    ports.sort(key=lambda p: p.vid != 0x303A)
    return ports[0].device if ports else None


class WheelLink:
    """Sends the wheel state to the ESP32. Never stops the demo: on any serial error it warns once
    and the demo carries on with the on-screen wheel only."""

    def __init__(self, port, baud):
        import serial  # pyserial
        import streamer  # reuse its boot wait and echo reader

        self.port = port
        print(f"ESP32: connecting on {port} at {baud} baud...")
        self.ser = serial.serial_for_url(port, baudrate=baud, timeout=0.2, write_timeout=0.5)
        if not port.startswith("loop://"):
            print(f"ESP32: waiting {streamer.BOOT_WAIT_S} s for it to boot...")
            time.sleep(streamer.BOOT_WAIT_S)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()
        self._drain = streamer.drain
        self.last = None
        self.last_t = 0.0
        self.sent = 0
        print("ESP32: connected.")

    def send(self, row, cues):
        """Send this row + wheel state when something changed, and repeat it every KEEPALIVE_S
        (e.g. while paused) so the ESP32 knows the laptop is still there."""
        if self.ser is None:
            return
        line = "%d,%s,%s,%s,%d,%d,%d,%d\n" % (
            int(float(row.get("lap", 0) or 0)), row.get("lap_distance_m", 0), row.get("cum_energy_kwh", 0),
            row.get("soc_pct", 0), int(cues.blue_led), int(cues.red_led), int(cues.buzzer_on),
            int(cues.buzzer_freq_hz))
        now = time.monotonic()
        if line == self.last and now - self.last_t < KEEPALIVE_S:
            return
        try:
            self.ser.write(line.encode("utf-8"))
            self.last, self.last_t = line, now
            self.sent += 1
            if not self.port.startswith("loop://"):
                self._drain(self.ser)  # print what the ESP32 echoes back
        except Exception as e:  # unplugged mid-demo etc.
            print(f"ESP32: lost the connection ({e}); carrying on with the screen only.")
            self.close()

    def close(self):
        if self.ser is not None:
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None


def open_link(args):
    """WheelLink for --port (or the auto-found ESP32), or None to run the screen only."""
    if args.no_serial:
        print("ESP32: off (--no-serial).")
        return None
    port = args.port or find_esp32_port()
    if not port:
        print("ESP32: none found - running the on-screen wheel only. Plug it in, or use --port COM3.")
        return None
    try:
        return WheelLink(port, args.baud)
    except ImportError:
        print("ESP32: pyserial is not installed (pip install pyserial) - running the screen only.")
    except Exception as e:
        print(f"ESP32: could not open {port} ({e}) - running the screen only.")
    return None


# ---------------------------------------------------------------- demo
def run_demo(args):
    """The visualiser with the strategy's cues, mirrored to the ESP32."""
    from strategy_bridge import LiveStrategy, read_rows
    import visuals12 as vis

    for fn in ("build_telemetry_stream", "evaluate_wheel_cues", "main"):
        if not hasattr(vis, fn):
            sys.exit(f"visuals12.py has no {fn}(); main.py cannot drive it.")
    telemetry = os.path.abspath(args.telemetry)
    if not os.path.isfile(telemetry):
        sys.exit(f"No such telemetry file: {telemetry}")

    live = LiveStrategy(args.strategy) if args.strategy else LiveStrategy()
    link = open_link(args)
    rows = []
    orig_build, orig_eval = vis.build_telemetry_stream, vis.evaluate_wheel_cues

    def build_with_cues(track_df, csv_path=None, *a, **kw):
        """Build the visualiser's frames, then tag each with its row number and the strategy's cue."""
        stream = orig_build(track_df, csv_path, *a, **kw)
        live.reset()
        rows[:] = list(read_rows(csv_path)) if csv_path and os.path.exists(csv_path) else []
        if len(rows) != len(stream):          # no usable CSV: feed the strategy the frames themselves
            rows[:] = [dict(f) for f in stream]
        cues = [live.cue(r) for r in rows]   # once per row, in order (the strategy keeps state)
        for i, (rec, c) in enumerate(zip(stream, cues)):
            rec["_cue"] = c
            rec["_row"] = i
        print("Demo: %s | strategy %s | %d rows | COAST on %.1f%% | step errors %d"
              % (os.path.basename(csv_path or "synthetic"), os.path.basename(live.strategy_file),
                 len(cues), 100.0 * sum(cues) / max(1, len(cues)), live.errors), flush=True)
        return stream

    def strategy_cues(telemetry_frame, track_info, force_mode=None, *a, **kw):
        """AUTO: COAST when the strategy says lift, else POWER ([P] / [O] still win). Mirror to the ESP32."""
        if force_mode is None and "_cue" in telemetry_frame:
            force_mode = "COAST" if telemetry_frame["_cue"] else "POWER"
        cues = orig_eval(telemetry_frame, track_info, force_mode, *a, **kw)
        if link is not None and rows:
            link.send(rows[telemetry_frame.get("_row", 0)], cues)
        return cues

    vis.build_telemetry_stream = build_with_cues
    vis.evaluate_wheel_cues = strategy_cues
    sys.argv = [os.path.join(ROOT, "visuals12.py"), "--telemetry", telemetry, "--track", DEFAULT_TRACK,
                "--speed", str(args.speed)] + (["--mute"] if args.mute else [])
    print("Window: [P] POWER  [O] COAST  [C] strategy  [SPACE] pause  [ / ] speed  [ESC] quit")
    try:
        vis.main()
    finally:
        if link is not None:
            print(f"ESP32: {link.sent} updates sent.")
            link.close()


# ---------------------------------------------------------------- other commands
def run_tool(script, extra):
    """Run a strategy/ tool in this console (Ctrl+C reaches it directly)."""
    cmd = [sys.executable, os.path.join(STRATEGY_DIR, script)] + extra
    try:
        return subprocess.call(cmd, cwd=STRATEGY_DIR)
    except KeyboardInterrupt:
        return 130


def main():
    ap = argparse.ArgumentParser(description="BC Hacks lift-and-coast demo: visualiser + ESP32 wheel, "
                                             "plus the optimizer and scorer.")
    ap.add_argument("command", nargs="?", default="demo", choices=["demo", "optimize", "score"],
                    help="demo (default): visualiser + ESP32 | optimize: Monte Carlo search | score: test scores")
    ap.add_argument("--telemetry", default=DEFAULT_TELEMETRY, help="race log to play (demo)")
    ap.add_argument("--strategy", default=None,
                    help="strategy file (default: strategy/team_submission_tuned.py)")
    ap.add_argument("--port", default=None, help="ESP32 serial port, e.g. COM3 (default: found automatically)")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--no-serial", action="store_true", help="screen only, no ESP32")
    ap.add_argument("--speed", type=float, default=0.25, help="initial playback speed (demo)")
    ap.add_argument("--mute", action="store_true", help="no buzzer sound from the laptop")
    ap.add_argument("--workers", type=int, default=None, help="CPU workers (optimize)")
    args = ap.parse_args()

    if args.command == "optimize":
        sys.exit(run_tool("mc_optimize.py", ["--forever"] + (["--workers", str(args.workers)] if args.workers else [])))
    if args.command == "score":
        strat = os.path.abspath(args.strategy) if args.strategy else "team_submission_tuned.py"
        sys.exit(run_tool("fastsim.py", ["--strategy", strat]))
    run_demo(args)


if __name__ == "__main__":
    main()
