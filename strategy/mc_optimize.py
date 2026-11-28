"""
mc_optimize.py - Monte Carlo search for the best lift-and-coast settings.

What it does
------------
1. Measures every corner: for each braking zone and lift distance, how much
   SoC a lift saves and how much time it costs (cached in zone_table.json).
2. RANDOM SEARCH: tries --samples random settings for team_submission.py
   (which corners, how far before them, target SoC, voltage guard, ...).
3. REFINE: takes the best one and tries --refine small random tweaks of it,
   keeping any tweak that scores higher (hill climbing).
4. Writes the winner into a new strategy file (default team_submission_tuned.py)
   and best_params.json.

Score used to rank settings ("proxy score")
-------------------------------------------
Same 85-point scoring as test.py on the 5 public datasets, PLUS three stress
scenarios (ds1/ds3/ds5 with +25% battery resistance) standing in for the hidden
judging test, which is weighted 2.5 in the official score. Settings that fail a
safety gate on any scenario score 0 there, so risky settings lose.

Usage
-----
  python mc_optimize.py --samples 300 --refine 200
  python mc_optimize.py --workers 8 --seed 1   (data is read from the repo root)
  python mc_optimize.py --forever              (search until Ctrl+C, resumes next time)

Needs fastsim.py and team_submission.py in the same folder.
"""
import argparse
import csv
import importlib.util
import json
import multiprocessing as mp
import os
import random
import re
import threading
import time
from collections import deque
from datetime import datetime

import sys

# Make fastsim.py (same folder) importable however this file is started.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fastsim  # noqa: E402

# The strategy template, the braking-zone starts (m) and the lift distances (m) the search may use.
HERE = os.path.dirname(os.path.abspath(__file__))
STRATEGY = os.path.join(HERE, "team_submission.py")
ZONES = [28, 96, 132, 235, 270, 348, 425, 484, 559, 677, 698, 772, 849, 858, 925]
L_GRID = [20, 30, 45, 60, 85]

_SCS = None  # scenarios, loaded once per worker process


def _init_worker(data_dir):
    """Runs once in every worker process: ignore Ctrl+C (the parent handles it) and load the data."""
    global _SCS
    if mp.current_process().name != "MainProcess":
        import signal  # Ctrl+C in the console is handled by the parent only
        signal.signal(signal.SIGINT, signal.SIG_IGN)
    _SCS = fastsim.load_scenarios(data_dir, include_stress=True)


def _fresh_strategy(params):
    """A brand-new copy of team_submission.py (fresh state) with these settings patched in."""
    spec = importlib.util.spec_from_file_location("strat", STRATEGY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for k, v in params.items():
        if k == "ZONE_PLAN":
            v = [tuple(e) for e in v]
        setattr(mod, k, v)
    return mod


def evaluate(params, scs=None):
    """Return (proxy_score, public_score, details) for one set of settings.

    scs: list of fastsim Scenario objects (default: this process's own, set by
    the worker initialiser).
    """
    if scs is None:
        scs = _SCS
    tot = wt = pub = pub_w = 0.0
    details = {}
    for sc in scs:
        mod = _fresh_strategy(params)  # fresh module = fresh state, like test.py
        s, status = fastsim.score(sc, fastsim.simulate(sc, mod.step))
        details[sc.name] = (round(s, 2), status)
        tot += s * sc.weight
        wt += sc.weight
        if not sc.name.startswith("stress"):
            pub += s * sc.weight
            pub_w += sc.weight
    return tot / wt, pub / pub_w, details


# ---------------------------------------------------------------- zone table
def _zone_job(args):
    """Measure one corner: lift only before zone z, L metres early, and report time lost / SoC saved."""
    z, L = args
    sc = next(s for s in _SCS if s.name == "ds5_time_optimal")  # flat-out-ish driver

    def step(tel, trk):
        d = trk["dist_to_next_brake_m"]
        ld = tel["lap_distance_m"]
        nz = next((q for q in ZONES if q >= ld), ZONES[0])
        ok = nz == z and 10 <= d <= L and tel["brake_pct"] == 0 and trk["braking_zone"] == 0
        return {"lift_cue": int(ok)}

    m = fastsim.simulate(sc, step)
    dt = m["norm_time_s"] - sc.orig["norm_time_s"]
    dsoc = m["norm_final_soc"] - sc.orig["norm_final_soc"]
    return f"{z}_{L}", {"dt": dt, "dsoc": dsoc}


def build_zone_table(pool, path, log=print):
    """Cost/benefit of every (corner, lift distance) pair, measured once and cached in path."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    log("Measuring each corner (one-time, cached in zone_table.json)...")
    jobs = [(z, L) for z in ZONES for L in L_GRID]
    table = dict(pool.map(_zone_job, jobs))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(table, f, indent=1)
    return table


# ---------------------------------------------------------------- settings
def make_plan(lifts, table):
    """lifts: {zone: (L1, L2)} -> ZONE_PLAN sorted by SoC saved per second lost."""
    entries = []
    for z, (l1, l2) in lifts.items():
        if l1 <= 0:
            continue
        a = table[f"{z}_{l1}"]
        if a["dsoc"] > 0.02:
            entries.append((a["dsoc"] / max(a["dt"], 0.02), (z, l1, round(a["dsoc"] / 22, 4))))
        if l2 > l1:
            b = table[f"{z}_{l2}"]
            ds, dt = b["dsoc"] - a["dsoc"], b["dt"] - a["dt"]
            if ds > 0.02:
                entries.append((ds / max(dt, 0.02), (z, l2, round(ds / 22, 4))))
    entries.sort(key=lambda e: -e[0])
    return [e[1] for e in entries]


def random_settings(rng):
    """A completely random candidate: lift distances per corner plus random strategy settings."""
    lifts = {}
    for z in ZONES:
        l1 = rng.choice([0, 0] + L_GRID)
        bigger = [L for L in L_GRID if L > l1] if l1 else []
        l2 = rng.choice([0] + bigger) if bigger and rng.random() < 0.5 else 0
        lifts[z] = (l1, l2)
    return {
        "lifts": lifts,
        "TARGET_SOC": round(rng.uniform(4.0, 16.0), 2),
        "V_GUARD": round(rng.uniform(392.0, 412.0), 1),
        "V_FILT_ALPHA": round(rng.uniform(0.2, 1.0), 2),
        "RATE_LAPS": rng.randint(1, 4),
        "EFF_FRAC": round(rng.uniform(0.3, 1.0), 2),
        "ESCALATE_LAPS": rng.randint(0, 12),
        "LIFT_MIN_M": round(rng.uniform(10.0, 14.0), 1),
        "MIN_LEVEL": rng.choice([0, 0, 0, 1, 2, 3, 4]),
    }


def mutate(st, rng):
    """A copy of candidate st with 1-3 small random changes (used to refine the best one)."""
    st = json.loads(json.dumps(st))
    st["lifts"] = {int(k): tuple(v) for k, v in st["lifts"].items()}
    st.setdefault("MIN_LEVEL", 0)
    for _ in range(rng.randint(1, 3)):
        key = rng.choice(["lifts", "lifts", "TARGET_SOC", "V_GUARD", "V_FILT_ALPHA",
                          "RATE_LAPS", "EFF_FRAC", "ESCALATE_LAPS", "LIFT_MIN_M", "MIN_LEVEL"])
        if key == "lifts":
            z = rng.choice(ZONES)
            l1 = rng.choice([0] + L_GRID)
            bigger = [L for L in L_GRID if L > l1] if l1 else []
            st["lifts"][z] = (l1, rng.choice([0] + bigger) if bigger else 0)
        elif key == "TARGET_SOC":
            st[key] = round(min(20, max(3, st[key] + rng.gauss(0, 1.5))), 2)
        elif key == "V_GUARD":
            st[key] = round(min(415, max(392, st[key] + rng.gauss(0, 3))), 1)
        elif key == "V_FILT_ALPHA":
            st[key] = round(min(1, max(0.1, st[key] + rng.gauss(0, 0.15))), 2)
        elif key == "RATE_LAPS":
            st[key] = min(5, max(1, st[key] + rng.choice([-1, 1])))
        elif key == "EFF_FRAC":
            st[key] = round(min(1, max(0.2, st[key] + rng.gauss(0, 0.1))), 2)
        elif key == "ESCALATE_LAPS":
            st[key] = min(15, max(0, st[key] + rng.choice([-2, -1, 1, 2])))
        elif key == "MIN_LEVEL":
            st[key] = min(4, max(0, st[key] + rng.choice([-1, 1])))
        else:
            st[key] = round(min(15, max(10, st[key] + rng.gauss(0, 1))), 1)
    return st


def to_params(st, table):
    """Turn a search candidate into the exact values written into the strategy's PARAMS block."""
    plan = make_plan(st["lifts"], table)
    return {
        "TARGET_SOC": st["TARGET_SOC"], "V_GUARD": st["V_GUARD"],
        "V_FILT_ALPHA": st["V_FILT_ALPHA"], "RATE_LAPS": st["RATE_LAPS"],
        "EFFICIENT_LEVEL": max(1, round(st["EFF_FRAC"] * len(plan))) if plan else 0,
        "ESCALATE_LAPS": st["ESCALATE_LAPS"], "LIFT_MIN_M": st["LIFT_MIN_M"],
        "MIN_LEVEL": min(st.get("MIN_LEVEL", 0), len(plan)),
        "ZONE_PLAN": plan,
    }


_TABLE = None  # the zone table, set once per worker process by _init_all


def _eval_settings(st):
    """Worker job: score one candidate. Returns (proxy, public, details, candidate, params)."""
    st["lifts"] = {int(k): tuple(v) for k, v in st["lifts"].items()}
    p = to_params(st, _TABLE)
    proxy, pub, det = evaluate(p)
    return proxy, pub, det, st, p


def _init_all(data_dir, table):
    """Worker initialiser for the search: load the data and keep the zone table."""
    global _TABLE
    _init_worker(data_dir)
    _TABLE = table


# ---------------------------------------------------------------- output
def write_strategy(params, out_path):
    """Copy team_submission.py to out_path with its PARAMS block replaced by these settings."""
    with open(STRATEGY, encoding="utf-8") as f:
        src = f.read()
    plan_txt = ",\n".join(f"    ({z}, {L}, {p})" for z, L, p in params["ZONE_PLAN"])
    block = (
        "# --- PARAMS START ---\n"
        f"TARGET_SOC = {params['TARGET_SOC']}  # aim to finish the stint with at least this SoC (%)\n"
        f"LIFT_MIN_M = {params['LIFT_MIN_M']}  # end the cue this far before the braking zone (m)\n"
        "TIGHT_CORNER_M = 40.0  # no cue in corners tighter than this radius (m)\n"
        f"V_GUARD = {params['V_GUARD']}  # lift if smoothed pack voltage falls below this (V)\n"
        f"V_FILT_ALPHA = {params['V_FILT_ALPHA']}  # voltage smoothing: weight of the newest sample\n"
        f"RATE_LAPS = {params['RATE_LAPS']}  # laps used to estimate consumption rate\n"
        f"EFFICIENT_LEVEL = {params['EFFICIENT_LEVEL']}  # normally only use the first N ZONE_PLAN entries\n"
        f"ESCALATE_LAPS = {params['ESCALATE_LAPS']}  # allow the rest of ZONE_PLAN only in the last N laps\n"
        f"MIN_LEVEL = {params.get('MIN_LEVEL', 0)}  # always use at least the first N ZONE_PLAN entries\n"
        "# (braking-zone start [m], lift distance [m], SoC saved per lap [%]), most efficient first\n"
        f"ZONE_PLAN = [\n{plan_txt},\n]\n"
        "# --- PARAMS END ---"
    )
    src = re.sub(r"# --- PARAMS START ---.*?# --- PARAMS END ---", lambda _: block, src, flags=re.S)
    _atomic_write(out_path, src)


def _atomic_write(path, text):
    """Write text to path (UTF-8) via a temp file; fall back to a direct write."""
    tmp = path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    except OSError:
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)


def show(tag, proxy, pub, det):
    """Print one result line, listing any scenario that failed a safety gate."""
    fails = [k for k, (_, s) in det.items() if s != "PASS"]
    print(f"{tag} proxy {proxy:6.2f} | public {pub:6.2f}" + (f" | FAILS: {fails}" if fails else ""))


# ---------------------------------------------------------------- helpers
DEFAULT_DATA_DIR = fastsim.DEFAULT_DATA_DIR   # repo root: track.csv + BC_Hacks_*.csv


def _resolve_dir(data_dir):
    """data_dir as given if it exists, else relative to this file's folder."""
    if data_dir is None:
        return DEFAULT_DATA_DIR
    if os.path.isabs(data_dir) or os.path.isdir(data_dir):
        return os.path.abspath(data_dir)
    return os.path.join(HERE, data_dir)


def _norm_settings(st):
    """Settings from JSON (str keys, list values) -> the form mutate/to_params use."""
    st = json.loads(json.dumps(st))
    st["lifts"] = {int(k): tuple(v) for k, v in st["lifts"].items()}
    st.setdefault("MIN_LEVEL", 0)
    return st


def _details_json(det):
    """Per-scenario (score, status) tuples -> JSON-friendly lists."""
    return {k: [v[0], v[1]] for k, v in det.items()}


def _failing(det):
    """Names of the scenarios that did not PASS."""
    return [k for k, v in det.items() if v[1] != "PASS"]


def _now_iso():
    """Current local time, e.g. 2026-11-28T16:30:00-07:00."""
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _thin(hist, cap=500):
    """Halve the progress history (keeping the last point) until it has at most cap points."""
    while len(hist) > cap:
        hist[:] = hist[0:-1:2] + [hist[-1]]
    return hist


_MAIN_SCS = {}
_MAIN_LOCK = threading.Lock()


def _main_scs(data_dir):
    """Scenarios loaded in the calling process (not the pool workers), cached."""
    key = os.path.abspath(data_dir)
    with _MAIN_LOCK:
        if key not in _MAIN_SCS:
            _MAIN_SCS[key] = fastsim.load_scenarios(key, include_stress=True)
        return _MAIN_SCS[key]


# Columns of results_log.csv (one row per candidate tried).
LOG_HEADER = ["timestamp", "tries_total", "proxy", "public", "all_pass", "failing", "settings_json"]


def _read_log(path):
    """Return (data_row_count, history) from results_log.csv; history = running-max points."""
    n = 0
    hist = []
    best = None
    if not os.path.exists(path):
        return 0, hist
    try:
        with open(path, newline="", encoding="utf-8") as f:
            rd = csv.reader(f)
            next(rd, None)
            for row in rd:
                if len(row) < 3:
                    continue
                n += 1
                try:
                    proxy = float(row[2])
                    tt = int(float(row[1]))
                except ValueError:
                    continue
                if best is None or proxy > best:
                    best = proxy
                    hist.append([tt, round(proxy, 4)])
    except OSError:
        pass
    return n, _thin(hist)


# ---------------------------------------------------------------- background runner
class SearchRunner:
    """Continuous Monte Carlo search in a background thread (used by app.py and --forever).

    start() / stop() control it and status() returns a JSON-safe progress snapshot.
    The best result is saved to best_params.json + team_submission_tuned.py as soon as
    it is found, and every try is appended to results_log.csv so a later run resumes."""

    def __init__(self, data_dir=None, workers=None, seed=None, state_dir=None,
                 out_name="team_submission_tuned.py"):
        self.data_dir = _resolve_dir(data_dir)
        self.workers = int(workers) if workers else max(1, mp.cpu_count() - 1)
        self.seed = seed
        self.state_dir = os.path.abspath(state_dir) if state_dir else HERE
        self.out_name = out_name
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._reset_state()
        self._tries_total = 0
        self._history = []

    # -- state
    def _reset_state(self):
        """Clear the per-session progress (called at construction and at every start)."""
        self._running = False
        self._phase = "idle"
        self._tries = 0
        self._t_start = None
        self._t_end = None
        self._t_search = None
        self._baseline = None
        self._best = None
        self._best_settings = None
        self._log = deque(maxlen=200)
        self._error = None

    def _say(self, msg):
        """Add a timestamped line to the log shown in the app."""
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        with self._lock:
            self._log.append(line)

    def _set_phase(self, phase):
        with self._lock:
            self._phase = phase

    # -- public API
    def start(self):
        """Start searching in the background (does nothing if a search is already running)."""
        old = self._thread
        if old is not None and old.is_alive():
            if self._stop.is_set():
                old.join(60)          # a stop is in progress: let it finish
            if old.is_alive():
                return                # already running
        with self._lock:
            # new session: per-session counters reset; tries_total/history carry on
            keep_total, keep_hist = self._tries_total, self._history
            self._reset_state()
            self._tries_total, self._history = keep_total, keep_hist
            self._running = True
            self._phase = "starting"
            self._t_start = time.time()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name="SearchRunner", daemon=True)
        self._thread.start()

    def stop(self, wait=False):
        """Ask the search to stop after the current batch; wait=True blocks until it has."""
        t = self._thread
        if t is not None and t.is_alive():
            self._stop.set()
            with self._lock:
                if self._phase != "error":
                    self._phase = "stopping"
            if wait:
                t.join()

    def status(self):
        """Snapshot of the progress (phase, tries, rate, baseline, best, log) as plain JSON data."""
        with self._lock:
            now = time.time()
            if self._t_start is None:
                elapsed = 0.0
            else:
                elapsed = (now if self._running else (self._t_end or now)) - self._t_start
            rate = 0.0
            if self._t_search is not None and self._tries:
                span = (now if self._running else (self._t_end or now)) - self._t_search
                rate = self._tries / span * 60.0 if span > 0 else 0.0
            snap = {
                "running": self._running, "phase": self._phase, "workers": self.workers,
                "tries": self._tries, "tries_total": self._tries_total,
                "elapsed_s": round(elapsed, 1), "rate_per_min": round(rate, 1),
                "baseline": self._baseline, "best": self._best,
                "history": self._history, "log": list(self._log), "error": self._error,
            }
            return json.loads(json.dumps(snap))

    # -- thread body
    def _run(self):
        """Thread body: run one session and report any crash to the app instead of dying silently."""
        try:
            self._session()
        except BaseException as e:  # noqa: BLE001 - report anything to the UI
            with self._lock:
                self._error = f"{type(e).__name__}: {e}"
                self._phase = "error"
            self._say(f"ERROR: {type(e).__name__}: {e}")
        finally:
            with self._lock:
                self._running = False
                self._t_end = time.time()
                if self._phase != "error":
                    self._phase = "idle"
            self._say("Stopped.")

    def _session(self):
        """One search session: zone table -> baseline / resume -> search until stopped."""
        # Work out where the state files live (zone_table.json falls back to the shipped copy).
        ctx = mp.get_context("spawn")
        rng = random.Random(self.seed)
        os.makedirs(self.state_dir, exist_ok=True)
        best_path = os.path.join(self.state_dir, "best_params.json")
        log_path = os.path.join(self.state_dir, "results_log.csv")
        out_path = os.path.join(self.state_dir, self.out_name)
        table_path = os.path.join(self.state_dir, "zone_table.json")
        if not os.path.exists(table_path) and os.path.exists(os.path.join(HERE, "zone_table.json")):
            table_path = os.path.join(HERE, "zone_table.json")
        self._say(f"Starting with {self.workers} worker(s).")

        # 1. zone table
        if not os.path.exists(table_path):
            self._set_phase("measuring corners")
            with ctx.Pool(self.workers, initializer=_init_worker, initargs=(self.data_dir,)) as p:
                table = build_zone_table(p, table_path, log=self._say)
            self._say("Corner measurements done.")
        else:
            with open(table_path, encoding="utf-8") as f:
                table = json.load(f)
        if self._stop.is_set():
            return

        # 2. baseline + resume
        self._set_phase("starting")
        scs = _main_scs(self.data_dir)
        proxy, pub, det = evaluate({}, scs)
        with self._lock:
            self._baseline = {"proxy": proxy, "public": pub, "details": _details_json(det)}
        self._say(f"Baseline (current team_submission.py): proxy {proxy:.2f}, public {pub:.2f}")

        n_rows, hist = _read_log(log_path)
        with self._lock:
            self._tries_total = n_rows
            self._history = hist
        if n_rows:
            self._say(f"Resuming: {n_rows} earlier tries found in results_log.csv.")
        try:
            with open(best_path, encoding="utf-8") as f:
                saved = json.load(f)
        except (OSError, ValueError):
            saved = None
        if saved and saved.get("settings"):
            try:
                st = _norm_settings(saved["settings"])
                params = to_params(st, table)
                bp, bpub, bdet = evaluate(params, scs)
                best = {"proxy": bp, "public": bpub, "details": _details_json(bdet),
                        "params": params, "found_at": saved.get("found_at") or _now_iso(),
                        "tries_total_at": saved.get("tries_total_at", self._tries_total)}
                with self._lock:
                    self._best = best
                    self._best_settings = st
                    if not self._history or self._history[-1][1] < round(bp, 4):
                        self._history.append([self._tries_total, round(bp, 4)])
                write_strategy(params, out_path)
                self._say(f"Loaded saved best: proxy {bp:.2f}, public {bpub:.2f}")
            except Exception as e:  # noqa: BLE001 - bad saved file: just start fresh
                self._say(f"Could not reuse best_params.json ({e}); starting fresh.")
        if self._stop.is_set():
            return

        # 3. search loop
        pending = []  # log rows that could not be written yet (file locked, etc.)
        header_needed = not (os.path.exists(log_path) and os.path.getsize(log_path) > 0)
        pool = ctx.Pool(self.workers, initializer=_init_all, initargs=(self.data_dir, table))
        try:
            with self._lock:
                self._phase = "searching" if not self._stop.is_set() else "stopping"
                self._t_search = time.time()
            self._say("Searching...")
            last_note = time.time()
            while not self._stop.is_set():
                # One batch: ~30% brand-new random candidates, the rest tweaks of the best so far.
                with self._lock:
                    bs = self._best_settings
                cands = [random_settings(rng) if (bs is None or rng.random() < 0.3) else mutate(bs, rng)
                         for _ in range(self.workers * 2)]
                results = list(pool.imap_unordered(_eval_settings, cands))

                # Count every result, queue it for the log, and save it at once if it is a new best.
                for proxy, pub, det, st, params in results:
                    with self._lock:
                        self._tries += 1
                        self._tries_total += 1
                        tt = self._tries_total
                        cur = self._best["proxy"] if self._best else self._baseline["proxy"]
                    fails = _failing(det)
                    pending.append([_now_iso(), tt, round(proxy, 4), round(pub, 4),
                                    int(not fails), ";".join(fails), json.dumps(st, sort_keys=True)])
                    if proxy > cur:
                        best = {"proxy": proxy, "public": pub, "details": _details_json(det),
                                "params": params, "found_at": _now_iso(), "tries_total_at": tt}
                        with self._lock:
                            self._best = best
                            self._best_settings = st
                            self._history.append([tt, round(proxy, 4)])
                            _thin(self._history)
                        self._save_best(best, st, best_path, out_path)
                        self._say(f"New best: proxy {proxy:.2f}, public {pub:.2f} (try {tt})")
                # Append the batch to results_log.csv (kept in memory and retried if the file is locked).
                try:
                    with open(log_path, "a", newline="", encoding="utf-8") as f:
                        w = csv.writer(f)
                        if header_needed:
                            w.writerow(LOG_HEADER)
                            header_needed = False
                        w.writerows(pending)
                    pending = []
                except OSError as e:
                    if len(pending) > 5000:
                        pending = pending[-5000:]
                    self._say(f"Could not write results_log.csv ({e}); will retry.")

                # A progress line in the log every 30 s.
                if time.time() - last_note > 30:
                    last_note = time.time()
                    st_ = self.status()
                    self._say(f"{st_['tries']} tries this session, {st_['rate_per_min']:.0f}/min, "
                              f"best proxy {(st_['best'] or st_['baseline'])['proxy']:.2f}")
        finally:
            pool.close()
            pool.join()

    def _save_best(self, best, settings, best_path, out_path):
        """Write best_params.json and regenerate team_submission_tuned.py for a new best."""
        data = {"proxy": best["proxy"], "public": best["public"], "details": best["details"],
                "params": best["params"], "settings": settings, "found_at": best["found_at"],
                "tries_total_at": best["tries_total_at"]}
        try:
            _atomic_write(best_path, json.dumps(data, indent=1))
            write_strategy(best["params"], out_path)
        except OSError as e:
            self._say(f"Could not save best files ({e}).")


# ---------------------------------------------------------------- lap view / score check
_SC_CACHE = {}          # (data_dir, file_name) -> (Scenario, no-cue trace stats)
_SC_LOCK = threading.Lock()


def _strategy_params(strategy, state_dir=None):
    """Params dict for "best" (from best_params.json) or {} for "current"."""
    if strategy == "best":
        path = os.path.join(os.path.abspath(state_dir) if state_dir else HERE, "best_params.json")
        try:
            with open(path, encoding="utf-8") as f:
                p = json.load(f).get("params")
            if p:
                return p
        except (OSError, ValueError):
            pass
    elif strategy != "current":
        raise ValueError("strategy must be 'best' or 'current'")
    return {}


def _lap_scenario(data_dir, file_name):
    """Load one race file as a Scenario plus its no-cue trace (cached; only plain .csv names)."""
    data_dir = _resolve_dir(data_dir)
    if os.path.basename(file_name) != file_name or not file_name.lower().endswith(".csv"):
        raise ValueError(f"bad file name: {file_name!r}")
    key = (data_dir, file_name)
    with _SC_LOCK:
        if key not in _SC_CACHE:
            path = os.path.join(data_dir, file_name)
            if not os.path.isfile(path):
                raise FileNotFoundError(f"{file_name} not found in {data_dir}")
            ir = next((p[2] for p in fastsim.PUBLIC_DATASETS if p[1] == file_name), 1.0)
            tctx = fastsim.load_track_ctx(data_dir)
            sc = fastsim.Scenario(file_name, fastsim.load_clean_csv(path), tctx, ir, 1.0)
            orig = fastsim.simulate(sc, lambda a, b: {"lift_cue": 0}, trace=True)
            _SC_CACHE[key] = (sc, orig["trace"])
        return _SC_CACHE[key]


def _pick_auto_lap(tr, track_len):
    """The full lap on which the strategy lifts the most (most lift-cue rows)."""
    per = {}
    for l, c, d in zip(tr["lap"], tr["cue"], tr["lap_dist"]):
        e = per.setdefault(l, [0, 0, 1e300, -1e300])
        e[0] += 1 if c else 0
        e[1] += 1
        e[2] = min(e[2], d)
        e[3] = max(e[3], d)
    full = {l: e for l, e in per.items() if e[3] - e[2] >= 0.9 * track_len}
    pool = full or per
    # most lift rows; ties (e.g. no lifts at all) -> the lap nearest lap 10
    return int(min(pool, key=lambda l: (-pool[l][0], abs(l - 10), l)))


def lap_view(data_dir, file_name, lap, strategy="best", state_dir=None):
    """One lap of a race file, with and without the strategy (speed, SoC, time, cue) for the app."""
    # Run the whole race with the strategy, then pick the lap to show.
    sc, otr = _lap_scenario(data_dir, file_name)
    mod = _fresh_strategy(_strategy_params(strategy, state_dir))
    m = fastsim.simulate(sc, mod.step, trace=True)
    tr = m["trace"]
    if lap == "auto":
        track_len = max(v for v in sc.lap_dist if v == v)
        lap = _pick_auto_lap(tr, track_len)
    lap = int(lap)
    if lap < 1 or lap > sc.logged_laps:
        raise ValueError(f"lap must be 1..{sc.logged_laps}")
    # Keep only that lap's samples and return them next to the no-cue run.
    idx = [i for i, l in enumerate(tr["lap"]) if l == lap]
    pick = lambda arr: [round(arr[i], 3) for i in idx]  # noqa: E731
    s, status = fastsim.score(sc, m)
    return {
        "file": file_name, "lap": lap, "ir_scale": sc.ir_scale,
        "lap_dist": pick(tr["lap_dist"]),
        "orig_speed": pick(otr["speed_kmh"]),
        "ref_speed": pick(tr["ref_speed_kmh"]),
        "mod_speed": pick(tr["speed_kmh"]),
        "cue": [int(tr["cue"][i]) for i in idx],
        "orig_soc": pick(otr["soc"]),
        "mod_soc": pick(tr["soc"]),
        "orig_time": pick(otr["time_s"]),
        "mod_time": pick(tr["time_s"]),
        "score": [round(s, 2), status],
    }


def check_scores(data_dir, strategy="best", state_dir=None):
    """Score the saved best ("best") or the untuned file ("current") on every scenario."""
    scs = _main_scs(_resolve_dir(data_dir))
    proxy, pub, det = evaluate(_strategy_params(strategy, state_dir), scs)
    return {"proxy": proxy, "public": pub, "details": _details_json(det)}


# ---------------------------------------------------------------- CLI
def main():
    """Command-line search: random search + refine, then write the winner if it beats the saved one."""
    ap = argparse.ArgumentParser(description="Monte Carlo tuner for team_submission.py")
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                    help="folder with track.csv and BC_Hacks_*.csv (default: the repo root)")
    ap.add_argument("--samples", type=int, default=200, help="random settings to try")
    ap.add_argument("--refine", type=int, default=150, help="hill-climbing tweaks of the best")
    ap.add_argument("--workers", type=int, default=max(1, mp.cpu_count() - 1))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="team_submission_tuned.py")
    ap.add_argument("--forever", action="store_true",
                    help="search continuously until Ctrl+C (resumes from best_params.json)")
    a = ap.parse_args()
    a.data_dir = _resolve_dir(a.data_dir)
    if a.forever:
        return forever(a)
    rng = random.Random(a.seed)
    t0 = time.time()
    ctx = mp.get_context("spawn")

    # 0. Corner cost/benefit table (cached after the first run).
    with ctx.Pool(a.workers, initializer=_init_worker, initargs=(a.data_dir,)) as pool:
        table = build_zone_table(pool, os.path.join(HERE, "zone_table.json"))

    with ctx.Pool(a.workers, initializer=_init_all, initargs=(a.data_dir, table)) as pool:
        # Baseline: current team_submission.py settings
        _init_all(a.data_dir, table)
        base = evaluate({})
        show("Current team_submission.py:", *base)
        best = (base[0], base[1], base[2], None, {})

        # 1. Random search
        print(f"\nRandom search: {a.samples} samples on {a.workers} workers")
        cands = [random_settings(rng) for _ in range(a.samples)]
        for i, (proxy, pub, det, st, p) in enumerate(pool.imap_unordered(_eval_settings, cands), 1):
            if proxy > best[0]:
                best = (proxy, pub, det, st, p)
                show(f"  [{i:4d}] new best", proxy, pub, det)
            elif i % 25 == 0:
                print(f"  [{i:4d}] ... {time.time() - t0:5.0f} s")

        # 2. Refine around the best (batches of tweaks evaluated in parallel)
        if best[3] is not None and a.refine > 0:
            print(f"\nRefining: {a.refine} tweaks")
            done = 0
            while done < a.refine:
                batch = [mutate(best[3], rng) for _ in range(min(a.workers * 2, a.refine - done))]
                for proxy, pub, det, st, p in pool.map(_eval_settings, batch):
                    if proxy > best[0]:
                        best = (proxy, pub, det, st, p)
                        show(f"  [{done:4d}] better", proxy, pub, det)
                done += len(batch)

    # 3. Report the winner and save it - unless best_params.json already holds something better.
    proxy, pub, det, st, params = best
    print("\n=== BEST ===")
    show("", proxy, pub, det)
    for k, v in det.items():
        print(f"  {k:<20} {v[1]:<8} {v[0]:6.2f}")
    if st is None:
        print("No random setting beat the current file; nothing written.")
        return
    bp_path = os.path.join(HERE, "best_params.json")
    try:
        with open(bp_path, encoding="utf-8") as f:
            old = json.load(f)
    except (OSError, ValueError):
        old = None
    if old and old.get("proxy", -1) >= proxy:
        print(f"\nbest_params.json already holds a better result (proxy {old['proxy']:.2f}); "
              "left untouched.")
        return
    out = a.out if os.path.isabs(a.out) else os.path.join(HERE, a.out)
    write_strategy(params, out)
    _atomic_write(bp_path, json.dumps(
        {"proxy": proxy, "public": pub, "details": _details_json(det), "params": params,
         "settings": st, "found_at": _now_iso(), "tries_total_at": a.samples + a.refine}, indent=1))
    print(f"\nWrote {a.out} and best_params.json  ({time.time() - t0:.0f} s total)")
    print(f"Check it with:  python fastsim.py --strategy {a.out}")


def forever(a):
    """--forever: run SearchRunner in the console, printing its log until Ctrl+C."""
    runner = SearchRunner(data_dir=a.data_dir, workers=a.workers, seed=a.seed, out_name=a.out)
    runner.start()
    last = None
    print("Searching until Ctrl+C. Progress is saved; run again to resume.")
    try:
        while True:
            time.sleep(1.0)
            st = runner.status()
            lines = st["log"]
            start = lines.index(last) + 1 if last in lines else 0
            for line in lines[start:]:
                print(line)
            if lines:
                last = lines[-1]
            if not st["running"]:
                if st["error"]:
                    print("Error:", st["error"])
                break
    except KeyboardInterrupt:
        print("\nStopping (finishing the current batch)...")
    runner.stop(wait=True)
    st = runner.status()
    if st["best"]:
        print(f"Best: proxy {st['best']['proxy']:.2f}, public {st['best']['public']:.2f}")
        print(f"Wrote {a.out} and best_params.json")


if __name__ == "__main__":
    mp.freeze_support()
    main()
