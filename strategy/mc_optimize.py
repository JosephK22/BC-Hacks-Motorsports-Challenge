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

--forever runs a continuous search instead, built to keep finding improvements:
  - a shortlist of the best different candidates, each one a starting point for tweaks;
  - a tweak size that adapts with the 1/5 success rule (Rechenberg);
  - a restart with bigger tweaks after STALL_TRIES tries without a new best;
  - no repeats, and racing: candidates that can no longer reach the shortlist stop being
    scored early (the scenarios most likely to fail are run first).
  Only fully scored candidates can become the best, so saved results are exact.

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

# Safety margin for the stress (hidden-test stand-in) scenarios: a run whose lowest voltage comes
# within this many volts of the 392 V cutoff counts as a fail there, so the winner keeps a buffer
# for a hidden test that may be a little harsher than our stand-ins.
STRESS_V_MARGIN = 2.0

# Search tuning for --forever (see SearchRunner._session for how each one is used).
POOL_SIZE = 8          # shortlist of the best different candidates; new tweaks start from these
RANDOM_FRAC = 0.15     # share of brand-new random candidates once the shortlist is full
RACE_SLACK = 3.0       # racing: assume an unrun scenario can score up to (best seen there + this)
STALL_TRIES = 4000     # this many tries with no new best -> restart the shortlist with bigger tweaks
BATCH_PER_WORKER = 6   # candidates per worker per batch (big enough that workers rarely sit idle)
STEP_MIN, STEP_MAX = 0.6, 4.0   # limits of the adaptive tweak size (1.0 = the classic 1-3 changes)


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


def _score_one(params, sc):
    """Score one set of settings on one scenario: (score, status)."""
    mod = _fresh_strategy(params)  # fresh module = fresh state, like test.py
    m = fastsim.simulate(sc, mod.step)
    s, status = fastsim.score(sc, m)
    if sc.name.startswith("stress") and status == "PASS" and m["min_v"] < fastsim.V_CUTOFF + STRESS_V_MARGIN:
        s, status = 0.0, "VMargin"
    return s, status


def evaluate(params, scs=None):
    """Return (proxy_score, public_score, details) for one set of settings.

    scs: list of fastsim Scenario objects (default: this process's own, set by
    the worker initialiser).
    """
    proxy, pub, details, _ = evaluate_raced(params, scs=scs)
    return proxy, pub, details


def evaluate_raced(params, order=None, threshold=None, caps=None, scs=None):
    """Like evaluate(), but can stop early ("racing").

    Scenarios run in `order` (names; the most likely to fail first). After each one, the best
    proxy the candidate could still reach is worked out, assuming every scenario not yet run scores
    caps[name] (the best score seen there so far plus a slack). If even that is below `threshold`,
    the candidate cannot get into the shortlist, so the rest is skipped.
    Returns (proxy, public, details, complete); for a stopped candidate proxy is that upper bound
    and public is None. With threshold=None every scenario runs (same result as before).
    """
    if scs is None:
        scs = _SCS
    by_name = {sc.name: sc for sc in scs}
    names = [n for n in (order or []) if n in by_name]
    names += [sc.name for sc in scs if sc.name not in names]
    total_w = sum(sc.weight for sc in scs)
    caps = caps or {}
    still_open = sum(caps.get(n, 85.0) * by_name[n].weight for n in names)
    scores, details = {}, {}
    acc = 0.0
    for n in names:
        sc = by_name[n]
        s, status = _score_one(params, sc)
        scores[n] = s
        details[n] = (round(s, 2), status)
        acc += s * sc.weight
        still_open -= caps.get(n, 85.0) * sc.weight
        if threshold is not None and len(scores) < len(names):
            bound = (acc + still_open) / total_w
            if bound < threshold:
                return bound, None, details, False
    # Full result, summed in the scenario-file order so it matches the old evaluate() exactly.
    proxy = sum(scores[sc.name] * sc.weight for sc in scs) / total_w
    pubs = [sc for sc in scs if not sc.name.startswith("stress")]
    pub = sum(scores[sc.name] * sc.weight for sc in pubs) / sum(sc.weight for sc in pubs)
    details = {sc.name: details[sc.name] for sc in scs}
    return proxy, pub, details, True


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
        "V_GUARD": round(rng.uniform(392.0, 430.0), 1),
        "V_FILT_ALPHA": round(rng.uniform(0.2, 1.0), 2),
        "RATE_LAPS": rng.randint(1, 4),
        "EFF_FRAC": round(rng.uniform(0.3, 1.0), 2),
        "ESCALATE_LAPS": rng.randint(0, 12),
        "LIFT_MIN_M": round(rng.uniform(10.0, 14.0), 1),
        "MIN_LEVEL": rng.choice([0, 0, 0, 1, 2, 3, 4]),
        "V_FLOOR": rng.choice([0.0, round(rng.uniform(392.0, 440.0), 1)]),
        "V_SOC_GAIN": round(rng.uniform(0.1, 2.0), 2),
    }


def mutate(st, rng, strength=1.0):
    """A copy of candidate st with a few random changes (used to refine good candidates).

    strength scales the tweak: 1.0 = 1-3 changes with the normal step sizes; smaller = fewer,
    finer changes; larger = more and bigger ones (the search adapts it as it goes)."""
    g = max(0.05, float(strength))
    st = json.loads(json.dumps(st))
    st["lifts"] = {int(k): tuple(v) for k, v in st["lifts"].items()}
    st.setdefault("MIN_LEVEL", 0)
    st.setdefault("V_FLOOR", 0.0)
    st.setdefault("V_SOC_GAIN", 0.5)
    for _ in range(rng.randint(1, max(1, round(3 * g)))):
        key = rng.choice(["lifts", "lifts", "TARGET_SOC", "V_GUARD", "V_FILT_ALPHA", "RATE_LAPS",
                          "EFF_FRAC", "ESCALATE_LAPS", "LIFT_MIN_M", "MIN_LEVEL", "V_FLOOR", "V_SOC_GAIN"])
        if key == "lifts":
            z = rng.choice(ZONES)
            l1 = rng.choice([0] + L_GRID)
            bigger = [L for L in L_GRID if L > l1] if l1 else []
            st["lifts"][z] = (l1, rng.choice([0] + bigger) if bigger else 0)
        elif key == "TARGET_SOC":
            st[key] = round(min(20, max(3, st[key] + rng.gauss(0, 1.5 * g))), 2)
        elif key == "V_GUARD":
            st[key] = round(min(430, max(392, st[key] + rng.gauss(0, 3 * g))), 1)
        elif key == "V_FILT_ALPHA":
            st[key] = round(min(1, max(0.1, st[key] + rng.gauss(0, 0.15 * g))), 2)
        elif key == "RATE_LAPS":
            st[key] = min(5, max(1, st[key] + rng.choice([-1, 1])))
        elif key == "EFF_FRAC":
            st[key] = round(min(1, max(0.2, st[key] + rng.gauss(0, 0.1 * g))), 2)
        elif key == "ESCALATE_LAPS":
            st[key] = min(15, max(0, st[key] + rng.choice([-2, -1, 1, 2])))
        elif key == "MIN_LEVEL":
            st[key] = min(4, max(0, st[key] + rng.choice([-1, 1])))
        elif key == "V_FLOOR":
            # Switch the voltage budget on/off, or nudge its floor.
            if st[key] <= 0 or rng.random() < 0.15:
                st[key] = 0.0 if st[key] > 0 else round(rng.uniform(392.0, 440.0), 1)
            else:
                st[key] = round(min(445, max(392, st[key] + rng.gauss(0, 4 * g))), 1)
        elif key == "V_SOC_GAIN":
            st[key] = round(min(3, max(0.05, st[key] + rng.gauss(0, 0.25 * g))), 2)
        else:
            st[key] = round(min(15, max(10, st[key] + rng.gauss(0, 1 * g))), 1)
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
        "V_FLOOR": st.get("V_FLOOR", 0.0), "V_SOC_GAIN": st.get("V_SOC_GAIN", 0.5),
        "ZONE_PLAN": plan,
    }


_TABLE = None  # the zone table, set once per worker process by _init_all


def _eval_settings(st):
    """Worker job: score one candidate. Returns (proxy, public, details, candidate, params)."""
    st["lifts"] = {int(k): tuple(v) for k, v in st["lifts"].items()}
    p = to_params(st, _TABLE)
    proxy, pub, det = evaluate(p)
    return proxy, pub, det, st, p


def _race_job(job):
    """Worker job for --forever: (key, settings, order, threshold, caps) -> scored candidate.

    The settings are turned into params here (as in _eval_settings) and scored with racing."""
    key, st, order, threshold, caps = job
    st["lifts"] = {int(k): tuple(v) for k, v in st["lifts"].items()}
    p = to_params(st, _TABLE)
    proxy, pub, det, complete = evaluate_raced(p, order, threshold, caps)
    return key, proxy, pub, det, complete, st, p


def _pkey(params):
    """Identity of a candidate: different settings can give the exact same strategy."""
    return json.dumps(params, sort_keys=True)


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
        f"V_FLOOR = {params.get('V_FLOOR', 0.0)}  # voltage budget: keep projected end-of-stint sag above this (V); 0 = off\n"
        f"V_SOC_GAIN = {params.get('V_SOC_GAIN', 0.5)}  # voltage budget: extra SoC (%) saved per volt short\n"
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
    st.setdefault("V_FLOOR", 0.0)
    st.setdefault("V_SOC_GAIN", 0.5)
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


def _top_logged(path, k):
    """The settings of the k highest-scoring different candidates in results_log.csv (best first).

    Used to re-seed the shortlist when a search resumes. Their logged scores may come from older
    scoring, so they are only starting points: each is scored again before it counts."""
    rows = []
    try:
        with open(path, newline="", encoding="utf-8") as f:
            rd = csv.reader(f)
            next(rd, None)
            for row in rd:
                try:
                    rows.append((float(row[2]), row[6]))
                except (ValueError, IndexError):
                    continue
    except OSError:
        return []
    out, seen = [], set()
    for _, js in sorted(rows, key=lambda r: -r[0]):
        if js in seen:
            continue
        seen.add(js)
        try:
            out.append(_norm_settings(json.loads(js)))
        except (ValueError, KeyError, AttributeError):
            continue
        if len(out) >= k:
            break
    return out


# ---------------------------------------------------------------- background runner
class SearchRunner:
    """Continuous Monte Carlo search in a background thread (used by --forever).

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
        except BaseException as e:  # noqa: BLE001 - report anything to the console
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
        # How it avoids getting stuck and wasting time:
        # - Shortlist: the POOL_SIZE best different candidates so far. Each tweak starts from one of
        #   them (the better of two picked at random), not only from the single best, so good
        #   alternatives get explored too.
        # - Adaptive tweak size (the 1/5 success rule): it grows when tweaks often beat the candidate
        #   they came from and shrinks when they rarely do.
        # - Restart: after STALL_TRIES tries with no new best, the shortlist is cut back to the best
        #   alone and the tweaks are made much bigger, so the search looks further away.
        # - No repeats: a strategy already scored this session is skipped.
        # - Racing: the scenarios most likely to fail run first, and scoring stops as soon as a
        #   candidate cannot reach the shortlist any more. Every candidate that could beat the best
        #   is still scored in full, and only full scores are ever saved.
        pending = []  # log rows that could not be written yet (file locked, etc.)
        header_needed = not (os.path.exists(log_path) and os.path.getsize(log_path) > 0)
        weight = {sc.name: sc.weight for sc in scs}
        elite = []    # shortlist entries: {"key", "proxy", "st"}, best first
        caps = {}     # scenario -> best score seen there on a fully scored candidate
        runs, fails = {}, {}  # scenario -> times scored / times failed
        if self._best is not None:
            elite.append({"key": hash(_pkey(self._best["params"])), "proxy": self._best["proxy"],
                          "st": self._best_settings})
            for n, v in self._best["details"].items():
                caps[n] = v[0]
        seen = {e["key"] for e in elite}
        seeds = _top_logged(log_path, POOL_SIZE * 2)  # earlier good candidates, scored again first
        step = 1.0
        since_best = n_raced = n_dupes = n_restarts = 0
        pool = ctx.Pool(self.workers, initializer=_init_all, initargs=(self.data_dir, table))
        try:
            with self._lock:
                self._phase = "searching" if not self._stop.is_set() else "stopping"
                self._t_search = time.time()
            self._say("Searching...")
            last_note = time.time()
            while not self._stop.is_set():
                # Racing settings for this batch (only once the shortlist is full).
                full = len(elite) >= POOL_SIZE
                threshold = elite[-1]["proxy"] if full else None
                race_caps = {n: min(85.0, caps.get(n, 85.0) + RACE_SLACK) for n in weight} if full else None
                order = sorted(weight, key=lambda n: (-weight[n] * (fails.get(n, 0) + 1) / (runs.get(n, 0) + 2),
                                                      not n.startswith("stress")))

                # One batch of new, not-yet-seen candidates.
                jobs, parent_of = [], {}
                attempts = self.workers * BATCH_PER_WORKER * 20
                while len(jobs) < self.workers * BATCH_PER_WORKER and attempts > 0:
                    attempts -= 1
                    parent = None
                    if seeds:
                        st = seeds.pop(0)
                    elif not elite or rng.random() < (RANDOM_FRAC if full else 0.5):
                        st = random_settings(rng)
                    else:
                        a, b = rng.choice(elite), rng.choice(elite)
                        parent = a if a["proxy"] >= b["proxy"] else b
                        st = mutate(parent["st"], rng, step)
                    key = hash(_pkey(to_params(st, table)))
                    if key in seen:
                        n_dupes += 1
                        continue
                    seen.add(key)
                    parent_of[key] = parent["proxy"] if parent else None
                    jobs.append((key, st, order, threshold, race_caps))
                if len(seen) > 2_000_000:
                    seen = {e["key"] for e in elite}
                if not jobs:
                    step = min(STEP_MAX, step * 1.5)  # everything nearby already tried: look further
                    continue
                results = list(pool.imap_unordered(_race_job, jobs))

                # Count every result, queue it for the log, update the shortlist, save a new best at once.
                n_tweaks = n_better = 0
                for key, proxy, pub, det, complete, st, params in results:
                    with self._lock:
                        self._tries += 1
                        self._tries_total += 1
                        tt = self._tries_total
                        cur = self._best["proxy"] if self._best else self._baseline["proxy"]
                    since_best += 1
                    for n, (_, status) in det.items():
                        runs[n] = runs.get(n, 0) + 1
                        if status != "PASS":
                            fails[n] = fails.get(n, 0) + 1
                    if parent_of.get(key) is not None:
                        n_tweaks += 1
                        n_better += int(complete and proxy > parent_of[key])
                    failing = _failing(det)
                    if not complete:
                        n_raced += 1
                        pending.append([_now_iso(), tt, "", "", 0, ";".join(failing + ["stopped_early"]),
                                        json.dumps(st, sort_keys=True)])
                        continue
                    for n, (s, _) in det.items():
                        caps[n] = max(caps.get(n, 0.0), s)
                    pending.append([_now_iso(), tt, round(proxy, 4), round(pub, 4),
                                    int(not failing), ";".join(failing), json.dumps(st, sort_keys=True)])
                    # Shortlist: one entry per score - an exactly equal score is (almost surely) the same
                    # strategy with a setting that has no effect, and copies would crowd out variety.
                    fits = len(elite) < POOL_SIZE or proxy > elite[-1]["proxy"]
                    if fits and all(abs(proxy - e["proxy"]) > 1e-6 for e in elite):
                        elite.append({"key": key, "proxy": proxy, "st": st})
                        elite.sort(key=lambda e: -e["proxy"])
                        del elite[POOL_SIZE:]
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
                        since_best = 0

                # 1/5 success rule: bigger tweaks while they often help, smaller when they rarely do.
                if n_tweaks:
                    step *= 1.5 ** ((n_better / n_tweaks - 0.2) / 0.8)
                    step = min(STEP_MAX, max(STEP_MIN, step))

                # Restart when stuck: keep only the best in the shortlist and look further away.
                if since_best >= STALL_TRIES and self._best is not None:
                    n_restarts += 1
                    since_best = 0
                    elite = elite[:1]
                    step = STEP_MAX / 2
                    self._say(f"No new best in {STALL_TRIES} tries: restart {n_restarts} "
                              "(shortlist cut back to the best, bigger tweaks).")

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
                    done = max(1, st_["tries"])
                    self._say(f"{st_['tries']} tries this session, {st_['rate_per_min']:.0f}/min, "
                              f"best proxy {(st_['best'] or st_['baseline'])['proxy']:.2f} | "
                              f"stopped early {100 * n_raced / done:.0f}%, repeats skipped {n_dupes}, "
                              f"tweak size {step:.2f}"
                              + (f", shortlist {elite[-1]['proxy']:.2f}-{elite[0]['proxy']:.2f}" if elite else ""))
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
    if old and old.get("params") is not None:
        # Re-score the saved best under the CURRENT scenarios: its stored proxy may come from an
        # older scoring (e.g. before new stress tests were added) and would no longer compare fairly.
        old_proxy, _, _ = evaluate(old["params"], _main_scs(a.data_dir))
        if old_proxy >= proxy:
            print(f"\nbest_params.json already holds a better result (proxy {old_proxy:.2f} "
                  "re-scored now); left untouched.")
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
