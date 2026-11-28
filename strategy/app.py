"""
app.py - local web app for the lift-and-coast optimizer (standard library only).

Run:  python app.py            (opens your browser at http://127.0.0.1:8765)
      python app.py --port 9000 --no-browser
"""
import argparse
import json
import math
import multiprocessing
import os
import shutil
import subprocess
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

HERE = os.path.dirname(os.path.abspath(__file__))
UI_DIR = os.path.join(HERE, "ui")
# Repo root (the folder above strategy/) holds track.csv + BC_Hacks_*.csv; hid_data/ holds
# the single-lap HID test files. API file ids are "repo/<name>.csv" and "hid/<name>.csv".
ROOT_DIR = os.path.dirname(HERE)
HID_DIR = os.path.join(HERE, "hid_data")
DATA_DIRS = {"repo": os.path.realpath(ROOT_DIR), "hid": os.path.realpath(HID_DIR)}
sys.path.insert(0, HERE)

import fastsim  # noqa: E402

try:
    import mc_optimize  # noqa: E402
    _MC_ERR = None
except Exception as e:  # keep the server alive; Data/Track tabs still work
    mc_optimize = None
    _MC_ERR = "mc_optimize.py could not be imported: %s" % e


class ApiError(Exception):
    def __init__(self, code, msg):
        Exception.__init__(self, msg)
        self.code, self.msg = code, msg


# ---------------------------------------------------------------- data cache
_cache = {}
_cache_lock = threading.Lock()


def safe_path(rel):
    """Resolve an API file id ("repo/<name>.csv" or "hid/<name>.csv") to a real path.

    Only .csv files that sit DIRECTLY in the repo root or in strategy/hid_data/ are allowed:
    no sub-folders, no "..", no absolute paths; the resolved real path must be a direct child
    of the matching folder (so symlinks pointing elsewhere are refused too)."""
    if not isinstance(rel, str) or not rel or "\x00" in rel:
        raise ApiError(400, "missing or invalid 'file' parameter")
    kind, sep, name = rel.partition("/")
    if not sep or kind not in DATA_DIRS:
        raise ApiError(400, "file must look like repo/<name>.csv or hid/<name>.csv")
    if not name or "/" in name or "\\" in name or ":" in name or ".." in name:
        raise ApiError(400, "invalid file name")
    if not name.lower().endswith(".csv"):
        raise ApiError(400, "only .csv files can be read")
    d = DATA_DIRS[kind]
    full = os.path.realpath(os.path.join(d, name))
    if os.path.normcase(os.path.dirname(full)) != os.path.normcase(d):
        raise ApiError(403, "file is outside the data folders")
    if not os.path.isfile(full):
        raise ApiError(404, "file not found: " + rel)
    return full


def load(rel):
    full = safe_path(rel)
    with _cache_lock:
        if full not in _cache:
            _cache[full] = fastsim.load_clean_csv(full)
        return _cache[full]


def clean(v):
    if isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
        return None
    return v


def clean_list(lst):
    return [clean(v) for v in lst]


def kind_of(rel):
    if rel.startswith("hid/"):
        return "hid"
    return "track" if rel == "repo/track.csv" else "race"


def _nums(cols, name):
    return [v for v in cols.get(name, []) if isinstance(v, float) and not math.isnan(v)]


def summarize(cols, kind):
    if kind == "track":
        d = _nums(cols, "lap_distance_m")
        return {"length_m": round(max(d), 1) if d else None}
    s = {}
    laps = cols.get("lap", [])
    s["laps"] = int(max(laps)) if laps else None
    soc = _nums(cols, "soc_pct")
    s["start_soc"] = round(soc[0], 2) if soc else None
    s["end_soc"] = round(soc[-1], 2) if soc else None
    e = _nums(cols, "cum_energy_kwh")
    s["energy_kwh"] = round(max(e), 3) if e else None
    p = _nums(cols, "dc_power_kw")
    s["max_power_kw"] = round(max(p), 1) if p else None
    v = _nums(cols, "bus_voltage_v")
    s["min_voltage_v"] = round(min(v), 1) if v else None
    t = _nums(cols, "time_s")
    s["duration_s"] = round(t[-1] - t[0], 1) if t else None
    return s


_files_cache = None


def api_files(q):
    global _files_cache
    if _files_cache is None:
        out = []
        for folder, d in (("repo", ROOT_DIR), ("hid", HID_DIR)):
            if not os.path.isdir(d):
                continue
            for name in sorted(os.listdir(d)):
                if not name.lower().endswith(".csv") or not os.path.isfile(os.path.join(d, name)):
                    continue
                rel = folder + "/" + name
                try:
                    cols = load(rel)
                except Exception as e:
                    out.append({"path": rel, "kind": kind_of(rel), "rows": 0,
                                "columns": [], "summary": {}, "error": str(e)})
                    continue
                k = kind_of(rel)
                n = len(next(iter(cols.values()))) if cols else 0
                out.append({"path": rel, "kind": k, "rows": n, "columns": list(cols.keys()),
                            "summary": summarize(cols, k)})
        _files_cache = {"files": out}
    return _files_cache


def api_table(q):
    cols = load(q.get("file", ""))
    try:
        offset = max(0, int(q.get("offset", 0)))
        limit = max(1, min(1000, int(q.get("limit", 200))))
    except ValueError:
        raise ApiError(400, "offset/limit must be integers")
    names = list(cols.keys())
    total = len(cols[names[0]]) if names else 0
    rows = [[clean(cols[c][i]) for c in names] for i in range(offset, min(total, offset + limit))]
    return {"columns": names, "rows": rows, "total": total}


def api_series(q):
    cols = load(q.get("file", ""))
    x = q.get("x", "")
    ys = [y for y in q.get("y", "").split(",") if y]
    if x not in cols:
        raise ApiError(400, "unknown x column: %r" % x)
    for y in ys:
        if y not in cols:
            raise ApiError(400, "unknown y column: %r" % y)
    try:
        mp_ = max(10, min(20000, int(q.get("max_points", 2000))))
    except ValueError:
        raise ApiError(400, "max_points must be an integer")
    n = len(cols[x])
    stride = max(1, int(math.ceil(n / float(mp_))))
    idx = list(range(0, n, stride))
    if idx and idx[-1] != n - 1:
        idx.append(n - 1)
    return {"x": [clean(cols[x][i]) for i in idx],
            "y": {y: [clean(cols[y][i]) for i in idx] for y in ys}}


_track_cache = None


def api_track(q):
    global _track_cache
    if _track_cache is None:
        c = load("repo/track.csv")
        d, bz = c["lap_distance_m"], c["braking_zone"]
        zones = []
        prev = 0
        for i, b in enumerate(bz):
            on = 1 if (b == b and b > 0) else 0
            if on and not prev:
                zones.append({"start_m": clean(d[i]), "x": clean(c["pos_x_m"][i]),
                              "z": clean(c["pos_z_m"][i])})
            prev = on
        _track_cache = {"x": clean_list(c["pos_x_m"]), "z": clean_list(c["pos_z_m"]),
                        "lap_dist": clean_list(d),
                        "braking_zone": [1 if (b == b and b > 0) else 0 for b in bz],
                        "zones": zones}
    return _track_cache


# ------------------------------------------------------------------ optimizer
_runner = None
_runner_cfg = None
_runner_lock = threading.Lock()
_check_state = {"busy": False}


def need_mc():
    if mc_optimize is None:
        raise ApiError(503, _MC_ERR)
    return mc_optimize


def need_runner_class():
    m = need_mc()
    if not hasattr(m, "SearchRunner"):
        raise ApiError(503, "mc_optimize.SearchRunner is not available yet (update mc_optimize.py)")
    return m.SearchRunner


IDLE_STATUS = {"running": False, "phase": "idle", "workers": 0, "tries": 0, "tries_total": 0,
               "elapsed_s": 0, "rate_per_min": 0, "baseline": None, "best": None,
               "history": [], "log": [], "error": None}


_baseline_cache = {"v": None}


def _warm_baseline():
    """Score the untuned team_submission.py once (a few seconds) so the UI can show 'started at'."""
    try:
        m = need_mc()
        proxy, pub, det = m.evaluate({}, m._main_scs(ROOT_DIR))
        _baseline_cache["v"] = {"proxy": proxy, "public": pub, "details": m._details_json(det)}
    except Exception:
        pass


def _extras(s):
    cpu = os.cpu_count() or 1
    s["cpu_count"] = cpu
    s["default_workers"] = max(1, cpu - 1)
    s["tuned_file"] = os.path.isfile(os.path.join(HERE, "team_submission_tuned.py"))
    if s.get("baseline") is None:
        s["baseline"] = _baseline_cache["v"]
    return s


def _status():
    if _runner is None:
        s = dict(IDLE_STATUS)
        if mc_optimize is None or not hasattr(mc_optimize, "SearchRunner"):
            s["error"] = _MC_ERR or "mc_optimize.SearchRunner is not available yet"
        try:  # show progress saved by an earlier run before Start is pressed
            s["best"] = api_params({}).get("best")
            with open(os.path.join(HERE, "results_log.csv"), encoding="utf-8") as f:
                s["tries_total"] = max(0, sum(1 for _ in f) - 1)
        except Exception:
            pass
        return _extras(s)
    return _extras(_runner.status())


def api_status(q):
    return _status()


def api_open_folder(body):
    """Open the strategy folder in the OS file manager. The path is fixed (never from the request)."""
    path = HERE
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)  # noqa: S606 - fixed path
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        else:
            exe = shutil.which("xdg-open")
            if not exe:
                return {"ok": False, "path": path,
                        "error": "No file manager found. Open this folder yourself: " + path}
            subprocess.Popen([exe, path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        return {"ok": False, "path": path, "error": "Could not open the folder (%s). Open it yourself: %s" % (e, path)}
    return {"ok": True, "path": path}


def _opt_int(v, lo, hi, name):
    if v in (None, ""):
        return None
    try:
        v = int(v)
    except (TypeError, ValueError):
        raise ApiError(400, "%s must be a whole number" % name)
    if not lo <= v <= hi:
        raise ApiError(400, "%s must be between %d and %d" % (name, lo, hi))
    return v


def api_start(body):
    global _runner, _runner_cfg
    cls = need_runner_class()
    workers = _opt_int(body.get("workers"), 1, 256, "workers")
    seed = _opt_int(body.get("seed"), 0, 2 ** 31, "seed")
    with _runner_lock:
        if _runner is not None and _runner.status().get("running"):
            return _runner.status()
        if _runner is None or _runner_cfg != (workers, seed):
            _runner = cls(data_dir=ROOT_DIR, workers=workers, seed=seed,
                          state_dir=HERE)
            _runner_cfg = (workers, seed)
        _runner.start()
        return _runner.status()


def api_stop(body):
    with _runner_lock:
        if _runner is not None:
            _runner.stop()
        return _status()


def api_lapview(q):
    m = need_mc()
    if not hasattr(m, "lap_view"):
        raise ApiError(503, "mc_optimize.lap_view is not available yet")
    fname = os.path.basename(q.get("file", ""))
    safe_path("repo/" + fname)
    lap = q.get("lap", "auto")
    if lap != "auto":
        try:
            lap = int(lap)
        except ValueError:
            raise ApiError(400, "lap must be an integer or 'auto'")
    strat = q.get("strategy", "best")
    if strat not in ("best", "current"):
        raise ApiError(400, "strategy must be best or current")
    try:
        r = m.lap_view(ROOT_DIR, fname, lap, strategy=strat, state_dir=HERE)
    except (ValueError, KeyError, IndexError) as e:
        raise ApiError(400, "cannot build lap view: %s" % e)
    except FileNotFoundError as e:
        raise ApiError(404, "file not found: %s" % e)
    r = _deep_clean(r)
    try:
        tl = max(v for v in load("repo/track.csv")["lap_distance_m"] if v == v)
        ld = [v for v in r.get("lap_dist", []) if v is not None]
        r["partial"] = bool(ld) and (max(ld) - min(ld)) < 0.9 * tl
    except Exception:
        r["partial"] = False
    if strat == "best" and not _has_best():
        r["note"] = ("No tuned best exists yet - showing the current team_submission.py instead. "
                     "Run the optimizer to create one.")
    return r


def _has_best():
    try:
        with open(os.path.join(HERE, "best_params.json"), encoding="utf-8") as f:
            return bool(json.load(f).get("params"))
    except (OSError, ValueError, AttributeError):
        return False


def api_check(body):
    m = need_mc()
    if not hasattr(m, "check_scores"):
        raise ApiError(503, "mc_optimize.check_scores is not available yet")
    strat = body.get("strategy", "best")
    if strat not in ("best", "current"):
        raise ApiError(400, "strategy must be best or current")
    if _check_state["busy"]:
        raise ApiError(409, "a score check is already running")
    _check_state["busy"] = True
    res = {}

    def work():
        try:
            res["r"] = m.check_scores(ROOT_DIR, strategy=strat)
        except Exception as e:
            res["e"] = e

    t = threading.Thread(target=work, daemon=True)
    t.start()
    t.join(300)
    _check_state["busy"] = False
    if "e" in res:
        raise ApiError(500, "check failed: %s" % res["e"])
    if "r" not in res:
        raise ApiError(504, "check timed out")
    out = _deep_clean(res["r"])
    if strat == "best" and not _has_best():
        out["note"] = ("No tuned best exists yet - these are the scores of the current "
                       "team_submission.py. Run the optimizer first.")
    return out


def api_params(q):
    """Best params (for the Results tab table), straight from best_params.json."""
    p = os.path.join(HERE, "best_params.json")
    if not os.path.isfile(p):
        return {"best": None}
    try:
        with open(p, encoding="utf-8") as f:
            return {"best": _deep_clean(json.load(f))}
    except Exception as e:
        raise ApiError(500, "cannot read best_params.json: %s" % e)


def _deep_clean(o):
    if isinstance(o, float):
        return clean(o)
    if isinstance(o, dict):
        return {k: _deep_clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_deep_clean(v) for v in o]
    return o


GET_ROUTES = {"/api/files": api_files, "/api/table": api_table, "/api/series": api_series,
              "/api/track": api_track, "/api/search/status": api_status,
              "/api/lapview": api_lapview, "/api/params": api_params}
POST_ROUTES = {"/api/search/start": api_start, "/api/search/stop": api_stop,
               "/api/check": api_check, "/api/open-folder": api_open_folder}

MIME = {".html": "text/html; charset=utf-8", ".js": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8", ".json": "application/json", ".png": "image/png",
        ".svg": "image/svg+xml", ".ico": "image/x-icon"}


class Handler(BaseHTTPRequestHandler):
    server_version = "LiftCoastApp/1.0"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code, obj):
        self._send(code, json.dumps(obj, allow_nan=False).encode("utf-8"), "application/json")

    def _static(self, path):
        if path in ("", "/"):
            path = "/index.html"
        if path.startswith("/ui/"):
            path = path[3:]
        full = os.path.realpath(os.path.join(UI_DIR, path.lstrip("/")))
        root = os.path.realpath(UI_DIR)
        if os.path.commonpath([full, root]) != root or not os.path.isfile(full):
            return self._json(404, {"error": "not found"})
        with open(full, "rb") as f:
            data = f.read()
        self._send(200, data, MIME.get(os.path.splitext(full)[1].lower(), "application/octet-stream"))

    def _dispatch(self, fn, arg):
        try:
            self._json(200, fn(arg))
        except ApiError as e:
            self._json(e.code, {"error": e.msg})
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            try:
                self._json(500, {"error": "%s: %s" % (type(e).__name__, e)})
            except Exception:
                pass

    def do_GET(self):
        u = urlparse(self.path)
        if u.path.startswith("/api/"):
            fn = GET_ROUTES.get(u.path)
            if not fn:
                return self._json(404, {"error": "unknown endpoint"})
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            return self._dispatch(fn, q)
        self._static(u.path)

    def do_POST(self):
        u = urlparse(self.path)
        fn = POST_ROUTES.get(u.path)
        if not fn:
            return self._json(404, {"error": "unknown endpoint"})
        try:
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n else b""
            body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            if not isinstance(body, dict):
                raise ValueError
        except Exception:
            return self._json(400, {"error": "request body must be a JSON object"})
        self._dispatch(fn, body)


def main():
    ap = argparse.ArgumentParser(description="Lift-and-coast optimizer app")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    srv = None
    for port in range(args.port, args.port + 20):
        try:
            srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    if srv is None:
        print("Could not find a free port starting at %d." % args.port)
        sys.exit(1)
    srv.daemon_threads = True
    threading.Thread(target=_warm_baseline, daemon=True).start()
    url = "http://127.0.0.1:%d/" % srv.server_address[1]
    print("Lift-and-coast app running at " + url)
    print("Press Ctrl+C in this window to stop (a running search is stopped cleanly).")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping...")
    finally:
        if _runner is not None:
            try:
                _runner.stop()
            except Exception:
                pass
        srv.server_close()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
