"""
fastsim.py - fast copy of the simulator and scoring in the organizers' test.py
(kept here as official_test.py).

Same physics and scoring as test.py's simulate_trace() / evaluate_scenario(),
but it reads the data into plain lists once instead of using pandas row by
row, and it skips plotting. Pure Python: no pandas or numpy needed (so it runs
even where Windows Smart App Control blocks those libraries).
Run `python fastsim.py` (or `--strategy other_file.py`) to print scores.
"""
import csv
import io
import math
import os

# The CSV data (track.csv, BC_Hacks_*.csv) lives in the repo root = the folder above strategy/.
HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DATA_DIR = os.path.dirname(HERE)

# Race and car constants - these must match official_test.py exactly or the scores drift.
TOTAL_LAPS = 22
DT_S = 0.10
PACK_CAPACITY_KWH = 5.04
V_MAX = 588.0
V_CUTOFF = 392.0
P_DC_LIMIT_KW = 75.0
MIN_SOC_RESERVE_PCT = 2.0
OPTIMAL_SOC_TARGET_PCT = 5.0
VEH_MASS_KG = 295.0
RHO_AIR = 1.225
CDA = 1.15
CRR = 0.015
G = 9.81
R_PACK_NOM_OHM = 0.50

# The 5 public datasets: (scenario name, file, battery-resistance multiplier, score weight).
PUBLIC_DATASETS = [
    ("ds1_unmanaged", "BC_Hacks_unmanaged_energy.csv", 1.00, 1.0),
    ("ds2_lift_coast", "BC_Hacks_Lift_and_cost.csv", 1.00, 1.0),
    ("ds3_hard_push", "BC_Hacks_hard_push_and_recover_drive.csv", 1.00, 1.2),
    ("ds4_noisy_ir", "BC_Hacks_noisy_data.csv", 1.25, 1.2),
    ("ds5_time_optimal", "BC_Hacks_time_optimized.csv", 1.00, 1.1),
]
# Extra "what if" scenarios standing in for the hidden test (weight 2.5 in test.py), used by
# the optimizer only - they never change the public score. Total stress weight = 2.5.
# 1) Same drives, but with +25% battery resistance -> deeper voltage sag.
STRESS_DATASETS = [
    ("stress_ds1_highIR", "BC_Hacks_unmanaged_energy.csv", 1.25, 2.5 / 6),
    ("stress_ds3_highIR", "BC_Hacks_hard_push_and_recover_drive.csv", 1.25, 2.5 / 6),
    ("stress_ds5_highIR", "BC_Hacks_time_optimized.csv", 1.25, 2.5 / 6),
]
# 2) Composites shaped like the hidden "22-lap composite stress test" (challenge brief/README):
# laps stitched from the public logs and labelled with PHASE names, so - exactly as in test.py -
# battery resistance is +25% only in PHASE4_NOISY_HIGH_IR and PHASE5_LOW_SOC_ENDGAME.
# Each segment: (file, first lap, last lap, phase label). Balanced so that with no cues the pack
# ends near the 2% reserve (like the brief's judging lap: 6.5% -> 2.02%) with a high-IR endgame.
COMPOSITE_STRESS = [
    ("stress_composite_A", 2.5 / 6, [
        ("BC_Hacks_hard_push_and_recover_drive.csv", 1, 7, "PHASE1_AGGRESSIVE_PUSH"),
        ("BC_Hacks_Lift_and_cost.csv", 8, 14, "PHASE2_LIFT_COAST"),
        ("BC_Hacks_time_optimized.csv", 15, 17, "PHASE3_TIME_OPTIMAL"),
        ("BC_Hacks_noisy_data.csv", 18, 19, "PHASE4_NOISY_HIGH_IR"),
        ("BC_Hacks_time_optimized.csv", 20, 22, "PHASE5_LOW_SOC_ENDGAME")]),
    ("stress_composite_B", 2.5 / 6, [
        ("BC_Hacks_time_optimized.csv", 1, 10, "PHASE1_TIME_OPTIMAL"),
        ("BC_Hacks_unmanaged_energy.csv", 11, 13, "PHASE2_FULL_ATTACK"),
        ("BC_Hacks_Lift_and_cost.csv", 14, 14, "PHASE3_LIFT_COAST"),
        ("BC_Hacks_noisy_data.csv", 15, 18, "PHASE4_NOISY_HIGH_IR"),
        ("BC_Hacks_time_optimized.csv", 19, 22, "PHASE5_LOW_SOC_ENDGAME")]),
    ("stress_composite_C", 2.5 / 6, [
        ("BC_Hacks_unmanaged_energy.csv", 1, 6, "PHASE1_FULL_ATTACK"),
        ("BC_Hacks_Lift_and_cost.csv", 7, 11, "PHASE2_LIFT_COAST"),
        ("BC_Hacks_time_optimized.csv", 12, 15, "PHASE3_TIME_OPTIMAL"),
        ("BC_Hacks_noisy_data.csv", 16, 18, "PHASE4_NOISY_HIGH_IR"),
        ("BC_Hacks_time_optimized.csv", 19, 22, "PHASE5_LOW_SOC_ENDGAME")]),
]

# Open-circuit voltage curve of the pack: SoC fraction (x) -> volts (y), linearly interpolated.
_OCV_XP = [0.00, 0.05, 0.15, 0.50, 0.85, 1.00]
_OCV_FP = [392.0, 448.0, 476.0, 508.0, 556.0, 588.0]


# Linear interpolation of x on the (xp, fp) curve, clamped at both ends (like numpy.interp).
def _interp(x, xp, fp):
    if x <= xp[0]:
        return fp[0]
    for k in range(1, len(xp)):
        if x <= xp[k]:
            return fp[k - 1] + (fp[k] - fp[k - 1]) * (x - xp[k - 1]) / (xp[k] - xp[k - 1])
    return fp[-1]


# Keep x inside [lo, hi].
def _clip(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


# Pack open-circuit voltage (V) at a given state of charge (%).
def ocv(soc_pct):
    return _interp(_clip(soc_pct / 100.0, 0.0, 1.0), _OCV_XP, _OCV_FP)


# float(s), or NaN when the cell is blank or not a number (like pandas does).
def _num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


def load_clean_csv(filepath):
    """Same cleaning rules as test.py. Returns {column: list}."""
    # Skip any text before the header row (some files have a preamble or LaTeX-escaped "\_").
    with open(filepath, "rb") as f:
        raw = f.read()
    for marker in (b"time\\_s", b"time_s", b"lap\\_distance\\_m", b"lap_distance_m"):
        idx = raw.find(marker)
        if idx != -1:
            break
    else:
        idx = 0
    text = raw[idx:].decode("utf-8", errors="ignore").replace("\\_", "_")

    # Parse the CSV, dropping blank lines and rows with the wrong number of fields.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    reader = csv.reader(io.StringIO("\n".join(lines)))
    header = next(reader)
    ncol = len(header)
    rows = [r for r in reader if len(r) == ncol]  # like on_bad_lines="skip"
    cols = {h: [] for h in header}
    for r in rows:
        for h, v in zip(header, r):
            cols[h].append(v if h == "stint_phase" else _num(v))
    n = len(rows)

    # Drop rows missing key values, then cut the file where time (telemetry) or lap
    # distance (track) jumps backwards, i.e. where a second recording was appended.
    if "time_s" in cols:
        need = ["time_s", "lap_distance_m", "speed_kmh", "soc_pct"]
        keep = [i for i in range(n) if not any(math.isnan(cols[c][i]) for c in need)]
        cols = {h: [v[i] for i in keep] for h, v in cols.items()}
        t = cols["time_s"]
        cut = next((i for i in range(1, len(t)) if t[i] - t[i - 1] < -1.0), None)
    else:
        need = ["lap_distance_m", "dist_to_next_brake_m"]
        keep = [i for i in range(n) if not any(math.isnan(cols[c][i]) for c in need)]
        cols = {h: [v[i] for i in keep] for h, v in cols.items()}
        d = cols["lap_distance_m"]
        cut = next((i for i in range(1, len(d)) if d[i] - d[i - 1] < -10.0), None)
    if cut is not None:
        cols = {h: v[:cut] for h, v in cols.items()}
    return cols


class Scenario:
    """One dataset, pre-converted to arrays, with its unmodified-run stats cached."""

    def __init__(self, name, df, track_ctx, ir_scale, weight):
        # Copy the columns the simulator needs into plain lists.
        self.name, self.ir_scale, self.weight = name, ir_scale, weight
        self.n = len(df["lap"])
        self.track_ctx = track_ctx
        self.lap = [int(x) for x in df["lap"]]
        self.lap_dist = df["lap_distance_m"]
        self.total_dist = df["total_distance_m"]
        self.speed = df["speed_kmh"]
        self.thr = df["throttle_pct"]
        self.brk = df["brake_pct"]
        self.cur = df["bus_current_a"]
        self.glat = df["g_lat"]
        self.glong = df["g_long"]
        self.power = df["dc_power_kw"]

        # Energy used in each 0.1 s step, the starting SoC, and how many laps were logged.
        cum = df["cum_energy_kwh"]
        self.d_energy = [max(0.0, cum[0])] + [max(0.0, cum[i] - cum[i - 1]) for i in range(1, self.n)]
        self.soc0 = float(df["soc_pct"][0])
        self.logged_laps = max(1, max(self.lap))

        # Battery resistance per row: the hidden-test style file raises it only in its
        # noisy / low-SoC phases; every other file uses one value for the whole run.
        ph = [str(p) for p in df.get("stint_phase", [])]
        if any(p.startswith("PHASE") for p in ph):
            hi = ("PHASE4_NOISY_HIGH_IR", "PHASE5_LOW_SOC_ENDGAME")
            self.r_int = [R_PACK_NOM_OHM * (1.25 if p in hi else 1.0) for p in ph]
        else:
            self.r_int = [R_PACK_NOM_OHM * ir_scale] * self.n

        # Which per-metre track row each sample uses, and the run with no lift cues at all
        # (the baseline every score is compared against).
        last = len(track_ctx) - 1
        self.trk_idx = [int(_clip(round(0.0 if math.isnan(x) else x), 0, last)) for x in self.lap_dist]
        self.orig = simulate(self, lambda a, b: {"lift_cue": 0})


def simulate(sc, step_fn, trace=False):
    """Replay one scenario, asking step_fn for a lift cue every 0.1 s; returns the metrics
    the scorer needs (and, with trace=True, every sample for plotting)."""
    # Set up the run: results are scaled to a full 22-lap stint, counters start at zero.
    stint_scale = TOTAL_LAPS / float(sc.logged_laps)
    soc = sc.soc0
    cum_e = 0.0
    t_sim = 0.0
    v = sc.speed[0] / 3.6
    min_v, max_p = V_MAX, 0.0
    chatter, prev_cue, sw = 0, 0, 0
    tp = fp = fn = 0
    sq = 0.0
    n = sc.n
    e_target_total = PACK_CAPACITY_KWH * (1.0 - OPTIMAL_SOC_TARGET_PCT / 100.0) / stint_scale
    drag_k = 0.5 * RHO_AIR * CDA
    f_roll = CRR * VEH_MASS_KG * G
    if trace:
        tr = {k: [] for k in ("lap", "lap_dist", "speed_kmh", "ref_speed_kmh",
                              "cue", "soc", "v_term", "power_kw", "time_s")}
    for i in range(n):
        # Build the telemetry the strategy sees (voltage from the previous step's current).
        trk = sc.track_ctx[sc.trk_idx[i]]
        r = sc.r_int[i]
        i_prev = sc.cur[i]
        v_meas = max(350.0, ocv(soc) - abs(i_prev) * r)
        tel = {
            "time_s": round(t_sim, 2), "lap": int(sc.lap[i]), "lap_distance_m": sc.lap_dist[i],
            "total_distance_m": sc.total_dist[i], "speed_kmh": round(v * 3.6, 2),
            "throttle_pct": sc.thr[i], "brake_pct": sc.brk[i], "bus_voltage_v": round(v_meas, 2),
            "bus_current_a": i_prev, "soc_pct": round(soc, 3), "cum_energy_kwh": round(cum_e, 4),
            "g_lat": sc.glat[i], "g_long": sc.glong[i], "total_laps": sc.logged_laps,
        }
        # Ask the strategy for this step's cue.
        out = step_fn(tel, trk) or {}
        cue = 1 if int(out.get("lift_cue", 0)) > 0 else 0

        # Chatter: count cue on/off switches within 90 m of a brake zone (more than 2 is penalised).
        d_brk = trk["dist_to_next_brake_m"]
        if d_brk <= 90.0:
            if cue != prev_cue:
                sw += 1
        else:
            if sw > 2:
                chatter += sw - 2
            sw = 0
        prev_cue = cue

        # Spatial accuracy: a cue is "right" when it is 10-85 m before a brake zone and not braking.
        win = (10.0 <= d_brk <= 85.0) and (sc.brk[i] == 0)
        if cue and win:
            tp += 1
        elif cue:
            fp += 1
        elif win:
            fn += 1

        # Car physics for this step: braking follows the log; a lift coasts against drag,
        # rolling resistance and grade; otherwise the car catches back up to the logged speed.
        ref_v = sc.speed[i] / 3.6
        if sc.brk[i] > 1.0:
            v = ref_v
            p_kw = 0.0
            de = 0.0
        elif cue and sc.thr[i] > 5.0:
            f_grade = VEH_MASS_KG * G * (trk["grade_pct"] / 100.0)
            v = max(1.0, v - (drag_k * v * v + f_roll + f_grade) / VEH_MASS_KG * DT_S)
            p_kw = 0.15
            de = p_kw * DT_S / 3600.0
        else:
            v = 0.75 * v + 0.25 * ref_v
            catch = min(12.0, (VEH_MASS_KG * v * max(0.0, ref_v - v) / DT_S) / 1000.0)
            p_kw = min(P_DC_LIMIT_KW, max(0.0, sc.power[i]) + 0.15 * catch)
            de = sc.d_energy[i] + (0.15 * catch * DT_S) / 3600.0

        # Advance time (slower than logged = more time), then the battery: terminal voltage
        # under this power draw, energy used and the new SoC.
        ratio = max(0.75, min(1.10, v / max(1.0, ref_v)))
        t_sim += DT_S / ratio
        vo = ocv(soc)
        disc = max(0.0, vo * vo - 4.0 * r * (p_kw * 1000.0))
        i_bus = (vo - math.sqrt(disc)) / (2.0 * r)
        v_term = vo - i_bus * r
        cum_e += de
        soc -= de / PACK_CAPACITY_KWH * 100.0

        # Record the sample (trace mode only) and track the worst voltage, peak power and
        # how far the energy use strays from an even spend over the stint.
        if trace:
            tr["lap"].append(sc.lap[i])
            tr["lap_dist"].append(sc.lap_dist[i])
            tr["speed_kmh"].append(v * 3.6)
            tr["ref_speed_kmh"].append(sc.speed[i])
            tr["cue"].append(cue)
            tr["soc"].append(soc)
            tr["v_term"].append(v_term)
            tr["power_kw"].append(p_kw)
            tr["time_s"].append(t_sim)
        if v_term < min_v:
            min_v = v_term
        if p_kw > max_p:
            max_p = p_kw
        sq += (cum_e - (i + 1) / n * e_target_total) ** 2

    # Summarise the run, normalised to a full 22-lap stint.
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    res = {
        "logged_laps": sc.logged_laps,
        "norm_time_s": t_sim * stint_scale,
        "norm_final_soc": 100.0 - (cum_e * stint_scale / PACK_CAPACITY_KWH) * 100.0,
        "min_v": min_v, "max_p_kw": max_p, "chatter_events": chatter,
        "spatial_f1": 2 * prec * rec / max(1e-6, prec + rec),
    }
    if trace:
        res["trace"] = tr
    return res


def score(sc, m):
    """Same 85-point scoring as test.py's evaluate_scenario()."""
    # Safety gates: running the pack below 2% SoC, under 392 V or over 75 kW scores 0.
    o = sc.orig
    fails = []
    if m["norm_final_soc"] < MIN_SOC_RESERVE_PCT:
        fails.append("SoC")
    if m["min_v"] < V_CUTOFF:
        fails.append("Voltage")
    if m["max_p_kw"] > P_DC_LIMIT_KW + 0.1:
        fails.append("Power")
    if fails:
        return 0.0, ",".join(fails)
    # Pace (45): lose points for each second over 3 s slower than the no-cue run.
    # Energy (25): SoC saved vs the no-cue run. Ergonomics (15): little chatter + well-placed cues.
    dt = m["norm_time_s"] - o["norm_time_s"]
    pace = 45.0 * _clip(1.0 - max(0.0, dt - 3.0) / 30.0, 0.0, 1.0)
    gain = max(0.0, m["norm_final_soc"] - o["norm_final_soc"])
    eff = max(gain, m["norm_final_soc"] if o["norm_final_soc"] >= 25.0 else 0.0)
    energy = 25.0 * _clip(min(25.0, eff) / 25.0, 0.0, 1.0)
    budget = max(25.0, m["logged_laps"] * 8.0)
    ergo = 8.0 * _clip(1.0 - m["chatter_events"] / budget, 0.0, 1.0) + 7.0 * m["spatial_f1"]
    return pace + energy + ergo, "PASS"


def load_track_ctx(data_dir):
    """Per-metre track context list from data_dir/track.csv."""
    track_df = load_clean_csv(os.path.join(data_dir, "track.csv"))
    cols = ["sector", "grade_pct", "curvature_inv_m", "corner_radius_m", "ref_speed_kmh",
            "braking_zone", "dist_to_next_brake_m"]
    track_ctx = []
    for i in range(len(track_df["lap_distance_m"])):
        d = {c: float(track_df[c][i]) for c in cols}
        d["sector"] = int(d["sector"])
        d["braking_zone"] = int(d["braking_zone"])
        track_ctx.append(d)
    return track_ctx


def load_scenarios(data_dir, include_stress=True):
    """All public (and optionally stress) scenarios; each CSV file is read only once."""
    track_ctx = load_track_ctx(data_dir)
    sets = list(PUBLIC_DATASETS) + (list(STRESS_DATASETS) if include_stress else [])
    cache = {}
    out = []
    for name, fname, ir, w in sets:
        if fname not in cache:
            cache[fname] = load_clean_csv(os.path.join(data_dir, fname))
        out.append(Scenario(name, cache[fname], track_ctx, ir, w))
    # Composite hidden-test stand-ins (stress only); ir_scale is unused because the PHASE labels set it.
    if include_stress:
        for name, w, segments in COMPOSITE_STRESS:
            for fname, _, _, _ in segments:
                if fname not in cache:
                    cache[fname] = load_clean_csv(os.path.join(data_dir, fname))
            out.append(Scenario(name, build_composite(cache, segments), track_ctx, 1.0, w))
    return out


def build_composite(cache, segments):
    """Stitch lap ranges of already-loaded logs into one 22-lap run with PHASE labels.

    Per-step energy and distance are re-accumulated across the joins so the run is continuous;
    every other column is copied as logged."""
    cols = {k: [] for k in cache[segments[0][0]] if k not in ("cum_energy_kwh", "total_distance_m")}
    cum_e, cum_d = [], []
    e_tot = d_tot = 0.0
    for fname, lap_lo, lap_hi, phase in segments:
        src = cache[fname]
        for i, lap in enumerate(src["lap"]):
            if not lap_lo <= lap <= lap_hi:
                continue
            # Energy / distance used in this step of the source log (0 for its first row).
            de = max(0.0, src["cum_energy_kwh"][i] - src["cum_energy_kwh"][i - 1]) if i else 0.0
            dd = max(0.0, src["total_distance_m"][i] - src["total_distance_m"][i - 1]) if i else 0.0
            e_tot += de
            d_tot += dd
            cum_e.append(e_tot)
            cum_d.append(d_tot)
            for k in cols:
                cols[k].append(phase if k == "stint_phase" else src[k][i])
    cols["cum_energy_kwh"] = cum_e
    cols["total_distance_m"] = cum_d
    return cols


if __name__ == "__main__":
    # Self-check: score a strategy file on every scenario and print the public weighted score.
    import argparse, importlib.util, time
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DEFAULT_DATA_DIR,
                    help="folder with track.csv and BC_Hacks_*.csv (default: the repo root)")
    ap.add_argument("--strategy", default=os.path.join(HERE, "team_submission.py"))
    a = ap.parse_args()
    scs = load_scenarios(a.data_dir, include_stress=True)
    t0 = time.time()
    tot = wt = 0.0
    for sc in scs:
        # Load the strategy afresh for every scenario so no state carries over (as test.py does).
        spec = importlib.util.spec_from_file_location("strat", a.strategy)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        s, status = score(sc, simulate(sc, mod.step))
        print(f"{sc.name:<20} {status:<8} {s:6.2f}")
        # Only the public scenarios count toward the printed score; stress ones are shown for info.
        if not sc.name.startswith("stress"):
            tot += s * sc.weight
            wt += sc.weight
    print(f"Public weighted score: {tot / wt:.2f} / 85   ({time.time() - t0:.1f} s)")
