"""
BC Hacks 2026 - FSAE EV Lift-and-Coast strategy (team_submission.py)

step(telemetry, track) is called at 10 Hz and returns {"lift_cue": 0 or 1}.

How it works
------------
1. SAFETY: never cue while braking, inside a braking zone, or in a tight corner.
2. ENERGY BUDGET (re-planned every lap): estimate what the driver would use per
   lap without our lifts, then turn on just enough lifts (most energy-efficient
   corners first) to finish the stint at TARGET_SOC.
3. VOLTAGE GUARD: the pack voltage sags under high power when the battery is
   low. If it gets close to the 392 V cutoff, cue a lift immediately.
4. NO FLICKER: once a lift starts before a corner it is held until the brakes
   come on; noisy voltage is smoothed.

The block between PARAMS START / PARAMS END is rewritten by mc_optimize.py.
"""

LAP_M = 993.85

# --- PARAMS START ---
TARGET_SOC = 5.88
LIFT_MIN_M = 13.8
TIGHT_CORNER_M = 40.0
V_GUARD = 415
V_FILT_ALPHA = 0.56
RATE_LAPS = 1
EFFICIENT_LEVEL = 7
ESCALATE_LAPS = 0
MIN_LEVEL = 3
# (braking-zone start [m], lift distance [m], SoC saved per lap [%])
ZONE_PLAN = [
    (132, 85, 0.034),
    (235, 20, 0.0332),
    (772, 20, 0.0481),
    (96, 20, 0.0168),
    (235, 30, 0.1093),
    (96, 30, 0.1109),
    (559, 45, 0.3648),
    (425, 60, 0.4352),
    (772, 45, 0.3271),
    (925, 45, 0.2536),
]
# --- PARAMS END ---

BRAKE_STARTS = [28, 96, 132, 235, 270, 348, 425, 484, 559, 677, 698, 772, 849, 858, 925]

_s = {"soc0": None, "level": 0, "last_lap": None, "lap_soc": {}, "latched": False,
      "v_filt": None, "first_lap": None}


def _next_zone(lap_dist):
    for z in BRAKE_STARTS:
        if z >= lap_dist:
            return z
    return BRAKE_STARTS[0]


def _replan(tel):
    """Called at the start of each lap: pick how many ZONE_PLAN entries to use."""
    s = _s
    lap, soc = tel["lap"], tel["soc_pct"]
    s["lap_soc"][lap] = soc
    total = tel.get("total_laps", 22)
    done = lap - 1
    laps_left = total - done
    if laps_left <= 0:
        return
    if done < 1:
        s["level"] = min(MIN_LEVEL, len(ZONE_PLAN))
        return
    first = max(1, lap - RATE_LAPS)
    if first in s["lap_soc"] or s["first_lap"] == 1:
        measured = (s["lap_soc"].get(first, s["soc0"]) - soc) / (lap - first)  # %/lap
    else:
        # Playback started mid-stint (no lap history): assume a full pack at lap 1.
        measured = (100.0 - soc) / done
    unmanaged = measured + sum(p for _, _, p in ZONE_PLAN[: s["level"]])
    need_per_lap = (TARGET_SOC - (soc - unmanaged * laps_left)) / laps_left
    cap = len(ZONE_PLAN) if laps_left <= ESCALATE_LAPS else min(EFFICIENT_LEVEL, len(ZONE_PLAN))
    level, saved = 0, 0.0
    while saved < need_per_lap and level < cap:
        saved += ZONE_PLAN[level][2]
        level += 1
    s["level"] = min(max(level, MIN_LEVEL), len(ZONE_PLAN))


def step(telemetry, track):
    s = _s
    tel = telemetry
    if s["soc0"] is None:
        s["soc0"] = tel["soc_pct"]
        s["first_lap"] = tel["lap"]
    if tel["lap"] != s["last_lap"]:
        s["last_lap"] = tel["lap"]
        _replan(tel)

    v = tel["bus_voltage_v"]
    s["v_filt"] = v if s["v_filt"] is None else (1 - V_FILT_ALPHA) * s["v_filt"] + V_FILT_ALPHA * v

    d = track["dist_to_next_brake_m"]
    braking = tel["brake_pct"] > 0 or track["braking_zone"] == 1

    # 1. Safety suppress
    if braking or track["corner_radius_m"] < TIGHT_CORNER_M:
        s["latched"] = False
        return {"lift_cue": 0}

    # 3. Voltage guard
    if s["v_filt"] < V_GUARD:
        return {"lift_cue": 1}

    if d < LIFT_MIN_M:
        s["latched"] = False
        return {"lift_cue": 0}

    # 2. Lift distance for the upcoming corner this lap
    zone = _next_zone(tel["lap_distance_m"])
    lift_m = 0.0
    for z, L, _ in ZONE_PLAN[: s["level"]]:
        if z == zone and L > lift_m:
            lift_m = L
    if lift_m and d <= lift_m:
        s["latched"] = True

    # 4. Hold until braking
    return {"lift_cue": 1 if s["latched"] else 0}
