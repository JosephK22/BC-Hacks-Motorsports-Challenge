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
   VOLTAGE BUDGET: the deepest sag of each lap is tracked; if its trend says the
   finish would sag below V_FLOOR (e.g. out of tight corners, where cues are not
   allowed), extra lifts are planned on the straights to keep more charge.
4. NO FLICKER: once a lift starts before a corner it is held until the brakes
   come on; noisy voltage is smoothed.

The block between PARAMS START / PARAMS END is rewritten by mc_optimize.py
(team_submission_tuned.py is this file with the tuned values filled in).
"""

# Length of one lap of the track (m).
LAP_M = 993.85

# Tunable settings - mc_optimize.py replaces everything between these two markers.
# --- PARAMS START ---
TARGET_SOC = 8.0        # aim to finish the stint with at least this SoC (%)
LIFT_MIN_M = 10.0       # end the cue this far before the braking zone (m)
TIGHT_CORNER_M = 40.0   # no cue in corners tighter than this radius (m)
V_GUARD = 398.0         # lift if smoothed pack voltage falls below this (V)
V_FILT_ALPHA = 0.4      # voltage smoothing: weight of the newest sample (0-1)
RATE_LAPS = 3           # laps used to estimate consumption rate
EFFICIENT_LEVEL = 9     # normally only use the first N entries of ZONE_PLAN
ESCALATE_LAPS = 6       # allow the rest of ZONE_PLAN only in the last N laps
MIN_LEVEL = 0           # always use at least the first N ZONE_PLAN entries (0 = none)
V_FLOOR = 0.0           # voltage budget: keep the projected end-of-stint sag above this (V); 0 = off
V_SOC_GAIN = 0.5        # voltage budget: extra SoC (%) to save per volt the projection falls short
# (braking-zone start on the lap [m], lift distance before it [m],
#  approx. SoC saved per lap [%] by adding this entry), most efficient first
ZONE_PLAN = [
    (132, 30, 0.034), (270, 30, 0.007), (484, 30, 0.063), (425, 30, 0.115),
    (235, 30, 0.143), (28, 30, 0.160), (96, 30, 0.128), (772, 30, 0.156),
    (559, 30, 0.188), (425, 85, 0.358), (28, 85, 0.369), (772, 85, 0.340),
    (559, 85, 0.355), (235, 85, 0.500),
]
# --- PARAMS END ---

# Where each braking zone starts on the lap (m), in lap order.
BRAKE_STARTS = [28, 96, 132, 235, 270, 348, 425, 484, 559, 677, 698, 772, 849, 858, 925]

# State kept between calls: starting SoC, how many ZONE_PLAN entries are active ("level"),
# SoC at the start of each lap, whether a lift is being held, the smoothed voltage, and the
# lowest smoothed voltage of each lap (lap_vmin) / of the lap in progress (vmin_now).
_s = {"soc0": None, "level": 0, "last_lap": None, "lap_soc": {}, "latched": False,
      "v_filt": None, "first_lap": None, "lap_vmin": {}, "vmin_now": None}


def _next_zone(lap_dist):
    """Start of the next braking zone ahead of lap_dist (wraps to the first one after the last)."""
    for z in BRAKE_STARTS:
        if z >= lap_dist:
            return z
    return BRAKE_STARTS[0]


def _replan(tel):
    """Called at the start of each lap: pick how many ZONE_PLAN entries to use."""
    # Remember this lap's starting SoC and work out how many laps are left.
    s = _s
    lap, soc = tel["lap"], tel["soc_pct"]
    s["lap_soc"][lap] = soc
    total = tel.get("total_laps", 22)
    done = lap - 1
    laps_left = total - done
    if laps_left <= 0:
        return

    # On the very first lap there is no history yet, so start with the minimum plan.
    if done < 1:
        s["level"] = min(MIN_LEVEL, len(ZONE_PLAN))
        return

    # Measured SoC use per lap over the last RATE_LAPS laps.
    first = max(1, lap - RATE_LAPS)
    if first in s["lap_soc"] or s["first_lap"] == 1:
        measured = (s["lap_soc"].get(first, s["soc0"]) - soc) / (lap - first)  # %/lap
    else:
        # Playback started mid-stint (no lap history): assume a full pack at lap 1.
        measured = (100.0 - soc) / done

    # Add back what our current lifts save to get the driver's "unmanaged" use, then work out
    # how much we must save per lap to finish at TARGET_SOC.
    unmanaged = measured + sum(p for _, _, p in ZONE_PLAN[: s["level"]])
    need_per_lap = (TARGET_SOC - (soc - unmanaged * laps_left)) / laps_left

    # Voltage budget: project the per-lap sag floor to the finish; if it would end below V_FLOOR,
    # save extra SoC (a fuller pack sags less) and allow the whole ZONE_PLAN.
    danger = False
    hist = [s["lap_vmin"][l] for l in sorted(s["lap_vmin"])][-(RATE_LAPS + 1):]
    if V_FLOOR > 0 and len(hist) >= 2:
        drop_per_lap = max(0.0, (hist[0] - hist[-1]) / (len(hist) - 1))
        projected = hist[-1] - drop_per_lap * laps_left
        if projected < V_FLOOR:
            need_per_lap += V_SOC_GAIN * (V_FLOOR - projected) / laps_left
            danger = True

    # Turn on ZONE_PLAN entries (most efficient first) until the saving is enough; the less
    # efficient entries are only allowed in the last ESCALATE_LAPS laps (or when voltage is in danger).
    cap = len(ZONE_PLAN) if (laps_left <= ESCALATE_LAPS or danger) else min(EFFICIENT_LEVEL, len(ZONE_PLAN))
    level, saved = 0, 0.0
    while saved < need_per_lap and level < cap:
        saved += ZONE_PLAN[level][2]
        level += 1
    s["level"] = min(max(level, MIN_LEVEL), len(ZONE_PLAN))


def step(telemetry, track):
    """One 10 Hz decision: return {"lift_cue": 1} to ask the driver to lift, else 0."""
    # First call: remember where the stint started. New lap: re-plan the lifts.
    s = _s
    tel = telemetry
    if s["soc0"] is None:
        s["soc0"] = tel["soc_pct"]
        s["first_lap"] = tel["lap"]
    if tel["lap"] != s["last_lap"]:
        # Close the finished lap's sag record, then re-plan.
        if s["last_lap"] is not None and s["vmin_now"] is not None:
            s["lap_vmin"][s["last_lap"]] = s["vmin_now"]
        s["vmin_now"] = None
        s["last_lap"] = tel["lap"]
        _replan(tel)

    # Smooth the pack voltage so sensor noise does not trigger the guard; track this lap's lowest value.
    v = tel["bus_voltage_v"]
    s["v_filt"] = v if s["v_filt"] is None else (1 - V_FILT_ALPHA) * s["v_filt"] + V_FILT_ALPHA * v
    if s["vmin_now"] is None or s["v_filt"] < s["vmin_now"]:
        s["vmin_now"] = s["v_filt"]

    d = track["dist_to_next_brake_m"]
    braking = tel["brake_pct"] > 0 or track["braking_zone"] == 1

    # 1. Safety suppress: never cue while braking or in a tight corner.
    if braking or track["corner_radius_m"] < TIGHT_CORNER_M:
        s["latched"] = False
        return {"lift_cue": 0}

    # 3. Voltage guard: lift right away if the voltage is close to the cutoff.
    if s["v_filt"] < V_GUARD:
        return {"lift_cue": 1}

    # Too close to the braking zone: end the cue here.
    if d < LIFT_MIN_M:
        s["latched"] = False
        return {"lift_cue": 0}

    # 2. Lift distance for the upcoming corner this lap (0 = this corner is not in the plan).
    zone = _next_zone(tel["lap_distance_m"])
    lift_m = 0.0
    for z, L, _ in ZONE_PLAN[: s["level"]]:
        if z == zone and L > lift_m:
            lift_m = L
    if lift_m and d <= lift_m:
        s["latched"] = True

    # 4. Hold the lift until braking starts, so the light does not flicker.
    return {"lift_cue": 1 if s["latched"] else 0}
