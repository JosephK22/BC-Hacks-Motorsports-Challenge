"""
BC Hacks FSAE EV - lift-and-coast strategy (team_submission.py)

test.py calls step(telemetry, track) at 10 Hz; it returns {"lift_cue": 0 or 1}.

Every decision the algorithm makes is driven by a value in PARAMS below.

The algorithm: cue a lift when the next braking zone is between lift_end_m and
lift_start_m ahead - never while braking or in a tight corner - and only when
the driver is fast and hard on the throttle (that is when a lift actually saves
energy). An energy budget moves the lift start earlier when the battery is
behind plan, later when it is ahead.

PARAMS holds the best values found so far; optimize.py rewrites them automatically
whenever it finds and verifies a better set (see the AUTO-TUNED line above PARAMS
for when, and its scores; every change is logged in params/history.jsonl).
The plain DEFAULT ALGORITHM from the challenge brief (lift 35 m -> 10 m before
every braking zone, nothing else; 42.53 / 85) is kept in params/default.json:
    python simulate.py --params params/default.json
Change the numbers here, or try values without editing via
simulate.py --set / --params, or search for better ones with optimize.py.
"""

LAP_M = 993.85
PACK_KWH = 5.04

# AUTO-TUNED by optimize.py 2026-11-28 22:15 | public 65.83/85 | stress 63.86/85 | objective 64.84
PARAMS = {
    # --- Where to lift ---------------------------------------------------------
    "lift_start_m": 23.58,     # start the cue this far before the braking zone (m)       [default 35]
    "lift_end_m": 18.68,       # stop the cue this far before the braking zone (m)        [default 10]
    "tight_corner_m": 33.91,   # never cue in a corner tighter than this radius (m)       [default 40]
    "min_speed_kmh": 66.98,    # only cue above this speed (km/h); 0 = any speed          [default 0]
    "min_throttle_pct": 46.60, # only start a cue if the driver is on at least this throttle (%) [default 0]

    # --- Hold the cue steady (anti-chatter) -----------------------------------
    "latch": True,            # once a cue starts, hold it until the brakes / lift_end_m

    # --- Energy budget: lift longer when the battery is behind plan -----------
    "target_soc_pct": 26.97,   # SoC we want to finish the stint with (%)                [default 5]
    "budget_gain_m": 18.05,    # extra lift metres per 1% of projected SoC shortfall; 0 = off [default 0]
    "lift_start_max_m": 36.19, # the budget can never start a lift earlier than this (m) [default 85]
    "lift_start_min_m": 11.94, # ...or later than this (m) when we are ahead of plan     [default 15]
    "budget_after_pct": 5.51,  # ignore the budget for the first N% of the stint (noisy start)

    # --- Voltage guard: lift early when the pack sags near the 392 V cutoff ---
    "v_guard_v": 384.89,         # if smoothed voltage is below this, use lift_start_max_m; 0 = off
    "v_filter_alpha": 0.23,    # voltage smoothing: weight of the newest sample (0-1)
}


def make_step(params=None):
    """Build a fresh step() function (with its own memory) from a set of params."""
    p = dict(PARAMS)
    if params:
        unknown = set(params) - set(PARAMS)
        if unknown:
            raise KeyError(f"unknown param(s): {sorted(unknown)}")
        p.update(params)

    state = {"soc0": None, "dist0": None, "v_filt": None, "latched": False}

    def lift_start_now(tel):
        """How far before the braking zone the lift starts, given the energy situation."""
        start = p["lift_start_m"]

        # Energy budget: project the finish SoC from consumption so far.
        if p["budget_gain_m"] > 0.0:
            stint_m = max(1.0, tel.get("total_laps", 22) * LAP_M)
            progress = (tel["total_distance_m"] - state["dist0"]) / stint_m
            if progress * 100.0 >= p["budget_after_pct"]:
                used = state["soc0"] - tel["soc_pct"]
                projected_final = state["soc0"] - used / max(progress, 1e-6)
                shortfall = p["target_soc_pct"] - projected_final   # >0 = behind plan
                start += p["budget_gain_m"] * shortfall
                start = min(p["lift_start_max_m"], max(p["lift_start_min_m"], start))

        # Voltage guard: battery is sagging close to the cutoff -> lift as early as allowed.
        if p["v_guard_v"] > 0.0 and state["v_filt"] < p["v_guard_v"]:
            start = p["lift_start_max_m"]
        return start

    def step(telemetry, track):
        if state["soc0"] is None:
            state["soc0"] = telemetry["soc_pct"]
            state["dist0"] = telemetry["total_distance_m"]
            state["v_filt"] = telemetry["bus_voltage_v"]
        a = p["v_filter_alpha"]
        state["v_filt"] = a * telemetry["bus_voltage_v"] + (1.0 - a) * state["v_filt"]

        d = track["dist_to_next_brake_m"]
        braking = telemetry["brake_pct"] > 0.0 or track["braking_zone"] == 1
        tight = track["corner_radius_m"] < p["tight_corner_m"]

        # Hard stops: never cue while braking, in a tight corner, or past the end point.
        if braking or tight or d < p["lift_end_m"]:
            state["latched"] = False
            return {"lift_cue": 0}

        # Holding an active cue.
        if state["latched"] and p["latch"]:
            return {"lift_cue": 1}

        start = lift_start_now(telemetry)
        want = (
            d <= start
            and telemetry["speed_kmh"] >= p["min_speed_kmh"]
            and telemetry["throttle_pct"] >= p["min_throttle_pct"]
        )
        state["latched"] = want
        return {"lift_cue": 1 if want else 0}

    return step


# test.py reloads this file for every scenario, so this starts fresh each time.
step = make_step()
