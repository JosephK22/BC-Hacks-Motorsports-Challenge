#!/usr/bin/env python3
"""
BC Hacks — Official Judging & Benchmark Harness (`test.py`)
==============================================================
Evaluates participant algorithms across the 5 public reference datasets AND
the private composite stress-test dataset (`BC_Hacks_hidden_judging_stress_test.csv`),
generating side-by-side comparison graphs of Original (unmodified) vs. Modified
(strategy-controlled) runs for every scenario plus a multi-scenario summary chart.

Usage:
    python test.py --strategy sample_solution.py
    python test.py --strategy team_submission.py --plots-dir ./eval_plots --json-out results.json
    python test.py --strategy team_submission.py --hidden-only
"""

import argparse
import importlib.util
import io
import json
import math
import os
import time
from dataclasses import dataclass, asdict
from typing import Callable, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ==============================================================================
# 1. VEHICLE & COMPETITION CONSTANTS (Official Challenge Brief)
# ==============================================================================
TOTAL_LAPS = 22
LAP_LENGTH_M = 993.85
DT_S = 0.10                       # 10 Hz sampling rate
PACK_CAPACITY_KWH = 5.04          # 140S2P Molicel P50B (280 cells * 18.0 Wh)
V_MAX = 588.0                     # 4.20 V/cell
V_NOM = 504.0                     # 3.60 V/cell
V_CUTOFF = 392.0                  # 2.80 V/cell hard BMS cutoff
P_DC_LIMIT_KW = 75.0              # Vehicle DC bus ceiling
MIN_SOC_RESERVE_PCT = 2.0         # Rule reserve margin at Lap 22 finish
OPTIMAL_SOC_TARGET_PCT = 5.0      # Time-optimal calibrated target

# Longitudinal proxy physics parameters
VEH_MASS_KG = 295.0
RHO_AIR = 1.225
CDA = 1.15
CRR = 0.015
G = 9.81
R_PACK_NOM_OHM = 0.50             # Nominal pack DC internal resistance

# Normalized 22-lap benchmark time envelope
T_OPTIMAL_S = 1380.5              # ds5_time_optimal_5pct_soc
T_CONSERVATIVE_S = 1393.8         # ds2_lift_coast_benchmark

PUBLIC_DATASETS = [
    ("ds1_unmanaged", "BC_Hacks_unmanaged_energy.csv", 1.00, 1.0),
    ("ds2_lift_coast", "BC_Hacks_Lift_and_cost.csv", 1.00, 1.0),
    ("ds3_hard_push", "BC_Hacks_hard_push_and_recover_drive.csv", 1.00, 1.2),
    ("ds4_noisy_ir", "BC_Hacks_noisy_data.csv", 1.25, 1.2),
    ("ds5_time_optimal", "BC_Hacks_time_optimized.csv", 1.00, 1.1),
]

HIDDEN_DATASET = ("hidden_stress_22lap", "BC_Hacks_hidden_judging_stress_test.csv", 1.25, 2.5)


# ==============================================================================
# 2. ROBUST CSV LOADER
# ==============================================================================
def load_clean_csv(filepath: str) -> pd.DataFrame:
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found: {filepath}")

    with open(filepath, "rb") as f:
        raw = f.read()

    for marker in (b"time\_s", b"time_s", b"lap\_distance\_m", b"lap_distance_m"):
        idx = raw.find(marker)
        if idx != -1:
            break
    else:
        idx = 0

    text = raw[idx:].decode("utf-8", errors="ignore").replace("\_", "_")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    df = pd.read_csv(io.StringIO("\n".join(lines)), on_bad_lines="skip")

    for col in df.columns:
        if col != "stint_phase":
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "time_s" in df.columns:
        df = df.dropna(subset=["time_s", "lap_distance_m", "speed_kmh", "soc_pct"]).reset_index(drop=True)
        resets = df.index[df["time_s"].diff() < -1.0].tolist()
        if resets:
            df = df.iloc[: resets[0]].reset_index(drop=True)
    else:
        df = df.dropna(subset=["lap_distance_m", "dist_to_next_brake_m"]).reset_index(drop=True)
        resets = df.index[df["lap_distance_m"].diff() < -10.0].tolist()
        if resets:
            df = df.iloc[: resets[0]].reset_index(drop=True)
    return df


# ==============================================================================
# 3. CLOSED-LOOP EVALUATION ENGINE (WITH TRACE LOGGING)
# ==============================================================================
@dataclass
class ScenarioResult:
    scenario: str
    passed_gate: bool
    failure_reason: str
    orig_time_s: float
    sim_time_s: float
    orig_final_soc_pct: float
    final_soc_pct: float
    orig_min_voltage_v: float
    min_voltage_v: float
    max_power_kw: float
    orig_energy_kwh: float
    total_energy_kwh: float
    chatter_events: int
    spatial_f1: float
    rebudget_rmse_kwh: float
    avg_step_ms: float
    score_total: float
    score_breakdown: Dict[str, float]


def open_circuit_voltage(soc_pct: float) -> float:
    s = np.clip(soc_pct / 100.0, 0.0, 1.0)
    xp = [0.00, 0.05, 0.15, 0.50, 0.85, 1.00]
    fp = [392.0, 448.0, 476.0, 508.0, 556.0, 588.0]
    return float(np.interp(s, xp, fp))


def lookup_track_context(track_df: pd.DataFrame, lap_dist_m: float) -> dict:
    safe_dist = 0.0 if (lap_dist_m is None or math.isnan(lap_dist_m)) else lap_dist_m
    idx = int(np.clip(round(safe_dist), 0, len(track_df) - 1))
    row = track_df.iloc[idx]
    return {
        "sector": int(row["sector"]),
        "grade_pct": float(row["grade_pct"]),
        "curvature_inv_m": float(row["curvature_inv_m"]),
        "corner_radius_m": float(row["corner_radius_m"]),
        "ref_speed_kmh": float(row["ref_speed_kmh"]),
        "braking_zone": int(row["braking_zone"]),
        "dist_to_next_brake_m": float(row["dist_to_next_brake_m"]),
    }


def simulate_trace(
    df: pd.DataFrame,
    track_df: pd.DataFrame,
    step_fn: Callable[[dict, dict], dict],
    ir_scale: float = 1.0,
) -> Tuple[pd.DataFrame, dict]:
    """
    Runs a 10 Hz closed-loop proxy simulation and returns both the full step-by-step
    telemetry DataFrame and summary metrics.
    """
    logged_laps = max(1, int(df["lap"].max()))
    stint_scale = TOTAL_LAPS / float(logged_laps)

    soc = float(df["soc_pct"].iloc[0])
    cum_energy_kwh = 0.0
    sim_time_s = 0.0
    v_ms = float(df["speed_kmh"].iloc[0]) / 3.6

    min_v = V_MAX
    max_p_kw = 0.0
    chatter_events = 0
    prev_cue = 0
    in_approach_switches = 0

    tp_spatial = 0
    fp_spatial = 0
    fn_spatial = 0
    budget_sq_errors = []
    step_times_ms = []

    n = len(df)
    rec_time = np.zeros(n)
    rec_lap = np.zeros(n)
    rec_lap_dist = np.zeros(n)
    rec_speed = np.zeros(n)
    rec_soc = np.zeros(n)
    rec_voltage = np.zeros(n)
    rec_power = np.zeros(n)
    rec_energy = np.zeros(n)
    rec_cue = np.zeros(n, dtype=int)
    rec_orig_cue = df["lift_and_coast_active"].fillna(0).astype(int).values if "lift_and_coast_active" in df.columns else np.zeros(n, dtype=int)

    is_composite_hidden = "stint_phase" in df.columns and df["stint_phase"].astype(str).str.startswith("PHASE").any()

    for i in range(n):
        row = df.iloc[i]
        lap_dist = float(row["lap_distance_m"])
        track_ctx = lookup_track_context(track_df, lap_dist)

        if is_composite_hidden:
            phase = str(row["stint_phase"])
            r_internal = R_PACK_NOM_OHM * (1.25 if phase in ("PHASE4_NOISY_HIGH_IR", "PHASE5_LOW_SOC_ENDGAME") else 1.00)
        else:
            r_internal = R_PACK_NOM_OHM * ir_scale

        v_ocv_now = open_circuit_voltage(soc)
        i_prev = float(row["bus_current_a"])
        v_meas = max(350.0, v_ocv_now - abs(i_prev) * r_internal)

        telemetry_pkt = {
            "time_s": round(sim_time_s, 2),
            "lap": int(row["lap"]),
            "lap_distance_m": lap_dist,
            "total_distance_m": float(row["total_distance_m"]),
            "speed_kmh": round(v_ms * 3.6, 2),
            "throttle_pct": float(row["throttle_pct"]),
            "brake_pct": float(row["brake_pct"]),
            "bus_voltage_v": round(v_meas, 2),
            "bus_current_a": i_prev,
            "soc_pct": round(soc, 3),
            "cum_energy_kwh": round(cum_energy_kwh, 4),
            "g_lat": float(row["g_lat"]),
            "g_long": float(row["g_long"]),
            "total_laps": logged_laps,
        }

        t0 = time.perf_counter()
        out = step_fn(telemetry_pkt, track_ctx) or {}
        step_times_ms.append((time.perf_counter() - t0) * 1000.0)

        cue = 1 if int(out.get("lift_cue", 0)) > 0 else 0

        dist_brake = track_ctx["dist_to_next_brake_m"]
        if dist_brake <= 90.0:
            if cue != prev_cue:
                in_approach_switches += 1
        else:
            if in_approach_switches > 2:
                chatter_events += (in_approach_switches - 2)
            in_approach_switches = 0
        prev_cue = cue

        # Early coasting (up to 85 m prior to braking zone) is valid and rewarded
        optimal_window = (10.0 <= dist_brake <= 85.0) and (row["brake_pct"] == 0)
        if cue == 1 and optimal_window:
            tp_spatial += 1
        elif cue == 1 and not optimal_window:
            fp_spatial += 1
        elif cue == 0 and optimal_window:
            fn_spatial += 1

        ref_v_ms = float(row["speed_kmh"]) / 3.6
        ref_power_kw = max(0.0, float(row["dc_power_kw"]))
        braking = float(row["brake_pct"]) > 1.0

        if i > 0:
            ref_d_energy = max(0.0, float(row["cum_energy_kwh"]) - float(df.iloc[i - 1]["cum_energy_kwh"]))
        else:
            ref_d_energy = max(0.0, float(row["cum_energy_kwh"]))

        if braking:
            v_ms = ref_v_ms
            dc_power_kw = 0.0
            d_energy_kwh = 0.0
        elif cue == 1 and float(row["throttle_pct"]) > 5.0:
            f_drag = 0.5 * RHO_AIR * CDA * (v_ms ** 2)
            f_roll = CRR * VEH_MASS_KG * G
            f_grade = VEH_MASS_KG * G * (track_ctx["grade_pct"] / 100.0)
            a_coast = -(f_drag + f_roll + f_grade) / VEH_MASS_KG
            v_ms = max(1.0, v_ms + a_coast * DT_S)
            dc_power_kw = 0.15
            d_energy_kwh = (dc_power_kw * DT_S) / 3600.0
        else:
            v_ms = 0.75 * v_ms + 0.25 * ref_v_ms
            speed_deficit = max(0.0, ref_v_ms - v_ms)
            catchup_kw = min(12.0, (VEH_MASS_KG * v_ms * speed_deficit / DT_S) / 1000.0)
            dc_power_kw = min(P_DC_LIMIT_KW, ref_power_kw + 0.15 * catchup_kw)
            d_energy_kwh = ref_d_energy + (0.15 * catchup_kw * DT_S) / 3600.0

        speed_ratio = max(0.75, min(1.10, v_ms / max(1.0, ref_v_ms)))
        dt_eff = DT_S / speed_ratio
        sim_time_s += dt_eff

        v_ocv = open_circuit_voltage(soc)
        disc = max(0.0, v_ocv ** 2 - 4.0 * r_internal * (dc_power_kw * 1000.0))
        i_bus = (v_ocv - math.sqrt(disc)) / (2.0 * r_internal)
        v_term = v_ocv - i_bus * r_internal

        cum_energy_kwh += d_energy_kwh
        soc -= (d_energy_kwh / PACK_CAPACITY_KWH) * 100.0

        min_v = min(min_v, v_term)
        max_p_kw = max(max_p_kw, dc_power_kw)

        progress = (i + 1) / n
        target_energy_now = progress * (PACK_CAPACITY_KWH * (1.0 - OPTIMAL_SOC_TARGET_PCT / 100.0) / stint_scale)
        budget_sq_errors.append((cum_energy_kwh - target_energy_now) ** 2)

        rec_time[i] = sim_time_s
        rec_lap[i] = float(row["lap"])
        rec_lap_dist[i] = lap_dist
        rec_speed[i] = v_ms * 3.6
        rec_soc[i] = soc
        rec_voltage[i] = v_term
        rec_power[i] = dc_power_kw
        rec_energy[i] = cum_energy_kwh
        rec_cue[i] = cue

    trace_df = pd.DataFrame({
        "time_s": rec_time,
        "lap": rec_lap,
        "lap_distance_m": rec_lap_dist,
        "speed_kmh": rec_speed,
        "soc_pct": rec_soc,
        "bus_voltage_v": rec_voltage,
        "dc_power_kw": rec_power,
        "cum_energy_kwh": rec_energy,
        "lift_cue": rec_cue,
        "orig_lift_cue": rec_orig_cue,
    })

    precision = tp_spatial / max(1, tp_spatial + fp_spatial)
    recall = tp_spatial / max(1, tp_spatial + fn_spatial)
    spatial_f1 = (2 * precision * recall) / max(1e-6, precision + recall)

    stats = {
        "logged_laps": logged_laps,
        "norm_time_s": sim_time_s * stint_scale,
        "norm_energy_kwh": cum_energy_kwh * stint_scale,
        "norm_final_soc": 100.0 - ((cum_energy_kwh * stint_scale) / PACK_CAPACITY_KWH) * 100.0,
        "min_v": min_v,
        "max_p_kw": max_p_kw,
        "chatter_events": chatter_events,
        "spatial_f1": spatial_f1,
        "rmse_kwh": math.sqrt(float(np.mean(budget_sq_errors))) * stint_scale,
        "avg_step_ms": float(np.mean(step_times_ms)) if step_times_ms else 0.0,
    }
    return trace_df, stats


# ==============================================================================
# 4. GRAPH GENERATION (ORIGINAL VS. MODIFIED COMPARISON PLOTS)
# ==============================================================================
def plot_scenario_comparison(
    scenario_name: str,
    orig_trace: pd.DataFrame,
    mod_trace: pd.DataFrame,
    orig_stats: dict,
    mod_stats: dict,
    plots_dir: str,
) -> str:
    """
    Creates a 4-panel engineering comparison plot conforming to the 22-lap
    hidden stress test layout for every dataset:
      1. Full 22-lap State-of-Charge (%) trajectory vs. 2.0% rule reserve
      2. Full 22-lap Pack Terminal Voltage (V) vs. 392.0 V hard BMS cutoff
      3. Full 22-lap Cumulative Energy Consumption (kWh) vs. 5.04 kWh pack ceiling
      4. Last Complete Lap (0–994 m) Speed Profile (km/h) + Lift-and-Coast Cue Windows
    """
    plt.style.use("seaborn-v0_8-darkgrid")
    fig, axes = plt.subplots(2, 2, figsize=(15, 9), dpi=140)
    fig.patch.set_facecolor("#11141a")

    c_orig = "#ff6b6b"   # Coral red for Original (unmodified) run
    c_mod = "#00d4ff"    # Electric cyan for Modified (strategy) run
    c_limit = "#ffd166"  # Amber for rule thresholds

    for ax in axes.flat:
        ax.set_facecolor("#181c24")
        ax.tick_params(colors="#d0d7de", labelsize=9)
        ax.xaxis.label.set_color("#e6edf3")
        ax.yaxis.label.set_color("#e6edf3")
        ax.title.set_color("#ffffff")
        ax.grid(True, color="#2b313c", linestyle="--", linewidth=0.6)

    # Normalize time, SoC, energy, and voltage envelope to full 22-lap stint scale
    logged_laps = max(1, int(mod_stats.get("logged_laps", orig_trace["lap"].max())))
    stint_scale = TOTAL_LAPS / float(logged_laps)

    o_time_22 = orig_trace["time_s"].values * stint_scale
    m_time_22 = mod_trace["time_s"].values * stint_scale

    o_soc_start = float(orig_trace["soc_pct"].iloc[0])
    m_soc_start = float(mod_trace["soc_pct"].iloc[0])
    o_soc_22 = o_soc_start - (o_soc_start - orig_trace["soc_pct"].values) * stint_scale
    m_soc_22 = m_soc_start - (m_soc_start - mod_trace["soc_pct"].values) * stint_scale

    o_energy_22 = orig_trace["cum_energy_kwh"].values * stint_scale
    m_energy_22 = mod_trace["cum_energy_kwh"].values * stint_scale

    # Adjust terminal voltage curve for full 22-lap OCV depletion while preserving sag spikes
    o_ocv_logged = np.array([open_circuit_voltage(s) for s in orig_trace["soc_pct"].values])
    o_ocv_22 = np.array([open_circuit_voltage(s) for s in o_soc_22])
    o_sag = o_ocv_logged - orig_trace["bus_voltage_v"].values
    o_volt_22 = o_ocv_22 - o_sag

    m_ocv_logged = np.array([open_circuit_voltage(s) for s in mod_trace["soc_pct"].values])
    m_ocv_22 = np.array([open_circuit_voltage(s) for s in m_soc_22])
    m_sag = m_ocv_logged - mod_trace["bus_voltage_v"].values
    m_volt_22 = m_ocv_22 - m_sag

    # Panel 1: State of Charge (%)
    ax = axes[0, 0]
    ax.plot(o_time_22, o_soc_22, color=c_orig, lw=2.0, alpha=0.88, zorder=3,
            label=f"Original Run (End: {orig_stats['norm_final_soc']:.1f}%)")
    ax.plot(m_time_22, m_soc_22, color=c_mod, lw=1.7, ls="--", alpha=0.95, zorder=4,
            label=f"Modified Run (End: {mod_stats['norm_final_soc']:.1f}%)")
    ax.axhline(MIN_SOC_RESERVE_PCT, color=c_limit, ls="--", lw=1.2, label="2.0% Rule Reserve Floor")
    ax.set_title("State of Charge (SoC %) Trajectory", fontweight="bold")
    ax.set_xlabel("Elapsed Stint Time (s)")
    ax.set_ylabel("Pack SoC (%)")
    ax.legend(facecolor="#1e2430", edgecolor="#3b4252", labelcolor="#ffffff", fontsize=8.5)

    # Panel 2: Terminal Voltage (V)
    ax = axes[0, 1]
    ax.plot(o_time_22, o_volt_22, color=c_orig, lw=1.3, alpha=0.75, zorder=3,
            label=f"Original Run (Min: {min(orig_stats['min_v'], float(o_volt_22.min())):.1f} V)")
    ax.plot(m_time_22, m_volt_22, color=c_mod, lw=1.1, alpha=0.88, zorder=4,
            label=f"Modified Run (Min: {min(mod_stats['min_v'], float(m_volt_22.min())):.1f} V)")
    ax.axhline(V_CUTOFF, color=c_limit, ls="--", lw=1.4, label="392.0 V Hard BMS Cutoff")
    ax.set_title("Pack Terminal Voltage & Sag Envelope", fontweight="bold")
    ax.set_xlabel("Elapsed Stint Time (s)")
    ax.set_ylabel("Terminal Voltage (V)")
    ax.legend(facecolor="#1e2430", edgecolor="#3b4252", labelcolor="#ffffff", fontsize=8.5)

    # Panel 3: Cumulative Energy Consumption (kWh)
    ax = axes[1, 0]
    ax.plot(o_time_22, o_energy_22, color=c_orig, lw=2.0, alpha=0.88, zorder=3,
            label=f"Original Run (22-Lap Norm: {orig_stats['norm_energy_kwh']:.2f} kWh)")
    ax.plot(m_time_22, m_energy_22, color=c_mod, lw=1.7, ls="--", alpha=0.95, zorder=4,
            label=f"Modified Run (22-Lap Norm: {mod_stats['norm_energy_kwh']:.2f} kWh)")
    ax.axhline(PACK_CAPACITY_KWH, color=c_limit, ls=":", lw=1.2, label="5.04 kWh Total Pack Capacity")
    ax.set_title("Cumulative Electrical Energy Consumed (kWh)", fontweight="bold")
    ax.set_xlabel("Elapsed Stint Time (s)")
    ax.set_ylabel("Cumulative Energy (kWh)")
    ax.legend(facecolor="#1e2430", edgecolor="#3b4252", labelcolor="#ffffff", fontsize=8.5)

    # Panel 4: Full Lap (0–994 m) Speed & Lift-and-Coast Cue Windows
    ax = axes[1, 1]
    lap_spans = orig_trace.groupby("lap")["lap_distance_m"].agg(lambda s: float(s.max() - s.min()))
    complete_laps = lap_spans[lap_spans >= 980.0].index.tolist()
    if not complete_laps:
        complete_laps = [lap_spans.idxmax()]

    # Prefer the last complete lap where strategy lift cues were active; otherwise fall back to last complete lap
    active_complete_laps = [
        lp for lp in complete_laps
        if (mod_trace.loc[mod_trace["lap"] == lp, "lift_cue"] > 0).any()
    ]
    target_lap = active_complete_laps[-1] if active_complete_laps else complete_laps[-1]

    o_lap = orig_trace[orig_trace["lap"] == target_lap]
    m_lap = mod_trace[mod_trace["lap"] == target_lap]

    # Plot Original Speed as solid coral line and Modified Speed as crisp dashed cyan line so both remain visible even when identical
    ax.plot(o_lap["lap_distance_m"], o_lap["speed_kmh"], color=c_orig, lw=2.2, alpha=0.90, zorder=3,
            label="Original Speed (km/h)")
    ax.plot(m_lap["lap_distance_m"], m_lap["speed_kmh"], color=c_mod, lw=1.6, ls="--", alpha=0.96, zorder=4,
            label="Modified Speed (km/h)")

    ymax = max(115.0, float(o_lap["speed_kmh"].max()) * 1.12)

    # Shade baseline dataset lift-and-coast windows if present in original telemetry (e.g., ds2_lift_coast)
    orig_lift_mask = o_lap["orig_lift_cue"].values > 0
    if np.any(orig_lift_mask):
        orig_duty_pct = 100.0 * float(np.mean(orig_lift_mask))
        ax.fill_between(
            o_lap["lap_distance_m"], 0, ymax,
            where=orig_lift_mask, color="#ffd166", alpha=0.18, zorder=1,
            label=f"Baseline Dataset Lift-and-Coast ({orig_duty_pct:.1f}% lap)"
        )

    # Shade strategy active lift-and-coast cue windows
    lift_mask = m_lap["lift_cue"].values > 0
    lift_duty_pct = 100.0 * float(np.mean(lift_mask)) if len(lift_mask) > 0 else 0.0
    ax.fill_between(
        m_lap["lap_distance_m"], 0, ymax,
        where=lift_mask, color="#06d6a0", alpha=0.25, zorder=2,
        label=f"Strategy Lift-and-Coast Cue ({lift_duty_pct:.1f}% lap)"
    )

    ax.set_xlim(0, LAP_LENGTH_M)
    ax.set_ylim(0, ymax)
    ax.set_title(f"Lap {int(target_lap)} Speed Profile & Lift-and-Coast Cue Windows", fontweight="bold")
    ax.set_xlabel("Lap Distance (m)")
    ax.set_ylabel("Vehicle Speed (km/h)")
    ax.legend(facecolor="#1e2430", edgecolor="#3b4252", labelcolor="#ffffff", fontsize=8.5)

    fig.suptitle(
        f"BC Hacks FSAE EV Telemetry Comparison — {scenario_name}  |  "
        f"Time: {orig_stats['norm_time_s']:.1f}s -> {mod_stats['norm_time_s']:.1f}s  |  "
        f"End SoC: {orig_stats['norm_final_soc']:.1f}% -> {mod_stats['norm_final_soc']:.1f}%",
        color="#ffffff", fontsize=12.5, fontweight="bold", y=0.98
    )
    plt.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(plots_dir, f"compare_{scenario_name}.png")
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def plot_overall_summary(results: List[ScenarioResult], strategy_name: str, plots_dir: str) -> str:
    """Generates a multi-scenario bar chart comparing Original vs. Modified key metrics."""
    plt.style.use("seaborn-v0_8-darkgrid")
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.2), dpi=140)
    fig.patch.set_facecolor("#11141a")

    scenarios = [r.scenario for r in results]
    x = np.arange(len(scenarios))
    w = 0.36

    c_orig = "#ff6b6b"
    c_mod = "#00d4ff"
    c_limit = "#ffd166"

    for ax in axes:
        ax.set_facecolor("#181c24")
        ax.tick_params(colors="#d0d7de", labelsize=8.5)
        ax.xaxis.label.set_color("#e6edf3")
        ax.yaxis.label.set_color("#e6edf3")
        ax.title.set_color("#ffffff")
        ax.set_xticks(x)
        ax.set_xticklabels(scenarios, rotation=22, ha="right")
        ax.grid(True, color="#2b313c", linestyle="--", linewidth=0.6)

    # Subplot 1: Final SoC (%)
    ax = axes[0]
    ax.bar(x - w / 2, [r.orig_final_soc_pct for r in results], width=w, color=c_orig, label="Original Run")
    ax.bar(x + w / 2, [r.final_soc_pct for r in results], width=w, color=c_mod, label="Modified Run")
    ax.axhline(MIN_SOC_RESERVE_PCT, color=c_limit, ls="--", lw=1.2, label="2.0% Min Reserve")
    ax.set_title("22-Lap Final SoC (%)", fontweight="bold")
    ax.set_ylabel("Remaining SoC (%)")
    ax.legend(facecolor="#1e2430", edgecolor="#3b4252", labelcolor="#ffffff", fontsize=8)

    # Subplot 2: Minimum Terminal Voltage (V)
    ax = axes[1]
    ax.bar(x - w / 2, [r.orig_min_voltage_v for r in results], width=w, color=c_orig, label="Original Run")
    ax.bar(x + w / 2, [r.min_voltage_v for r in results], width=w, color=c_mod, label="Modified Run")
    ax.axhline(V_CUTOFF, color=c_limit, ls="--", lw=1.2, label="392.0 V Cutoff")
    ax.set_ylim(240, 520)
    ax.set_title("Minimum Pack Voltage (V)", fontweight="bold")
    ax.set_ylabel("Min Voltage (V)")
    ax.legend(facecolor="#1e2430", edgecolor="#3b4252", labelcolor="#ffffff", fontsize=8)

    # Subplot 3: 22-Lap Normalized Stint Time (s)
    ax = axes[2]
    ax.bar(x - w / 2, [r.orig_time_s for r in results], width=w, color=c_orig, label="Original Run")
    ax.bar(x + w / 2, [r.sim_time_s for r in results], width=w, color=c_mod, label="Modified Run")
    ax.axhline(T_OPTIMAL_S, color="#06d6a0", ls="--", lw=1.1, label="1380.5s Optimal")
    ax.axhline(T_CONSERVATIVE_S, color=c_limit, ls=":", lw=1.1, label="1393.8s Conservative")
    ax.set_ylim(1280, 1460)
    ax.set_title("22-Lap Normalized Stint Time (s)", fontweight="bold")
    ax.set_ylabel("Total Stint Time (s)")
    ax.legend(facecolor="#1e2430", edgecolor="#3b4252", labelcolor="#ffffff", fontsize=8)

    fig.suptitle(f"BC Hacks Multi-Scenario Benchmark Summary — {strategy_name}", color="#ffffff", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    summary_path = os.path.join(plots_dir, "benchmark_summary_comparison.png")
    plt.savefig(summary_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return summary_path


# ==============================================================================
# 5. SCENARIO SCORING & SUITE RUNNER
# ==============================================================================
def evaluate_scenario(
    name: str,
    df: pd.DataFrame,
    track_df: pd.DataFrame,
    step_fn: Callable[[dict, dict], dict],
    ir_scale: float = 1.0,
    plots_dir: str = "eval_plots",
) -> Tuple[ScenarioResult, str]:
    # 1) Run Original (unmodified baseline with lift_cue = 0)
    orig_trace, orig_stats = simulate_trace(df, track_df, lambda tel, trk: {"lift_cue": 0}, ir_scale=ir_scale)

    # 2) Run Modified (team strategy)
    mod_trace, mod_stats = simulate_trace(df, track_df, step_fn, ir_scale=ir_scale)

    # 3) Generate Original vs. Modified telemetry comparison graph
    plot_path = plot_scenario_comparison(name, orig_trace, mod_trace, orig_stats, mod_stats, plots_dir)

    norm_time_s = mod_stats["norm_time_s"]
    norm_energy_kwh = mod_stats["norm_energy_kwh"]
    norm_final_soc = mod_stats["norm_final_soc"]
    min_v = mod_stats["min_v"]
    max_p_kw = mod_stats["max_p_kw"]
    chatter_events = mod_stats["chatter_events"]
    spatial_f1 = mod_stats["spatial_f1"]
    rmse_kwh = mod_stats["rmse_kwh"]
    avg_step_ms = mod_stats["avg_step_ms"]

    failure_reasons = []
    if norm_final_soc < MIN_SOC_RESERVE_PCT:
        failure_reasons.append(f"SoC < 2.0% reserve ({norm_final_soc:.2f}%)")
    if min_v < V_CUTOFF:
        failure_reasons.append(f"Voltage < 392.0V cutoff ({min_v:.1f}V)")
    if max_p_kw > P_DC_LIMIT_KW + 0.1:
        failure_reasons.append(f"Power > 75.0kW limit ({max_p_kw:.2f}kW)")

    passed_gate = len(failure_reasons) == 0

    if not passed_gate:
        breakdown = {"pace_45": 0.0, "energy_25": 0.0, "ergonomics_15": 0.0, "auto_subtotal_85": 0.0}
        total_score = 0.0
    else:
        # 1) Pace (45 pts): Compare modified run time against unaltered baseline run time
        # Full 45 pts if time delta <= 3.0 s over 22 laps; tapers linearly to 0 pts at +33.0 s
        orig_time_s = orig_stats["norm_time_s"]
        time_delta_s = norm_time_s - orig_time_s
        pace_ratio = 1.0 - max(0.0, time_delta_s - 3.0) / 30.0
        score_pace = 45.0 * float(np.clip(pace_ratio, 0.0, 1.0))

        # 2) Energy Accuracy (25 pts): Improvement over unaltered run, hard-capped at >= 25.0%
        # Evaluates SoC improvement (norm_final_soc - orig_final_soc) or >= 25% reserve cap
        orig_final_soc = orig_stats["norm_final_soc"]
        soc_gain_pct = max(0.0, norm_final_soc - orig_final_soc)
        effective_energy_metric = max(soc_gain_pct, norm_final_soc if orig_final_soc >= 25.0 else 0.0)
        capped_energy_pct = min(25.0, effective_energy_metric)
        score_energy = 25.0 * float(np.clip(capped_energy_pct / 25.0, 0.0, 1.0))

        # 3) Driver Ergonomics (15 pts): Per-lap scaled chatter + early-coasting-friendly spatial F1
        chatter_budget = max(25.0, mod_stats["logged_laps"] * 8.0)
        score_chatter = 8.0 * float(np.clip(1.0 - chatter_events / chatter_budget, 0.0, 1.0))
        score_spatial = 7.0 * spatial_f1
        score_ergo = score_chatter + score_spatial

        breakdown = {
            "pace_45": round(score_pace, 2),
            "energy_25": round(score_energy, 2),
            "ergonomics_15": round(score_ergo, 2),
            "auto_subtotal_85": round(score_pace + score_energy + score_ergo, 2),
        }
        total_score = breakdown["auto_subtotal_85"]

    res = ScenarioResult(
        scenario=name,
        passed_gate=passed_gate,
        failure_reason="; ".join(failure_reasons) if failure_reasons else "PASS",
        orig_time_s=round(orig_stats["norm_time_s"], 2),
        sim_time_s=round(norm_time_s, 2),
        orig_final_soc_pct=round(orig_stats["norm_final_soc"], 2),
        final_soc_pct=round(norm_final_soc, 2),
        orig_min_voltage_v=round(orig_stats["min_v"], 2),
        min_voltage_v=round(min_v, 2),
        max_power_kw=round(max_p_kw, 2),
        orig_energy_kwh=round(orig_stats["norm_energy_kwh"], 3),
        total_energy_kwh=round(norm_energy_kwh, 3),
        chatter_events=chatter_events,
        spatial_f1=round(spatial_f1, 3),
        rebudget_rmse_kwh=round(rmse_kwh, 3),
        avg_step_ms=round(avg_step_ms, 4),
        score_total=round(total_score, 2),
        score_breakdown=breakdown,
    )
    return res, plot_path


def load_team_strategy(script_path: str) -> Callable[[dict, dict], dict]:
    spec = importlib.util.spec_from_file_location("team_strategy", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not hasattr(module, "step"):
        raise AttributeError(f"{script_path} must define a top-level `step(telemetry, track)` function.")
    return module.step


def run_benchmark(
    script_path: str,
    data_dir: str = ".",
    plots_dir: str = "eval_plots",
    hidden_only: bool = False,
    public_only: bool = False,
) -> dict:
    os.makedirs(plots_dir, exist_ok=True)
    track_df = load_clean_csv(os.path.join(data_dir, "track.csv"))

    hidden_path = os.path.join(data_dir, HIDDEN_DATASET[1])
    hidden_exists = os.path.exists(hidden_path)

    if hidden_only:
        if not hidden_exists:
            raise FileNotFoundError(f"--hidden-only requested, but private dataset not found: {hidden_path}")
        suite = [HIDDEN_DATASET]
    elif public_only or not hidden_exists:
        suite = list(PUBLIC_DATASETS)
        if not public_only and not hidden_exists:
            print(f"[Info] Private judging file ({HIDDEN_DATASET[1]}) not found in '{data_dir}' — running 5 public datasets.")
    else:
        suite = list(PUBLIC_DATASETS) + [HIDDEN_DATASET]

    results: List[ScenarioResult] = []
    generated_plots: List[str] = []
    weighted_sum = 0.0
    total_weight = 0.0

    for name, filename, ir_scale, weight in suite:
        step_fn = load_team_strategy(script_path)
        df = load_clean_csv(os.path.join(data_dir, filename))
        res, p_path = evaluate_scenario(name, df, track_df, step_fn, ir_scale=ir_scale, plots_dir=plots_dir)
        results.append(res)
        generated_plots.append(p_path)
        weighted_sum += res.score_total * weight
        total_weight += weight

    summary_plot = plot_overall_summary(results, os.path.basename(script_path), plots_dir)
    generated_plots.append(summary_plot)

    overall_auto_score = round(weighted_sum / total_weight, 2)

    print("\n" + "=" * 116)
    print(f"BC HACKS FSAE EV JUDGING SUITE | Strategy: {os.path.basename(script_path)} | Weighted Auto Score: {overall_auto_score:.2f} / 85.00 (+15 HMI)")
    print("=" * 116)
    header = (
        f"{'Scenario':<20} {'Status':<7} {'Time(Orig->Mod)':>17} {'EndSoC(Orig->Mod)':>19} "
        f"{'MinV(Orig->Mod)':>17} {'Chatter':>8} {'SpatF1':>7} {'Score':>7}"
    )
    print(header)
    print("-" * 116)
    for r in results:
        status = "PASS" if r.passed_gate else "FAIL"
        t_str = f"{r.orig_time_s:.0f}->{r.sim_time_s:.0f}s"
        s_str = f"{r.orig_final_soc_pct:.1f}->{r.final_soc_pct:.1f}%"
        v_str = f"{r.orig_min_voltage_v:.0f}->{r.min_voltage_v:.0f}V"
        print(
            f"{r.scenario:<20} {status:<7} {t_str:>17} {s_str:>19} "
            f"{v_str:>17} {r.chatter_events:>8d} {r.spatial_f1:>7.3f} {r.score_total:>7.2f}"
        )
        if not r.passed_gate:
            print(f"   -> Gate Violation: {r.failure_reason}")
    print("=" * 116)
    print(f"Generated {len(generated_plots)} comparison plots in: {os.path.abspath(plots_dir)}\n")

    return {
        "strategy_file": os.path.basename(script_path),
        "weighted_auto_score_85": overall_auto_score,
        "scenarios_evaluated": len(results),
        "generated_plots": generated_plots,
        "scenarios": [asdict(r) for r in results],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BC Hacks Official FSAE Electric Strategy Evaluator with Graphs")
    parser.add_argument("--strategy", type=str, default="sample_solution.py", help="Path to team Python file exposing step(telemetry, track)")
    parser.add_argument("--data-dir", type=str, default=".", help="Directory containing track.csv and telemetry CSVs")
    parser.add_argument("--plots-dir", type=str, default="eval_plots", help="Output directory for PNG comparison graphs")
    parser.add_argument("--public-only", action="store_true", help="Evaluate only on the 5 public reference datasets")
    parser.add_argument("--hidden-only", action="store_true", help="Evaluate only on the private 22-lap composite stress test")
    parser.add_argument("--json-out", type=str, help="Optional JSON output path for leaderboard ingestion")
    args = parser.parse_args()

    report = run_benchmark(
        args.strategy,
        data_dir=args.data_dir,
        plots_dir=args.plots_dir,
        hidden_only=args.hidden_only,
        public_only=args.public_only,
    )
    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(report, f, indent=2)
