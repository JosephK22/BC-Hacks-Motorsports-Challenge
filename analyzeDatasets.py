import numpy as np
import pandas as pd

# Load track and benchmark datasets directly from the root workspace
track_df = pd.read_csv("track.csv")  #[span_1](start_span)[span_1](end_span)
lift_df = pd.read_csv("BC_Hacks_Lift_and_cost.csv")  #[span_2](start_span)[span_2](end_span)
opt_df = pd.read_csv("BC_Hacks_time_optimized.csv")  #[span_3](start_span)[span_3](end_span)

print("--- UBCO FSAE ALGORITHM CALIBRATION REPORT ---")

# 1. Verify Track Length & Geometry
total_track_length = track_df["lap_distance_m"].max()
print(f"Total Track Length: {total_track_length:.2f} meters[span_4](start_span)[span_4](end_span)")

# 2. Extract Exact Braking Zones from Lap 2 of Lift-and-Coast dataset
lap2 = lift_df[lift_df["lap"] == 2]
braking_events = lap2[
    (lap2["brake_pct"] > 15.0) & (lap2["brake_pct"].shift(1, fill_value=0) <= 15.0)
]
brake_zones = braking_events["lap_distance_m"].round(1).tolist()
print(f"Detected Braking Zone Start Coordinates (m): {brake_zones}[span_5](start_span)[span_5](end_span)")

# 3. Calculate Target Energy Slope from Time-Optimized Benchmark
total_energy_used = opt_df["cum_energy_kwh"].max()
final_soc = opt_df["soc_pct"].iloc[-1]
print(
    f"Time-Optimized Total Energy Used: {total_energy_used:.3f} kWh (Final"
    f" SoC: {final_soc:.1f}%)[span_6](start_span)[span_6](end_span)"
)

target_kwh_per_lap = total_energy_used / 22.0
print(f"Target Average Energy Budget: {target_kwh_per_lap:.4f} kWh / lap[span_7](start_span)[span_7](end_span)")
print("---------------------------------------------")
