import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pygame


@dataclass
class WheelCueState:
    blue_led: bool = False        # ON when providing power, OFF when coasting
    blue_intensity: float = 0.0   # 0.0 to 1.0
    red_led: bool = False         # ON when coasting, OFF when providing power
    red_intensity: float = 0.0    # 0.0 to 1.0
    buzzer_on: bool = False       # ON when coasting, OFF when providing power
    buzzer_freq_hz: int = 1050    # Pitch in Hz for synth audio
    mode_label: str = "POWER"


def _smooth_closed_seam_1d(arr: np.ndarray, blend_half: int = 4) -> np.ndarray:
    """Smoothly blends across the closed-loop seam (end -> start) using a cubic Hermite spline."""
    n = len(arr)
    if n <= 2 * blend_half + 2:
        return arr.copy()
    out = arr.astype(float).copy()
    i_start = n - 1 - blend_half
    i_end = blend_half
    seam_idx = list(range(i_start, n)) + list(range(0, i_end + 1))
    m = len(seam_idx)

    p0 = out[seam_idx[0]]
    p1 = out[seam_idx[-1]]
    v0 = (out[seam_idx[1]] - out[seam_idx[0]]) * (m - 1)
    v1 = (out[seam_idx[-1]] - out[seam_idx[-2]]) * (m - 1)

    for k, idx in enumerate(seam_idx):
        t = k / (m - 1)
        h00 = 2.0 * t**3 - 3.0 * t**2 + 1.0
        h10 = t**3 - 2.0 * t**2 + t
        h01 = -2.0 * t**3 + 3.0 * t**2
        h11 = t**3 - t**2
        out[idx] = h00 * p0 + h10 * v0 + h01 * p1 + h11 * v1

    return out


def generate_fallback_track(num_points: int = 500, lap_length_m: float = 993.85) -> pd.DataFrame:
    """Generates a closed-loop FS UK style circuit (993.85 m) if track.csv is not present."""
    t = np.linspace(0.0, 2.0 * np.pi, num_points, endpoint=False)
    x = 135.0 * np.cos(t) + 38.0 * np.cos(2.0 * t - 0.5) - 18.0 * np.sin(3.0 * t)
    z = 95.0 * np.sin(t) + 28.0 * np.sin(2.0 * t + 0.3) + 14.0 * np.cos(3.0 * t)

    dx = np.gradient(x)
    dz = np.gradient(z)
    seg_len = np.hypot(dx, dz)
    cum_dist = np.concatenate([[0.0], np.cumsum(seg_len[:-1])])
    total_raw = max(cum_dist[-1] + seg_len[-1], 1e-6)
    lap_distance_m = cum_dist * (lap_length_m / total_raw)

    ddx = np.gradient(dx)
    ddz = np.gradient(dz)
    denom = np.power(np.hypot(dx, dz), 3) + 1e-6
    curv = np.abs(dx * ddz - dz * ddx) / denom
    curv_norm = curv / (np.max(curv) + 1e-9)

    sector = np.where(
        lap_distance_m < lap_length_m / 3.0,
        1,
        np.where(lap_distance_m < 2.0 * lap_length_m / 3.0, 2, 3),
    )
    grade_pct = 2.2 * np.sin(t * 2.0) - 1.1 * np.cos(t)
    ref_speed_kmh = np.clip(158.0 - 82.0 * curv_norm, 55.0, 165.0)

    power_zones = (curv_norm > 0.42).astype(int)
    dist_to_power_zone = np.full(num_points, 120.0)
    power_dists = lap_distance_m[power_zones == 1]
    if len(power_dists) > 0:
        for i, d in enumerate(lap_distance_m):
            ahead = power_dists[power_dists >= d]
            if len(ahead) > 0:
                dist_to_power_zone[i] = ahead[0] - d
            else:
                dist_to_power_zone[i] = (lap_length_m - d) + power_dists[0]

    return pd.DataFrame({
        "lap_distance_m": lap_distance_m,
        "pos_x_m": x,
        "pos_z_m": z,
        "sector": sector,
        "grade_pct": grade_pct,
        "curvature_inv_m": curv,
        "ref_speed_kmh": ref_speed_kmh,
        "braking_zone": np.zeros(num_points, dtype=int),
        "dist_to_next_brake_m": dist_to_power_zone,
    })


def load_track_df(track_path: Optional[str], lap_length_m: float = 993.85) -> pd.DataFrame:
    candidates = [track_path] if track_path else ["track.csv", os.path.join("data", "track.csv")]
    for p in candidates:
        if p and os.path.exists(p):
            df = pd.read_csv(p)
            if "lap_distance_m" not in df.columns and {"pos_x_m", "pos_z_m"}.issubset(df.columns):
                dx = np.diff(df["pos_x_m"], prepend=df["pos_x_m"].iloc[0])
                dz = np.diff(df["pos_z_m"], prepend=df["pos_z_m"].iloc[0])
                d = np.cumsum(np.hypot(dx, dz))
                df["lap_distance_m"] = d * (lap_length_m / max(d[-1], 1e-6))
            for col, default in [
                ("sector", 1),
                ("grade_pct", 0.0),
                ("curvature_inv_m", 0.01),
                ("ref_speed_kmh", 120.0),
                ("braking_zone", 0),
                ("dist_to_next_brake_m", 80.0),
            ]:
                if col not in df.columns:
                    df[col] = default
            df = df.sort_values("lap_distance_m").reset_index(drop=True)
            if {"pos_x_m", "pos_z_m"}.issubset(df.columns) and len(df) > 10:
                df["pos_x_m"] = _smooth_closed_seam_1d(df["pos_x_m"].to_numpy(dtype=float), blend_half=4)
                df["pos_z_m"] = _smooth_closed_seam_1d(df["pos_z_m"].to_numpy(dtype=float), blend_half=4)
            return df
    return generate_fallback_track(lap_length_m=lap_length_m)


def sample_track_at_distance(track_df: pd.DataFrame, dist_m: float, lap_length_m: float = 993.85) -> Dict[str, float]:
    d = dist_m % lap_length_m
    idx = int(np.searchsorted(track_df["lap_distance_m"].values, d, side="right")) - 1
    idx = max(0, min(idx, len(track_df) - 1))
    row = track_df.iloc[idx]
    return {
        "pos_x_m": float(row.get("pos_x_m", 0.0)),
        "pos_z_m": float(row.get("pos_z_m", 0.0)),
        "sector": int(row.get("sector", 1)),
        "grade_pct": float(row.get("grade_pct", 0.0)),
        "curvature_inv_m": float(row.get("curvature_inv_m", 0.01)),
        "ref_speed_kmh": float(row.get("ref_speed_kmh", 120.0)),
        "braking_zone": 0,
        "dist_to_next_brake_m": float(row.get("dist_to_next_brake_m", 80.0)),
    }


def evaluate_wheel_cues(
    telemetry: Dict[str, float],
    track_info: Dict[str, float],
    force_mode: Optional[str] = None,
) -> WheelCueState:
    """
    Cue mapping (timing unchanged):
    - POWER: Blue LED ON, Red LED OFF, Buzzer OFF
    - COAST: Red LED ON, Blue LED OFF, Buzzer ON
    """
    if force_mode in ("POWER", "COAST"):
        providing_power = (force_mode == "POWER")
    elif "lift_cue" in telemetry:
        # Simulated laps from simulate.py: show exactly what the strategy decided,
        # with braking as its own state so it never shows as POWER.
        if int(telemetry["lift_cue"]) == 0 and float(telemetry.get("brake_pct", 0.0)) > 0.0:
            return WheelCueState(mode_label="BRAKE")  # all LEDs and buzzer off
        providing_power = int(telemetry["lift_cue"]) == 0
    else:
        dist_zone = float(track_info.get("dist_to_next_brake_m", 999.0))
        throttle_pct = float(telemetry.get("throttle_pct", 0.0))
        power_kw = float(telemetry.get("dc_power_kw", 0.0))
        providing_power = (dist_zone <= 55.0) or (throttle_pct > 1.0 and power_kw > 1.0)

    if providing_power:
        return WheelCueState(
            blue_led=True,
            blue_intensity=1.0,
            red_led=False,
            red_intensity=0.0,
            buzzer_on=False,
            buzzer_freq_hz=1050,
            mode_label="POWER",
        )
    else:
        return WheelCueState(
            blue_led=False,
            blue_intensity=0.0,
            red_led=True,
            red_intensity=1.0,
            buzzer_on=True,
            buzzer_freq_hz=1050,
            mode_label="COAST",
        )


class BuzzerAudioEngine:
    """Non-blocking synthesized buzzer tone using pygame.mixer if audio hardware is available."""

    def __init__(self) -> None:
        self.enabled = False
        self.channel: Optional[pygame.mixer.Channel] = None
        self.current_freq: Optional[int] = None
        self.sounds: Dict[int, pygame.mixer.Sound] = {}
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)
            self.channel = pygame.mixer.Channel(0)
            self.enabled = True
        except Exception:
            self.enabled = False

    def _get_sound(self, freq_hz: int) -> pygame.mixer.Sound:
        if freq_hz not in self.sounds:
            sr = 22050
            dur = 0.25
            t = np.linspace(0, dur, int(sr * dur), endpoint=False)
            wave = 0.22 * np.sign(np.sin(2.0 * np.pi * freq_hz * t))
            env = np.clip(np.minimum(t / 0.01, (dur - t) / 0.01), 0.0, 1.0)
            samples = (wave * env * 32767).astype(np.int16)
            self.sounds[freq_hz] = pygame.mixer.Sound(buffer=samples.tobytes())
        return self.sounds[freq_hz]

    def update(self, active: bool, freq_hz: int, mute: bool = False) -> None:
        if not self.enabled or self.channel is None:
            return
        if mute or not active:
            if self.channel.get_busy():
                self.channel.stop()
            self.current_freq = None
            return
        snd = self._get_sound(freq_hz)
        if not self.channel.get_busy() or self.current_freq != freq_hz:
            self.channel.play(snd, loops=-1)
            self.current_freq = freq_hz


def build_telemetry_stream(
    track_df: pd.DataFrame,
    csv_path: Optional[str] = None,
    lap_length_m: float = 993.85,
) -> List[Dict[str, float]]:
    """Loads a telemetry CSV if supplied, otherwise synthesizes a 22-lap power/coast stint."""
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        records: List[Dict[str, float]] = []
        for i, r in df.iterrows():
            dist = float(r.get("lap_distance_m", (i * 4.5) % lap_length_m))
            t_info = sample_track_at_distance(track_df, dist, lap_length_m)
            rec = {
                "time_s": float(r.get("time_s", i * 0.1)),
                "lap": int(r.get("lap", 1)),
                "lap_distance_m": dist,
                "speed_kmh": float(r.get("speed_kmh", 110.0)),
                "throttle_pct": float(r.get("throttle_pct", 70.0)),
                "brake_pct": float(r.get("brake_pct", 0.0)),
                "bus_voltage_v": float(r.get("bus_voltage_v", 495.0)),
                "soc_pct": float(r.get("soc_pct", 55.0)),
                "dc_power_kw": float(r.get("dc_power_kw", 42.0)),
                "_track": t_info,
            }
            if "lift_cue" in df.columns:  # simulated laps written by simulate.py
                rec["lift_cue"] = int(r["lift_cue"])
                rec["total_laps"] = int(r.get("total_laps", 22))
            records.append(rec)
        if records:
            return records

    dt = 0.1
    stream: List[Dict[str, float]] = []
    lap = 1
    lap_dist = 0.0
    total_dist = 0.0
    time_s = 0.0
    speed = 92.0
    soc = 88.0
    energy_kwh = 0.0
    pack_kwh = 5.04

    while lap <= 22:
        t_info = sample_track_at_distance(track_df, lap_dist, lap_length_m)
        dist_zone = t_info["dist_to_next_brake_m"]
        ref_spd = t_info["ref_speed_kmh"]

        stint_progress = total_dist / (22.0 * lap_length_m)
        target_soc = 88.0 - 81.5 * stint_progress

        providing_power = dist_zone <= 55.0
        if providing_power:
            target_pwr_spd = min(158.0, ref_spd + 12.0)
            throttle = 82.0 if speed < target_pwr_spd else 48.0
            accel_kmh_s = 14.0 if speed < target_pwr_spd else -1.5
            speed = max(62.0, min(160.0, speed + accel_kmh_s * dt))
            power_kw = min(74.0, max(18.0, (throttle / 100.0) * 64.0 + 3.5 * math.sin(time_s * 1.3)))
        else:
            throttle = 0.0
            drag_decel_kmh_s = 4.2 + 0.025 * max(0.0, speed - 60.0)
            speed = max(62.0, min(160.0, speed - drag_decel_kmh_s * dt))
            power_kw = 0.0

        energy_kwh += power_kw * (dt / 3600.0)
        soc = max(2.0, min(100.0, target_soc + 0.6 * math.sin(lap * 0.5) - (energy_kwh / pack_kwh) * 12.0))
        voltage_v = 392.0 + (soc / 100.0) * (588.0 - 392.0) - power_kw * 0.14

        stream.append({
            "time_s": round(time_s, 2),
            "lap": lap,
            "lap_distance_m": lap_dist,
            "speed_kmh": float(speed),
            "throttle_pct": float(throttle),
            "brake_pct": 0.0,
            "bus_voltage_v": float(voltage_v),
            "soc_pct": float(soc),
            "dc_power_kw": float(power_kw),
            "_track": t_info,
        })

        step_m = (speed / 3.6) * dt
        lap_dist += step_m
        total_dist += step_m
        time_s += dt
        if lap_dist >= lap_length_m:
            lap_dist -= lap_length_m
            lap += 1

    return stream


def follow_cue_speed(shown_kmh: float, data_kmh: float, mode: str, dt_s: float) -> float:
    """
    Speed shown to the driver, made to obey the cue:
      COAST - only slows down, at the drag + rolling-resistance rate (same physics as test.py)
      POWER - only speeds up, towards the simulated speed (and a little beyond it)
      BRAKE - drops to the simulated speed at braking rate
    """
    if dt_s <= 0.0:
        return shown_kmh
    v = shown_kmh / 3.6
    if mode == "COAST":
        decel = (0.5 * 1.225 * 1.15 * v * v + 0.015 * 295.0 * 9.81) / 295.0  # m/s^2
        return max(0.0, shown_kmh - decel * 3.6 * dt_s)
    if mode == "POWER":
        accel_kmh_s = 35.0 if data_kmh > shown_kmh else 3.0  # ~1 g catching up, gentle push otherwise
        return min(max(shown_kmh, data_kmh + 15.0), shown_kmh + accel_kmh_s * dt_s)
    # BRAKE (or anything else): move towards the simulated speed, ~1.5 g
    step = 53.0 * dt_s
    return shown_kmh + max(-step, min(step, data_kmh - shown_kmh))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _heading_at(track_df: pd.DataFrame, dist_m: float, lap_length_m: float) -> Tuple[float, float]:
    """Returns normalized forward direction (fx, fz) at track distance dist_m."""
    p0 = sample_track_at_distance(track_df, dist_m - 1.5, lap_length_m)
    p1 = sample_track_at_distance(track_df, dist_m + 1.5, lap_length_m)
    dx = p1["pos_x_m"] - p0["pos_x_m"]
    dz = p1["pos_z_m"] - p0["pos_z_m"]
    length = math.hypot(dx, dz)
    if length < 1e-6:
        return 1.0, 0.0
    return dx / length, dz / length


def _world_to_camera(
    wx: float,
    wy: float,
    wz: float,
    cam_x: float,
    cam_y: float,
    cam_z: float,
    fwd_x: float,
    fwd_z: float,
    right_x: float,
    right_z: float,
) -> Tuple[float, float, float]:
    """Transforms world coordinates (x, y_up, z) into camera space (x_right, y_up, z_forward)."""
    dx = wx - cam_x
    dy = wy - cam_y
    dz = wz - cam_z
    z_cam = dx * fwd_x + dz * fwd_z
    x_cam = dx * right_x + dz * right_z
    y_cam = dy
    return x_cam, y_cam, z_cam


def _project_camera_point(
    x_cam: float,
    y_cam: float,
    z_cam: float,
    screen_w: int,
    horizon_y: int,
    focal_px: float,
    min_z: float = 0.15,
    max_coord: float = 24000.0,
) -> Optional[Tuple[int, int]]:
    """Standard 3D pin-hole perspective projection with 1/z depth foreshortening."""
    if z_cam <= min_z:
        return None
    sx = screen_w * 0.5 + (x_cam * focal_px) / z_cam
    sy = horizon_y - (y_cam * focal_px) / z_cam
    sx = max(-max_coord, min(screen_w + max_coord, sx))
    sy = max(-max_coord, min(max_coord, sy))
    return int(sx), int(sy)


def _draw_sky_and_clouds(
    surface: pygame.Surface,
    screen_w: int,
    horizon_y: int,
    car_dist_m: float,
) -> None:
    """Draws a daytime blue sky with a bright sun and drifting clouds."""
    top_col = (46, 126, 224)
    bot_col = (162, 214, 250)
    for y in range(0, horizon_y, 4):
        t = y / max(1, horizon_y - 1)
        r = int(lerp(top_col[0], bot_col[0], t))
        g = int(lerp(top_col[1], bot_col[1], t))
        b = int(lerp(top_col[2], bot_col[2], t))
        pygame.draw.rect(surface, (r, g, b), (0, y, screen_w, 4))

    sun_x, sun_y = int(screen_w * 0.76), 62
    glow_surf = pygame.Surface((180, 180), pygame.SRCALPHA)
    pygame.draw.circle(glow_surf, (255, 240, 175, 55), (90, 90), 76)
    pygame.draw.circle(glow_surf, (255, 244, 195, 110), (90, 90), 48)
    surface.blit(glow_surf, (sun_x - 90, sun_y - 90))
    pygame.draw.circle(surface, (255, 248, 205), (sun_x, sun_y), 26)

    parallax_px = (car_dist_m * 0.45) % (screen_w + 400)
    cloud_specs = [
        (140, 68, 1.0),
        (430, 52, 0.8),
        (740, 84, 1.15),
        (1040, 62, 0.9),
        (1290, 76, 1.0),
    ]
    for base_x, base_y, scale in cloud_specs:
        cx = int(((base_x - parallax_px) % (screen_w + 360)) - 180)
        cy = base_y
        puffs = [
            (0, 0, int(34 * scale)),
            (-int(26 * scale), int(6 * scale), int(24 * scale)),
            (int(28 * scale), int(5 * scale), int(26 * scale)),
            (int(10 * scale), -int(10 * scale), int(22 * scale)),
        ]
        for dx, dy, rad in puffs:
            pygame.draw.circle(surface, (238, 245, 255), (cx + dx, cy + dy), rad)
            pygame.draw.circle(surface, (252, 254, 255), (cx + dx, cy + dy - 2), max(4, rad - 4))


def _is_clear_of_track(
    track_df: pd.DataFrame,
    wx: float,
    wz: float,
    center_dist_m: float,
    lap_length_m: float,
    min_clearance_m: float,
) -> bool:
    """
    Checks all track points outside the immediate tire neighborhood (|d_other - center_dist_m| >= 18 m)
    so tires never sit on or overlap nearby/tight-corner track sections.
    """
    xs = track_df["pos_x_m"].values
    zs = track_df["pos_z_m"].values
    dists = track_df["lap_distance_m"].values
    d_mod = center_dist_m % lap_length_m

    raw_diff = np.abs(dists - d_mod)
    circ_diff = np.minimum(raw_diff, lap_length_m - raw_diff)
    far_mask = circ_diff >= 18.0

    if np.any(far_mask):
        near_sq = (xs[far_mask] - wx) ** 2 + (zs[far_mask] - wz) ** 2
        if float(np.min(near_sq)) < (min_clearance_m + 1.2) ** 2:
            return False

    for offset in np.linspace(-16.0, 16.0, 17):
        if abs(float(offset)) < 4.5:
            continue
        p = sample_track_at_distance(track_df, center_dist_m + float(offset), lap_length_m)
        if math.hypot(wx - p["pos_x_m"], wz - p["pos_z_m"]) < min_clearance_m + 0.8:
            return False

    return True


def _draw_3d_tire_barrier(
    surface: pygame.Surface,
    wx: float,
    wz: float,
    cam_x: float,
    cam_y: float,
    cam_z: float,
    fwd_x: float,
    fwd_z: float,
    right_x: float,
    right_z: float,
    screen_w: int,
    horizon_y: int,
    focal_px: float,
) -> None:
    """Draws a 3D cylindrical tire barrier with outer tread sidewall, top face, and inner bore."""
    outer_r = 0.50
    inner_r = 0.22
    tire_h = 0.34
    num_seg = 16

    base_pts: List[Tuple[int, int]] = []
    top_outer: List[Tuple[int, int]] = []
    top_inner: List[Tuple[int, int]] = []

    for k in range(num_seg):
        ang = (2.0 * math.pi * k) / num_seg
        ca, sa = math.cos(ang), math.sin(ang)

        ox_w = wx + (right_x * ca + fwd_x * sa) * outer_r
        oz_w = wz + (right_z * ca + fwd_z * sa) * outer_r
        ix_w = wx + (right_x * ca + fwd_x * sa) * inner_r
        iz_w = wz + (right_z * ca + fwd_z * sa) * inner_r

        p_base = _project_camera_point(
            *_world_to_camera(ox_w, 0.0, oz_w, cam_x, cam_y, cam_z, fwd_x, fwd_z, right_x, right_z),
            screen_w, horizon_y, focal_px, min_z=2.0,
        )
        p_top_o = _project_camera_point(
            *_world_to_camera(ox_w, tire_h, oz_w, cam_x, cam_y, cam_z, fwd_x, fwd_z, right_x, right_z),
            screen_w, horizon_y, focal_px, min_z=2.0,
        )
        p_top_i = _project_camera_point(
            *_world_to_camera(ix_w, tire_h, iz_w, cam_x, cam_y, cam_z, fwd_x, fwd_z, right_x, right_z),
            screen_w, horizon_y, focal_px, min_z=2.0,
        )
        if not (p_base and p_top_o and p_top_i):
            return
        base_pts.append(p_base)
        top_outer.append(p_top_o)
        top_inner.append(p_top_i)

    for k in range(num_seg):
        nk = (k + 1) % num_seg
        side_quad = [base_pts[k], base_pts[nk], top_outer[nk], top_outer[k]]
        pygame.draw.polygon(surface, (20, 22, 26), side_quad)
        pygame.draw.line(surface, (58, 64, 74), base_pts[k], top_outer[k], 1)

    pygame.draw.polygon(surface, (48, 52, 60), top_outer)
    pygame.draw.polygon(surface, (128, 136, 148), top_outer, width=1)
    pygame.draw.polygon(surface, (14, 16, 20), top_inner)


def _draw_perpendicular_finish_line_and_tower(
    surface: pygame.Surface,
    track_df: pd.DataFrame,
    car_dist_m: float,
    lap_length_m: float,
    half_road_w: float,
    kerb_w: float,
    cam_x: float,
    cam_y: float,
    cam_z: float,
    fwd_x: float,
    fwd_z: float,
    right_x: float,
    right_z: float,
    screen_w: int,
    horizon_y: int,
    focal_px: float,
) -> None:
    """
    Draws a straight perpendicular checkered finish strip spanning across the road,
    plus a 3D finish line gantry tower aligned to the closed-loop seam.
    """
    lap_idx = math.floor(car_dist_m / lap_length_m)
    finish_d = lap_idx * lap_length_m
    if finish_d + 4.0 < car_dist_m:
        finish_d += lap_length_m

    rel_d = finish_d - car_dist_m
    if rel_d < 3.0 or rel_d > 92.0:
        return

    pt = sample_track_at_distance(track_df, finish_d, lap_length_m)
    tx, tz = _heading_at(track_df, finish_d, lap_length_m)
    nrx, nrz = -tz, tx

    cx_w, cz_w = pt["pos_x_m"], pt["pos_z_m"]
    line_half_len = 1.25
    num_rows = 3
    num_cols = 8

    grid: List[List[Optional[Tuple[int, int]]]] = []
    for r in range(num_rows + 1):
        s_frac = -1.0 + 2.0 * (r / num_rows)
        s = s_frac * line_half_len
        row_pts: List[Optional[Tuple[int, int]]] = []
        for c in range(num_cols + 1):
            w_frac = -1.0 + 2.0 * (c / num_cols)
            w = w_frac * half_road_w
            wx = cx_w + tx * s + nrx * w
            wz = cz_w + tz * s + nrz * w
            row_pts.append(
                _project_camera_point(
                    *_world_to_camera(wx, 0.02, wz, cam_x, cam_y, cam_z, fwd_x, fwd_z, right_x, right_z),
                    screen_w, horizon_y, focal_px, min_z=2.0,
                )
            )
        grid.append(row_pts)

    for r in range(num_rows):
        for c in range(num_cols):
            p00 = grid[r][c]
            p01 = grid[r][c + 1]
            p11 = grid[r + 1][c + 1]
            p10 = grid[r + 1][c]
            if p00 and p01 and p11 and p10:
                sq_col = (248, 248, 248) if ((r + c) % 2 == 0) else (20, 22, 26)
                pygame.draw.polygon(surface, sq_col, [p00, p01, p11, p10])

    tower_span = half_road_w + kerb_w + 0.65
    tower_h = 4.2
    banner_bot_h = 3.25
    banner_top_h = 4.05

    l_base_w = (cx_w - nrx * tower_span, cz_w - nrz * tower_span)
    r_base_w = (cx_w + nrx * tower_span, cz_w + nrz * tower_span)

    p_lb = _project_camera_point(*_world_to_camera(l_base_w[0], 0.0, l_base_w[1], cam_x, cam_y, cam_z, fwd_x, fwd_z, right_x, right_z), screen_w, horizon_y, focal_px, min_z=2.0)
    p_lt = _project_camera_point(*_world_to_camera(l_base_w[0], tower_h, l_base_w[1], cam_x, cam_y, cam_z, fwd_x, fwd_z, right_x, right_z), screen_w, horizon_y, focal_px, min_z=2.0)
    p_rb = _project_camera_point(*_world_to_camera(r_base_w[0], 0.0, r_base_w[1], cam_x, cam_y, cam_z, fwd_x, fwd_z, right_x, right_z), screen_w, horizon_y, focal_px, min_z=2.0)
    p_rt = _project_camera_point(*_world_to_camera(r_base_w[0], tower_h, r_base_w[1], cam_x, cam_y, cam_z, fwd_x, fwd_z, right_x, right_z), screen_w, horizon_y, focal_px, min_z=2.0)

    p_b_bl = _project_camera_point(*_world_to_camera(l_base_w[0], banner_bot_h, l_base_w[1], cam_x, cam_y, cam_z, fwd_x, fwd_z, right_x, right_z), screen_w, horizon_y, focal_px, min_z=2.0)
    p_b_br = _project_camera_point(*_world_to_camera(r_base_w[0], banner_bot_h, r_base_w[1], cam_x, cam_y, cam_z, fwd_x, fwd_z, right_x, right_z), screen_w, horizon_y, focal_px, min_z=2.0)
    p_b_tr = _project_camera_point(*_world_to_camera(r_base_w[0], banner_top_h, r_base_w[1], cam_x, cam_y, cam_z, fwd_x, fwd_z, right_x, right_z), screen_w, horizon_y, focal_px, min_z=2.0)
    p_b_tl = _project_camera_point(*_world_to_camera(l_base_w[0], banner_top_h, l_base_w[1], cam_x, cam_y, cam_z, fwd_x, fwd_z, right_x, right_z), screen_w, horizon_y, focal_px, min_z=2.0)

    if p_lb and p_lt and p_rb and p_rt:
        pygame.draw.line(surface, (215, 222, 232), p_lb, p_lt, 6)
        pygame.draw.line(surface, (215, 222, 232), p_rb, p_rt, 6)
    if p_b_bl and p_b_br and p_b_tr and p_b_tl:
        banner_poly = [p_b_bl, p_b_br, p_b_tr, p_b_tl]
        pygame.draw.polygon(surface, (28, 34, 46), banner_poly)
        pygame.draw.polygon(surface, (235, 65, 65), banner_poly, width=3)


def draw_driver_pov_road(
    surface: pygame.Surface,
    track_df: pd.DataFrame,
    car_dist_m: float,
    lap_length_m: float = 993.85,
    screen_w: int = 1240,
    screen_h: int = 740,
    horizon_y: int = 260,
) -> float:
    """
    Renders a 3D perspective driver-POV track view with:
    - Blue sky, sun, and clouds above horizon_y; bright green grass below
    - Road and kerbs extending past the bottom edge of the screen even on sharp turns
    - 3D tires placed safely clear of all track segments
    Returns normalized cornering steer demand (-1.0 to +1.0).
    """
    _draw_sky_and_clouds(surface, screen_w, horizon_y, car_dist_m)
    pygame.draw.rect(surface, (52, 148, 56), (0, horizon_y, screen_w, screen_h - horizon_y))
    pygame.draw.line(surface, (130, 175, 205), (0, horizon_y), (screen_w, horizon_y), 2)

    if len(track_df) < 4:
        return 0.0

    cam_y = 1.65
    focal_px = 540.0
    half_road_w = 4.4
    kerb_w = 0.85

    p_cur = sample_track_at_distance(track_df, car_dist_m, lap_length_m)
    cam_x, cam_z = p_cur["pos_x_m"], p_cur["pos_z_m"]
    fwd_x, fwd_z = _heading_at(track_df, car_dist_m, lap_length_m)
    right_x, right_z = -fwd_z, fwd_x

    fwd_ahead_x, fwd_ahead_z = _heading_at(track_df, car_dist_m + 18.0, lap_length_m)
    cross_z = fwd_x * fwd_ahead_z - fwd_z * fwd_ahead_x
    dot_z = max(-1.0, min(1.0, fwd_x * fwd_ahead_x + fwd_z * fwd_ahead_z))
    turn_angle_rad = math.atan2(cross_z, dot_z)
    steer_demand = max(-1.0, min(1.0, turn_angle_rad * 1.65))

    step_m = 3.0
    num_slices = 34
    slices: List[Dict[str, object]] = []

    for i in range(num_slices):
        d0 = car_dist_m - 0.8 + i * step_m
        d1 = d0 + step_m
        pt0 = sample_track_at_distance(track_df, d0, lap_length_m)
        pt1 = sample_track_at_distance(track_df, d1, lap_length_m)
        tx0, tz0 = _heading_at(track_df, d0, lap_length_m)
        tx1, tz1 = _heading_at(track_df, d1, lap_length_m)
        nrx0, nrz0 = -tz0, tx0
        nrx1, nrz1 = -tz1, tx1

        def quad_pts(w_in: float, w_out: float, side: float) -> Optional[List[Tuple[int, int]]]:
            a_in = _project_camera_point(
                *_world_to_camera(
                    pt0["pos_x_m"] + side * nrx0 * w_in,
                    0.0,
                    pt0["pos_z_m"] + side * nrz0 * w_in,
                    cam_x, cam_y, cam_z, fwd_x, fwd_z, right_x, right_z,
                ),
                screen_w, horizon_y, focal_px, min_z=0.15,
            )
            a_out = _project_camera_point(
                *_world_to_camera(
                    pt0["pos_x_m"] + side * nrx0 * w_out,
                    0.0,
                    pt0["pos_z_m"] + side * nrz0 * w_out,
                    cam_x, cam_y, cam_z, fwd_x, fwd_z, right_x, right_z,
                ),
                screen_w, horizon_y, focal_px, min_z=0.15,
            )
            b_out = _project_camera_point(
                *_world_to_camera(
                    pt1["pos_x_m"] + side * nrx1 * w_out,
                    0.0,
                    pt1["pos_z_m"] + side * nrz1 * w_out,
                    cam_x, cam_y, cam_z, fwd_x, fwd_z, right_x, right_z,
                ),
                screen_w, horizon_y, focal_px, min_z=0.15,
            )
            b_in = _project_camera_point(
                *_world_to_camera(
                    pt1["pos_x_m"] + side * nrx1 * w_in,
                    0.0,
                    pt1["pos_z_m"] + side * nrz1 * w_in,
                    cam_x, cam_y, cam_z, fwd_x, fwd_z, right_x, right_z,
                ),
                screen_w, horizon_y, focal_px, min_z=0.15,
            )
            if a_in and a_out and b_out and b_in:
                return [a_in, a_out, b_out, b_in]
            return None

        road_poly = quad_pts(-half_road_w, half_road_w, 1.0)
        left_kerb = quad_pts(half_road_w, half_road_w + kerb_w, -1.0)
        right_kerb = quad_pts(half_road_w, half_road_w + kerb_w, 1.0)

        c0 = _project_camera_point(
            *_world_to_camera(pt0["pos_x_m"], 0.0, pt0["pos_z_m"], cam_x, cam_y, cam_z, fwd_x, fwd_z, right_x, right_z),
            screen_w, horizon_y, focal_px, min_z=0.15,
        )
        c1 = _project_camera_point(
            *_world_to_camera(pt1["pos_x_m"], 0.0, pt1["pos_z_m"], cam_x, cam_y, cam_z, fwd_x, fwd_z, right_x, right_z),
            screen_w, horizon_y, focal_px, min_z=0.15,
        )

        stripe_idx = int(max(0.0, d0) // step_m)
        kerb_color = (225, 45, 45) if (stripe_idx % 2 == 0) else (244, 244, 244)

        slices.append({
            "road_poly": road_poly,
            "left_kerb": left_kerb,
            "right_kerb": right_kerb,
            "kerb_color": kerb_color,
            "center_seg": (c0, c1) if (c0 and c1 and stripe_idx % 2 == 0) else None,
        })

    for sl in reversed(slices):
        if sl["road_poly"]:
            pygame.draw.polygon(surface, (36, 40, 48), sl["road_poly"])  # type: ignore[arg-type]
        if sl["left_kerb"]:
            pygame.draw.polygon(surface, sl["kerb_color"], sl["left_kerb"])  # type: ignore[arg-type]
        if sl["right_kerb"]:
            pygame.draw.polygon(surface, sl["kerb_color"], sl["right_kerb"])  # type: ignore[arg-type]
        if sl["center_seg"]:
            pygame.draw.line(surface, (245, 195, 55), sl["center_seg"][0], sl["center_seg"][1], 3)  # type: ignore[index]

    near_road_pts: List[Tuple[int, int]] = []
    for sl in slices[:4]:
        rp = sl.get("road_poly")
        if rp and len(rp) == 4:  # type: ignore[arg-type]
            for pt_xy in rp:  # type: ignore[union-attr]
                near_road_pts.append(pt_xy)
    if near_road_pts:
        low_pts = sorted(near_road_pts, key=lambda p: p[1], reverse=True)[:4]
        leftmost_x = min(p[0] for p in low_pts) - 180
        rightmost_x = max(p[0] for p in low_pts) + 180
        top_y = min(p[1] for p in low_pts)
        ext_band = [
            (leftmost_x, top_y),
            (rightmost_x, top_y),
            (rightmost_x + 240, screen_h + 80),
            (leftmost_x - 240, screen_h + 80),
        ]
        pygame.draw.polygon(surface, (36, 40, 48), ext_band)

    _draw_perpendicular_finish_line_and_tower(
        surface=surface,
        track_df=track_df,
        car_dist_m=car_dist_m,
        lap_length_m=lap_length_m,
        half_road_w=half_road_w,
        kerb_w=kerb_w,
        cam_x=cam_x,
        cam_y=cam_y,
        cam_z=cam_z,
        fwd_x=fwd_x,
        fwd_z=fwd_z,
        right_x=right_x,
        right_z=right_z,
        screen_w=screen_w,
        horizon_y=horizon_y,
        focal_px=focal_px,
    )

    tire_spacing = 5.0
    base_tire_d = math.floor((car_dist_m + 3.0) / tire_spacing) * tire_spacing
    tire_dists = [base_tire_d + k * tire_spacing for k in range(18, -1, -1)]
    min_track_clearance = half_road_w + kerb_w + 1.45

    for td in tire_dists:
        pt = sample_track_at_distance(track_df, td, lap_length_m)
        tx, tz = _heading_at(track_df, td, lap_length_m)
        nrx, nrz = -tz, tx

        for side in (-1.0, 1.0):
            wx = pt["pos_x_m"] + side * nrx * (half_road_w + kerb_w + 0.90)
            wz = pt["pos_z_m"] + side * nrz * (half_road_w + kerb_w + 0.90)
            if not _is_clear_of_track(track_df, wx, wz, td, lap_length_m, min_track_clearance):
                continue
            _draw_3d_tire_barrier(
                surface=surface,
                wx=wx,
                wz=wz,
                cam_x=cam_x,
                cam_y=cam_y,
                cam_z=cam_z,
                fwd_x=fwd_x,
                fwd_z=fwd_z,
                right_x=right_x,
                right_z=right_z,
                screen_w=screen_w,
                horizon_y=horizon_y,
                focal_px=focal_px,
            )

    return steer_demand


def draw_f1_cockpit_dashboard(
    surface: pygame.Surface,
    screen_w: int,
    screen_h: int,
    steer_angle_deg: float,
) -> None:
    """Draws an F1-inspired carbon-fiber cockpit cowling and side pods in the lower frame."""
    shift_x = int(max(-18.0, min(18.0, -steer_angle_deg * 0.25)))

    left_pod = [
        (0, screen_h),
        (0, 460),
        (260 + shift_x, 500),
        (395 + shift_x, 615),
        (430 + shift_x, screen_h),
    ]
    right_pod = [
        (screen_w, screen_h),
        (screen_w, 460),
        (screen_w - 260 + shift_x, 500),
        (screen_w - 395 + shift_x, 615),
        (screen_w - 430 + shift_x, screen_h),
    ]
    pygame.draw.polygon(surface, (20, 24, 32), left_pod)
    pygame.draw.polygon(surface, (20, 24, 32), right_pod)
    pygame.draw.lines(surface, (72, 86, 110), False, [(0, 460), (260 + shift_x, 500), (395 + shift_x, 615)], 3)
    pygame.draw.lines(surface, (72, 86, 110), False, [(screen_w, 460), (screen_w - 260 + shift_x, 500), (screen_w - 395 + shift_x, 615)], 3)

    dash_shelf = [
        (0, screen_h),
        (0, 565),
        (360 + shift_x, 545),
        (screen_w - 360 + shift_x, 545),
        (screen_w, 565),
        (screen_w, screen_h),
    ]
    pygame.draw.polygon(surface, (15, 19, 26), dash_shelf)
    pygame.draw.line(surface, (85, 102, 130), (0, 565), (360 + shift_x, 545), 3)
    pygame.draw.line(surface, (85, 102, 130), (360 + shift_x, 545), (screen_w - 360 + shift_x, 545), 3)
    pygame.draw.line(surface, (85, 102, 130), (screen_w - 360 + shift_x, 545), (screen_w, 565), 3)

    for rx in range(60, screen_w - 40, 110):
        pygame.draw.line(surface, (26, 32, 43), (rx, 562), (rx + 18, screen_h), 2)


def draw_minimap(
    surface: pygame.Surface,
    rect: pygame.Rect,
    track_df: pd.DataFrame,
    car_x: float,
    car_z: float,
    providing_power: bool,
    font: pygame.font.Font,
    coast_m: Optional[set] = None,
) -> None:
    """coast_m: track metres where the strategy cues COAST on this lap (drawn red)."""
    pygame.draw.rect(surface, (14, 18, 25), rect, border_radius=10)
    pygame.draw.rect(surface, (62, 82, 112), rect, width=2, border_radius=10)

    title = font.render("MINIMAP — FS UK (90°)", True, (190, 210, 235))
    surface.blit(title, (rect.x + 10, rect.y + 6))

    xs = -track_df["pos_z_m"].values
    zs = track_df["pos_x_m"].values
    min_x, max_x = float(np.min(xs)), float(np.max(xs))
    min_z, max_z = float(np.min(zs)), float(np.max(zs))

    pad = 14
    plot_w = max(10, rect.width - 2 * pad)
    plot_h = max(10, rect.height - 32)
    span_x = max(max_x - min_x, 1e-3)
    span_z = max(max_z - min_z, 1e-3)
    scale = min(plot_w / span_x, plot_h / span_z)

    offset_x = rect.x + pad + (plot_w - span_x * scale) * 0.5
    offset_y = rect.y + 24 + (plot_h - span_z * scale) * 0.5

    def to_px(rx: float, rz: float) -> Tuple[int, int]:
        px = int(offset_x + (rx - min_x) * scale)
        py = int(offset_y + (rz - min_z) * scale)
        return px, py

    pts = [to_px(float(x), float(z)) for x, z in zip(xs, zs)]
    if len(pts) > 1:
        pygame.draw.lines(surface, (95, 110, 135), True, pts, 4)
    if coast_m:
        dists = track_df["lap_distance_m"].values
        for k in range(len(pts) - 1):
            if int(round(dists[k])) in coast_m:
                pygame.draw.line(surface, (255, 55, 65), pts[k], pts[k + 1], 5)

    if pts:
        pygame.draw.circle(surface, (240, 240, 240), pts[0], 4)

    rot_car_x = -car_z
    rot_car_z = car_x
    cx, cy = to_px(rot_car_x, rot_car_z)
    marker_color = (35, 170, 255) if providing_power else (255, 55, 65)
    pygame.draw.circle(surface, marker_color, (cx, cy), 7)
    pygame.draw.circle(surface, (255, 255, 255), (cx, cy), 7, width=2)


def draw_steering_wheel_and_dashboard(
    surface: pygame.Surface,
    cx: int,
    cy: int,
    telemetry: Dict[str, float],
    track_info: Dict[str, float],
    cues: WheelCueState,
    steer_angle_deg: float,
    font_lg: pygame.font.Font,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
) -> None:
    dash_rect = pygame.Rect(cx - 210, 578, 420, 102)
    pygame.draw.rect(surface, (12, 16, 23), dash_rect, border_radius=10)
    pygame.draw.rect(surface, (62, 82, 112), dash_rect, width=2, border_radius=10)

    speed_txt = font_md.render(f"{telemetry['speed_kmh']:5.1f} km/h", True, (245, 250, 255))
    surface.blit(speed_txt, (dash_rect.x + 14, dash_rect.y + 10))

    sub_txt = font_sm.render(
        f"LAP {int(telemetry['lap'])}/{int(telemetry.get('total_laps', 22))} | S{int(track_info['sector'])} | {telemetry['lap_distance_m']:5.1f}m | BRAKE IN {track_info['dist_to_next_brake_m']:4.1f}m",
        True,
        (165, 185, 210),
    )
    surface.blit(sub_txt, (dash_rect.x + 14, dash_rect.y + 38))

    volt = telemetry["bus_voltage_v"]
    volt_color = (255, 75, 75) if volt <= 398.0 else (120, 235, 165)
    batt_txt = font_sm.render(
        f"SoC:{telemetry['soc_pct']:4.1f}%  BUS:{volt:5.1f}V  PWR:{telemetry['dc_power_kw']:4.1f}/75kW",
        True,
        volt_color,
    )
    surface.blit(batt_txt, (dash_rect.x + 14, dash_rect.y + 66))

    thr = max(0.0, min(1.0, telemetry["throttle_pct"] / 100.0))
    bx = dash_rect.right - 44
    pygame.draw.rect(surface, (28, 36, 50), (bx, dash_rect.y + 14, 22, 62), border_radius=4)
    fill_h = int(62 * thr)
    if fill_h > 0:
        pygame.draw.rect(
            surface, (55, 215, 115), (bx, dash_rect.y + 14 + (62 - fill_h), 22, fill_h), border_radius=4
        )
    surface.blit(font_sm.render("THR", True, (180, 195, 215)), (bx - 1, dash_rect.y + 80))

    wheel_surf = pygame.Surface((460, 360), pygame.SRCALPHA)
    wcx, wcy = 230, 185

    body_rect = pygame.Rect(wcx - 175, wcy - 105, 350, 210)
    pygame.draw.rect(wheel_surf, (28, 32, 40), body_rect, border_radius=46)
    pygame.draw.rect(wheel_surf, (85, 96, 115), body_rect, width=5, border_radius=46)

    pygame.draw.rect(wheel_surf, (20, 24, 30), (wcx - 85, wcy - 68, 170, 136), border_radius=18)
    pygame.draw.rect(wheel_surf, (50, 62, 80), (wcx - 85, wcy - 68, 170, 136), width=2, border_radius=18)

    blue_fill = (35, 170, 255) if cues.blue_led else (22, 42, 68)
    blue_glow = (120, 215, 255) if cues.blue_led else (40, 68, 105)
    for lx in [wcx - 142, wcx + 114]:
        pygame.draw.rect(wheel_surf, blue_fill, (lx, wcy - 54, 28, 108), border_radius=7)
        pygame.draw.rect(wheel_surf, blue_glow, (lx, wcy - 54, 28, 108), width=2, border_radius=7)
    wheel_surf.blit(font_sm.render("BLUE", True, (135, 215, 255)), (wcx - 144, wcy - 76))
    wheel_surf.blit(font_sm.render("BLUE", True, (135, 215, 255)), (wcx + 112, wcy - 76))

    red_fill = (255, 55, 65) if cues.red_led else (68, 24, 28)
    red_glow = (255, 140, 145) if cues.red_led else (110, 42, 48)
    for rx in [wcx - 72, wcx + 44]:
        pygame.draw.circle(wheel_surf, red_fill, (rx + 14, wcy - 44), 14)
        pygame.draw.circle(wheel_surf, red_glow, (rx + 14, wcy - 44), 14, width=2)
    wheel_surf.blit(font_sm.render("RED LED", True, (255, 145, 150)), (wcx - 82, wcy - 24))
    wheel_surf.blit(font_sm.render("RED LED", True, (255, 145, 150)), (wcx + 34, wcy - 24))

    buz_bg = (255, 195, 40) if cues.buzzer_on else (38, 42, 52)
    buz_txt_col = (15, 18, 24) if cues.buzzer_on else (165, 175, 190)
    buz_rect = pygame.Rect(wcx - 64, wcy + 12, 128, 42)
    pygame.draw.rect(wheel_surf, buz_bg, buz_rect, border_radius=8)
    pygame.draw.rect(
        wheel_surf,
        (255, 220, 110) if cues.buzzer_on else (75, 85, 105),
        buz_rect,
        width=2,
        border_radius=8,
    )
    buz_label = f"BUZZER {'ON' if cues.buzzer_on else 'OFF'}"
    buz_render = font_sm.render(buz_label, True, buz_txt_col)
    wheel_surf.blit(buz_render, buz_render.get_rect(center=buz_rect.center))

    rotated = pygame.transform.rotozoom(wheel_surf, -steer_angle_deg, 1.0)
    surface.blit(rotated, rotated.get_rect(center=(cx, cy)))

    banner_color = {"POWER": (35, 170, 255), "BRAKE": (255, 190, 60)}.get(cues.mode_label, (255, 75, 75))
    mode_surf = font_md.render(f"MODE: {cues.mode_label}  ({steer_angle_deg:+.0f}°)", True, banner_color)
    surface.blit(mode_surf, mode_surf.get_rect(center=(cx, dash_rect.bottom + 24)))


def draw_score_panel(
    surface: pygame.Surface,
    rect: pygame.Rect,
    name: str,
    ds_index: int,
    ds_count: int,
    d: Optional[Dict],
    weighted: Optional[float],
    coast_m_this_lap: int,
    font_md: pygame.font.Font,
    font_sm: pygame.font.Font,
) -> None:
    """The test.py score and stats for the dataset being replayed (from sim_laps/scores.json)."""
    pygame.draw.rect(surface, (12, 16, 23), rect, border_radius=10)
    pygame.draw.rect(surface, (62, 82, 112), rect, width=2, border_radius=10)
    x, y = rect.x + 12, rect.y + 10
    surface.blit(font_md.render(f"{name}  ({ds_index + 1}/{max(ds_count, 1)})", True, (230, 238, 250)), (x, y))
    if not d:
        surface.blit(font_sm.render("No score for this file - run simulate.py", True, (155, 172, 195)), (x, y + 30))
        return
    ok_col = (120, 235, 165) if d["passed"] else (255, 75, 75)
    surface.blit(font_md.render(f"SCORE {d['score']:5.2f} / 85", True, ok_col), (x, y + 26))
    surface.blit(font_sm.render("PASS" if d["passed"] else "FAIL", True, ok_col), (x + 220, y + 29))
    dt = d["time_s"] - d["orig_time_s"]
    lines = [
        (f"Pace {d['pace_45']:5.2f}/45  Energy {d['energy_25']:5.2f}/25", (210, 225, 245)),
        (f"Ergonomics {d['ergonomics_15']:5.2f}/15", (210, 225, 245)),
        (f"Time    {d['orig_time_s']:7.1f} -> {d['time_s']:7.1f} s ({dt:+.1f})", (155, 172, 195)),
        (f"End SoC {d['orig_soc_pct']:6.1f} -> {d['soc_pct']:6.1f} %", (155, 172, 195)),
        (f"Min V {d['min_voltage_v']:.0f}  Chatter {d['chatter']}  Timing F1 {d['spatial_f1']:.2f}", (155, 172, 195)),
        (f"Coast this lap: {coast_m_this_lap} m   All 5 weighted: "
         f"{weighted:.2f}" if weighted is not None else f"Coast this lap: {coast_m_this_lap} m", (255, 140, 145)),
    ]
    if not d["passed"]:
        lines.insert(0, (f"-> {d['failure']}", (255, 75, 75)))
    for i, (txt, col) in enumerate(lines):
        surface.blit(font_sm.render(txt, True, col), (x, y + 56 + i * 21))


def draw_battery_warning(surface: pygame.Surface, soc_pct: float, volt_v: float, font: pygame.font.Font) -> None:
    """Steady (non-flashing) warning when the pack is nearly empty or close to the 392 V cutoff."""
    if volt_v < 397.0:
        text, col = f"VOLTAGE {volt_v:.0f} V - NEAR 392 V CUTOFF", (255, 75, 75)
    elif soc_pct < 5.0:
        text, col = f"LOW BATTERY {soc_pct:.1f}% - SAVE ENERGY", (255, 190, 60)
    else:
        return
    r = pygame.Rect(440, 16, 420, 40)
    pygame.draw.rect(surface, (30, 14, 16), r, border_radius=10)
    pygame.draw.rect(surface, col, r, width=3, border_radius=10)
    s = font.render(text, True, col)
    surface.blit(s, s.get_rect(center=r.center))


def _sim_laps_out_of_date(scores_path: str, submission_path: str) -> bool:
    """True if there are no simulated laps, or they were made with PARAMS other than the current ones."""
    if not os.path.exists(scores_path):
        return True
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("current_submission", submission_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        with open(scores_path) as f:
            saved = json.load(f).get("params", {})
        return saved != mod.PARAMS
    except Exception:
        return False  # can't tell: play what is there


def main() -> None:
    parser = argparse.ArgumentParser(description="EV Driver POV + Minimap + Power/Coast Wheel Cue Simulator")
    parser.add_argument("--track", type=str, default=None, help="Path to track.csv")
    parser.add_argument("--telemetry", type=str, default=None, help="Path to telemetry CSV (optional)")
    parser.add_argument("--speed", type=float, default=0.25, help="Initial playback speed multiplier (default: 0.25)")
    parser.add_argument("--mute", action="store_true", help="Mute synthesized buzzer audio")
    parser.add_argument("--lap", type=int, default=1, help="Lap to start playback from (default: 1)")
    parser.add_argument("--sim-dir", type=str, default=None,
                        help="Folder of simulated laps from simulate.py (default: sim_laps next to this file)")
    parser.add_argument("--synthetic", action="store_true", help="Play the built-in synthetic stint instead")
    args = parser.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    if args.track is None and os.path.exists(os.path.join(here, "data", "track.csv")):
        args.track = os.path.join(here, "data", "track.csv")

    # Simulated datasets (with their scores) to replay. With no --telemetry this is the default:
    # every dataset in sim_laps/, running simulate.py first if it has not been run yet.
    scores: Dict = {}
    datasets: List[Tuple[str, str]] = []  # (name, csv path)
    if not args.synthetic:
        sim_dir = args.sim_dir or (os.path.dirname(os.path.abspath(args.telemetry)) if args.telemetry
                                   else os.path.join(here, "sim_laps"))
        scores_path = os.path.join(sim_dir, "scores.json")
        if args.telemetry is None and _sim_laps_out_of_date(scores_path, os.path.join(here, "team_submission.py")):
            print("Simulated laps missing or made with different PARAMS - running simulate.py first ...")
            import subprocess
            subprocess.run([sys.executable, os.path.join(here, "simulate.py"), "--out-dir", sim_dir], check=True)
        if os.path.exists(scores_path):
            with open(scores_path) as f:
                scores = json.load(f)
            datasets = [(n, os.path.join(sim_dir, d["file"])) for n, d in scores.get("datasets", {}).items()]
        if args.telemetry:
            tel_name = os.path.splitext(os.path.basename(args.telemetry))[0]
            if tel_name not in [n for n, _ in datasets]:
                datasets = [(tel_name, args.telemetry)] + datasets
    ds_index = 0
    if args.telemetry:
        ds_index = [n for n, _ in datasets].index(os.path.splitext(os.path.basename(args.telemetry))[0])

    pygame.init()
    screen = pygame.display.set_mode((1240, 740))
    pygame.display.set_caption("EV Driver POV — Power/Coast Steering Wheel + Minimap")
    clock = pygame.time.Clock()

    font_lg = pygame.font.SysFont("consolas", 30, bold=True)
    font_md = pygame.font.SysFont("consolas", 18, bold=True)
    font_sm = pygame.font.SysFont("consolas", 14)

    track_df = load_track_df(args.track)
    audio = BuzzerAudioEngine()

    loaded: Dict[int, Tuple[List[Dict[str, float]], Dict[int, int], Dict[int, set]]] = {}

    def load_dataset(i: int):
        """stream, first row of each lap, coast spots (track metres) on each lap."""
        if i not in loaded:
            screen.fill((12, 15, 22))
            msg = f"Loading {datasets[i][0]} ..." if datasets else "Loading ..."
            screen.blit(font_md.render(msg, True, (210, 225, 245)), (40, 40))
            pygame.display.flip()
            s = build_telemetry_stream(track_df, datasets[i][1] if datasets else None)
            starts: Dict[int, int] = {}
            coast: Dict[int, set] = {}
            for j, fr in enumerate(s):
                lp = int(fr["lap"])
                starts.setdefault(lp, j)
                if int(fr.get("lift_cue", 0)) == 1:
                    coast.setdefault(lp, set()).add(int(round(float(fr["lap_distance_m"]))))
            loaded[i] = (s, starts, coast)
        return loaded[i]

    stream, lap_starts, coast_spots = load_dataset(ds_index)
    simulated = bool(stream) and "lift_cue" in stream[0]
    total_laps = int(stream[0].get("total_laps", 22)) if stream else 22
    idx = next((i for i, f in enumerate(stream) if int(f["lap"]) >= args.lap), 0)
    step_accum = 0.0
    shown_speed: Optional[float] = None  # speed shown on screen, made to obey the cue
    last_idx = idx
    paused = False
    playback_speed = max(0.015625, min(8.0, float(args.speed)))
    smooth_steer_deg = 0.0
    force_mode: Optional[str] = None
    base_steps_per_sec = 10.0 if simulated else 3.0  # simulated laps are 10 Hz: 1x = real time
    lap_length_m = 993.85

    while True:
        dt = min(clock.tick(60) / 1000.0, 0.05)

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                audio.update(False, 1000, mute=True)
                pygame.quit()
                sys.exit(0)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    audio.update(False, 1000, mute=True)
                    pygame.quit()
                    sys.exit(0)
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_LEFTBRACKET:
                    playback_speed = max(0.015625, playback_speed * 0.5)
                elif event.key == pygame.K_RIGHTBRACKET:
                    playback_speed = min(8.0, playback_speed * 2.0)
                elif event.key == pygame.K_p:
                    force_mode = None if force_mode == "POWER" else "POWER"
                elif event.key == pygame.K_o:
                    force_mode = None if force_mode == "COAST" else "COAST"
                elif event.key == pygame.K_c:
                    force_mode = None
                elif datasets and (event.key == pygame.K_TAB or pygame.K_1 <= event.key <= pygame.K_9):
                    # Switch dataset, staying on the same lap.
                    new_i = ((ds_index + 1) % len(datasets) if event.key == pygame.K_TAB
                             else event.key - pygame.K_1)
                    if new_i < len(datasets) and new_i != ds_index:
                        cur_lap = int(stream[idx]["lap"])
                        ds_index = new_i
                        stream, lap_starts, coast_spots = load_dataset(ds_index)
                        total_laps = int(stream[0].get("total_laps", 22))
                        idx = lap_starts.get(min(cur_lap, max(lap_starts)), 0)
                        step_accum, shown_speed = 0.0, None
                elif event.key in (pygame.K_LEFT, pygame.K_RIGHT) and lap_starts:
                    # Jump to the start of the previous / next lap.
                    cur_lap = int(stream[idx]["lap"])
                    target = cur_lap + (1 if event.key == pygame.K_RIGHT else -1)
                    if event.key == pygame.K_LEFT and idx - lap_starts.get(cur_lap, 0) > 30:
                        target = cur_lap  # first press goes back to the start of this lap
                    if target in lap_starts:
                        idx, step_accum, shown_speed = lap_starts[target], 0.0, None

        if not paused and len(stream) > 0:
            step_accum += playback_speed * base_steps_per_sec * dt
            while step_accum >= 1.0:
                idx = (idx + 1) % len(stream)
                step_accum -= 1.0

        f0 = dict(stream[idx])
        t0 = dict(f0.pop("_track"))
        next_idx = (idx + 1) % len(stream) if len(stream) > 0 else 0
        f1 = dict(stream[next_idx])
        t1 = dict(f1.pop("_track"))
        alpha = max(0.0, min(1.0, step_accum)) if not paused else 0.0

        frame = dict(f0)
        frame["speed_kmh"] = lerp(float(f0["speed_kmh"]), float(f1["speed_kmh"]), alpha)
        if float(f1["lap_distance_m"]) >= float(f0["lap_distance_m"]):  # don't sweep backwards at the lap line
            frame["lap_distance_m"] = lerp(float(f0["lap_distance_m"]), float(f1["lap_distance_m"]), alpha)

        track_info = dict(t0)
        track_info["pos_x_m"] = lerp(float(t0["pos_x_m"]), float(t1["pos_x_m"]), alpha)
        track_info["pos_z_m"] = lerp(float(t0["pos_z_m"]), float(t1["pos_z_m"]), alpha)
        track_info["curvature_inv_m"] = lerp(float(t0["curvature_inv_m"]), float(t1["curvature_inv_m"]), alpha)

        cues = evaluate_wheel_cues(frame, track_info, force_mode=force_mode)
        if simulated:
            # Make the car on screen obey the cue.
            if shown_speed is None or abs(idx - last_idx) > 50:  # start, or jumped (loop)
                shown_speed = float(frame["speed_kmh"])
            last_idx = idx
            sim_dt = 0.0 if paused else playback_speed * dt  # simulated seconds this frame
            shown_speed = follow_cue_speed(shown_speed, float(frame["speed_kmh"]), cues.mode_label, sim_dt)
            frame["speed_kmh"] = shown_speed
            if cues.mode_label == "POWER":
                frame["throttle_pct"] = max(float(frame["throttle_pct"]), 65.0)
                frame["dc_power_kw"] = max(float(frame["dc_power_kw"]), 25.0)
            else:  # COAST or BRAKE: off the pedal, no traction power
                frame["throttle_pct"] = 0.0
                frame["dc_power_kw"] = 0.15 if cues.mode_label == "COAST" else 0.0
        elif cues.mode_label == "POWER":
            frame["throttle_pct"] = max(float(frame["throttle_pct"]), 65.0)
            frame["dc_power_kw"] = max(float(frame["dc_power_kw"]), 25.0)
        else:
            frame["throttle_pct"] = 0.0
            frame["dc_power_kw"] = 0.0

        audio.update(cues.buzzer_on, cues.buzzer_freq_hz, mute=args.mute)

        screen.fill((12, 15, 22))
        horizon_y = 260
        steer_demand = draw_driver_pov_road(
            screen,
            track_df=track_df,
            car_dist_m=frame["lap_distance_m"],
            lap_length_m=lap_length_m,
            screen_w=1240,
            screen_h=740,
            horizon_y=horizon_y,
        )

        target_steer_deg = max(-52.0, min(52.0, steer_demand * 52.0))
        max_turn_rate_deg_per_sec = max(110.0, 210.0 * max(0.35, playback_speed))
        delta_steer = target_steer_deg - smooth_steer_deg
        max_step = max_turn_rate_deg_per_sec * dt
        if abs(delta_steer) <= max_step:
            smooth_steer_deg = target_steer_deg
        else:
            smooth_steer_deg += math.copysign(max_step, delta_steer)

        draw_f1_cockpit_dashboard(
            surface=screen,
            screen_w=1240,
            screen_h=740,
            steer_angle_deg=smooth_steer_deg,
        )

        draw_steering_wheel_and_dashboard(
            surface=screen,
            cx=620,
            cy=442,
            telemetry=frame,
            track_info=track_info,
            cues=cues,
            steer_angle_deg=smooth_steer_deg,
            font_lg=font_lg,
            font_md=font_md,
            font_sm=font_sm,
        )

        minimap_rect = pygame.Rect(940, 568, 284, 156)
        draw_minimap(
            screen,
            minimap_rect,
            track_df,
            car_x=track_info["pos_x_m"],
            car_z=track_info["pos_z_m"],
            providing_power=(cues.mode_label == "POWER"),
            font=font_sm,
            coast_m=coast_spots.get(int(frame["lap"])) if simulated else None,
        )

        if simulated:
            name = datasets[ds_index][0] if datasets else "simulated laps"
            draw_score_panel(screen, pygame.Rect(16, 16, 392, 196), name, ds_index, len(datasets),
                             scores.get("datasets", {}).get(name), scores.get("weighted_score"),
                             len(coast_spots.get(int(frame["lap"]), ())), font_md, font_sm)
            draw_battery_warning(screen, float(frame["soc_pct"]), float(frame["bus_voltage_v"]), font_md)

        ctrl_rect = pygame.Rect(16, 578, 305, 146)
        pygame.draw.rect(surface=screen, color=(12, 16, 23), rect=ctrl_rect, border_radius=10)
        pygame.draw.rect(surface=screen, color=(62, 82, 112), rect=ctrl_rect, width=2, border_radius=10)
        override_str = force_mode if force_mode else ("STRATEGY" if simulated else "AUTO")
        controls_lines = [
            f"SPD:{playback_speed:.4g}x | {cues.mode_label} ({override_str})",
            f"FRM:{idx}/{len(stream)}  [SPACE] Pause",
            "[[ / ]] Speed   [C] Strategy",
            "[P] POWER  [O] COAST",
        ]
        if simulated:
            controls_lines += ["[1-5]/[TAB] Dataset", "[<- / ->] Prev / next lap"]
        for i, line in enumerate(controls_lines):
            col = (210, 225, 245) if i == 0 else (155, 172, 195)
            screen.blit(font_sm.render(line, True, col), (ctrl_rect.x + 10, ctrl_rect.y + 8 + i * 22))

        pygame.display.flip()


if __name__ == "__main__":
    main()