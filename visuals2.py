import argparse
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
    blue_led: bool = False        # ON when providing power
    blue_intensity: float = 0.0   # 0.0 to 1.0
    red_led: bool = False         # ON when coasting
    red_intensity: float = 0.0    # 0.0 to 1.0
    buzzer_on: bool = False       # ON when providing power, OFF when coasting
    buzzer_freq_hz: int = 1050    # Pitch in Hz for synth audio
    mode_label: str = "POWER"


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

    # Mark high-curvature zones so coasting cues trigger smoothly before/through turns
    coast_zones = (curv_norm > 0.42).astype(int)
    dist_to_coast = np.full(num_points, 120.0)
    coast_dists = lap_distance_m[coast_zones == 1]
    if len(coast_dists) > 0:
        for i, d in enumerate(lap_distance_m):
            ahead = coast_dists[coast_dists >= d]
            if len(ahead) > 0:
                dist_to_coast[i] = ahead[0] - d
            else:
                dist_to_coast[i] = (lap_length_m - d) + coast_dists[0]

    return pd.DataFrame({
        "lap_distance_m": lap_distance_m,
        "pos_x_m": x,
        "pos_z_m": z,
        "sector": sector,
        "grade_pct": grade_pct,
        "curvature_inv_m": curv,
        "ref_speed_kmh": ref_speed_kmh,
        "braking_zone": np.zeros(num_points, dtype=int),
        "dist_to_next_brake_m": dist_to_coast,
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
            return df.sort_values("lap_distance_m").reset_index(drop=True)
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
    Only two states:
    - POWER: Blue LED ON, Red LED OFF, Buzzer ON
    - COAST: Blue LED OFF, Red LED ON, Buzzer OFF
    """
    if force_mode in ("POWER", "COAST"):
        providing_power = (force_mode == "POWER")
    else:
        dist_zone = float(track_info.get("dist_to_next_brake_m", 999.0))
        throttle_pct = float(telemetry.get("throttle_pct", 0.0))
        power_kw = float(telemetry.get("dc_power_kw", 0.0))
        coasting = (dist_zone <= 55.0) or (throttle_pct <= 1.0 and power_kw <= 1.0)
        providing_power = not coasting

    if providing_power:
        return WheelCueState(
            blue_led=True,
            blue_intensity=1.0,
            red_led=False,
            red_intensity=0.0,
            buzzer_on=True,
            buzzer_freq_hz=1050,
            mode_label="POWER",
        )
    else:
        return WheelCueState(
            blue_led=False,
            blue_intensity=0.0,
            red_led=True,
            red_intensity=1.0,
            buzzer_on=False,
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
    """Loads a telemetry CSV if supplied, otherwise synthesizes a 22-lap power/coast stint (no braking)."""
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        records: List[Dict[str, float]] = []
        for i, r in df.iterrows():
            dist = float(r.get("lap_distance_m", (i * 4.5) % lap_length_m))
            t_info = sample_track_at_distance(track_df, dist, lap_length_m)
            records.append({
                "time_s": float(r.get("time_s", i * 0.1)),
                "lap": int(r.get("lap", 1)),
                "lap_distance_m": dist,
                "speed_kmh": float(r.get("speed_kmh", 110.0)),
                "throttle_pct": float(r.get("throttle_pct", 70.0)),
                "brake_pct": 0.0,
                "bus_voltage_v": float(r.get("bus_voltage_v", 495.0)),
                "soc_pct": float(r.get("soc_pct", 55.0)),
                "dc_power_kw": float(r.get("dc_power_kw", 42.0)),
                "_track": t_info,
            })
        if records:
            return records

    dt = 0.1
    stream: List[Dict[str, float]] = []
    lap = 1
    lap_dist = 0.0
    total_dist = 0.0
    time_s = 0.0
    speed = 110.0
    soc = 88.0
    energy_kwh = 0.0
    pack_kwh = 5.04

    while lap <= 22:
        t_info = sample_track_at_distance(track_df, lap_dist, lap_length_m)
        dist_zone = t_info["dist_to_next_brake_m"]
        ref_spd = t_info["ref_speed_kmh"]

        stint_progress = total_dist / (22.0 * lap_length_m)
        target_soc = 88.0 - 81.5 * stint_progress

        if dist_zone <= 55.0:
            # Coasting: no throttle, no braking, natural speed decay
            throttle = 0.0
            speed = max(58.0, speed - 3.2 * dt * 10.0)
            power_kw = 0.0
        else:
            # Providing power: accelerate/hold toward target speed
            throttle = 85.0 if speed < ref_spd else 50.0
            speed = min(162.0, max(60.0, speed + (18.0 if speed < ref_spd else -2.0) * dt))
            power_kw = min(74.0, max(15.0, (throttle / 100.0) * 62.0 + 4.0 * math.sin(time_s * 1.3)))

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


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def draw_minimap(
    surface: pygame.Surface,
    rect: pygame.Rect,
    track_df: pd.DataFrame,
    car_x: float,
    car_z: float,
    providing_power: bool,
    font: pygame.font.Font,
) -> None:
    pygame.draw.rect(surface, (16, 20, 28), rect, border_radius=12)
    pygame.draw.rect(surface, (55, 70, 95), rect, width=2, border_radius=12)

    title = font.render("MINIMAP — FS UK ENDURANCE (993.85 m)", True, (190, 210, 235))
    surface.blit(title, (rect.x + 12, rect.y + 8))

    xs = track_df["pos_x_m"].values
    zs = track_df["pos_z_m"].values
    min_x, max_x = float(np.min(xs)), float(np.max(xs))
    min_z, max_z = float(np.min(zs)), float(np.max(zs))

    pad = 28
    plot_w = max(10, rect.width - 2 * pad)
    plot_h = max(10, rect.height - 54)
    span_x = max(max_x - min_x, 1e-3)
    span_z = max(max_z - min_z, 1e-3)
    scale = min(plot_w / span_x, plot_h / span_z)

    offset_x = rect.x + pad + (plot_w - span_x * scale) * 0.5
    offset_y = rect.y + 34 + (plot_h - span_z * scale) * 0.5

    def to_px(wx: float, wz: float) -> Tuple[int, int]:
        px = int(offset_x + (wx - min_x) * scale)
        py = int(offset_y + (wz - min_z) * scale)
        return px, py

    pts = [to_px(float(x), float(z)) for x, z in zip(xs, zs)]
    if len(pts) > 1:
        pygame.draw.lines(surface, (95, 110, 135), True, pts, 5)

    if pts:
        pygame.draw.circle(surface, (240, 240, 240), pts[0], 5)

    cx, cy = to_px(car_x, car_z)
    marker_color = (35, 170, 255) if providing_power else (255, 55, 65)
    pygame.draw.circle(surface, marker_color, (cx, cy), 8)
    pygame.draw.circle(surface, (255, 255, 255), (cx, cy), 8, width=2)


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
    dash_rect = pygame.Rect(cx - 290, 22, 580, 128)
    pygame.draw.rect(surface, (14, 18, 26), dash_rect, border_radius=12)
    pygame.draw.rect(surface, (55, 72, 98), dash_rect, width=2, border_radius=12)

    speed_txt = font_lg.render(f"{telemetry['speed_kmh']:5.1f} km/h", True, (245, 250, 255))
    surface.blit(speed_txt, (dash_rect.x + 18, dash_rect.y + 12))

    sub_txt = font_sm.render(
        f"LAP {int(telemetry['lap'])}/22  |  S{int(track_info['sector'])}  |  DIST {telemetry['lap_distance_m']:5.1f} m  |  COAST IN {track_info['dist_to_next_brake_m']:4.1f} m",
        True,
        (165, 185, 210),
    )
    surface.blit(sub_txt, (dash_rect.x + 18, dash_rect.y + 52))

    volt = telemetry["bus_voltage_v"]
    volt_color = (255, 75, 75) if volt <= 398.0 else (120, 235, 165)
    batt_txt = font_md.render(
        f"SoC: {telemetry['soc_pct']:4.1f}%   BUS: {volt:5.1f}V (min 392V)   PWR: {telemetry['dc_power_kw']:4.1f}/75kW",
        True,
        volt_color,
    )
    surface.blit(batt_txt, (dash_rect.x + 18, dash_rect.y + 84))

    thr = max(0.0, min(1.0, telemetry["throttle_pct"] / 100.0))
    bx = dash_rect.right - 66
    pygame.draw.rect(surface, (30, 38, 52), (bx, dash_rect.y + 22, 28, 76), border_radius=4)
    fill_h = int(76 * thr)
    if fill_h > 0:
        pygame.draw.rect(
            surface, (55, 215, 115), (bx, dash_rect.y + 22 + (76 - fill_h), 28, fill_h), border_radius=4
        )
    surface.blit(font_sm.render("THR", True, (180, 195, 215)), (bx, dash_rect.y + 102))

    wheel_surf = pygame.Surface((460, 360), pygame.SRCALPHA)
    wcx, wcy = 230, 185

    body_rect = pygame.Rect(wcx - 175, wcy - 105, 350, 210)
    pygame.draw.rect(wheel_surf, (28, 32, 40), body_rect, border_radius=46)
    pygame.draw.rect(wheel_surf, (85, 96, 115), body_rect, width=5, border_radius=46)

    pygame.draw.rect(wheel_surf, (20, 24, 30), (wcx - 85, wcy - 68, 170, 136), border_radius=18)
    pygame.draw.rect(wheel_surf, (50, 62, 80), (wcx - 85, wcy - 68, 170, 136), width=2, border_radius=18)

    # BLUE LEDs (ON when providing power)
    blue_fill = (35, 170, 255) if cues.blue_led else (22, 42, 68)
    blue_glow = (120, 215, 255) if cues.blue_led else (40, 68, 105)
    for lx in [wcx - 142, wcx + 114]:
        pygame.draw.rect(wheel_surf, blue_fill, (lx, wcy - 54, 28, 108), border_radius=7)
        pygame.draw.rect(wheel_surf, blue_glow, (lx, wcy - 54, 28, 108), width=2, border_radius=7)
    wheel_surf.blit(font_sm.render("BLUE", True, (135, 215, 255)), (wcx - 144, wcy - 76))
    wheel_surf.blit(font_sm.render("BLUE", True, (135, 215, 255)), (wcx + 112, wcy - 76))

    # RED LEDs (ON when coasting)
    red_fill = (255, 55, 65) if cues.red_led else (68, 24, 28)
    red_glow = (255, 140, 145) if cues.red_led else (110, 42, 48)
    for rx in [wcx - 72, wcx + 44]:
        pygame.draw.circle(wheel_surf, red_fill, (rx + 14, wcy - 44), 14)
        pygame.draw.circle(wheel_surf, red_glow, (rx + 14, wcy - 44), 14, width=2)
    wheel_surf.blit(font_sm.render("RED LED", True, (255, 145, 150)), (wcx - 82, wcy - 24))
    wheel_surf.blit(font_sm.render("RED LED", True, (255, 145, 150)), (wcx + 34, wcy - 24))

    # BUZZER (ON when providing power, OFF when coasting)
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

    banner_color = (35, 170, 255) if cues.mode_label == "POWER" else (255, 75, 75)
    mode_surf = font_md.render(f"MODE: {cues.mode_label}", True, banner_color)
    surface.blit(mode_surf, mode_surf.get_rect(center=(cx, cy + 195)))


def main() -> None:
    parser = argparse.ArgumentParser(description="EV Driver POV + Minimap + Power/Coast Wheel Cue Simulator")
    parser.add_argument("--track", type=str, default=None, help="Path to track.csv")
    parser.add_argument("--telemetry", type=str, default=None, help="Path to telemetry CSV (optional)")
    parser.add_argument("--speed", type=float, default=0.25, help="Initial playback speed multiplier (default: 0.25)")
    parser.add_argument("--mute", action="store_true", help="Mute synthesized buzzer audio")
    args = parser.parse_args()

    pygame.init()
    screen = pygame.display.set_mode((1240, 740))
    pygame.display.set_caption("EV Driver POV — Power/Coast Steering Wheel + Minimap")
    clock = pygame.time.Clock()

    font_lg = pygame.font.SysFont("consolas", 30, bold=True)
    font_md = pygame.font.SysFont("consolas", 18, bold=True)
    font_sm = pygame.font.SysFont("consolas", 14)

    track_df = load_track_df(args.track)
    stream = build_telemetry_stream(track_df, args.telemetry)
    audio = BuzzerAudioEngine()

    idx = 0
    step_accum = 0.0
    paused = False
    playback_speed = max(0.015625, min(8.0, float(args.speed)))
    smooth_steer_deg = 0.0
    force_mode: Optional[str] = None  # None = auto, "POWER", or "COAST"
    base_steps_per_sec = 3.0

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
        frame["lap_distance_m"] = lerp(float(f0["lap_distance_m"]), float(f1["lap_distance_m"]), alpha)

        track_info = dict(t0)
        track_info["pos_x_m"] = lerp(float(t0["pos_x_m"]), float(t1["pos_x_m"]), alpha)
        track_info["pos_z_m"] = lerp(float(t0["pos_z_m"]), float(t1["pos_z_m"]), alpha)
        track_info["curvature_inv_m"] = lerp(float(t0["curvature_inv_m"]), float(t1["curvature_inv_m"]), alpha)

        cues = evaluate_wheel_cues(frame, track_info, force_mode=force_mode)
        if cues.mode_label == "POWER":
            frame["throttle_pct"] = max(float(frame["throttle_pct"]), 65.0)
            frame["dc_power_kw"] = max(float(frame["dc_power_kw"]), 25.0)
        else:
            frame["throttle_pct"] = 0.0
            frame["dc_power_kw"] = 0.0

        audio.update(cues.buzzer_on, cues.buzzer_freq_hz, mute=args.mute)

        target_steer_deg = max(-35.0, min(35.0, float(track_info.get("curvature_inv_m", 0.0)) * 900.0))
        max_turn_rate_deg_per_sec = max(12.0, 95.0 * playback_speed)
        delta_steer = target_steer_deg - smooth_steer_deg
        max_step = max_turn_rate_deg_per_sec * dt
        if abs(delta_steer) <= max_step:
            smooth_steer_deg = target_steer_deg
        else:
            smooth_steer_deg += math.copysign(max_step, delta_steer)

        screen.fill((12, 15, 22))
        horizon_y = 260
        pygame.draw.rect(screen, (20, 28, 44), (0, 0, 1240, horizon_y))
        pygame.draw.line(screen, (70, 90, 120), (0, horizon_y), (1240, horizon_y), 2)

        road_poly = [(455, horizon_y), (785, horizon_y), (1180, 740), (60, 740)]
        pygame.draw.polygon(screen, (34, 38, 46), road_poly)
        pygame.draw.line(screen, (220, 220, 220), (455, horizon_y), (60, 740), 4)
        pygame.draw.line(screen, (220, 220, 220), (785, horizon_y), (1180, 740), 4)
        pygame.draw.line(screen, (245, 195, 55), (620, horizon_y), (620, 740), 3)

        minimap_rect = pygame.Rect(910, 22, 308, 250)
        draw_minimap(
            screen,
            minimap_rect,
            track_df,
            car_x=track_info["pos_x_m"],
            car_z=track_info["pos_z_m"],
            providing_power=(cues.mode_label == "POWER"),
            font=font_sm,
        )

        draw_steering_wheel_and_dashboard(
            screen,
            cx=620,
            cy=475,
            telemetry=frame,
            track_info=track_info,
            cues=cues,
            steer_angle_deg=smooth_steer_deg,
            font_lg=font_lg,
            font_md=font_md,
            font_sm=font_sm,
        )

        ctrl_rect = pygame.Rect(20, 540, 365, 180)
        pygame.draw.rect(surface=screen, color=(16, 20, 28), rect=ctrl_rect, border_radius=10)
        pygame.draw.rect(surface=screen, color=(55, 70, 95), rect=ctrl_rect, width=2, border_radius=10)
        override_str = force_mode if force_mode else "AUTO"
        controls_lines = [
            f"SPEED: {playback_speed:.4g}x | MODE: {cues.mode_label} ({override_str})",
            f"FRAME: {idx}/{len(stream)}   [SPACE] Pause",
            "[[ / ]] Slower / Faster",
            "[P] Force POWER (Blue + Buzzer)",
            "[O] Force COAST (Red, No Buzzer)",
            "[C] Return to AUTO",
        ]
        for i, line in enumerate(controls_lines):
            col = (210, 225, 245) if i == 0 else (155, 172, 195)
            screen.blit(font_sm.render(line, True, col), (ctrl_rect.x + 12, ctrl_rect.y + 10 + i * 27))

        pygame.display.flip()


if __name__ == "__main__":
    main()