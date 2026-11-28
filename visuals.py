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
    blue_led: bool = False        # Lift-and-coast / optimal coasting cue
    blue_intensity: float = 0.0   # 0.0 to 1.0
    red_led: bool = False         # High power / low SoC / near 392V / braking alert
    red_intensity: float = 0.0    # 0.0 to 1.0
    buzzer_on: bool = False       # Audible / visual buzzer active
    buzzer_freq_hz: int = 1150    # Pitch in Hz for synth audio
    mode_label: str = "PUSH"


def generate_fallback_track(num_points: int = 500, lap_length_m: float = 993.85) -> pd.DataFrame:
    """Generates a closed-loop FS UK style circuit (993.85 m) if track.csv is not present."""
    t = np.linspace(0.0, 2.0 * np.pi, num_points, endpoint=False)
    # Closed smooth multi-corner loop scaled roughly to ~993.85 m perimeter
    x = 135.0 * np.cos(t) + 38.0 * np.cos(2.0 * t - 0.5) - 18.0 * np.sin(3.0 * t)
    z = 95.0 * np.sin(t) + 28.0 * np.sin(2.0 * t + 0.3) + 14.0 * np.cos(3.0 * t)

    dx = np.gradient(x)
    dz = np.gradient(z)
    seg_len = np.hypot(dx, dz)
    cum_dist = np.concatenate([[0.0], np.cumsum(seg_len[:-1])])
    total_raw = max(cum_dist[-1] + seg_len[-1], 1e-6)
    lap_distance_m = cum_dist * (lap_length_m / total_raw)

    # Approximate curvature
    ddx = np.gradient(dx)
    ddz = np.gradient(dz)
    denom = np.power(np.hypot(dx, dz), 3) + 1e-6
    curv = np.abs(dx * ddz - dz * ddx) / denom
    curv_norm = curv / (np.max(curv) + 1e-9)

    # Mark high-curvature entries as braking zones
    braking_zone = ((curv_norm > 0.42) & (np.gradient(curv_norm) > -0.02)).astype(int)
    sector = np.where(lap_distance_m < lap_length_m / 3.0, 1,
                      np.where(lap_distance_m < 2.0 * lap_length_m / 3.0, 2, 3))
    grade_pct = 2.2 * np.sin(t * 2.0) - 1.1 * np.cos(t)
    ref_speed_kmh = np.clip(158.0 - 82.0 * curv_norm, 55.0, 165.0)

    # Distance to next braking zone along lap
    dist_to_next_brake = np.full(num_points, 120.0)
    brake_dists = lap_distance_m[braking_zone == 1]
    if len(brake_dists) > 0:
        for i, d in enumerate(lap_distance_m):
            ahead = brake_dists[brake_dists >= d]
            if len(ahead) > 0:
                dist_to_next_brake[i] = ahead[0] - d
            else:
                dist_to_next_brake[i] = (lap_length_m - d) + brake_dists[0]

    return pd.DataFrame({
        "lap_distance_m": lap_distance_m,
        "pos_x_m": x,
        "pos_z_m": z,
        "sector": sector,
        "grade_pct": grade_pct,
        "curvature_inv_m": curv,
        "ref_speed_kmh": ref_speed_kmh,
        "braking_zone": braking_zone,
        "dist_to_next_brake_m": dist_to_next_brake,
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
        "braking_zone": int(row.get("braking_zone", 0)),
        "dist_to_next_brake_m": float(row.get("dist_to_next_brake_m", 80.0)),
    }


def evaluate_wheel_cues(
    telemetry: Dict[str, float],
    track_info: Dict[str, float],
    manual_lift_override: Optional[bool] = None,
    manual_blue_led: Optional[bool] = None,
    manual_red_led: Optional[bool] = None,
    manual_buzzer: Optional[bool] = None,
) -> WheelCueState:
    """
    Computes steering-wheel Blue LED (lift-and-coast), Red LED (warning/limit),
    and Buzzer state from telemetry + track context, with optional manual/data overrides.
    """
    dist_brake = float(track_info.get("dist_to_next_brake_m", 999.0))
    braking = int(track_info.get("braking_zone", 0)) == 1
    brake_pct = float(telemetry.get("brake_pct", 0.0))
    speed_kmh = float(telemetry.get("speed_kmh", 0.0))
    soc_pct = float(telemetry.get("soc_pct", 50.0))
    volt_v = float(telemetry.get("bus_voltage_v", 504.0))
    power_kw = float(telemetry.get("dc_power_kw", 0.0))

    # Lift-and-coast window: 15m - 75m prior to braking zone when not actively braking
    auto_lift = (not braking) and (brake_pct < 2.0) and (15.0 <= dist_brake <= 75.0) and (speed_kmh > 75.0)
    lift_active = auto_lift if manual_lift_override is None else manual_lift_override

    # Critical / warning conditions for Red LED & Buzzer
    near_voltage_floor = volt_v <= 398.0
    low_soc = soc_pct <= 5.0
    high_power = power_kw >= 68.0
    hard_braking = braking or brake_pct > 15.0

    blue_led = lift_active if manual_blue_led is None else manual_blue_led
    red_led = (near_voltage_floor or low_soc or high_power or hard_braking) if manual_red_led is None else manual_red_led

    # Buzzer triggers cleanly on lift-cue transition/window or urgent low-voltage/SoC
    auto_buzzer = lift_active or near_voltage_floor or (soc_pct <= 3.0)
    buzzer_on = auto_buzzer if manual_buzzer is None else manual_buzzer

    if near_voltage_floor or soc_pct <= 3.0:
        freq = 1780
        label = "CRITICAL ENERGY"
    elif lift_active:
        freq = 1050
        label = "LIFT & COAST"
    elif hard_braking:
        freq = 720
        label = "BRAKING"
    else:
        freq = 900
        label = "POWER / PUSH"

    return WheelCueState(
        blue_led=bool(blue_led),
        blue_intensity=1.0 if blue_led else 0.0,
        red_led=bool(red_led),
        red_intensity=1.0 if red_led else 0.0,
        buzzer_on=bool(buzzer_on),
        buzzer_freq_hz=freq,
        mode_label=label,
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
            # Crisp square-ish pulse wave with smooth envelope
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
    """Loads a telemetry CSV if supplied, otherwise synthesizes a 22-lap stint along the track."""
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
                "brake_pct": float(r.get("brake_pct", 0.0)),
                "bus_voltage_v": float(r.get("bus_voltage_v", 495.0)),
                "soc_pct": float(r.get("soc_pct", 55.0)),
                "dc_power_kw": float(r.get("dc_power_kw", 42.0)),
                "_track": t_info,
            })
        if records:
            return records

    # Realistic 22-lap synthetic stint along the 993.85 m track
    dt = 0.1
    stream: List[Dict[str, float]] = []
    lap = 1
    lap_dist = 0.0
    total_dist = 0.0
    time_s = 0.0
    soc = 88.0
    energy_kwh = 0.0
    pack_kwh = 5.04

    while lap <= 22:
        t_info = sample_track_at_distance(track_df, lap_dist, lap_length_m)
        dist_brake = t_info["dist_to_next_brake_m"]
        braking = t_info["braking_zone"] == 1
        ref_spd = t_info["ref_speed_kmh"]

        # Smooth stint progression from 88% down toward ~6% SoC
        stint_progress = total_dist / (22.0 * lap_length_m)
        target_soc = 88.0 - 81.5 * stint_progress

        if braking:
            throttle = 0.0
            brake = min(100.0, max(35.0, (130.0 - ref_spd) * 1.1))
            speed = max(52.0, ref_spd - 8.0)
            power_kw = 0.0
        elif 15.0 <= dist_brake <= 75.0:
            throttle = 0.0
            brake = 0.0
            speed = max(65.0, ref_spd * 0.92 - 0.15 * (75.0 - dist_brake))
            power_kw = 0.0
        else:
            throttle = 85.0 if speed < ref_spd else 45.0
            brake = 0.0
            speed = min(162.0, ref_spd + 6.0 * math.sin(time_s * 0.7))
            power_kw = min(74.0, max(12.0, (throttle / 100.0) * 62.0 + 4.0 * math.sin(time_s * 1.3)))

        energy_kwh += power_kw * (dt / 3600.0)
        soc = max(2.0, min(100.0, target_soc + 0.6 * math.sin(lap * 0.5) - (energy_kwh / pack_kwh) * 12.0))
        voltage_v = 392.0 + (soc / 100.0) * (588.0 - 392.0) - power_kw * 0.14

        stream.append({
            "time_s": round(time_s, 2),
            "lap": lap,
            "lap_distance_m": lap_dist,
            "speed_kmh": float(speed),
            "throttle_pct": float(throttle),
            "brake_pct": float(brake),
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


def draw_minimap(
    surface: pygame.Surface,
    rect: pygame.Rect,
    track_df: pd.DataFrame,
    car_x: float,
    car_z: float,
    lift_active: bool,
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

    # Highlight braking zone segments in red-orange
    brakes = track_df["braking_zone"].values
    for i in range(len(pts)):
        if brakes[i] == 1:
            pygame.draw.circle(surface, (235, 90, 55), pts[i], 3)

    # Start/finish line marker
    if pts:
        pygame.draw.circle(surface, (240, 240, 240), pts[0], 5)

    # Moving car marker
    cx, cy = to_px(car_x, car_z)
    marker_color = (45, 175, 255) if lift_active else (255, 215, 50)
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
    # 1. Dashboard cluster above/behind the wheel
    dash_rect = pygame.Rect(cx - 290, 22, 580, 128)
    pygame.draw.rect(surface, (14, 18, 26), dash_rect, border_radius=12)
    pygame.draw.rect(surface, (55, 72, 98), dash_rect, width=2, border_radius=12)

    speed_txt = font_lg.render(f"{telemetry['speed_kmh']:5.1f} km/h", True, (245, 250, 255))
    surface.blit(speed_txt, (dash_rect.x + 18, dash_rect.y + 12))

    sub_txt = font_sm.render(
        f"LAP {int(telemetry['lap'])}/22  |  S{int(track_info['sector'])}  |  DIST {telemetry['lap_distance_m']:5.1f} m  |  NEXT BRAKE {track_info['dist_to_next_brake_m']:4.1f} m",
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

    # Throttle & Brake vertical bars on dashboard right
    thr = max(0.0, min(1.0, telemetry["throttle_pct"] / 100.0))
    brk = max(0.0, min(1.0, telemetry["brake_pct"] / 100.0))
    for label, val, col, bx in [("THR", thr, (55, 215, 115), dash_rect.right - 88),
                                ("BRK", brk, (235, 65, 65), dash_rect.right - 44)]:
        pygame.draw.rect(surface, (30, 38, 52), (bx, dash_rect.y + 22, 24, 76), border_radius=4)
        fill_h = int(76 * val)
        if fill_h > 0:
            pygame.draw.rect(
                surface, col, (bx, dash_rect.y + 22 + (76 - fill_h), 24, fill_h), border_radius=4
            )
        surface.blit(font_sm.render(label, True, (180, 195, 215)), (bx - 2, dash_rect.y + 102))

    # 2. Rotating FSAE/F1 Steering Wheel
    wheel_surf = pygame.Surface((460, 360), pygame.SRCALPHA)
    wcx, wcy = 230, 185

    # Outer butterfly/rounded-rect wheel body
    body_rect = pygame.Rect(wcx - 175, wcy - 105, 350, 210)
    pygame.draw.rect(wheel_surf, (28, 32, 40), body_rect, border_radius=46)
    pygame.draw.rect(wheel_surf, (85, 96, 115), body_rect, width=5, border_radius=46)

    # Center hub & grips
    pygame.draw.rect(wheel_surf, (20, 24, 30), (wcx - 85, wcy - 68, 170, 136), border_radius=18)
    pygame.draw.rect(wheel_surf, (50, 62, 80), (wcx - 85, wcy - 68, 170, 136), width=2, border_radius=18)

    # BLUE LEDs (Left & Right lift-and-coast light bars on steering wheel)
    blue_fill = (35, 170, 255) if cues.blue_led else (22, 42, 68)
    blue_glow = (120, 215, 255) if cues.blue_led else (40, 68, 105)
    for lx in [wcx - 142, wcx + 114]:
        pygame.draw.rect(wheel_surf, blue_fill, (lx, wcy - 54, 28, 108), border_radius=7)
        pygame.draw.rect(wheel_surf, blue_glow, (lx, wcy - 54, 28, 108), width=2, border_radius=7)
    wheel_surf.blit(font_sm.render("BLUE", True, (135, 215, 255)), (wcx - 144, wcy - 76))
    wheel_surf.blit(font_sm.render("BLUE", True, (135, 215, 255)), (wcx + 112, wcy - 76))

    # RED LEDs (Top-left & Top-right alert LEDs on steering wheel)
    red_fill = (255, 55, 65) if cues.red_led else (68, 24, 28)
    red_glow = (255, 140, 145) if cues.red_led else (110, 42, 48)
    for rx in [wcx - 72, wcx + 44]:
        pygame.draw.circle(wheel_surf, red_fill, (rx + 14, wcy - 44), 14)
        pygame.draw.circle(wheel_surf, red_glow, (rx + 14, wcy - 44), 14, width=2)
    wheel_surf.blit(font_sm.render("RED LED", True, (255, 145, 150)), (wcx - 82, wcy - 24))
    wheel_surf.blit(font_sm.render("RED LED", True, (255, 145, 150)), (wcx + 34, wcy - 24))

    # BUZZER module integrated on center-bottom of steering wheel
    buz_bg = (255, 195, 40) if cues.buzzer_on else (38, 42, 52)
    buz_txt_col = (15, 18, 24) if cues.buzzer_on else (165, 175, 190)
    buz_rect = pygame.Rect(wcx - 64, wcy + 12, 128, 42)
    pygame.draw.rect(wheel_surf, buz_bg, buz_rect, border_radius=8)
    pygame.draw.rect(wheel_surf, (255, 220, 110) if cues.buzzer_on else (75, 85, 105), buz_rect, width=2, border_radius=8)
    buz_label = f"BUZZER {'ON' if cues.buzzer_on else 'OFF'}"
    buz_render = font_sm.render(buz_label, True, buz_txt_col)
    wheel_surf.blit(buz_render, buz_render.get_rect(center=buz_rect.center))

    rotated = pygame.transform.rotozoom(wheel_surf, -steer_angle_deg, 1.0)
    surface.blit(rotated, rotated.get_rect(center=(cx, cy)))

    # Cue status banner just below the wheel
    banner_color = (35, 170, 255) if cues.blue_led else ((255, 75, 75) if cues.red_led else (110, 215, 145))
    mode_surf = font_md.render(f"CUE STATE: {cues.mode_label}", True, banner_color)
    surface.blit(mode_surf, mode_surf.get_rect(center=(cx, cy + 195)))


def main() -> None:
    parser = argparse.ArgumentParser(description="EV FSAE/F1 Driver POV + Minimap + Steering Wheel Cue Simulator")
    parser.add_argument("--track", type=str, default=None, help="Path to track.csv")
    parser.add_argument("--telemetry", type=str, default=None, help="Path to telemetry CSV (optional)")
    parser.add_argument("--mute", action="store_true", help="Mute synthesized buzzer audio")
    args = parser.parse_args()

    pygame.init()
    screen = pygame.display.set_mode((1240, 740))
    pygame.display.set_caption("EV Driver POV — Lift & Coast Steering Wheel + Minimap")
    clock = pygame.time.Clock()

    font_lg = pygame.font.SysFont("consolas", 30, bold=True)
    font_md = pygame.font.SysFont("consolas", 18, bold=True)
    font_sm = pygame.font.SysFont("consolas", 14)

    track_df = load_track_df(args.track)
    stream = build_telemetry_stream(track_df, args.telemetry)
    audio = BuzzerAudioEngine()

    idx = 0
    paused = False
    playback_speed = 1.0

    # Manual / external data override states so you can test any LED/buzzer/telemetry condition on demand
    manual_lift: Optional[bool] = None
    manual_blue: Optional[bool] = None
    manual_red: Optional[bool] = None
    manual_buzzer: Optional[bool] = None
    injected_volt_override: Optional[float] = None
    injected_soc_override: Optional[float] = None

    while True:
        dt = clock.tick(60) / 1000.0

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
                    playback_speed = max(0.25, playback_speed * 0.5)
                elif event.key == pygame.K_RIGHTBRACKET:
                    playback_speed = min(8.0, playback_speed * 2.0)
                elif event.key == pygame.K_b:
                    manual_blue = None if manual_blue is not None else True
                elif event.key == pygame.K_r:
                    manual_red = None if manual_red is not None else True
                elif event.key == pygame.K_z:
                    manual_buzzer = None if manual_buzzer is not None else True
                elif event.key == pygame.K_l:
                    manual_lift = None if manual_lift is not None else True
                elif event.key == pygame.K_v:
                    # Toggle low-voltage sag near 392V cutoff
                    injected_volt_override = None if injected_volt_override is not None else 393.5
                elif event.key == pygame.K_s:
                    # Toggle critical low SoC (2.8%)
                    injected_soc_override = None if injected_soc_override is not None else 2.8
                elif event.key == pygame.K_c:
                    # Clear all overrides
                    manual_lift = manual_blue = manual_red = manual_buzzer = None
                    injected_volt_override = injected_soc_override = None

        if not paused and len(stream) > 0:
            # Advance ~10 Hz telemetry steps scaled by playback_speed
            idx = (idx + max(1, int(round(playback_speed * 0.16 * 60 * dt)))) % len(stream)

        frame = dict(stream[idx])
        track_info = dict(frame.pop("_track"))
        if injected_volt_override is not None:
            frame["bus_voltage_v"] = injected_volt_override
        if injected_soc_override is not None:
            frame["soc_pct"] = injected_soc_override

        cues = evaluate_wheel_cues(
            frame,
            track_info,
            manual_lift_override=manual_lift,
            manual_blue_led=manual_blue,
            manual_red_led=manual_red,
            manual_buzzer=manual_buzzer,
        )
        audio.update(cues.buzzer_on, cues.buzzer_freq_hz, mute=args.mute)

        # Subtle steering angle derived from curvature
        steer_deg = max(-35.0, min(35.0, float(track_info.get("curvature_inv_m", 0.0)) * 900.0))

        # Background POV (horizon, road/track ahead, and side barriers)
        screen.fill((12, 15, 22))
        horizon_y = 260
        pygame.draw.rect(screen, (20, 28, 44), (0, 0, 1240, horizon_y))
        pygame.draw.line(screen, (70, 90, 120), (0, horizon_y), (1240, horizon_y), 2)

        # Perspective track lane lines ahead of driver POV
        road_poly = [(455, horizon_y), (785, horizon_y), (1180, 740), (60, 740)]
        pygame.draw.polygon(screen, (34, 38, 46), road_poly)
        pygame.draw.line(screen, (220, 220, 220), (455, horizon_y), (60, 740), 4)
        pygame.draw.line(screen, (220, 220, 220), (785, horizon_y), (1180, 740), 4)
        pygame.draw.line(screen, (245, 195, 55), (620, horizon_y), (620, 740), 3)

        # Minimap in top-right corner
        minimap_rect = pygame.Rect(910, 22, 308, 250)
        draw_minimap(
            screen,
            minimap_rect,
            track_df,
            car_x=track_info["pos_x_m"],
            car_z=track_info["pos_z_m"],
            lift_active=cues.blue_led,
            font=font_sm,
        )

        # Steering wheel + dashboard centered in driver POV
        draw_steering_wheel_and_dashboard(
            screen,
            cx=620,
            cy=475,
            telemetry=frame,
            track_info=track_info,
            cues=cues,
            steer_angle_deg=steer_deg,
            font_lg=font_lg,
            font_md=font_md,
            font_sm=font_sm,
        )

        # Controls & data injection panel (bottom-left)
        ctrl_rect = pygame.Rect(20, 545, 340, 175)
        pygame.draw.rect(screen, (16, 20, 28), ctrl_rect, border_radius=10)
        pygame.draw.rect(screen, (55, 70, 95), ctrl_rect, width=2, border_radius=10)
        controls_lines = [
            f"CONTROLS (Speed: {playback_speed:.2f}x | {'PAUSED' if paused else 'PLAY'})",
            "[SPACE] Pause/Resume   [[ / ]] Speed",
            "[L] Toggle Lift Cue   [Z] Toggle Buzzer",
            "[B] Toggle Blue LED   [R] Toggle Red LED",
            "[V] Inject 393.5V Sag  [S] Inject 2.8% SoC",
            "[C] Clear All Overrides",
        ]
        for i, line in enumerate(controls_lines):
            col = (210, 225, 245) if i == 0 else (155, 172, 195)
            screen.blit(font_sm.render(line, True, col), (ctrl_rect.x + 12, ctrl_rect.y + 10 + i * 25))

        pygame.display.flip()


if __name__ == "__main__":
    main()