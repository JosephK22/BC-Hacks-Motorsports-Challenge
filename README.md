# BC-Hacks-Motorsports-Challenge

Lift-and-coast energy strategy for an FSAE electric race car: the strategy tells the driver when to
lift off the throttle and coast so the pack lasts the full 22-lap stint without hitting the voltage
cutoff, while losing as little lap time as possible. The cue is shown on a steering wheel - on screen
and on a real ESP32 wheel - and the strategy is tuned by a Monte Carlo optimizer.

## Run the demo

```
python main.py
```

One command runs everything together:

1. loads the tuned strategy (`strategy/team_submission_tuned.py`),
2. plays a race log on the steering-wheel visualiser (`visuals12.py`) with the strategy's cues,
3. mirrors the wheel to the ESP32 over USB serial, in step with the screen:

| Mode | Blue LED | Red LED | Buzzer |
| --- | --- | --- | --- |
| POWER | on | off | on (1050 Hz) |
| COAST | off | on | off |

The ESP32 is found automatically; if none is plugged in, the demo runs on screen only.

| Option | |
| --- | --- |
| `--port COM3` | use this serial port for the ESP32 |
| `--no-serial` | screen only |
| `--telemetry BC_Hacks_time_optimized.csv` | play a different race log |
| `--speed 1` | starting playback speed (default 0.25) |
| `--mute` | no buzzer sound from the laptop |

Keys in the window: **P** force POWER, **O** force COAST, **C** back to the strategy, **Space** pause,
**[ / ]** slower / faster, **Esc** quit.

```
python main.py optimize      # Monte Carlo optimizer: improves the strategy until Ctrl+C
python main.py score         # the strategy's score on every test
```

## ESP32

`firmware/wheel_receiver/wheel_receiver.ino` is a reference sketch: set the LED and buzzer pins at
the top to your wiring and flash it. It reads one line per update at 115200 baud:

```
lap,lap_distance_m,cum_energy_kwh,soc_pct,blue_led,red_led,buzzer_on,buzzer_freq_hz
3,412.5,0.861,88.2,0,1,0,1050
```

The first four fields are the same as `streamer.py` sends. The laptop repeats the current state
every 0.5 s, and the sketch turns everything off if it hears nothing for 2 s.

## Layout

| Path | What it is |
| --- | --- |
| `main.py` | **The demo** (visualiser + ESP32), plus `optimize` and `score`. |
| `visuals12.py` | Steering-wheel visualiser (pygame). |
| `streamer.py` | Original telemetry streamer to the ESP32; `main.py` reuses its serial settings. |
| `firmware/` | Reference ESP32 sketch for the wheel. |
| `strategy/` | The strategy, the Monte Carlo optimizer, and the scorers. See `strategy/START_HERE.txt`. |
| `strategy/team_submission_tuned.py` | **The file we submit.** Rewritten by the optimizer whenever it finds a better strategy. |
| `track.csv`, `BC_Hacks_*.csv` | Track map and the 5 public drive logs. |

Needs Python 3 with `pygame`, `numpy`, `pandas` (visualiser) and `pyserial` (ESP32). The optimizer
and scorer use only the standard library. See `strategy/INTEGRATION.md` for how the pieces fit
together.
