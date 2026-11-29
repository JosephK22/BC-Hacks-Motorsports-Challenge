# strategy/ - how the pieces fit together

This folder is the **lift-and-coast strategy** plus the tools that tune it. Everything here is plain
Python (standard library only - no pandas/numpy needed), and every path is relative to the file
itself, so it works wherever the repo is cloned.

| File | What it is |
| --- | --- |
| `team_submission.py` | The strategy. `step(telemetry, track)` returns `{"lift_cue": 0 or 1}`. |
| `team_submission_tuned.py` | The same strategy with the best settings the optimizer found. **This is the file we submit.** Created by the optimizer. |
| `best_params.json` | The best settings found so far (the optimizer resumes from it). |
| `mc_optimize.py` | Monte Carlo optimizer (terminal only). `--forever` searches until Ctrl+C and resumes from `best_params.json`. |
| `run_optimizer.bat` | Windows double-click launcher for `mc_optimize.py --forever`. |
| `fastsim.py` | Fast copy of the organizers' simulator and scoring (`python fastsim.py` prints the score). |
| `official_test.py` | The organizers' `test.py` (renamed). Needs pandas/numpy. |
| `strategy_bridge.py` | `LiveStrategy`: lets the streamer and the visuals call the strategy. |
| `run_visuals.py` | Runs the wheel visualiser (`../visuals12.py`) with its POWER / COAST cue taken from the tuned strategy. Needs pygame. |
| `hid_data/` | Three single-lap test files (nominal, low-SoC sag, noisy) for demos. |

The data (`track.csv`, `BC_Hacks_*.csv`) stays in the repo root, one folder up.

## Run things (from this folder)

```
python mc_optimize.py --forever                     # search until Ctrl+C (or double-click run_optimizer.bat)
python mc_optimize.py --samples 200 --refine 150    # one fixed-size search, then stop
python fastsim.py --strategy team_submission_tuned.py     # score a strategy file
python official_test.py --strategy team_submission_tuned.py --data-dir ..    # organizers' scorer (needs pandas)
```

## Try the strategy on a CSV (no hardware)

```
python strategy_bridge.py ../BC_Hacks_unmanaged_energy.csv
python strategy_bridge.py hid_data/hid_test_2_low_soc_sag.csv --realtime
python strategy_bridge.py hid_data/hid_test_2_low_soc_sag.csv --realtime --serial COM3 --baud 115200
```

It feeds the rows to the strategy in order and prints the cue for every row, then a summary (rows,
lift windows, % of rows lifted). With `--serial` it also writes `"<cue>\n"` to the port for every
row (needs `pip install pyserial`; pyserial is only imported when `--serial` is used).

## Using the strategy in your code

```python
from strategy_bridge import LiveStrategy

live = LiveStrategy()      # loads team_submission_tuned.py if it exists, else team_submission.py
cue = live.cue(row)        # row = one CSV row as a dict (e.g. df.iloc[i].to_dict()) -> 0 or 1
live.reset()               # forget everything - call when the playback starts over
```

Rules: call `cue()` **once per row, in order** (the strategy remembers the previous rows), and call
`reset()` when you restart from the first row. A missing or blank column never crashes it; it just
uses a sensible default.

### streamer.py (ESP32)

Put the strategy folder on the import path and send the cue with every row:

```python
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "strategy"))
from strategy_bridge import LiveStrategy
live = LiveStrategy()

...
for index, row in df.iterrows():
    cue = live.cue(row.to_dict())
    payload = f"{int(row['lap'])},{row['lap_distance_m']},{row['cum_energy_kwh']},{row['soc_pct']},{cue}\n"
```

The firmware must accept the extra 5th field (or you can send only `f"{cue}\n"`) - agree the format
with whoever owns the ESP32 code.

### visuals12.py (steering-wheel simulator)

Already wired up: `python run_visuals.py` runs `visuals12.py` with the strategy's cue, without
changing the visualiser file. It works out the cue for every row once, in order, before playback (so
the result does not depend on the frame rate), and in AUTO mode the wheel shows COAST when the cue is
1. `[P]` / `[O]` force POWER / COAST and `[C]` hands control back to the strategy.

## Rules to remember

- The judges require the live demo to run the **same `step()` as the submitted file**. Do not write
  a separate lift rule in the visualiser or the firmware - always take the cue from `LiveStrategy`.
- If you re-tune, resubmit `team_submission_tuned.py` and restart the demo so both use the new file.
- The strategy never cues while braking or inside a braking zone (checked on every dataset).
- Playback that starts mid-stint (the single-lap HID files, e.g. lap 21) works: the strategy
  assumes a full pack at lap 1 to estimate how much energy has been used per lap.
- `results_log.csv`, `__pycache__/` and `eval_plots/` are ignored by git (`.gitignore`);
  `best_params.json` and `team_submission_tuned.py` are meant to be committed.
