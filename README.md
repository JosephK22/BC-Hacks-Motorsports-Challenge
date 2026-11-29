# BC-Hacks-Motorsports-Challenge

Lift-and-coast energy strategy for an FSAE electric race car: the strategy tells the driver when to
lift off the throttle and coast so the pack lasts the full 22-lap stint without hitting the voltage
cutoff, while losing as little lap time as possible.

## Layout

| Path | What it is |
| --- | --- |
| `track.csv`, `BC_Hacks_*.csv` | Track map and the 5 public drive logs. |
| `strategy/` | The strategy, the Monte Carlo optimizer that tunes it, and the scorers. **Start with `strategy/START_HERE.txt`.** |
| `strategy/team_submission_tuned.py` | **The file we submit.** Rewritten by the optimizer whenever it finds a better strategy. |
| `visuals12.py` | Steering-wheel visualiser (pygame). Run it with the strategy's cues through `strategy/run_visuals.py`. |
| `streamer.py` | Streams a drive log to the ESP32 wheel over serial. |

## Run it

All commands are run from the `strategy/` folder. The optimizer and scorer use only the standard
library; the visualiser needs `pygame`, the official scorer needs `pandas`/`numpy`, and serial output
needs `pyserial`.

```
python mc_optimize.py --forever                             # Monte Carlo search until Ctrl+C (or run_optimizer.bat)
python fastsim.py --strategy team_submission_tuned.py      # score the tuned strategy
python official_test.py --strategy team_submission_tuned.py --data-dir ..   # organizers' scorer
python run_visuals.py                                       # wheel visualiser driven by the strategy
python strategy_bridge.py ../BC_Hacks_unmanaged_energy.csv  # print the cue for every row of a log
```

See `strategy/INTEGRATION.md` for how the pieces fit together and how to call the strategy from the
streamer or the firmware.
