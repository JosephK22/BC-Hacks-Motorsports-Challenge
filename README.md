# BC Hacks FSAE EV - Lift-and-Coast

How it works: the **algorithm** decides coast or go every 0.1 s -> the judges' **test.py**
simulates the 22 laps with those decisions -> it is **scored** (/85) -> **visualskinky.py**
replays the simulated laps with the score on screen.

| File | What it is |
| --- | --- |
| `team_submission.py` | The algorithm. `step(telemetry, track)` -> `{"lift_cue": 0/1}`. All behaviour comes from `PARAMS`, which `optimize.py` updates automatically. The plain default algorithm is in `params/default.json`. |
| `optimize.py` | Overnight optimizer (Optuna). Finds better `PARAMS`, writes the best into `team_submission.py`, refreshes the simulated laps. |
| `simulate.py` | Runs the algorithm through test.py's simulator, prints the score, saves laps + scores to `sim_laps/`. |
| `visualskinky.py` | Cockpit visualiser: replays `sim_laps/` with score panel, coast zones on the minimap, low-battery warning. |
| `test.py` | The organisers' judging harness, unmodified. |
| `tune.py` | Older simple search (random + tweaks); `optimize.py` replaces it. |
| `data/` | `track.csv`, the 5 public datasets, and the 3 HID test laps in `data/hid/`. |
| `params/` | `default.json`, `best.json` (current best), `history.jsonl` (every adopted improvement). |

## Everyday use

```
python visualskinky.py          # watch the current algorithm (re-simulates first if PARAMS changed)
python simulate.py              # just print the score and refresh sim_laps/
python test.py --strategy team_submission.py --data-dir data   # exactly what the judges run
```

Visualiser keys: **1-5 / Tab** dataset, **<- / ->** previous / next lap, **Space** pause,
**[ / ]** slower / faster (1x = real time), **P / O** force POWER / COAST, **C** back to the strategy,
**Esc** quit.

## Overnight optimization

```
python optimize.py --hours 8
```

* Uses all but 2 CPU cores and keeps the PC awake while running.
* Every try is scored on the 5 public datasets **and** 9 Monte Carlo stress variants (weaker battery,
  sensor noise) that stand in for the judges' hidden test.
* Each new best that passes every safety gate is written straight into `PARAMS` in
  `team_submission.py` (and `params/best.json`, `params/history.jsonl`).
* Stop any time with **Ctrl+C** or by creating a file named `STOP` in this folder. Run the same command
  again to resume - every try is saved in `optuna/journal.log`. `--fresh` starts a new search.
* When it stops it re-runs `simulate.py`, so the visualiser shows the new best straight away.

Try values by hand without editing any file:

```
python simulate.py --set lift_start_m=60 budget_gain_m=8 --save-params params/try1.json
python simulate.py --params params/try1.json
```
