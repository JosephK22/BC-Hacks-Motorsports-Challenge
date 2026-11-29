"""
Overnight optimizer: searches for better PARAMS with Optuna, scoring every try with the
official test.py simulator, and automatically makes the best verified result the default.

    python optimize.py                 # run until Ctrl+C (or create a file called STOP)
    python optimize.py --hours 8       # run for 8 hours, then finish up
    python optimize.py --fresh         # forget earlier runs and start a new search

Safe to stop at any time: every try is saved to optuna/journal.log, and running the same
command again resumes where it left off.

How a try is scored
  public  - the 5 public datasets, weighted exactly as test.py weights them (/85)
  stress  - 9 Monte Carlo variants standing in for the judges' hidden test: every dataset with
            a weaker battery (+25 % resistance), the two low-SoC drivers with +30 %, and two
            datasets with random sensor noise (fixed seeds, so every try sees the same variants)
  objective = 0.5 * public + 0.5 * stress  (a try that only wins the public files loses)

When a try beats the best so far and passes every safety gate on the public datasets, it is
written straight into PARAMS in team_submission.py (and params/best.json). When the run ends,
simulate.py re-runs so sim_laps/ and the visualiser show the new best.
"""

import argparse
import ctypes
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
import warnings
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import numpy as np  # noqa: E402
import optuna  # noqa: E402
from optuna.storages import JournalStorage  # noqa: E402
from optuna.storages.journal import JournalFileBackend, JournalFileOpenLock  # noqa: E402

import test as official  # noqa: E402
import team_submission as strategy  # noqa: E402

DATA = os.path.join(ROOT, "data")
SUBMISSION = os.path.join(ROOT, "team_submission.py")
OPT_DIR = os.path.join(ROOT, "optuna")
STOP_FILE = os.path.join(ROOT, "STOP")

# Search space: name -> (low, high) for numbers, or a list of choices.
SPACE = {
    "lift_start_m": (15.0, 85.0),
    "lift_end_m": (0.0, 25.0),
    "tight_corner_m": (0.0, 40.0),
    "min_speed_kmh": (0.0, 110.0),
    "min_throttle_pct": (0.0, 60.0),
    "latch": [True, False],
    "target_soc_pct": (2.5, 30.0),
    "budget_gain_m": (0.0, 20.0),
    "lift_start_min_m": (10.0, 60.0),
    "lift_start_max_m": (30.0, 85.0),
    "budget_after_pct": (0.0, 20.0),
    "v_guard_v": (380.0, 440.0),  # below 392 V it never triggers, i.e. "off"
    "v_filter_alpha": (0.05, 1.0),
}

PUBLIC = list(official.PUBLIC_DATASETS)  # (name, file, ir_scale, weight)
# Monte Carlo stress variants: (name, file, ir_scale, noise_seed or None)
STRESS = [(f"{n}_ir1.25", f, 1.25, None) for n, f, _, _ in PUBLIC] + [
    ("ds1_ir1.30", "BC_Hacks_unmanaged_energy.csv", 1.30, None),
    ("ds5_ir1.30", "BC_Hacks_time_optimized.csv", 1.30, None),
    ("ds2_noise", "BC_Hacks_Lift_and_cost.csv", 1.0, 11),
    ("ds3_noise", "BC_Hacks_hard_push_and_recover_drive.csv", 1.2, 23),
]

_W = {}  # per-worker cache


def _worker_init():
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C is handled by the main process
    _W["track"] = official.load_clean_csv(os.path.join(DATA, "track.csv"))
    _W["runs"] = []
    for name, fname, ir, weight in PUBLIC:
        _W["runs"].append(("public", name, _load(fname, None), ir, weight))
    for name, fname, ir, seed in STRESS:
        _W["runs"].append(("stress", name, _load(fname, seed), ir, 1.0))
    # "Never lift" baselines do not depend on our params: compute once per worker.
    _W["orig"] = {name: official.simulate_trace(df, _W["track"], lambda t, k: {"lift_cue": 0}, ir)[1]
                  for _, name, df, ir, _ in _W["runs"]}


def _load(fname, noise_seed):
    df = official.load_clean_csv(os.path.join(DATA, fname))
    if noise_seed is not None:  # sensor noise, like the judges' noisy phase
        rng = np.random.default_rng(noise_seed)
        n = len(df)
        df["speed_kmh"] = (df["speed_kmh"] + rng.normal(0, 1.5, n)).clip(lower=0)
        df["throttle_pct"] = (df["throttle_pct"] + rng.normal(0, 4.0, n)).clip(0, 100)
        df["bus_current_a"] = df["bus_current_a"] + rng.normal(0, 12.0, n)
    return df


def score_scenario(orig, mod):
    """Exactly test.py's evaluate_scenario scoring. Returns (score, passed_gates)."""
    if (mod["norm_final_soc"] < official.MIN_SOC_RESERVE_PCT or mod["min_v"] < official.V_CUTOFF
            or mod["max_p_kw"] > official.P_DC_LIMIT_KW + 0.1):
        return 0.0, False
    dt = mod["norm_time_s"] - orig["norm_time_s"]
    pace = 45.0 * float(np.clip(1.0 - max(0.0, dt - 3.0) / 30.0, 0.0, 1.0))
    gain = max(0.0, mod["norm_final_soc"] - orig["norm_final_soc"])
    eff = max(gain, mod["norm_final_soc"] if orig["norm_final_soc"] >= 25.0 else 0.0)
    energy = 25.0 * float(np.clip(min(25.0, eff) / 25.0, 0.0, 1.0))
    chatter = 8.0 * float(np.clip(1.0 - mod["chatter_events"] / max(25.0, mod["logged_laps"] * 8.0), 0.0, 1.0))
    return pace + energy + chatter + 7.0 * mod["spatial_f1"], True


def evaluate(params):
    pub_sum = pub_w = 0.0
    stress = []
    all_public_pass = True
    detail = {}
    for kind, name, df, ir, weight in _W["runs"]:
        _, mod = official.simulate_trace(df, _W["track"], strategy.make_step(params), ir)
        s, ok = score_scenario(_W["orig"][name], mod)
        detail[name] = round(s, 2)
        if kind == "public":
            pub_sum += s * weight
            pub_w += weight
            all_public_pass &= ok
        else:
            stress.append(s)
    public = pub_sum / pub_w
    stress_avg = sum(stress) / len(stress)
    return {"objective": 0.5 * public + 0.5 * stress_avg, "public": public, "stress": stress_avg,
            "public_pass": all_public_pass, "detail": detail}


def suggest(trial):
    p = dict(strategy.PARAMS)
    for k, spec in SPACE.items():
        p[k] = trial.suggest_categorical(k, spec) if isinstance(spec, list) else trial.suggest_float(k, *spec)
    p["lift_start_m"] = max(p["lift_start_m"], p["lift_end_m"] + 2.0)
    p["lift_start_min_m"] = min(p["lift_start_min_m"], p["lift_start_max_m"])
    return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in p.items()}


def write_params_into_submission(params, info):
    """Replace each PARAMS value in team_submission.py in place, keeping the comments."""
    with open(SUBMISSION, encoding="utf-8") as f:
        src = f.read()
    for k, v in params.items():
        val = repr(bool(v)) if isinstance(v, bool) else f"{float(v):.2f}"
        src, n = re.subn(rf'("{re.escape(k)}":\s*)([^,\n]+)(,)', lambda m: m.group(1) + val + m.group(3), src, count=1)
        if n != 1:
            raise RuntimeError(f"could not find {k!r} in PARAMS of team_submission.py")
    stamp = (f"# AUTO-TUNED by optimize.py {datetime.now():%Y-%m-%d %H:%M} | public {info['public']:.2f}/85 | "
             f"stress {info['stress']:.2f}/85 | objective {info['objective']:.2f}")
    if "# AUTO-TUNED" in src:
        src = re.sub(r"# AUTO-TUNED[^\n]*", lambda m: stamp, src, count=1)
    else:
        src = src.replace("PARAMS = {", stamp + "\nPARAMS = {", 1)
    tmp = SUBMISSION + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(src)
    os.replace(tmp, SUBMISSION)
    os.makedirs(os.path.join(ROOT, "params"), exist_ok=True)
    with open(os.path.join(ROOT, "params", "best.json"), "w") as f:
        json.dump(params, f, indent=2)
    with open(os.path.join(ROOT, "params", "history.jsonl"), "a") as f:
        f.write(json.dumps({"time": f"{datetime.now():%Y-%m-%d %H:%M:%S}", **{k: round(v, 3) for k, v in info.items()
                            if isinstance(v, float)}, "params": params}) + "\n")


def keep_awake(on):
    """Stop Windows from sleeping while the optimizer runs (released when it ends)."""
    if os.name == "nt":
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def in_space(params):
    """The searchable values of params, clamped into the search ranges (e.g. v_guard 0 = off -> 380)."""
    out = {}
    for k, spec in SPACE.items():
        v = params[k]
        out[k] = v if isinstance(spec, list) else min(spec[1], max(spec[0], float(v)))
    return out


def make_sampler(round_no, best_params, seed):
    """Round 0 explores with TPE; later rounds run CMA-ES, alternating a tight search around
    the best so far with a wide restart from a random point (so it does not get stuck)."""
    if round_no == 0:
        return optuna.samplers.TPESampler(multivariate=True, n_startup_trials=40, seed=seed), "TPE explore"
    indep = optuna.samplers.TPESampler(seed=seed)
    if round_no % 2 == 1 and best_params:
        x0 = {k: v for k, v in in_space(best_params).items() if not isinstance(SPACE[k], list)}
        # sigma0 is on Optuna's 0-1 scaled ranges: 0.08 = steps of ~8 % of each range
        return (optuna.samplers.CmaEsSampler(x0=x0, sigma0=0.08, popsize=30, seed=seed, independent_sampler=indep,
                                             warn_independent_sampling=False), "CMA-ES refine around best")
    return (optuna.samplers.CmaEsSampler(popsize=30, seed=seed, independent_sampler=indep,
                                         warn_independent_sampling=False), "CMA-ES wide restart")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hours", type=float, default=0.0, help="stop after this many hours (0 = until Ctrl+C / STOP)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--round-trials", type=int, default=900, help="tries per search round before switching")
    ap.add_argument("--fresh", action="store_true", help="delete earlier runs and start over")
    ap.add_argument("--no-adopt", action="store_true", help="do not write the best into team_submission.py")
    ap.add_argument("--allow-sleep", action="store_true", help="let Windows sleep while running")
    args = ap.parse_args()

    os.makedirs(OPT_DIR, exist_ok=True)
    journal = os.path.join(OPT_DIR, "journal.log")
    if args.fresh and os.path.exists(journal):
        os.remove(journal)
    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    storage = JournalStorage(JournalFileBackend(journal, lock_obj=JournalFileOpenLock(journal)))  # Windows-safe lock

    # Resume: the best try of every earlier round.
    best = None
    old_rounds = sorted(s.study_name for s in optuna.get_all_study_summaries(storage))
    total_done = 0
    for name in old_rounds:
        st = optuna.load_study(study_name=name, storage=storage)
        done = [t for t in st.trials if t.state == optuna.trial.TrialState.COMPLETE]
        total_done += len(done)
        for t in done:
            if t.user_attrs.get("public_pass") and (best is None or t.value > best["objective"]):
                best = {"objective": t.value, "public": t.user_attrs["public"], "stress": t.user_attrs["stress"],
                        "params": t.user_attrs["params"]}

    t0 = time.time()
    deadline = t0 + args.hours * 3600 if args.hours > 0 else None
    print(f"Optimizer: {args.workers} workers | {len(PUBLIC)} public + {len(STRESS)} stress runs per try | "
          f"{'resuming ' + str(total_done) + ' earlier tries' if total_done else 'new search'}")
    print("Stop any time with Ctrl+C or by creating a file named STOP in this folder.\n")
    if not args.allow_sleep:
        keep_awake(True)

    pool = ProcessPoolExecutor(max_workers=args.workers, initializer=_worker_init)
    # The current PARAMS are the bar to beat.
    cur = pool.submit(evaluate, dict(strategy.PARAMS)).result()
    print(f"Current PARAMS: objective {cur['objective']:.2f} | public {cur['public']:.2f}/85 | "
          f"stress {cur['stress']:.2f}/85")
    if best is None or cur["objective"] >= best["objective"]:
        best = dict(cur, params=dict(strategy.PARAMS))
    adopted_objective = cur["objective"]
    if not args.no_adopt and best["objective"] > adopted_objective + 1e-9:  # an earlier run found better
        write_params_into_submission(best["params"], best)
        adopted_objective = best["objective"]
        print(f"Earlier run's best (objective {best['objective']:.2f}) written into team_submission.py PARAMS")

    round_no = len(old_rounds)
    n_this_round = 0
    sampler, label = make_sampler(round_no, best["params"], seed=round_no)
    study = optuna.create_study(study_name=f"round{round_no:03d}", storage=storage, sampler=sampler,
                                direction="maximize", load_if_exists=True)
    print(f"Round {round_no}: {label}")
    if round_no == 0:
        study.enqueue_trial(in_space(best["params"]))

    inflight = {}
    last_print = time.time()
    n_done = 0
    stop_reason = None
    try:
        while True:
            if deadline and time.time() > deadline:
                stop_reason = f"{args.hours} h time limit"
            elif os.path.exists(STOP_FILE):
                stop_reason = "STOP file"
            if stop_reason and not inflight:
                break
            while not stop_reason and len(inflight) < args.workers * 2:
                trial = study.ask()
                params = suggest(trial)
                inflight[pool.submit(evaluate, params)] = (study, trial, params)
            if not inflight:
                break
            done, _ = wait(list(inflight), timeout=5.0, return_when=FIRST_COMPLETED)
            for fut in done:
                st, trial, params = inflight.pop(fut)
                res = fut.result()
                for k in ("public", "stress", "public_pass"):
                    trial.set_user_attr(k, res[k])
                trial.set_user_attr("params", params)
                st.tell(trial, res["objective"])
                n_done += 1
                n_this_round += 1
                if res["public_pass"] and res["objective"] > best["objective"]:
                    best = dict(res, params=params)
                    print(f"  {time.strftime('%H:%M:%S')}  new best  objective {res['objective']:.2f} | "
                          f"public {res['public']:.2f}/85 | stress {res['stress']:.2f}/85")
                if (not args.no_adopt and best["objective"] > adopted_objective + 1e-9
                        and best["params"] == params):
                    write_params_into_submission(params, best)
                    adopted_objective = best["objective"]
                    print("           -> written into team_submission.py PARAMS")
            if n_this_round >= args.round_trials and not stop_reason:  # next round
                round_no += 1
                n_this_round = 0
                sampler, label = make_sampler(round_no, best["params"], seed=round_no)
                study = optuna.create_study(study_name=f"round{round_no:03d}", storage=storage, sampler=sampler,
                                            direction="maximize", load_if_exists=True)
                print(f"Round {round_no}: {label}")
            if time.time() - last_print > 60:
                rate = n_done / max(1e-6, time.time() - t0) * 60
                print(f"[{time.strftime('%H:%M:%S')}] {n_done} tries this run ({rate:.0f}/min) | best objective "
                      f"{best['objective']:.2f} | public {best['public']:.2f}/85 | stress {best['stress']:.2f}/85")
                last_print = time.time()
    except KeyboardInterrupt:
        stop_reason = "Ctrl+C"
        for fut in inflight:
            fut.cancel()
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
        keep_awake(False)

    print(f"\nStopped ({stop_reason}). {n_done} tries this run, {total_done + n_done} in total.")
    print(f"Best: objective {best['objective']:.2f} | public {best['public']:.2f}/85 | stress {best['stress']:.2f}/85")
    if not args.no_adopt:
        print("Refreshing sim_laps/ with the PARAMS now in team_submission.py ...")
        subprocess.run([sys.executable, os.path.join(ROOT, "simulate.py")], check=False)


if __name__ == "__main__":
    main()
