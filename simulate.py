"""
Run the strategy through the official test.py simulator, score it, and save the
simulated laps so visualskinky.py can play them back.

    python simulate.py                                  # default algorithm, all 5 datasets
    python simulate.py --set lift_start_m=60            # tweak one value
    python simulate.py --set budget_gain_m=8 v_guard_v=400
    python simulate.py --params params/my_try.json      # load a set of values from a file
    python simulate.py --dataset ds3_hard_push          # just one dataset
    python simulate.py --save-params params/my_try.json # save the values you used

Writes:
    sim_laps/<dataset>.csv     one row per 0.1 s of the simulated stint (for the visualiser)
    eval_plots/compare_*.png   test.py's original-vs-modified comparison plots
"""

import argparse
import importlib.util
import json
import os
import sys
import warnings

warnings.filterwarnings("ignore", category=SyntaxWarning)  # test.py has harmless "\_" escapes

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import test as official  # noqa: E402  (the organisers' harness, unmodified)


def load_strategy(path):
    spec = importlib.util.spec_from_file_location("strategy_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def parse_value(text):
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return float(text)
    except ValueError:
        return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", default=os.path.join(ROOT, "team_submission.py"))
    ap.add_argument("--data-dir", default=os.path.join(ROOT, "data"))
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "sim_laps"))
    ap.add_argument("--plots-dir", default=os.path.join(ROOT, "eval_plots"))
    ap.add_argument("--dataset", default="all", help="scenario name (e.g. ds2_lift_coast) or 'all'")
    ap.add_argument("--params", help="JSON file of param overrides")
    ap.add_argument("--set", nargs="*", default=[], metavar="NAME=VALUE", help="param overrides")
    ap.add_argument("--save-params", help="write the full param set used to this JSON file")
    args = ap.parse_args()

    strat = load_strategy(args.strategy)
    overrides = {}
    if args.params:
        with open(args.params) as f:
            overrides.update(json.load(f))
    for item in args.set:
        name, _, value = item.partition("=")
        overrides[name] = parse_value(value)
    params = dict(strat.PARAMS, **overrides)
    strat.make_step(params)  # fail fast on unknown names

    if args.save_params:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_params)), exist_ok=True)
        with open(args.save_params, "w") as f:
            json.dump(params, f, indent=2)

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(args.plots_dir, exist_ok=True)
    track_df = official.load_clean_csv(os.path.join(args.data_dir, "track.csv"))

    suite = [s for s in official.PUBLIC_DATASETS if args.dataset in ("all", s[0])]
    if not suite:
        sys.exit(f"unknown dataset {args.dataset!r}; choose from {[s[0] for s in official.PUBLIC_DATASETS]}")

    if overrides:
        print("Params changed from default:", ", ".join(f"{k}={v}" for k, v in overrides.items()))
    else:
        print(f"Params: PARAMS in {os.path.basename(args.strategy)} (no overrides)")
    print(f"{'Scenario':<18} {'Status':<6} {'Time orig->mod':>17} {'SoC orig->mod':>16} {'MinV':>6} "
          f"{'Chat':>5} {'F1':>6} {'Pace':>6} {'Enrg':>6} {'Ergo':>6} {'Score':>6}")

    weighted = total_w = 0.0
    summary = {"params": params, "changed": overrides, "datasets": {}}
    for name, filename, ir_scale, weight in suite:
        df = official.load_clean_csv(os.path.join(args.data_dir, filename))

        # Official score (runs baseline + our strategy and writes the comparison plot).
        res, _ = official.evaluate_scenario(name, df, track_df, strat.make_step(params),
                                            ir_scale=ir_scale, plots_dir=args.plots_dir)
        # Same simulation again to keep the step-by-step trace for the visualiser.
        trace, _ = official.simulate_trace(df, track_df, strat.make_step(params), ir_scale=ir_scale)
        save_trace(trace, df, os.path.join(args.out_dir, f"{name}.csv"))

        b = res.score_breakdown
        print(f"{name:<18} {'PASS' if res.passed_gate else 'FAIL':<6} "
              f"{res.orig_time_s:>7.1f}->{res.sim_time_s:<7.1f}s "
              f"{res.orig_final_soc_pct:>6.1f}->{res.final_soc_pct:<6.1f}% "
              f"{res.min_voltage_v:>6.0f} {res.chatter_events:>5d} {res.spatial_f1:>6.3f} "
              f"{b['pace_45']:>6.2f} {b['energy_25']:>6.2f} {b['ergonomics_15']:>6.2f} {res.score_total:>6.2f}")
        if not res.passed_gate:
            print(f"   -> {res.failure_reason}")
        weighted += res.score_total * weight
        total_w += weight
        summary["datasets"][name] = {
            "file": f"{name}.csv", "weight": weight, "passed": res.passed_gate, "failure": res.failure_reason,
            "score": res.score_total, "pace_45": b["pace_45"], "energy_25": b["energy_25"],
            "ergonomics_15": b["ergonomics_15"], "orig_time_s": res.orig_time_s, "time_s": res.sim_time_s,
            "orig_soc_pct": res.orig_final_soc_pct, "soc_pct": res.final_soc_pct,
            "min_voltage_v": res.min_voltage_v, "chatter": res.chatter_events, "spatial_f1": res.spatial_f1,
        }

    summary["weighted_score"] = round(weighted / total_w, 2)
    if args.dataset == "all":  # the visualiser reads this; only a full run gives a full picture
        with open(os.path.join(args.out_dir, "scores.json"), "w") as f:
            json.dump(summary, f, indent=2)
    print(f"\nWeighted score: {weighted / total_w:.2f} / 85   (public datasets only; judges add a hidden one)")
    print(f"Simulated laps saved in {os.path.relpath(args.out_dir, ROOT)}  ->  watch them: python visualskinky.py")


def save_trace(trace, src, path):
    """Simulated stint + the driver inputs from the source log, in the visualiser's format."""
    out = trace.copy()
    out["orig_speed_kmh"] = src["speed_kmh"].values
    out["brake_pct"] = src["brake_pct"].values
    # When we cue a lift on throttle the simulator cuts power: show the driver off the pedal.
    lifted = (out["lift_cue"] == 1) & (src["throttle_pct"].values > 5.0)
    out["throttle_pct"] = src["throttle_pct"].where(~lifted, 0.0).values
    out["total_laps"] = int(src["lap"].max())
    out.round(4).to_csv(path, index=False)


if __name__ == "__main__":
    main()
