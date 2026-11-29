"""
run_visuals.py - run a teammate's wheel visualiser (default visuals12.py) with the POWER / COAST
cue taken from the submitted strategy (team_submission_tuned.py), so the demo shows exactly the
cues the judges score. The visualiser file itself is not changed.

    python run_visuals.py                                            # visuals12.py, unmanaged-energy log
    python run_visuals.py --telemetry ../BC_Hacks_time_optimized.csv
    python run_visuals.py --visuals visuals2                         # the older 2-D visualiser
    python run_visuals.py --strategy team_submission.py              # untuned strategy instead
(--track, --speed and --mute are passed straight through to the visualiser)

How: the visualiser's build_telemetry_stream() and evaluate_wheel_cues() are swapped at runtime.
The cue for every row is worked out once, in order, before playback; in AUTO mode the wheel shows
COAST when the cue is 1. The [P] / [O] keys still force POWER / COAST and [C] returns to the strategy.
Only the cue comes from the strategy - speed, SoC and voltage are still the recorded log.
"""
import importlib
import os
import sys

# Put this folder (strategy_bridge, fastsim) and the repo root (the visualisers) on the import path.
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

from strategy_bridge import LiveStrategy, read_rows  # noqa: E402


def _pop_opt(argv, name, default=None):
    """Remove "--name value" from argv and return value, so the visualiser never sees our options."""
    if name in argv:
        i = argv.index(name)
        val = argv[i + 1] if i + 1 < len(argv) else default
        del argv[i:i + 2]
        return val
    return default


def main():
    # Our own options: which visualiser to run and which strategy file drives the cue.
    argv = sys.argv[1:]
    visuals_name = _pop_opt(argv, "--visuals", "visuals12")
    visuals_name = visuals_name[:-3] if visuals_name.endswith(".py") else visuals_name
    strategy_file = _pop_opt(argv, "--strategy")
    if strategy_file and not os.path.isabs(strategy_file) and not os.path.isfile(strategy_file):
        strategy_file = os.path.join(HERE, strategy_file)

    # Default to a real race log and the repo's track.csv, then hand the rest to the visualiser.
    if "--telemetry" not in argv:
        argv += ["--telemetry", os.path.join(ROOT, "BC_Hacks_unmanaged_energy.csv")]
    if "--track" not in argv:
        argv += ["--track", os.path.join(ROOT, "track.csv")]
    sys.argv = [os.path.join(ROOT, visuals_name + ".py")] + argv

    # Load the visualiser and check it has the two functions this launcher replaces.
    vis = importlib.import_module(visuals_name)
    for fn in ("build_telemetry_stream", "evaluate_wheel_cues", "main"):
        if not hasattr(vis, fn):
            sys.exit("%s.py has no %s(); it cannot be driven by the strategy." % (visuals_name, fn))
    live = LiveStrategy(strategy_file)
    orig_build = vis.build_telemetry_stream
    orig_eval = vis.evaluate_wheel_cues

    def build_with_cues(track_df, csv_path=None, *a, **kw):
        """Build the visualiser's frames as usual, then attach the strategy's cue to each as "_cue"."""
        stream = orig_build(track_df, csv_path, *a, **kw)
        live.reset()
        # The strategy needs the full CSV rows (the frames drop brake_pct, cum_energy_kwh, ...);
        # with no CSV, or if the row counts differ, it is fed the frames themselves.
        rows = list(read_rows(csv_path)) if csv_path and os.path.exists(csv_path) else []
        source = os.path.basename(csv_path) if rows else "synthetic stint"
        if len(rows) != len(stream):
            rows, source = stream, "frames"
        cues = [live.cue(r) for r in rows]  # once per row, in order
        for rec, c in zip(stream, cues):
            rec["_cue"] = c
        print("visuals: %s.py | strategy: %s | data: %s | rows: %d | COAST on %.1f%% of rows | step errors: %d"
              % (visuals_name, os.path.basename(live.strategy_file), source, len(cues),
                 100.0 * sum(cues) / max(1, len(cues)), live.errors), flush=True)
        return stream

    def strategy_cues(telemetry, track_info, force_mode=None, *a, **kw):
        """AUTO mode: COAST when the strategy cue is 1, else POWER. A P/O key override still wins."""
        if force_mode is None and "_cue" in telemetry:
            force_mode = "COAST" if telemetry["_cue"] else "POWER"
        return orig_eval(telemetry, track_info, force_mode, *a, **kw)

    # Swap in the two replacements and start the visualiser's normal window and loop.
    vis.build_telemetry_stream = build_with_cues
    vis.evaluate_wheel_cues = strategy_cues
    vis.main()


if __name__ == "__main__":
    main()
