"""
Trim the PyroStack fire records to their active fire-spread windows and filter the fires against MTBS.

Two steps, run around the cube generation of src/main.py:

1. trim: compute each candidate fire's active fire-spread window (fst_st, fst_ed; local solar time) from the
   cumulative burned area of its FEDS-MTBS perimeters (fst_algorithm.py). The window starts just before the first
   period of growth, skipping isolated single-step detections that precede sustained growth, and ends at the start
   of the last near-flat period after the fire reached 90% of its final area. Writes the candidate fire list with
   fst_st and fst_ed appended (inputData/fireslist2012-2024_trimmed.csv). The pipeline (util/feds_util.py, which
   reads its fire list from feds_firelist) trims each fire's FEDS record to this window when it builds the cube.

2. filter: for the cubes built from the trimmed fire list, compute per-fire statistics and keep the fires that pass
   three quality checks:
     - IoU: the IoU between the cube's final fire area (last farea band) and the MTBS final perimeter is at least
       --mtbs-iou;
     - minimum time steps: the cube has at least --min-feds-steps FEDS time steps;
     - start window: the cube's first FEDS time step is within [--window-start, --window-end] hours of the
       estimated ignition (the MTBS ignition date, with the time of day of fst_st when it falls on that day).
   Writes every fire's statistics and decision (--decisions-csv) and the trimmed fire list restricted to the kept
   fires (inputData/fireslist2012-2024_filtered_trimmed.csv), which is the fire list of the released dataset.

Usage (from the repository root):
    python src/trim_filter/main.py trim
    python src/trim_filter/main.py filter --cubes-dir output/cubes
    python src/trim_filter/main.py filter --mtbs-iou 0.6 --min-feds-steps 6 --window-start -48 --window-end 48
"""
import argparse
import os
import sys
from pathlib import Path

# Allow running as a script (python src/trim_filter/main.py) as well as a module (python -m trim_filter.main)
if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd

from trim_filter.compute import FIRE_STATS_CSV, check_cache_inputs, compute_fire_stats_all, list_cube_fids
from trim_filter.config import (
    CANDIDATE_FIRELIST, FEDS_DIR, FILTERED_FIRELIST, MTBS_PATH, OUTPUT_DIR, TRIMMED_FIRELIST, FilterConfig,
    RunSettings,
)
from trim_filter.fire_data import index_gpkgs, load_fire_spread_times, load_firelist, load_mtbs
from trim_filter.filters import DECISION_COLUMNS, apply_filters, filter_summary, prepare_fire_table
from trim_filter.trim import trim_fire_list


def load_fire_stats(fconfig, firelist, gpkg_index, mtbs, cube_fids):
    """
    Get the per-fire statistics of every cube: read from fconfig.results_dir when they cover every cube (nothing is
    written then), otherwise completed with compute_fire_stats_all (which saves them there).

    Args:
        fconfig (FilterConfig): Filter configuration.
        firelist (DataFrame): Fire metadata indexed by Event_ID.
        gpkg_index (dict): Dictionary mapping fire event IDs to FEDS GeoPackage paths.
        mtbs (GeoDataFrame): MTBS perimeters indexed by Event_ID.
        cube_fids (list): Fire event IDs of the cubes.

    Raises:
        SystemExit: Occurs when the statistics in fconfig.results_dir were computed from other inputs.

    Returns:
        DataFrame: Per-fire statistics.
    """
    try:
        check_cache_inputs(fconfig)
    except ValueError as e:
        raise SystemExit(f'{str(e).rsplit(chr(10), 1)[0]}\nPass --stats-dir with another directory, or --recompute.')
    stats_csv = os.path.join(fconfig.results_dir, FIRE_STATS_CSV)
    if not fconfig.recompute and os.path.exists(stats_csv):
        # round_trip parsing so the values are bit-identical to freshly computed ones
        cached = pd.read_csv(stats_csv, float_precision='round_trip')
        cached = cached[cached['Event_ID'].isin(cube_fids)]
        if set(cached.loc[cached['status'] != 'error', 'Event_ID']) == set(cube_fids):
            print(f'Per-fire statistics of all {len(cube_fids)} cubes read from {stats_csv}', flush=True)
            return cached.reset_index(drop=True)
    os.makedirs(fconfig.results_dir, exist_ok=True)
    fire_stats, _ = compute_fire_stats_all(fconfig, firelist, gpkg_index, mtbs, cube_fids)
    return fire_stats


def run_filter(args):
    """
    Filter the cubes in args.cubes_dir against MTBS, and save the decisions and the filtered fire list.

    Args:
        args (argparse.Namespace): Parsed arguments of the filter step.

    Returns:
        DataFrame: Per-fire filter values, results and decisions.
    """
    pd.set_option('display.width', 200)
    fconfig = FilterConfig(
        cubes_dir=args.cubes_dir, feds_dir=args.feds_dir, firelist_paths=[args.trimmed_firelist],
        mtbs_path=args.mtbs_path, fst_path=args.trimmed_firelist, results_dir=args.stats_dir,
        n_workers=args.n_workers, recompute=args.recompute,
    )
    settings = RunSettings(
        iou_threshold=args.mtbs_iou, min_timesteps=args.min_feds_steps,
        start_window_hours=(args.window_start, args.window_end),
    )
    print('Configuration:')
    for key, value in {**vars(fconfig), **vars(settings)}.items():
        print(f'  {key}: {value}')

    firelist = load_firelist(fconfig.firelist_paths)
    mtbs = load_mtbs(fconfig.mtbs_path)
    fire_spread = load_fire_spread_times(fconfig.fst_path)
    gpkg_index = index_gpkgs(fconfig.feds_dir)
    cube_fids = list_cube_fids(fconfig.cubes_dir)
    print(f'\n{len(cube_fids)} cubes found in {fconfig.cubes_dir}', flush=True)
    fire_stats = load_fire_stats(fconfig, firelist, gpkg_index, mtbs, cube_fids)
    fires = prepare_fire_table(fire_stats, firelist, mtbs, fire_spread, fconfig)
    result = apply_filters(fires, settings)
    decisions = result.fires.reindex(
        columns=DECISION_COLUMNS + [f'pass_{n}' for n in result.rules] + ['exclusion_reasons', 'decision']
    )
    print(f'\nFilters ({result.run_tag})')
    print(filter_summary(result).to_string())
    print('\nDecision')
    print(decisions['decision'].value_counts().rename('fires').to_string())

    os.makedirs(os.path.dirname(os.path.abspath(args.decisions_path)), exist_ok=True)
    decisions.to_csv(args.decisions_path, index=False)
    print(f'\nSaved {args.decisions_path}')

    # Trimmed fire list restricted to the kept fires, in the trimmed list's order
    kept = set(decisions.loc[decisions['decision'] == 'include', 'Event_ID'])
    trimmed = pd.read_csv(args.trimmed_firelist)
    filtered = trimmed[trimmed['Event_ID'].isin(kept)].reset_index(drop=True)
    filtered = filtered.drop(columns=['Unnamed: 0'], errors='ignore')
    os.makedirs(os.path.dirname(os.path.abspath(args.filtered_firelist)), exist_ok=True)
    filtered.to_csv(args.filtered_firelist)
    print(f'Saved {args.filtered_firelist} ({len(filtered)} fires)')
    return decisions


def parse_args(args=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    steps = parser.add_subparsers(dest='step', required=True)
    fmt = argparse.ArgumentDefaultsHelpFormatter

    trim = steps.add_parser('trim', formatter_class=fmt,
                            help="Compute each fire's active fire-spread window and write the trimmed fire list")
    trim.add_argument('--firelist', default=CANDIDATE_FIRELIST, help='Candidate fire list CSV')
    trim.add_argument('--feds-dir', default=FEDS_DIR, help='FEDS-MTBS GeoPackages (per-year folders)')
    trim.add_argument('--out', default=TRIMMED_FIRELIST, help='Output trimmed fire list CSV')

    filt = steps.add_parser('filter', formatter_class=fmt,
                            help='Filter the cubes against MTBS and write the decisions and the filtered fire list')
    filt.add_argument('--cubes-dir', default=FilterConfig.cubes_dir,
                      help='Cubes built from the trimmed fire list (one folder per fire)')
    filt.add_argument('--trimmed-firelist', default=TRIMMED_FIRELIST,
                      help='Trimmed fire list CSV (fire metadata and fst_st/fst_ed)')
    filt.add_argument('--mtbs-perimeters', dest='mtbs_path', default=MTBS_PATH,
                      help='MTBS burned area boundaries (final perimeters, Ig_Date, Asmnt_Type, irwinID, BurnBndAc)')
    filt.add_argument('--feds-dir', default=FEDS_DIR, help='FEDS-MTBS GeoPackages (per-year folders)')
    filt.add_argument('--stats-dir', default=FilterConfig.results_dir,
                      help='Directory of the per-fire statistics; reused when computed from the same inputs')
    filt.add_argument('--decisions-csv', dest='decisions_path',
                      default=os.path.join(OUTPUT_DIR, 'cubes_decisions.csv'),
                      help="CSV with every fire's filter values and decision")
    filt.add_argument('--filtered-firelist', default=FILTERED_FIRELIST, help='Output fire list of the kept fires')
    filt.add_argument('--mtbs-iou', type=float, default=RunSettings.iou_threshold,
                      help="Minimum IoU between the cube's final fire area and the MTBS final perimeter")
    filt.add_argument('--min-feds-steps', type=int, default=RunSettings.min_timesteps,
                      help='Minimum number of FEDS time steps in the cube')
    filt.add_argument('--window-start', type=float, default=RunSettings.start_window_hours[0],
                      help='Earliest first FEDS time step, in hours from the estimated ignition')
    filt.add_argument('--window-end', type=float, default=RunSettings.start_window_hours[1],
                      help='Latest first FEDS time step, in hours from the estimated ignition')
    filt.add_argument('--n-workers', type=int, default=FilterConfig.n_workers,
                      help='Number of threads used to compute the per-fire statistics')
    filt.add_argument('--recompute', action='store_true', help='Recompute the per-fire statistics in --stats-dir')

    args = parser.parse_args(args)
    if args.step == 'filter':
        if not 0 <= args.mtbs_iou <= 1:
            parser.error('--mtbs-iou must be between 0 and 1')
        if args.window_start > args.window_end:
            parser.error('--window-start must not be after --window-end')
    return args


def main(args=None):
    args = parse_args(args)
    if args.step == 'trim':
        trim_fire_list(args.firelist, args.feds_dir, args.out)
    else:
        run_filter(args)


if __name__ == '__main__':
    main()
