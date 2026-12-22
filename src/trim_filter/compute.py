import json
import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial

import pandas as pd
from tqdm import tqdm

from trim_filter.fire_data import feds_time_summary, read_feds_times
from trim_filter.iou import compute_fire_stats

FIRE_STATS_CSV = 'fire_stats.csv'
TIMESTEP_CSV = 'fire_timesteps.csv'
CACHE_INFO_JSON = 'cache_info.json'


def cache_info(config):
    """
    Get the inputs the per-fire statistics depend on (cubes, GeoPackages, fire lists, MTBS perimeters), as absolute
    paths.

    Args:
        config (FilterConfig): Filtering configuration.

    Returns:
        dict: Input paths of the per-fire statistics.
    """
    return {
        'cubes_dir': os.path.abspath(config.cubes_dir),
        'feds_dir': os.path.abspath(config.feds_dir),
        'firelist_paths': [os.path.abspath(p) for p in config.firelist_paths],
        'mtbs_path': os.path.abspath(config.mtbs_path),
    }


def _normalized(info):
    # Compare paths case-insensitively where the file system is (Windows)
    return {k: [os.path.normcase(p) for p in v] if isinstance(v, list) else os.path.normcase(v) for k, v in info.items()}


def check_cache_inputs(config):
    """
    Make sure cached per-fire statistics in config.results_dir were computed from the same inputs as the current
    configuration, so statistics for other cubes are never reused silently.

    Args:
        config (FilterConfig): Filtering configuration.

    Raises:
        ValueError: Occurs when the cache was computed from different inputs and config.recompute is not set.
    """
    info_path = os.path.join(config.results_dir, CACHE_INFO_JSON)
    if config.recompute or not os.path.exists(os.path.join(config.results_dir, FIRE_STATS_CSV)):
        return
    if not os.path.exists(info_path):
        print(f'Warning: cached results in {config.results_dir} have no {CACHE_INFO_JSON}; '
              f'assuming they were computed from the current inputs', flush=True)
        return
    with open(info_path, 'r', encoding='utf-8') as f:
        cached = json.load(f)
    current = cache_info(config)
    if _normalized(cached) != _normalized(current):
        raise ValueError(
            f'Cached per-fire results in {config.results_dir} were computed from different inputs:\n'
            f'  cached:  {cached}\n  current: {current}\n'
            f'Use --recompute to overwrite them, or a different --results-dir.'
        )


def list_cube_fids(cubes_dir):
    """
    Get the fire event IDs of all cubes (directories with a fire_times.csv file) in the given directory.

    Args:
        cubes_dir (str): Directory with one subdirectory per fire.

    Returns:
        list: Sorted list of fire event IDs.
    """
    return sorted(
        d for d in os.listdir(cubes_dir) if os.path.isfile(os.path.join(cubes_dir, d, 'fire_times.csv'))
    )


def process_fire(fid, cubes_dir, gpkg_index, firelist, mtbs):
    """
    Compute per-timestep and per-fire statistics for one fire, recording errors instead of raising them.

    Args:
        fid (str): Fire event ID.
        cubes_dir (str): Directory with one subdirectory per fire.
        gpkg_index (dict): Dictionary mapping fire event IDs to FEDS GeoPackage paths.
        firelist (DataFrame): Fire metadata indexed by Event_ID.
        mtbs (GeoDataFrame): MTBS perimeters indexed by Event_ID.

    Returns:
        tuple: (per-timestep DataFrame, per-fire summary dict)
    """
    cube_dir = os.path.join(cubes_dir, fid)
    try:
        if fid not in firelist.index:
            raise KeyError('fire not in fire lists')
        mtbs_geom = mtbs.geometry.get(fid)
        return compute_fire_stats(fid, cube_dir, gpkg_index.get(fid), firelist.loc[fid], mtbs_geom, mtbs.crs)
    except Exception as e:
        summary = {'Event_ID': fid, 'status': 'error', 'error': f'{type(e).__name__}: {e}'}
        # The timestep and start-time filters only need fire_times.csv, so record its info when it is readable
        try:
            summary.update(feds_time_summary(read_feds_times(cube_dir)))
        except Exception:
            pass
        return pd.DataFrame(), summary


def compute_fire_stats_all(config, firelist, gpkg_index, mtbs, cube_fids):
    """
    Compute per-fire statistics for every cube, reusing cached results in config.results_dir unless
    config.recompute is set (fires that previously errored are retried). Results are saved to config.results_dir,
    together with the inputs they were computed from (cache_info.json).

    Args:
        config (FilterConfig): Filtering configuration.
        firelist (DataFrame): Fire metadata indexed by Event_ID.
        gpkg_index (dict): Dictionary mapping fire event IDs to FEDS GeoPackage paths.
        mtbs (GeoDataFrame): MTBS perimeters indexed by Event_ID.
        cube_fids (list): Fire event IDs of the cubes to process.

    Returns:
        tuple: (per-fire DataFrame, per-timestep DataFrame)
    """
    check_cache_inputs(config)
    fire_csv = os.path.join(config.results_dir, FIRE_STATS_CSV)
    ts_csv = os.path.join(config.results_dir, TIMESTEP_CSV)

    # Reuse cached per-fire results (fires that previously errored are retried)
    cached_fires, cached_ts = pd.DataFrame(columns=['Event_ID']), pd.DataFrame(columns=['Event_ID'])
    if not config.recompute and os.path.exists(fire_csv) and os.path.exists(ts_csv):
        # round_trip parsing so cached floats are bit-identical to freshly computed ones
        cached_fires = pd.read_csv(fire_csv, float_precision='round_trip')
        cached_fires = cached_fires[(cached_fires['status'] != 'error') & cached_fires['Event_ID'].isin(cube_fids)]
        cached_ts = pd.read_csv(ts_csv, float_precision='round_trip')
        cached_ts = cached_ts[cached_ts['Event_ID'].isin(cached_fires['Event_ID'])]

    todo = [fid for fid in cube_fids if fid not in set(cached_fires['Event_ID'])]
    print(f'{len(cached_fires)} fires loaded from cache; computing {len(todo)} fires', flush=True)

    worker = partial(process_fire, cubes_dir=config.cubes_dir, gpkg_index=gpkg_index, firelist=firelist, mtbs=mtbs)
    with ThreadPoolExecutor(max_workers=config.n_workers) as executor:
        results = list(tqdm(executor.map(worker, todo), total=len(todo), desc='Fires'))

    fire_stats = pd.concat(
        [df for df in [cached_fires, pd.DataFrame([s for _, s in results])] if len(df)], ignore_index=True
    )
    timestep_stats = pd.concat(
        [df for df in [cached_ts] + [ts for ts, _ in results] if len(df)], ignore_index=True
    )
    fire_stats.to_csv(fire_csv, index=False)
    timestep_stats.to_csv(ts_csv, index=False)
    with open(os.path.join(config.results_dir, CACHE_INFO_JSON), 'w', encoding='utf-8') as f:
        json.dump(cache_info(config), f, indent=2)
    print(f'Saved {fire_csv} and {ts_csv}')
    return fire_stats, timestep_stats
