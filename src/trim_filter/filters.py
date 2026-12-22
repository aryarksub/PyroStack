import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from trim_filter.fire_data import estimate_ignition, lst_to_utc_delta

FILTER_NAMES = ['iou', 'min_timesteps', 'start_window']

DECISION_COLUMNS = [
    'Event_ID', 'Incid_Name', 'Year', 'Incid_Type', 'BurnBndAc', 'Asmnt_Type', 'duration_days', 'n_feds_times',
    'first_feds_time', 'Ig_Date', 'fst_st', 'ignition_utc', 'ignition_source', 'start_offset_hours',
    'mtbs_iou', 'cube_final_area_km2', 'mtbs_area_km2', 'cube_in_mtbs_frac', 'mtbs_in_cube_frac',
    'mtbs_outside_extent_frac', 'feds_mtbs_iou', 'mean_raster_iou', 'mean_area_ratio', 'status', 'error',
]


@dataclass
class FilterResult:
    """
    Result of applying the filters.

    Attributes:
        fires (DataFrame): Per-fire table with metadata, filter results (pass_* columns), exclusion reasons, and
         decisions ('include', 'exclude', 'not evaluated').
        failed (DataFrame): Boolean table (fires x filters) of failed filters, for every filter (enabled or not).
        unknown (DataFrame): Boolean table (fires x filters) of filters that could not be evaluated.
        enabled (list): Names of enabled filters.
        rules (dict): Dictionary mapping filter names to (enabled, rule description).
        run_tag (str): Tag encoding the enabled filters and their settings (name of the run's output folder).
    """
    fires: pd.DataFrame
    failed: pd.DataFrame
    unknown: pd.DataFrame
    enabled: list
    rules: dict
    run_tag: str


def bin_labels(edges, fmt, last_prefix):
    """
    Get readable interval labels, e.g. '2.5k–5k' and '≥100k'.

    Args:
        edges (list): Bin edges (the last may be np.inf).
        fmt (callable): Function formatting a bin edge.
        last_prefix (str): Prefix for the label of an unbounded last bin.

    Returns:
        list: Bin labels.
    """
    return [f'{last_prefix}{fmt(lo)}' if np.isinf(hi) else f'{fmt(lo)}–{fmt(hi)}' for lo, hi in zip(edges[:-1], edges[1:])]


def prepare_fire_table(fire_stats, firelist, mtbs, fire_spread, config):
    """
    Merge per-fire statistics with fire metadata, MTBS ignition dates and FEDS spread starts, and derive the
    columns used by the filters and summaries (ignition time, start offset, duration, size/duration bins).

    Times: the MTBS ignition date (a local calendar date) and the FEDS spread start (local solar time) are combined
    into an ignition time in local solar time (see fire_data.estimate_ignition), then shifted to UTC with the same
    per-fire offset the pipeline used for fire_times.csv. The offset between the cube's first observation and the
    ignition is therefore exact on the 12-hour FEDS grid; treating the MTBS calendar date as local solar time is off
    by at most about an hour (plus daylight saving), well under the 12-hour resolution.

    Args:
        fire_stats (DataFrame): Per-fire statistics.
        firelist (DataFrame): Fire metadata indexed by Event_ID.
        mtbs (GeoDataFrame): MTBS perimeters and attributes indexed by Event_ID.
        fire_spread (DataFrame): FEDS spread start/end indexed by Event_ID.
        config (FilterConfig): Filtering configuration.

    Returns:
        DataFrame: Per-fire table.
    """
    fires = fire_stats.merge(
        firelist[['Year', 'Incid_Name', 'BurnBndAc', 'Incid_Type', 'tst', 'ted', 'lon0', 'lon1']],
        left_on='Event_ID', right_index=True, how='left',
    )
    fires = fires.merge(pd.DataFrame(mtbs[['Ig_Date', 'Asmnt_Type', 'irwinID']]), left_on='Event_ID', right_index=True, how='left')
    fires = fires.merge(fire_spread, left_on='Event_ID', right_index=True, how='left')

    # Columns the filters need exist even when every fire errored
    for col in ['mtbs_iou', 'n_feds_times', 'first_feds_time', 'last_feds_time']:
        if col not in fires:
            fires[col] = np.nan
    # Fires that errored have missing values, so keep integer columns as nullable integers
    int_cols = [c for c in ['Year', 'BurnBndAc', 'n_bands', 'n_feds_times', 'final_band', 'n_perimeters',
                            'n_timesteps_used', 'n_timesteps_unmatched'] if c in fires]
    fires[int_cols] = fires[int_cols].astype('Int64')
    for col in ['first_feds_time', 'last_feds_time']:
        fires[col] = pd.to_datetime(fires[col])
    fires['state'] = fires['Event_ID'].str[:2]
    fires['region'] = np.where(fires['state'] == 'AK', 'Alaska', 'CONUS')
    fires['Incid_Type'] = fires['Incid_Type'].fillna('Unknown')

    # Duration as observed in the cube (first to last FEDS timestep)
    fires['duration_days'] = (fires['last_feds_time'] - fires['first_feds_time']).dt.total_seconds() / 86400

    # Ignition (local solar time) from the MTBS ignition date and the FEDS spread start, then shifted to UTC with the
    # same offset used for fire_times.csv
    fires['ignition_local'], fires['ignition_source'] = estimate_ignition(fires['Ig_Date'], fires['fst_st'])
    fires['lst_to_utc_hours'] = [
        lst_to_utc_delta(row) / pd.Timedelta(hours=1) if pd.notna(row['lon0']) else np.nan for _, row in fires.iterrows()
    ]
    fires['ignition_utc'] = fires['ignition_local'] + pd.to_timedelta(fires['lst_to_utc_hours'], unit='h')
    fires['start_offset_hours'] = (fires['first_feds_time'] - fires['ignition_utc']).dt.total_seconds() / 3600

    # Size bins include their lower edge; duration bins include their upper edge (so a 1-day fire is in '0–1')
    fires['size_bin'] = pd.cut(fires['BurnBndAc'].astype(float), config.size_bins_acres, right=False,
                               labels=bin_labels(config.size_bins_acres, lambda v: f'{v / 1000:g}k', '≥'))
    fires['duration_bin'] = pd.cut(fires['duration_days'], config.duration_bins_days, right=True, include_lowest=True,
                                   labels=bin_labels(config.duration_bins_days, lambda v: f'{v:g}', '>'))
    return fires


def check(values, passes):
    """
    Get per-fire filter results: True = passes, False = fails, <NA> = could not be evaluated (value missing).

    Args:
        values (pandas.Series): Values the filter is based on.
        passes (pandas.Series): Whether each value passes the filter.

    Returns:
        pandas.Series: Nullable boolean filter results.
    """
    return pd.Series(np.where(values.isna(), None, passes), index=values.index).astype('boolean')


def make_run_tag(settings):
    """
    Get a tag encoding the enabled filters and their settings, e.g. 'iou0.50_minsteps2_start-12h+36h'. The tag
    is also the name of the run's output folder.

    Args:
        settings (RunSettings): Filter settings of the run.

    Returns:
        str: Run tag.
    """
    lo_h, hi_h = settings.start_window_hours
    tags = [
        (settings.apply_iou_filter, f'iou{settings.iou_threshold:.2f}'),
        (settings.apply_min_timesteps_filter, f'minsteps{settings.min_timesteps}'),
        (settings.apply_start_window_filter, f'start{lo_h:+g}h{hi_h:+g}h'),
    ]
    return '_'.join(tag for on, tag in tags if on) or 'nofilters'


def apply_filters(fires, settings):
    """
    Apply the filters and decide which fires to include. A fire is excluded if it fails any enabled filter, included
    if it passes all of them, and not evaluated if no enabled filter failed but at least one could not be checked.

    Args:
        fires (DataFrame): Per-fire table (see prepare_fire_table).
        settings (RunSettings): Filter settings of the run.

    Returns:
        FilterResult: Filtered fire table and filter details.
    """
    fires = fires.copy()
    lo_h, hi_h = settings.start_window_hours
    filters = {
        # name: (enabled, rule description, pass/fail per fire)
        'iou': (settings.apply_iou_filter, f'IoU with the MTBS final perimeter >= {settings.iou_threshold:g}',
                check(fires['mtbs_iou'], fires['mtbs_iou'] >= settings.iou_threshold)),
        'min_timesteps': (settings.apply_min_timesteps_filter, f'FEDS timesteps >= {settings.min_timesteps}',
                          check(fires['n_feds_times'], fires['n_feds_times'] >= settings.min_timesteps)),
        'start_window': (settings.apply_start_window_filter,
                         f'first observation within ignition {lo_h:+g} h to {hi_h:+g} h',
                         check(fires['start_offset_hours'], fires['start_offset_hours'].between(lo_h, hi_h))),
    }
    enabled = [name for name, (on, _, _) in filters.items() if on]

    failed = pd.DataFrame({name: ~passed.fillna(True) for name, (_, _, passed) in filters.items()}).astype(bool)
    unknown = pd.DataFrame({name: passed.isna() for name, (_, _, passed) in filters.items()}).astype(bool)
    for name, (_, _, passed) in filters.items():
        fires[f'pass_{name}'] = passed

    fires['exclusion_reasons'] = [';'.join(n for n in enabled if failed.at[i, n]) for i in fires.index]
    fires['decision'] = np.select(
        [failed[enabled].any(axis=1), unknown[enabled].any(axis=1)], ['exclude', 'not evaluated'], default='include'
    )
    return FilterResult(
        fires=fires, failed=failed, unknown=unknown, enabled=enabled,
        rules={name: (on, rule) for name, (on, rule, _) in filters.items()}, run_tag=make_run_tag(settings),
    )


def filter_summary(result):
    """
    Get per-filter counts (computed for every filter; only enabled filters affect the decision).

    Args:
        result (FilterResult): Result of apply_filters.

    Returns:
        DataFrame: Per-filter counts of failing / only-failing / not evaluable fires.
    """
    failed, unknown, enabled = result.failed, result.unknown, result.enabled
    only_this = {
        n: int((failed[n] & ~failed[[m for m in enabled if m != n]].any(axis=1)).sum()) if n in enabled else pd.NA
        for n in result.rules
    }
    return pd.DataFrame({
        'enabled': {n: result.rules[n][0] for n in result.rules},
        'passes if': {n: result.rules[n][1] for n in result.rules},
        'fires failing': failed.sum(),
        'failing only this (enabled) filter': only_this,
        'not evaluable': unknown.sum(),
    })


def save_decisions(result, run_dir):
    """
    Save per-fire decisions (decisions.csv) and the list of excluded fire event IDs (excluded_fids.txt).

    Args:
        result (FilterResult): Result of apply_filters.
        run_dir (str): Output directory of the run.

    Returns:
        tuple: Paths to the decisions CSV and the excluded-FIDs TXT file.
    """
    decisions_csv = os.path.join(run_dir, 'decisions.csv')
    excluded_txt = os.path.join(run_dir, 'excluded_fids.txt')

    fires = result.fires
    columns = DECISION_COLUMNS + [f'pass_{n}' for n in result.rules] + ['exclusion_reasons', 'decision']
    fires.reindex(columns=columns).to_csv(decisions_csv, index=False)
    with open(excluded_txt, 'w', encoding='utf-8') as f:
        for fid in fires.loc[fires['decision'] == 'exclude', 'Event_ID']:
            f.write(f'{fid}\n')
    return decisions_csv, excluded_txt
