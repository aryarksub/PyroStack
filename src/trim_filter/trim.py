import os

import pandas as pd
import pyogrio

from trim_filter.fire_data import index_gpkgs
from trim_filter.fst_algorithm import compute_fst_ed, compute_fst_st


def fire_spread_window(gpkg_path):
    """
    Compute a fire's active fire-spread window from the cumulative burned area (farea) of its FEDS perimeters, with
    the algorithm of fst_algorithm.py.

    Args:
        gpkg_path (str): Path to the fire's FEDS-MTBS GeoPackage.

    Raises:
        ValueError: Occurs when the GeoPackage has no perimeters.

    Returns:
        tuple: (fst_st, fst_ed) as pandas Timestamps in local solar time.
    """
    df = pyogrio.read_dataframe(gpkg_path, layer='perimeter', read_geometry=False)
    if len(df) == 0:
        raise ValueError(f'{gpkg_path} has no perimeters')
    df = df.sort_values('t').reset_index(drop=True)
    t = df['t'].values
    farea = df['farea'].values
    return pd.Timestamp(t[compute_fst_st(farea)]), pd.Timestamp(t[compute_fst_ed(farea)])


def trim_fire_list(firelist_path, feds_dir, out_path):
    """
    Add each fire's active fire-spread window (fst_st, fst_ed) to a fire list and save it. Fires without a FEDS
    GeoPackage keep empty windows.

    Args:
        firelist_path (str): Fire list CSV with an Event_ID column.
        feds_dir (str): Top-level FEDS-MTBS directory (per-year folders of <Event_ID>.gpkg files).
        out_path (str): Output CSV: the fire list with fst_st and fst_ed appended.

    Returns:
        DataFrame: The trimmed fire list.
    """
    firelist = pd.read_csv(firelist_path)
    gpkgs = index_gpkgs(feds_dir)
    windows, missing = [], []
    for eid in firelist['Event_ID']:
        if eid in gpkgs:
            windows.append(fire_spread_window(gpkgs[eid]))
        else:
            windows.append((pd.NaT, pd.NaT))
            missing.append(eid)
    out = firelist.copy()
    # Written as 'YYYY-MM-DD HH:MM:SS' (pandas would drop the time of day when every window starts at midnight)
    for i, col in enumerate(['fst_st', 'fst_ed']):
        out[col] = pd.to_datetime(pd.Series([w[i] for w in windows])).dt.strftime('%Y-%m-%d %H:%M:%S').values
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    out.to_csv(out_path, index=False)
    print(f'{len(out)} fires; {len(missing)} without a FEDS GeoPackage{": " + ", ".join(missing[:5]) if missing else ""}')
    print(f'Saved {out_path}')
    return out
