"""Simard time-lag dead fuel moisture, an alternative to the NFDRS4 sticks.

Per cell and hour, from air T (degF), RH (%) and precip (in h-1):
- target: Simard (1968) equilibrium moisture content (EMC) of the hour's T and RH, with no
  fuel-level or solar adjustment; in a rain hour (precip >= 0.01 in) instead 41 + 0.5 d, d =
  rain hours among the valid hours of the last 24 h including this one (the NFDRS 1978 rain
  boundary condition);
- m += (target - m) (1 - exp(-dt / tau)) for tau = 1, 10, 100 h (MC1, MC10, MC100), dt =
  hours since the cell's last valid hour; the first valid hour starts m at the target.
An hour with T, RH or precip missing is skipped (outputs NaN).
"""

import numpy as np
from numba import njit, prange

TAUS = (1.0, 10.0, 100.0)    # h
RAIN_IN = 0.01               # in h-1 (0.254 mm): a rain hour
NEVER = -1.0e18


@njit(cache=True)
def simard(t_f, rh):
    """Simard (1968) EMC (%), T in degF, RH in %."""
    if rh < 10.0:
        return 0.03229 + 0.281073 * rh - 0.000578 * rh * t_f
    if rh < 50.0:
        return 2.22749 + 0.160107 * rh - 0.01478 * t_f
    return 21.0606 + 0.005565 * rh * rh - 0.00035 * rh * t_f - 0.483199 * rh


def new_state(n_cells):
    return dict(m=np.full((n_cells, 3), np.nan), last_h=np.full(n_cells, np.nan),
                rain_h=np.full((n_cells, 24), NEVER))


def run_cells(state, t_f, rh, ppt_in, start_hour):
    """Advance `state` through the hours; returns dead[k, cell, hour] = MC1, MC10, MC100
    (%), NaN where skipped. t_f, rh, ppt_in: (cells, hours); start_hour: first hour, UTC
    hours since 1970-01-01."""
    n_cells, n_hours = t_f.shape
    out = np.empty((3, n_cells, n_hours))
    run(np.ascontiguousarray(t_f, dtype=np.float64), np.ascontiguousarray(rh, dtype=np.float64),
        np.ascontiguousarray(ppt_in, dtype=np.float64), np.int64(start_hour), np.array(TAUS),
        state["m"], state["last_h"], state["rain_h"], out)
    return out


@njit(parallel=True, cache=True)
def run(t_f, rh, ppt_in, start_hour, taus, m, last_h, rain_h, out):
    n_cells, n_hours = t_f.shape
    for c in prange(n_cells):
        for k in range(n_hours):
            if np.isnan(t_f[c, k]) or np.isnan(rh[c, k]) or np.isnan(ppt_in[c, k]):
                for i in range(3):
                    out[i, c, k] = np.nan
                continue
            h = start_hour + k
            rain = ppt_in[c, k] >= RAIN_IN - 1e-9
            rain_h[c, h % 24] = h if rain else NEVER
            if rain:
                d = 0
                for s in range(24):
                    if rain_h[c, s] > h - 24:
                        d += 1
                target = 41.0 + 0.5 * d
            else:
                target = simard(t_f[c, k], rh[c, k])
            if np.isnan(last_h[c]):
                for i in range(3):
                    m[c, i] = target
            else:
                dt = h - last_h[c]
                for i in range(3):
                    m[c, i] += (target - m[c, i]) * (1.0 - np.exp(-dt / taus[i]))
            last_h[c] = h
            for i in range(3):
                out[i, c, k] = m[c, i]
