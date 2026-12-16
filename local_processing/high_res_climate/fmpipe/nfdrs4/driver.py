"""NFDRS4 driver: port of NFDRS4::Init and the 10-argument NFDRS4::Update of the NFDRS4
library's nfdrs4.cpp ("nf.cpp" below), run for many cells.

`run()` steps every cell through its hours in parallel (prange over cells, time loop
inside, float64). An hour with any of T, RH, precip or solar missing (NaN) is not passed to
the model, like a station hour that never arrived: the sticks integrate the elapsed time on
the next call and the 24 h rings get NORECORD. Its outputs are NaN.

State is a dict of arrays (new_state()). Indices into the arrays are the D_*, dead.S_*,
live.LS_*, live.HS_* names.

The 1000-hr stick and the fire danger indices (iCalcIndexes, KBDI) are not run: they
do not feed back into MC1/10/100, herb, woody or GSI.
"""

import numpy as np
import yaml
from numba import njit, prange

from fmpipe.nfdrs4 import dead, live
from fmpipe.nfdrs4.dead import NMAX

NORECORD = -999.0            # nf.cpp 222
BAROMETRIC_PRESSURE = 0.02179999999  # cal/cm3, hard-coded in nf.cpp 583-605

# Driver scalar state drv[cell, ...]. MCHERB/MCWOOD are kept per live product in the
# state's `lmc`; their slots here are unused.
(D_PREV_YEAR, D_YDAY, D_LAST_H, D_LAST_DAILY_H, D_NSNOW, D_MCHERB, D_MCWOOD, D_GSI,
 D_REINIT, D_RING_HEAD, D_QP_HEAD, D_QP_COUNT) = range(12)
ND = 12
HERB, WOODY = 0, 1


# --------------------------------------------------------------------------- units

def rh_from_t_td(t_k, td_k):
    """Relative humidity (%) from temperature and dewpoint (K), Alduchov & Eskridge
    (1996) over water."""
    t = np.asarray(t_k, dtype=np.float64) - 273.15
    td = np.asarray(td_k, dtype=np.float64) - 273.15
    es = np.exp(17.625 * t / (t + 243.04))
    e = np.exp(17.625 * td / (td + 243.04))
    return 100.0 * e / es


def to_nfdrs4_units(t2m_k, d2m_k, precip_mm_h, ghi_w_m2):
    """Storage units -> NFDRS4::Update units: degF, RH %, precip inches per hour,
    solar W m-2 (unchanged)."""
    t_f = (np.asarray(t2m_k, dtype=np.float64) - 273.15) * 9.0 / 5.0 + 32.0
    rh = rh_from_t_td(t2m_k, d2m_k)
    ppt_in = np.asarray(precip_mm_h, dtype=np.float64) / 25.4
    return t_f, rh, ppt_in, np.asarray(ghi_w_m2, dtype=np.float64)


# ---------------------------------------------------------------------- parameters

STICKS = ("one_hr", "ten_hr", "hundred_hr")


def load_params(path):
    """Read configs/nfdrs4_params.yaml into the arrays run() needs.

    stick_p[0, k] are the configured parameters of stick k (as set by
    NFDRS4::Set{One,Ten,Hundred}HourParams); stick_p[1, k] are the library defaults a
    stick reverts to when NFDRS4 re-initialises (gap > 30 days, nf.cpp 397-404, which
    calls initDeadFuelMoisture1/10/100 and so initializeParameters(radius))."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    stick_p = np.zeros((2, 3, dead.NP))
    stick_x = np.zeros((3, NMAX))
    for k, name in enumerate(STICKS):
        c = cfg["dead"][name]
        lib = dead.library_params(c["radius"], c["nodes"])
        conf = dict(lib)
        conf.update(adsorption_rate=c["adsorption_rate"],
                    max_local_moisture=c["max_local_moisture"],
                    stick_density=c["stick_density"],
                    desorption_rate=c["desorption_rate"])
        stick_p[0, k], stick_x[k] = dead.param_vector(conf)
        stick_p[1, k], _ = dead.param_vector(lib)
    live_p = np.stack([live.param_vector(cfg["herb"]), live.param_vector(cfg["woody"])])
    drv = cfg["driver"]
    return dict(
        stick_p=stick_p, stick_x=stick_x, live_p=live_p,
        reg_obs_hour=int(drv["RegObsHour"]),
        snow_trigger=int(drv["SNOWDAYS_TRIGGER"]),
        n_precip_queue=int(drv["nPrecipQueueDays"]),
        bp=float(cfg["dead"]["barometric_pressure_cal_cm3"]),
        config=cfg,
    )


def new_state(n_cells, params, n_live=1):
    """State of a freshly constructed and initialised NFDRS4 object (nf.cpp 243-324
    plus Set*HourParams / Set*GSIparams), for n_cells cells. n_live: number of live-fuel
    products (MaxGSI choices); each keeps its own MCHERB/MCWOOD (lmc) and
    herb state, everything else is shared."""
    lp = params["live_p"]
    ma_max = int(max(lp[HERB, live.L_MAPERIOD], lp[WOODY, live.L_MAPERIOD]))
    st = dict(
        stick_s=np.zeros((n_cells, 3, dead.NS)),
        stick_n=np.zeros((n_cells, 3, 4, NMAX)),
        drv=np.zeros((n_cells, ND)),
        ring=np.full((n_cells, 3, 24), NORECORD),  # temp_f, rh, ppt_in; Init pushes NORECORD
        qp=np.zeros((n_cells, params["n_precip_queue"])),
        qg=np.zeros((n_cells, 2, ma_max)),
        lfm=np.zeros((n_cells, 2, 3)),
        herb=np.zeros((n_cells, n_live, 4)),
        lmc=np.zeros((n_cells, n_live, 2)),        # MCHERB, MCWOOD per live product
    )
    s0 = np.zeros((3, dead.NS))
    n0 = np.zeros((3, 4, NMAX))
    for k in range(3):
        dead.init_stick(params["stick_p"][1, k], s0[k], n0[k])
    st["stick_s"][:] = s0
    st["stick_n"][:] = n0
    d = st["drv"]
    d[:, D_PREV_YEAR] = -999
    d[:, D_YDAY] = -999
    d[:, D_LAST_H] = np.nan        # C++: UTCTime() = "now", later than any input
    d[:, D_LAST_DAILY_H] = np.nan
    # MCHERB/MCWOOD = GetMinLFMVal() at Init (30, 60), then clamped by Set*GSIparams
    st["lmc"][:, :, HERB] = min(max(30.0, lp[HERB, live.L_MINLFM]), lp[HERB, live.L_MAXLFM])
    st["lmc"][:, :, WOODY] = min(max(60.0, lp[WOODY, live.L_MINLFM]), lp[WOODY, live.L_MAXLFM])
    st["lfm"][:, :, live.LS_LAST] = np.nan  # C++ lastUpdateTime = 0: no gap handling
    st["herb"][:, :, live.HS_LAST_HERB] = -1.0
    return st


def run_cells(state, params, t_f, rh, ppt_in, solar, snow, start_hour, lst_offset, lat,
              is_annual, max_gsi=None):
    """Advance `state` through len(hours) hours for every cell; return
    (dead, live): dead[k, cell, hour] = MC1, MC10, MC100 (%), live[k, cell, hour] =
    MCHERB, MCWOOD (%), GSI, all float64, NaN where the hour was skipped.

    t_f, rh, ppt_in, solar, snow: (cells, hours) in NFDRS4 units (snow 1/0, NaN = no
    snow). start_hour: first hour, UTC hours since 1970-01-01. lst_offset (h),
    lat (deg), is_annual (bool): per cell. max_gsi: optional per-cell MaxGSI for herb and
    woody; NaN or None keeps the configured constant. Several live products: max_gsi of
    shape (products, cells), the state made with new_state(..., n_live=products); live is
    then live[p, k, cell, hour]. Dead fuels and GSI do not depend on MaxGSI."""
    n_cells, n_hours = t_f.shape
    one = max_gsi is None or np.ndim(max_gsi) == 1
    max_gsi = (np.full((1, n_cells), np.nan) if max_gsi is None
               else np.atleast_2d(np.asarray(max_gsi, dtype=np.float64)))
    if state["herb"].shape[1] != max_gsi.shape[0]:
        raise ValueError(f"state has {state['herb'].shape[1]} live products, max_gsi {max_gsi.shape[0]}")
    out_dead = np.empty((3, n_cells, n_hours))
    out_live = np.empty((max_gsi.shape[0], 3, n_cells, n_hours))
    run(np.ascontiguousarray(t_f, dtype=np.float64), np.ascontiguousarray(rh, dtype=np.float64),
        np.ascontiguousarray(ppt_in, dtype=np.float64),
        np.ascontiguousarray(solar, dtype=np.float64),
        np.ascontiguousarray(snow, dtype=np.float64), np.int64(start_hour),
        np.asarray(lst_offset, dtype=np.int64), np.asarray(lat, dtype=np.float64),
        np.asarray(is_annual, dtype=np.bool_), max_gsi,
        params["stick_p"], params["stick_x"], params["live_p"], params["reg_obs_hour"],
        params["snow_trigger"], params["bp"],
        state["stick_s"], state["stick_n"], state["drv"], state["ring"], state["qp"],
        state["qg"], state["lfm"], state["herb"], state["lmc"], out_dead, out_live)
    return out_dead, (out_live[0] if one else out_live)


# --------------------------------------------------------------------- the kernel

@njit(cache=True)
def civil_from_days(z):
    """Days since 1970-01-01 -> (year, month, day), proleptic Gregorian."""
    z += 719468
    era = (z if z >= 0 else z - 146096) // 146097
    doe = z - era * 146097
    yoe = (doe - doe // 1460 + doe // 36524 - doe // 146096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + 3 if mp < 10 else mp - 9
    if m <= 2:
        y += 1
    return y, m, d


@njit(cache=True)
def calc_julian_day(year, month0, day):
    """CalcJulianDay(year, Month - 1, Day), nf.cpp 369-387."""
    days_of_month = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
    doy = 0
    for m in range(month0):
        doy += days_of_month[m]
    doy += day
    leap = year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)
    if leap and month0 >= 2:
        doy += 1
    return doy


@njit(cache=True)
def x_days_precip(qp, head, count, n_days):
    """GetXDaysPrecipitation, nf.cpp 1584-1598: sum of the last n_days entries."""
    cap = qp.shape[0]
    start = 0 if n_days >= count else count - n_days
    val = 0.0
    for k in range(start, count):
        val += qp[(head + k) % cap]
    return val


@njit(cache=True)
def reinit(stick_p, stick_s, stick_n, drv, ring, live_p, lmc):
    """NFDRS4::Init(..., isReinit = true), nf.cpp 278-324. The live objects, the
    90-day precip queue and the update clocks are kept. The dead sticks are rebuilt
    by initDeadFuelMoisture1/10/100, which reset them to the library parameters
    (dead.library_params), so the stick parameters set by Set*HourParams are lost
    from here on (D_REINIT = 1 selects stick_p[1])."""
    for k in range(3):
        dead.init_stick(stick_p[1, k], stick_s[k], stick_n[k])
    drv[D_REINIT] = 1.
    for p in range(lmc.shape[0]):
        lmc[p, HERB] = live_p[p, HERB, live.L_MINLFM]
        lmc[p, WOODY] = live_p[p, WOODY, live.L_MINLFM]
    drv[D_PREV_YEAR] = -999
    drv[D_YDAY] = -999
    drv[D_GSI] = 0.0
    drv[D_NSNOW] = 0.
    for v in range(3):  # 24 NORECORDs pushed; the window is then all NORECORD
        for h in range(24):
            ring[v, h] = NORECORD


@njit(cache=True)
def update(h, year, month, day, hour, temp_f, rh, ppt_in, solar, snow_day, lat,
           is_annual, stick_p, stick_x, live_p, reg_obs_hour, snow_trigger, bp,
           stick_s, stick_n, drv, ring, qp, qg, lfm, herb, lmc, work, mc):
    """NFDRS4::Update(Year, Month, Day, Hour, Temp, RH, PPTAmt, SolarRad, WS, SnowDay),
    nf.cpp 537-714, for one cell. h is the LST hour since 1970 (the C++ builds its
    UTCTime from the LST date/hour, so its timestamps are LST). live_p[p], herb[p] and
    lmc[p] are live product p: only MaxGSI differs between products, and
    it enters only CalcRunningAvgHerbFM/WoodyFM, so everything else is computed once."""
    julian = calc_julian_day(year, month - 1, day)
    # nf.cpp 540-547: re-init after a gap of more than 30 days or a year jump
    if drv[D_PREV_YEAR] > 0 and drv[D_YDAY] > 0:
        prev_year = drv[D_PREV_YEAR]
        if (year < prev_year or year > prev_year + 1
                or 365 * (year - prev_year) + julian - drv[D_YDAY] > 30):
            reinit(stick_p, stick_s, stick_n, drv, ring, live_p, lmc)
    # nf.cpp 550-556: herb state reset when the Julian day wraps (or first call)
    if julian < drv[D_YDAY] or drv[D_YDAY] < 0:
        for p in range(herb.shape[0]):
            live.reset_herb(herb[p])
    drv[D_PREV_YEAR] = year

    # nf.cpp 558-576: unit conversion and snow override for the sticks
    temp = (temp_f - 32.0) * 5.0 / 9.0
    nelrh = rh / 100.0
    nelsr = solar
    nelppt = ppt_in * 2.54
    neltemp = np.floor(temp * 100 + 0.5) / 100
    if snow_day:
        neltemp = 0.
        nelrh = 0.999
        nelsr = 0.
        nelppt = 0.

    # nf.cpp 577-610: dead sticks (1000-hr omitted)
    pset = int(drv[D_REINIT])
    for k in range(3):
        dead.update_at(stick_p[pset, k], stick_x[k], stick_s[k], stick_n[k], h,
                       neltemp, nelrh, nelsr, nelppt, bp, work)
        mc[k] = dead.median_radial_moisture(stick_p[pset, k], stick_n[k], work[0]) * 100

    # nf.cpp 615-669: 24 h rings (NORECORD for missing hours), min/max and pcp24
    head = int(drv[D_RING_HEAD])
    if not np.isnan(drv[D_LAST_H]):
        hours_diff = int(h - drv[D_LAST_H])
        for _ in range(min(hours_diff - 1, 24)):
            for v in range(3):
                ring[v, head] = NORECORD
            head = (head + 1) % 24
    ring[0, head] = ppt_in
    ring[1, head] = temp_f
    ring[2, head] = rh
    head = (head + 1) % 24
    drv[D_RING_HEAD] = head
    min_rh = NORECORD
    min_temp = NORECORD
    max_temp = NORECORD
    pcp24 = 0.0
    for j in range(24):  # front (oldest) to back, as the deque iterates
        i = (head + j) % 24
        t = ring[1, i]
        if t != NORECORD:
            max_temp = t if max_temp == NORECORD else max(max_temp, t)
            min_temp = t if min_temp == NORECORD else min(min_temp, t)
        r = ring[2, i]
        if r != NORECORD:
            min_rh = r if min_rh == NORECORD else min(min_rh, r)
        p = ring[0, i]
        if p != NORECORD:
            pcp24 += p

    # nf.cpp 671-706: live fuels once a day at RegObsHour
    if hour == reg_obs_hour:
        if snow_day:
            drv[D_NSNOW] += 1
        else:
            drv[D_NSNOW] = 0
        qhead = int(drv[D_QP_HEAD])
        qcount = int(drv[D_QP_COUNT])
        qcap = qp.shape[0]
        if not np.isnan(drv[D_LAST_DAILY_H]):
            days = int((h - drv[D_LAST_DAILY_H]) / 24.0)
            if days > 1:  # gap: insert zeros
                for _ in range(min(days - 1, qcap)):
                    if qcount == qcap:
                        qhead = (qhead + 1) % qcap
                        qcount -= 1
                    qp[(qhead + qcount) % qcap] = 0.0
                    qcount += 1
        if qcount == qcap:
            qhead = (qhead + 1) % qcap
            qcount -= 1
        qp[(qhead + qcount) % qcap] = pcp24
        qcount += 1
        drv[D_QP_HEAD] = qhead
        drv[D_QP_COUNT] = qcount
        for o in range(2):  # HerbFM.Update, WoodyFM.Update (MaxGSI not used)
            rt = x_days_precip(qp, qhead, qcount, int(live_p[0, o, live.L_NPRECIPDAYS]))
            live.lfm_update(live_p[0, o], qg[o], lfm[o], temp_f, max_temp, min_temp, rh,
                            min_rh, julian, rt, lat, h)
        drv[D_GSI] = live.running_avg_gsi(qg[HERB], int(lfm[HERB, live.LS_HEAD]),
                                          int(lfm[HERB, live.LS_COUNT]))
        snow_flag = drv[D_NSNOW] >= snow_trigger
        avg_woody = live.running_avg_gsi(qg[WOODY], int(lfm[WOODY, live.LS_HEAD]),
                                         int(lfm[WOODY, live.LS_COUNT]))
        for p in range(lmc.shape[0]):
            lmc[p, HERB] = live.herb_moisture(live_p[p, HERB], drv[D_GSI], snow_flag, herb[p],
                                              is_annual)
            lmc[p, WOODY] = live.woody_moisture(live_p[p, WOODY], avg_woody, snow_flag)
        drv[D_LAST_DAILY_H] = h

    drv[D_YDAY] = julian
    drv[D_LAST_H] = h


@njit(parallel=True, cache=True)
def run(t_f, rh, ppt_in, solar, snow, start_hour, lst_offset, lat, is_annual, max_gsi,
        stick_p, stick_x, live_p, reg_obs_hour, snow_trigger, bp,
        stick_s, stick_n, drv, ring, qp, qg, lfm, herb, lmc, out_dead, out_live):
    n_cells, n_hours = t_f.shape
    n_live = max_gsi.shape[0]
    for c in prange(n_cells):
        work = np.empty((6, NMAX))
        mc = np.empty(3)
        lp = np.empty((n_live,) + live_p.shape)   # per product and cell MaxGSI (NaN: the constant)
        for p in range(n_live):
            lp[p] = live_p
            if not np.isnan(max_gsi[p, c]):
                lp[p, HERB, live.L_MAXGSI] = max_gsi[p, c]
                lp[p, WOODY, live.L_MAXGSI] = max_gsi[p, c]
        for k in range(n_hours):
            if (np.isnan(t_f[c, k]) or np.isnan(rh[c, k]) or np.isnan(ppt_in[c, k])
                    or np.isnan(solar[c, k])):
                for v in range(3):
                    out_dead[v, c, k] = np.nan
                    for p in range(n_live):
                        out_live[p, v, c, k] = np.nan
                continue
            h = start_hour + k + lst_offset[c]  # LST hours since 1970
            days = h // 24
            year, month, day = civil_from_days(days)
            hour = h - days * 24
            snow_day = snow[c, k] == 1.0
            update(
                h, year, month, day, hour, t_f[c, k], rh[c, k], ppt_in[c, k],
                solar[c, k], snow_day, lat[c], is_annual[c], stick_p, stick_x, lp,
                reg_obs_hour, snow_trigger, bp, stick_s[c], stick_n[c], drv[c], ring[c],
                qp[c], qg[c], lfm[c], herb[c], lmc[c], work, mc)
            for v in range(3):
                out_dead[v, c, k] = mc[v]
            for p in range(n_live):
                out_live[p, 0, c, k] = lmc[c, p, HERB]
                out_live[p, 1, c, k] = lmc[c, p, WOODY]
                out_live[p, 2, c, k] = drv[c, D_GSI]
