"""Nelson dead fuel moisture stick: line-by-line port of the NFDRS4 library's
deadfuelmoisture.cpp ("dfm.cpp" below).

One stick is a parameter vector `p` (indices P_*), its radial node distances `x`,
a scalar state vector `s` (indices S_*) and node arrays `n[k, i]` (k = W, SAT, T, D:
moisture, fibre saturation, temperature, bound-water diffusivity). The driver keeps
these for every cell, so one stick of one cell is p[...], s[cell, stick, :] and
n[cell, stick, :, :].

Only the code paths NFDRS4 uses are ported: precipitation passed as an amount
(prcpAsAmnt = true), random seed 0 (no perturbation), and the parameters set by
initializeParameters(). Rainstorm, Rainfall2 and the rai0 ramp are kept behind
their flags, which the library sets to false.
"""

import numpy as np
from numba import njit

# Physical constants, dfm.cpp 56-79.
Aks = 2.0e-13
Ap = 0.000772
Aw = 0.8
Hfs = 0.99
Kelvin = 273.2
Pi = 3.141592654
Pr = 0.7
Sc = 0.58
Smv = 94.743
St = 72.8
Tcd = 6.
Tcn = 3.
Thdiff = 8.0
Wl = 0.0023
Srf = 14.82052
Wsf = 4.60517
Hrd = 0.116171
Hrn = 0.112467
Sir = 0.0714285
Scr = 0.285714

NMAX = 15  # maximum radial nodes supported (sticks use 11)

# Stick parameters p[...]
(P_RADIUS, P_NODES, P_MSTEPS, P_DSTEPS, P_HC, P_STCA, P_STCD, P_WMX, P_DENSITY,
 P_RAI0, P_RAI1, P_STV, P_WFILMK, P_RAINFALL2, P_RAINSTORM, P_RAMP_RAI0,
 P_DX, P_WMAX, P_HWF, P_AMLF, P_CAPF, P_VF) = range(22)
NP = 22

# Stick scalar state s[...] (dfm.h members that persist between update() calls)
(S_TA0, S_TA1, S_HA0, S_HA1, S_SV0, S_SV1, S_RA1, S_BP0, S_BP1, S_HF, S_WSA,
 S_RDUR, S_UPDATES, S_OBSTIME) = range(14)
NS = 14

# Node arrays n[k, i]
W, SAT, T, D = 0, 1, 2, 3

# DFM states, dfm.h 182-192 (only the ones update() branches on are used)
ST_NONE, ST_ADS, ST_DES, ST_COND1, ST_COND2, ST_EVAP = 0, 1, 2, 3, 4, 5
ST_RAIN1, ST_RAIN2, ST_STORM, ST_STAG = 6, 7, 8, 9


def library_params(radius, nodes=-1):
    """Parameters set by initializeParameters(radius, name, numNodes), dfm.cpp 821-846
    and 426-563. These are also what a stick reverts to on NFDRS4 re-init
    (initDeadFuelMoisture1/10/100, dfm.cpp 285-326)."""
    if nodes <= 0:  # deriveStickNodes, dfm.cpp 555-563
        nodes = int(10.727 + 0.1746 / radius)
        if nodes % 2 == 0:
            nodes += 1
    return dict(
        radius=radius,
        nodes=nodes,
        moisture_steps=int(9.8202 + 26.865 / radius ** 1.4),     # dfm.cpp 485-489
        diffusivity_steps=int(4.777 + 2.496 / radius ** 1.3),    # dfm.cpp 456-460
        planar_heat_transfer_rate=0.2195 + 0.05260 / radius ** 2.5,  # 508-512
        adsorption_rate=0.06 + 0.006126 / radius ** 2.6,          # 426-431
        rainfall_runoff_factor=0.02822 + 0.1056 / radius ** 2.2,  # 529-533
        stick_length=41.0,
        stick_density=0.400,
        water_film_contribution=0.0,
        max_local_moisture=0.60,
        desorption_rate=0.06,
        rainfall_adjustment_factor=0.5,
        storm_transition_value=9999.,
        allow_rainfall2=False,
        allow_rainstorm=False,
        ramp_rai0=False,
    )


def param_vector(d):
    """Pack a parameter dict into p[...] plus node distances x[...].

    The optimisation factors are those initializeStick() (dfm.cpp 947-1053) computes
    inside initializeParameters(), i.e. with the library stick density 0.400 and the
    radius-derived heat transfer rate. NFDRS4's Set*HourParams() change density,
    adsorption, desorption and max local moisture afterwards without calling
    initializeStick() again, so the factors keep the library values."""
    radius, nodes = d["radius"], int(d["nodes"])
    if nodes > NMAX:
        raise ValueError(f"stick nodes {nodes} > NMAX {NMAX}")
    lib = library_params(radius, nodes)
    density0 = lib["stick_density"]
    hc = lib["planar_heat_transfer_rate"]
    length = lib["stick_length"]
    p = np.zeros(NP)
    p[P_RADIUS] = radius
    p[P_NODES] = nodes
    p[P_MSTEPS] = d["moisture_steps"]
    p[P_DSTEPS] = d["diffusivity_steps"]
    p[P_HC] = d["planar_heat_transfer_rate"]
    p[P_STCA] = d["adsorption_rate"]
    p[P_STCD] = d["desorption_rate"]
    p[P_WMX] = d["max_local_moisture"]
    p[P_DENSITY] = d["stick_density"]
    p[P_RAI0] = d["rainfall_runoff_factor"]
    p[P_RAI1] = d["rainfall_adjustment_factor"]
    p[P_STV] = d["storm_transition_value"]
    p[P_WFILMK] = d["water_film_contribution"]
    p[P_RAINFALL2] = d["allow_rainfall2"]
    p[P_RAINSTORM] = d["allow_rainstorm"]
    p[P_RAMP_RAI0] = d["ramp_rai0"]
    dx = radius / float(nodes - 1)                          # dfm.cpp 957
    p[P_DX] = dx
    p[P_WMAX] = (1. / density0) - (1. / 1.53)               # dfm.cpp 961
    hwf = 0.622 * hc * (Pr / Sc) ** 0.667                    # dfm.cpp 1038
    p[P_HWF] = hwf
    p[P_AMLF] = hwf / (0.24 * density0 * radius)             # dfm.cpp 1041
    rcav = 0.5 * Aw * Wl                                     # dfm.cpp 1044-1046
    p[P_CAPF] = 3600. * Pi * St * rcav * rcav / (16. * radius * radius * length * density0)
    p[P_VF] = St / (density0 * Wl * Scr)                     # dfm.cpp 1051
    x = np.zeros(NMAX)                                       # dfm.cpp 981-987
    for i in range(nodes - 1):
        x[i] = radius - (dx * i)
    x[nodes - 1] = 0.0
    return p, x


@njit(cache=True)
def diffusivity(p, s, n, bp):
    """Bound water diffusivity at each node, dfm.cpp 583-674."""
    nodes = int(p[P_NODES])
    density = p[P_DENSITY]
    hf = s[S_HF]
    wsa = s[S_WSA]
    for i in range(nodes):
        tk = n[T, i] + 273.2
        qv = 13550. - 10.22 * tk
        cpv = 7.22 + .002374 * tk + 2.67e-07 * tk * tk
        dv = 0.22 * 3600. * (0.0242 / bp) * (tk / 273.2) ** 1.75
        ps1 = 0.0000239 * np.exp(20.58 - (5205. / tk))
        c1 = 0.1617 - 0.001419 * n[T, i]
        c2 = 0.4657 + 0.003578 * n[T, i]
        dhdm = 0.0
        if n[W, i] < wsa:
            wc = n[W, i]
            if c2 != 1. and hf < 1.0 and c1 != 0.0 and c2 != 0.0:
                dhdm = (1.0 - hf) * (-np.log(1.0 - hf)) ** (1.0 - c2) / (c1 * c2)
        else:
            wc = wsa
            if c2 != 1. and Hfs < 1.0 and c1 != 0.0 and c2 != 0.0:
                dhdm = (1.0 - Hfs) * Wsf ** (1.0 - c2) / (c1 * c2)
        daw = 1.3 - 0.64 * wc
        svaw = 1. / daw
        vfaw = svaw * wc / (0.685 + svaw * wc)
        vfcw = (0.685 + svaw * wc) / ((1.0 / density) + svaw * wc)
        rfcw = 1.0 - np.sqrt(1.0 - vfcw)
        fac = 1.0 / (rfcw * vfcw)
        con = 1.0 / (2.0 - vfaw)
        qw = 5040. * np.exp(-14.0 * wc)
        e = (qv + qw - cpv * tk) / 1.2
        dvpr = 18.0 * 0.016 * (1.0 - vfcw) * dv * ps1 * dhdm / (density * 1.987 * tk)
        n[D, i] = dvpr + 3600. * 0.0985 * con * fac * np.exp(-e / (1.987 * tk))


@njit(cache=True)
def init_stick(p_lib, s, n):
    """State after initializeStick() (dfm.cpp 947-1053) and initializeEnvironment()
    (dfm.cpp 780-811) with the library parameters `p_lib`, plus zero() (dfm.cpp
    2280-2341) for the update counter and rain duration.

    In NFDRS4 the stick's last initializeStick() always runs with the library
    parameters (max local moisture 0.60, density 0.400): in Set*HourParams() via
    initializeParameters(), and in initDeadFuelMoisture1/10/100() (dfm.cpp 285-326),
    whose setMoisture(0.2f) is overwritten by the initializeStick() that follows.
    So the start is 0.5 * 0.60 = 0.30 g/g at 20 degC at every node."""
    nodes = int(p_lib[P_NODES])
    wi = 0.5 * p_lib[P_WMX]
    s[S_TA0] = s[S_TA1] = 20.
    s[S_HA0] = s[S_HA1] = 0.20
    s[S_SV0] = s[S_SV1] = 0.0 / Smv
    s[S_RA1] = 0.
    s[S_BP0] = s[S_BP1] = 0.0218  # default bp, dfm.h 407
    s[S_HF] = 0.20 if 0.20 <= Hfs else Hfs
    s[S_WSA] = wi + .1
    s[S_RDUR] = 0.
    s[S_UPDATES] = 0.
    for i in range(NMAX):
        n[W, i] = wi if i < nodes else 0.
        n[SAT, i] = 0.
        n[T, i] = 20.0 if i < nodes else 0.
        n[D, i] = 0.
    diffusivity(p_lib, s, n, s[S_BP0])


@njit(cache=True)
def median_radial_moisture(p, n, work):
    """medianRadialMoisture(), dfm.cpp 1133-1143: the middle of the sorted node
    moistures (g/g)."""
    nodes = int(p[P_NODES])
    for i in range(nodes):
        work[i] = n[W, i]
    for i in range(1, nodes):  # insertion sort
        v = work[i]
        j = i - 1
        while j >= 0 and work[j] > v:
            work[j + 1] = work[j]
            j -= 1
        work[j + 1] = v
    return work[nodes // 2]


@njit(cache=True)
def update_at(p, x, s, n, hour, at, rh, sw, rcum, bpr, work):
    """update(year, month, day, hour, ...), dfm.cpp 1627-1686, with the date given as
    hours since 1970 (mkgmtime() is plain UTC arithmetic). The observation time is
    stored before the input checks, so a rejected update still moves the clock."""
    et = hour - s[S_OBSTIME]
    s[S_OBSTIME] = hour
    if s[S_UPDATES] == 0:
        et = 1.
    update(p, x, s, n, et, at, rh, sw, rcum, bpr, work)


@njit(cache=True)
def update(p, x, s, n, et, at, rh, sw, rcum, bpr, work):
    """update(et, at, rh, sW, rcum, bpr, prcpAsAmnt=true), dfm.cpp 1709-2230.

    at: air temperature (degC); rh: relative humidity (g/g); sw: solar (W/m2);
    rcum: this period's rainfall (cm); bpr: barometric pressure (cal/cm3).
    work: scratch array of shape (6, NMAX)."""
    nodes = int(p[P_NODES])
    dx = p[P_DX]
    wmx = p[P_WMX]
    s[S_UPDATES] += 1.

    # Input checks, dfm.cpp 1731-1799. (The regressive cumulative rainfall check is
    # skipped because precipitation is passed as an amount.)
    if et < 0.0000027:
        return
    if rh < 0.001 or rh > 1.0:
        return
    if at < -60. or at > 60.:
        return
    sw = 0.0 if sw < 0.0 else sw
    if sw > 2000.:
        return

    # dfm.cpp 1802-1850
    s[S_TA0] = s[S_TA1]
    s[S_HA0] = s[S_HA1]
    s[S_SV0] = s[S_SV1]
    s[S_BP0] = s[S_BP1]
    s[S_TA1] = at
    s[S_HA1] = rh
    s[S_SV1] = sw / Smv
    s[S_BP1] = bpr
    s[S_RA1] = rcum
    ta0, ta1 = s[S_TA0], s[S_TA1]
    ha0, ha1 = s[S_HA0], s[S_HA1]
    sv0, sv1 = s[S_SV0], s[S_SV1]
    bp0, bp1 = s[S_BP0], s[S_BP1]
    ra1 = s[S_RA1]
    rdur = 0.0 if ra1 < 0.0001 else s[S_RDUR]
    pptrate = ra1 / et / Pi
    mdt = et / p[P_MSTEPS]
    mdt_2 = mdt * 2.
    ddt = et / p[P_DSTEPS]
    rai0 = mdt * p[P_RAI0] * (1.0 - np.exp(-100. * pptrate))
    if ha1 < ha0:
        if p[P_RAMP_RAI0] != 0.:
            rai0 *= (1.0 - ((ha0 - ha1) / ha0))
        else:
            rai0 *= 0.15
    rai1 = mdt * p[P_RAI1] * pptrate

    hc = p[P_HC]
    wmax = p[P_WMAX]
    wold = work[0]
    sold = work[1]
    told = work[2]
    tv = work[3]
    to = work[4]
    tg = work[5]

    ddt_next = ddt
    tt = mdt
    nstep = 1
    # C++: for (int nstep=1; tt <= et; tt = nstep*m_mdt, nstep++). The increment
    # sets tt = 1*mdt again after the first pass, so the first step runs twice.
    while tt <= et:
        # dfm.cpp 1866-1896: environment interpolated to this step
        tfract = tt / et
        ta = ta0 + (ta1 - ta0) * tfract
        ha = ha0 + (ha1 - ha0) * tfract
        sv = sv0 + (sv1 - sv0) * tfract
        bp = bp0 + (bp1 - bp0) * tfract
        fsc = sv / Srf
        tka = ta + Kelvin
        tdw = 5205. / ((5205. / tka) - np.log(ha))
        tdp = tdw - Kelvin
        tsk = Tcn + Kelvin if fsc < 0.000001 else Tcd + Kelvin
        hr = Hrn if fsc < 0.000001 else Hrd
        sr = 0.0 if fsc < 0.000001 else Srf * fsc
        psa = 0.0000239 * np.exp(20.58 - (5205. / tka))
        pa = ha * psa
        psd = 0.0000239 * np.exp(20.58 - (5205. / tdw))
        rdur = (rdur + mdt) if ra1 > 0.0001 else 0.

        # dfm.cpp 1902-1939: stick surface temperature and humidity
        tfd = ta + (sr - hr * (ta - tsk + Kelvin)) / (hr + hc)
        qv = 13550. - 10.22 * (tfd + Kelvin)
        hw = (p[P_HWF] * Ap / 0.24) * qv / 18.
        n[T, 0] = tfd - (hw * (tfd - ta) / (hr + hc + hw))
        qw = 5040. * np.exp(-14. * n[W, 0])
        tkf = n[T, 0] + Kelvin
        gnu = 0.00439 + 0.00000177 * (338.76 - tkf) ** 2.1237
        c1 = 0.1617 - 0.001419 * n[T, 0]
        c2 = 0.4657 + 0.003578 * n[T, 0]
        wsa = c1 * Wsf ** c2
        s[S_WSA] = wsa
        wdiff = wmax - wsa
        wdiff = 0.000001 if wdiff < 0.000001 else wdiff
        ps1 = 0.0000239 * np.exp(20.58 - (5205. / tkf))
        p1 = pa + Ap * bp * (qv / (qv + qw)) * (tka - tkf)
        p1 = 0.000001 if p1 < 0.000001 else p1
        hf = p1 / ps1
        hf = Hfs if hf > Hfs else hf
        hf_log = -np.log(1. - hf)
        sem = c1 * hf_log ** c2

        # dfm.cpp 1948-2066: stick surface moisture content
        state = ST_NONE
        s_new = n[SAT, 0]
        w_new = n[W, 0]
        w_old = n[W, 0]
        if ra1 > 0.0:
            if p[P_RAINSTORM] != 0. and pptrate >= p[P_STV]:
                state = ST_STORM
                w_new = wmx
            else:
                if rdur < 1.0 or p[P_RAINFALL2] == 0.:
                    state = ST_RAIN1
                    w_new = w_old + rai0
                else:
                    state = ST_RAIN2
                    w_new = w_old + rai1
            s_new = (w_new - wsa) / wdiff
            n[T, 0] = tfd
            hf = Hfs
        else:
            if w_old > wsa:
                p1 = ps1
                hf = Hfs
                aml = p[P_AMLF] * (ps1 - psd) / bp
                if n[T, 0] <= tdp and p1 > psd:
                    aml = 0.
                w_new = w_old - aml * mdt_2
                if aml > 0.:
                    w_new -= (mdt * p[P_CAPF] / gnu)
                w_new = wmx if w_new > wmx else w_new
                s_new = (w_new - wsa) / wdiff
                if w_new > w_old:
                    state = ST_COND1
                elif w_new == w_old:
                    state = ST_STAG
                elif w_new < w_old:
                    state = ST_EVAP
            elif n[T, 0] <= tdp:
                state = ST_COND2
                aml = 0.0 if p1 > psd else p[P_AMLF] * (p1 - psd) / bp
                w_new = w_old - aml * mdt_2
                s_new = (w_new - wsa) / wdiff
            else:
                if w_old >= sem:
                    state = ST_DES
                    bi = p[P_STCD] * dx / n[D, 0]
                else:
                    state = ST_ADS
                    bi = p[P_STCA] * dx / n[D, 0]
                w_new = (n[W, 1] + bi * sem) / (1. + bi)
                s_new = 0.
        s[S_HF] = hf
        n[W, 0] = wmx if w_new > wmx else w_new
        n[SAT, 0] = 0.0 if s_new < 0. else s_new

        # dfm.cpp 2093-2100
        for i in range(nodes):
            wold[i] = n[W, i]
            sold[i] = n[SAT, i]
            told[i] = n[T, i]
            tv[i] = Thdiff * x[i]
            to[i] = n[D, i] * x[i]

        # dfm.cpp 2103-2191: propagate moisture
        if state != ST_STAG:
            for i in range(nodes):
                tg[i] = 0.0
                svp = (n[W, i] - wsa) / wdiff
                if svp >= Sir and svp <= Scr:
                    ak = Aks * (2. * np.sqrt(svp / Scr) - 1.)
                    tg[i] = (ak / (gnu * wdiff)) * x[i] * p[P_VF] * (Scr / svp) ** 1.5
            for i in range(1, nodes - 1):
                ae = tg[i + 1] / dx
                aw = tg[i - 1] / dx
                ar = x[i] * dx / mdt
                ap = ae + aw + ar
                v = (ae * sold[i + 1] + aw * sold[i - 1] + ar * sold[i]) / ap
                v = Sir if v > Sir else v
                n[SAT, i] = 0. if v < 0. else v
            n[SAT, nodes - 1] = n[SAT, nodes - 2]
            continuous_liquid = True
            for i in range(1, nodes - 1):
                if n[SAT, i] < Sir:
                    continuous_liquid = False
                    break
            if continuous_liquid:
                for i in range(1, nodes - 1):
                    v = wsa + n[SAT, i] * wdiff
                    v = wmx if v > wmx else v
                    n[W, i] = 0.0 if v < 0.0 else v
            else:
                for i in range(1, nodes - 1):
                    ae = to[i + 1] / dx
                    aw = to[i - 1] / dx
                    ar = x[i] * dx / mdt
                    ap = ae + aw + ar
                    v = (ae * wold[i + 1] + aw * wold[i - 1] + ar * wold[i]) / ap
                    v = wmx if v > wmx else v
                    n[W, i] = 0.0 if v < 0.0 else v
            n[W, nodes - 1] = n[W, nodes - 2]

        # dfm.cpp 2194-2208: propagate temperature
        for i in range(1, nodes - 1):
            ae = tv[i + 1] / dx
            aw = tv[i - 1] / dx
            ar = x[i] * dx / mdt
            ap = ae + aw + ar
            v = (ae * told[i + 1] + aw * told[i - 1] + ar * told[i]) / ap
            n[T, i] = 71. if v > 71. else v
        n[T, nodes - 1] = n[T, nodes - 2]

        # dfm.cpp 2211-2215
        if (ddt_next - tt) < (0.5 * mdt):
            diffusivity(p, s, n, bp)
            ddt_next += ddt

        tt = nstep * mdt
        nstep += 1
    s[S_RDUR] = rdur
