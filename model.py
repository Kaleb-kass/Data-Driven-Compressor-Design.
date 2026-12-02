"""Crank-angle model of a propane reciprocating compressor with pressure-driven valves.

One cylinder is one control volume. Mass and energy balances are integrated over crank
angle with CoolProp properties, so the P-V loop, the valve lifts and the valve pressure
losses follow from the pressures instead of being prescribed. SI units throughout.
"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import CoolProp.CoolProp as CP

FLUID = "R290"


@dataclass(frozen=True)
class Compressor:
    bore: float                # m
    stroke: float              # m
    rod: float                 # connecting rod length, m
    cylinders: int
    rpm: float
    clearance: float           # clearance volume / swept volume
    a_suc: float               # effective suction valve area (Cd*A, full lift) / piston area
    a_dis: float               # same for the discharge valve
    heat_frac: float           # share of electrical input that heats the suction gas
    eta_em: float              # electro-mechanical efficiency
    p_loss0: float             # constant loss, W
    crack_suc: float = 2e3     # pressure difference that starts to open the valve, Pa
    crack_dis: float = 5e3
    full_suc: float = 10e3     # extra pressure difference to full lift, Pa
    full_dis: float = 30e3
    c_ht: float = 0.7          # Annand heat transfer coefficient; 0 = adiabatic cylinder

    def __post_init__(self):
        if min(self.bore, self.stroke, self.rod, self.rpm, self.a_suc, self.a_dis, self.eta_em,
               self.full_suc, self.full_dis) <= 0:
            raise ValueError("Geometry, speed, valve areas, lift ranges and efficiency must be positive.")
        if self.rod <= self.stroke / 2:
            raise ValueError("Connecting rod must be longer than the crank radius (stroke/2).")
        if self.cylinders < 1 or not 0 < self.clearance < 0.5:
            raise ValueError("Need at least one cylinder and a clearance ratio between 0 and 0.5.")
        if not 0 <= self.heat_frac < 1 or min(self.crack_suc, self.crack_dis) < 0:
            raise ValueError("Heat fraction must be in [0, 1) and cracking pressures >= 0.")

    @property
    def piston_area(self):
        return np.pi / 4 * self.bore ** 2

    @property
    def swept(self):
        return self.piston_area * self.stroke

    def volume(self, theta):
        """Cylinder volume from slider-crank kinematics; theta = 0 at top dead centre."""
        r = self.stroke / 2
        x = r * (1 - np.cos(theta)) + self.rod - np.sqrt(self.rod ** 2 - (r * np.sin(theta)) ** 2)
        return self.clearance * self.swept + self.piston_area * x


def lift(dp, crack, full):
    """Quasi-steady valve lift (0 to 1) set by the pressure difference across the valve."""
    return min(max((dp - crack) / full, 0.0), 1.0)


def p_sat(t_c):
    return CP.PropsSI("P", "T", t_c + 273.15, "Q", 1, FLUID)


def _orifice(area, lft, rho_up, dp):
    return area * lft * (2.0 * rho_up * dp) ** 0.5 if lft > 0.0 else 0.0


@lru_cache(maxsize=1)
def _state():
    s = CP.AbstractState("HEOS", FLUID)
    s.specify_phase(CP.iphase_gas)
    return s


def _integrate(c, p_s, p_d, t_s, steps=720, max_cycles=40, tol=1e-6, start=None):
    """March one cylinder to a periodic cycle. Returns arrays over the last cycle."""
    st = _state()
    rho_s = CP.PropsSI("D", "P", p_s, "T", t_s, FLUID)
    h_s = CP.PropsSI("H", "P", p_s, "T", t_s, FLUID)
    dth = 2 * np.pi / steps
    dt = dth / (2 * np.pi * c.rpm / 60)
    th = np.arange(steps + 1) * dth
    vol = c.volume(th).tolist()
    as_, ad_ = c.a_suc * c.piston_area, c.a_dis * c.piston_area
    # Annand: h = c_ht (k/D) Re^0.7, Re = rho * mean piston speed * D / mu; k and mu at the cylinder inlet
    mu, k = CP.PropsSI("V", "P", p_s, "T", t_s, FLUID), CP.PropsSI("L", "P", p_s, "T", t_s, FLUID)
    c_h = c.c_ht * k / c.bore * (2 * c.stroke * c.rpm / 60 * c.bore / mu) ** 0.7

    def rates(m, t, v, dv, tw):
        rho = m / v
        st.update(CP.DmassT_INPUTS, rho, t)
        p = st.p()
        cv, dpdt = st.cvmass(), st.first_partial_deriv(CP.iP, CP.iT, CP.iDmass)
        u, h = st.umass(), st.hmass()
        ls = lift(p_s - p, c.crack_suc, c.full_suc)
        ld = lift(p - p_d, c.crack_dis, c.full_dis)
        mi = _orifice(as_, ls, rho_s, p_s - p)
        mo = _orifice(ad_, ld, rho, p - p_d)
        dm = mi - mo
        # du = cv dT + (p - T dp/dT)/rho^2 drho; drho from the mass and volume change
        drho = (dm - rho * dv) / v
        ha = c_h * rho ** 0.7 * (2 * c.piston_area + 4 * v / c.bore)  # head, piston and liner area
        dudt = (mi * (h_s - u) - mo * (h - u) - p * dv + ha * (tw - t)) / m
        d_t = (dudt - (p - t * dpdt) / rho ** 2 * drho) / cv
        return dm, d_t, p, ls, ld, mi, mo, mo * h, ha, ha * t

    # start at top dead centre, filled with gas at discharge pressure
    if start is None:
        t = t_s * (p_d / p_s) ** 0.12
        m = CP.PropsSI("D", "P", p_d, "T", t, FLUID) * vol[0]
        tw = 0.5 * (t_s + t)
    else:
        m, t, tw = start
    last, done = None, False
    for _ in range(max_cycles):
        out = np.empty((steps, 8))
        for i in range(steps):
            v0, v1 = vol[i], vol[i + 1]
            dv = (v1 - v0) / dt
            k1 = rates(m, t, v0, dv, tw)
            k2 = rates(m + k1[0] * dt, t + k1[1] * dt, v1, dv, tw)
            out[i] = (k1[2], k1[3], k1[4], 0.5 * (k1[5] + k2[5]), 0.5 * (k1[6] + k2[6]),
                      0.5 * (k1[7] + k2[7]), 0.5 * (k1[8] + k2[8]), 0.5 * (k1[9] + k2[9]))
            m += 0.5 * (k1[0] + k2[0]) * dt
            t += 0.5 * (k1[1] + k2[1]) * dt
        m_in, m_out = out[:, 3].sum() * dt, out[:, 4].sum() * dt
        done = last is not None and abs(m_in - last) < tol * m_in and abs(m_in - m_out) < tol * m_in
        # wall temperature for zero net heat over the cycle
        tw_new = out[:, 7].sum() / out[:, 6].sum() if c.c_ht > 0 else tw
        done = done and abs(tw_new - tw) < 0.01
        last = m_in
        if done:
            break
        tw = tw_new
    return dict(theta=th[:-1], volume=np.array(vol[:-1]), pressure=out[:, 0], lift_suc=out[:, 1],
                lift_dis=out[:, 2], m_cycle=m_in, m_out=m_out,
                h_out=out[:, 5].sum() / max(out[:, 4].sum(), 1e-30), h_s=h_s, converged=bool(done), end=(m, t, tw), t_wall=tw)


def simulate(c, te, tc, t_suc, steps=720):
    """Run one operating point. te, tc, t_suc in degC. Returns a dict of results."""
    if tc <= te:
        raise ValueError("Condensing temperature must exceed evaporating temperature.")
    if t_suc <= te:
        raise ValueError("Suction gas must be superheated (above the evaporating temperature).")
    p_s, p_d = p_sat(te), p_sat(tc)
    t1 = t_suc + 273.15
    h1 = CP.PropsSI("H", "P", p_s, "T", t1, FLUID)
    s1 = CP.PropsSI("S", "P", p_s, "T", t1, FLUID)
    rho1 = CP.PropsSI("D", "P", p_s, "T", t1, FLUID)
    h_is = CP.PropsSI("H", "P", p_d, "S", s1, FLUID)
    rev = c.rpm / 60

    h_in, start, prev = h1, None, None
    for _ in range(25):
        t_in = CP.PropsSI("T", "P", p_s, "H", h_in, FLUID)
        r = _integrate(c, p_s, p_d, t_in, steps, start=start)
        start = r["end"]
        m_dot = r["m_cycle"] * rev * c.cylinders
        if not m_dot > 0:
            raise ValueError("No flow: clearance or valve losses are too large for this pressure ratio.")
        pv, vv = np.append(r["pressure"], r["pressure"][0]), np.append(r["volume"], r["volume"][0])
        w_ind = -np.sum(0.5 * (pv[1:] + pv[:-1]) * np.diff(vv))  # work on the gas per cycle
        p_ind = w_ind * rev * c.cylinders
        p_el = p_ind / c.eta_em + c.p_loss0
        new = h1 + c.heat_frac * p_el / m_dot
        gap = new - h_in
        if abs(gap) < 5.0:  # J/kg
            break
        if prev is None or gap == prev[1]:
            step = 0.8 * gap
        else:  # secant
            step = -gap * (h_in - prev[0]) / (gap - prev[1])
        prev = (h_in, gap)
        h_in += step if abs(step) < 3 * abs(gap) else 0.8 * gap
        if not h1 - 1.0 <= h_in < h1 + 6e5:
            raise ValueError("Suction heating did not converge: reduce the heat fraction.")
    else:
        raise ValueError("Suction heating did not converge: reduce the heat fraction.")
    r.update(p_s=p_s, p_d=p_d, pressure_ratio=p_d / p_s, m_dot=m_dot, power_ind=p_ind, power_el=p_el,
             eta_vol=m_dot / (rho1 * c.swept * rev * c.cylinders), eta_global=m_dot * (h_is - h1) / p_el,
             t_suc_heated=t_in - 273.15, h1=h1, rho1=rho1,
             t_dis=CP.PropsSI("T", "P", p_d, "H", r["h_out"], FLUID) - 273.15,
             # shell outlet if no heat leaves to the surroundings: all electrical power stays in the gas
             t_dis_shell=CP.PropsSI("T", "P", p_d, "H", h1 + p_el / m_dot, FLUID) - 273.15)
    return r


def capacity(res, tc, t_liq):
    """Cooling capacity [W] for a liquid temperature t_liq [degC] before the expansion valve."""
    if t_liq >= tc:
        h_liq = CP.PropsSI("H", "T", t_liq + 273.15, "Q", 0, FLUID)
    else:
        h_liq = CP.PropsSI("H", "T", t_liq + 273.15, "P", p_sat(tc), FLUID)
    return res["m_dot"] * (res["h1"] - h_liq)
