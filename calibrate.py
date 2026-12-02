"""Calibrate the model on published propane data, then test it on points left out of the fit.

Run: python calibrate.py   (writes data/calibration.json and figures/validation.png)

1. Secop NLE10CN, hermetic, 1 cylinder: manufacturer map (12 points) for the fit,
   5 standard rating points held out.
2. Bitzer 6G-40.2-40P, semi-hermetic, 6 cylinders: efficiency equations (8) and (9) published by
   Da Riva and Del Col, Int. J. Refrigeration 34 (2011) 752-763, doi:10.1016/j.ijrefrig.2010.12.013.
   Fitted at the corners of their superheated range (IHX tests); the interior is held out.
"""
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import least_squares

from model import Compressor, capacity, p_sat, simulate
import CoolProp.CoolProp as CP

HERE = Path(__file__).resolve().parent
D_SECOP = (4 * 10.09e-6 / math.pi) ** (1 / 3)  # bore = stroke is an assumption; only displacement is published

GEOMETRY = {
    "secop": dict(bore=D_SECOP, stroke=D_SECOP, rod=2.2 * D_SECOP, cylinders=1, rpm=2900),
    "bitzer": dict(bore=0.075, stroke=0.055, rod=2.2 * 0.055, cylinders=6, rpm=1450),
}
# fitted: clearance, suction valve area, heat fraction, electro-mechanical efficiency, loss / scale
X0 = [0.03, 0.04, 0.30, 0.80, 0.10]
LO = [0.005, 0.005, 0.0, 0.50, 0.0]
HI = [0.12, 0.30, 0.80, 0.98, 0.60]
P_SCALE = {"secop": 300.0, "bitzer": 20000.0}


def build(name, x, **over):
    c, a, hf, eta, loss = (float(v) for v in x)
    # discharge port taken as 0.7 of the suction port: the data cannot separate the two
    return Compressor(**GEOMETRY[name], clearance=c, a_suc=a, a_dis=0.7 * a, heat_frac=hf, eta_em=eta,
                      p_loss0=loss * P_SCALE[name], **over)


def load_secop():
    rows = [l for l in (HERE / "data" / "secop_nle10cn_r290.csv").read_text().splitlines() if not l.startswith("#")]
    pts = []
    for r in csv.DictReader(rows):
        pts.append(dict(set=r["set"], te=float(r["te"]), tc=float(r["tc"]), ts=float(r["t_suc"]),
                        tl=float(r["t_liq"]), q=float(r["capacity_W"]), p=float(r["power_W"]),
                        m=float(r["m_dot_kg_h"]) / 3600))
    return pts


def da_riva_del_col(te, tc, sh):
    """Published efficiencies (shell-inlet definition) -> mass flow and electrical power."""
    p1, p3 = p_sat(te), p_sat(tc)
    t1 = te + sh + 273.15
    eta_v = 0.913 * (1 + 14.42 * math.log10(sh) / 100) * math.exp(-0.076 * p3 / p1)
    ratio = 1.1 * math.exp(-1.678 * (tc + 273.15) / (te + 273.15) + 2.068)
    eta_g = eta_v / ratio
    rho1 = CP.PropsSI("D", "P", p1, "T", t1, "R290")
    h1, s1 = CP.PropsSI("H", "P", p1, "T", t1, "R290"), CP.PropsSI("S", "P", p1, "T", t1, "R290")
    g = GEOMETRY["bitzer"]
    vs = math.pi / 4 * g["bore"] ** 2 * g["stroke"] * g["cylinders"] * g["rpm"] / 60
    m = eta_v * rho1 * vs
    return m, m * (CP.PropsSI("H", "P", p3, "S", s1, "R290") - h1) / eta_g


def load_bitzer():
    pts = []
    for tc in (40.0, 45.0, 50.0, 55.0):
        for sh in (21.0, 28.0, 35.0):
            m, p = da_riva_del_col(0.0, tc, sh)
            fit = tc in (40.0, 55.0) and sh in (21.0, 35.0)
            pts.append(dict(set="map" if fit else "rating", te=0.0, tc=tc, ts=sh, m=m, p=p))
    return pts


def errors(name, x, pts):
    c = build(name, x)
    out = []
    for d in pts:
        r = simulate(c, d["te"], d["tc"], d["ts"])
        out.append((r["m_dot"] / d["m"] - 1, r["power_el"] / d["p"] - 1, r))
    return out


def fit(name, pts):
    train = [d for d in pts if d["set"] == "map"]

    def residual(x):
        try:
            return np.array([e for a in errors(name, x, train) for e in a[:2]])
        except ValueError:
            return np.full(2 * len(train), 1.0)

    s = least_squares(residual, X0, bounds=(LO, HI), x_scale=[0.03, 0.04, 0.3, 0.2, 0.2], diff_step=3e-2)
    return s.x


def stats(err, i):
    e = np.array([v[i] for v in err]) * 100
    return dict(mean_abs=round(float(np.abs(e).mean()), 2), max_abs=round(float(np.abs(e).max()), 2))


def main():
    result, plot = {}, []
    for name, pts in (("secop", load_secop()), ("bitzer", load_bitzer())):
        x = fit(name, pts)
        summary = {}
        for label, key in (("fit", "map"), ("held_out", "rating")):
            sub = [d for d in pts if d["set"] == key]
            err = errors(name, x, sub)
            summary[label] = dict(n=len(sub), mass_flow_pct=stats(err, 0), power_pct=stats(err, 1))
            for d, e in zip(sub, err):
                plot.append((name, key, d["m"], e[2]["m_dot"], d["p"], e[2]["power_el"]))
                assert e[2]["converged"], (name, d)
                if "q" in d:
                    d["q_model"] = capacity(e[2], d["tc"], d["tl"])
        if name == "secop":
            q = [abs(d["q_model"] / d["q"] - 1) * 100 for d in pts if d["set"] == "rating"]
            summary["held_out"]["capacity_pct"] = dict(mean_abs=round(float(np.mean(q)), 2), max_abs=round(max(q), 2))
        keys = ("clearance", "a_suc", "heat_frac", "eta_em", "loss")
        at_bound = [k for k, v, lo, hi in zip(keys, x, LO, HI) if v - lo < 1e-3 * (hi - lo) or hi - v < 1e-3 * (hi - lo)]
        c = build(name, x)
        result[name] = dict(parameters={k: getattr(c, k) for k in c.__dataclass_fields__}, at_bound=at_bound,
                            errors=summary)
        print(name, dict(zip(keys, np.round(x, 4))), "at bound:", at_bound)
        print(json.dumps(summary, indent=1))
    (HERE / "data" / "calibration.json").write_text(json.dumps(result, indent=2))

    fig, axes = plt.subplots(2, 2, figsize=(8.4, 7.6))
    for row, (name, title) in enumerate((("secop", "Secop NLE10CN (map)"), ("bitzer", "Bitzer 6G-40.2 (published equations)"))):
        for col, (a, b, lab, k) in enumerate(((2, 3, "Mass flow (kg/h)", 3600), (4, 5, "Electrical power (W)", 1))):
            ax = axes[row][col]
            for key, mk, fc, lg in (("map", "o", "#0b3d91", "used in fit"), ("rating", "s", "#d1495b", "held out")):
                sel = [p for p in plot if p[0] == name and p[1] == key]
                ax.scatter([p[a] * k for p in sel], [p[b] * k for p in sel], marker=mk, s=26, color=fc, label=lg)
            lim = [v for p in plot if p[0] == name for v in (p[a] * k, p[b] * k)]
            lo, hi = min(lim) * 0.92, max(lim) * 1.05
            ax.plot([lo, hi], [lo, hi], color="#333333", lw=1)
            for f in (0.95, 1.05):
                ax.plot([lo, hi], [lo * f, hi * f], color="#999999", lw=0.8, ls="--")
            ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel=lab + ", reference", ylabel=lab + ", model", title=title)
            ax.title.set_size(10)
            if row == col == 0:
                ax.legend(frameon=False, fontsize=8)
    fig.text(0.5, 0.005, "Dashed lines: ±5 %", ha="center", fontsize=8, color="#555555")
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / "validation.png", dpi=150)


if __name__ == "__main__":
    main()
