"""Cycle and methodology figures for the paper. Run: python diagrams.py  (writes figures/fig_*.png and .pdf)"""
import json
from pathlib import Path

import CoolProp.CoolProp as CP
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle

from model import Compressor, simulate

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
F = "R290"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, PALE = "#1f2328", "#5c6570", "#e3e6ea", "#f3f5f8"
plt.rcParams.update({"font.family": "Arial", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42, "axes.linewidth": 0.8})
TE, TC, TS = -10.0, 45.0, 32.0


def secop():
    return Compressor(**json.loads((HERE / "data" / "calibration.json").read_text())["secop"]["parameters"])


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)


def prop(out, a, av, b, bv):
    return CP.PropsSI(out, a, av, b, bv, F)


def states(r):
    pe, pc = r["p_s"], r["p_d"]
    h1 = r["h1"]
    h2 = r["h_s"]                       # heated gas at the cylinder inlet
    h3 = r["h_out"]
    h3s = prop("H", "P", pc, "S", prop("S", "P", pe, "H", h1))
    h4 = prop("H", "P", pc, "Q", 0)
    pts = {"1": (pe, h1), "2": (pe, h2), "3": (pc, h3), "3s": (pc, h3s), "4": (pc, h4), "5": (pe, h4)}
    return {k: dict(p=p, h=h, t=prop("T", "P", p, "H", h) - 273.15, s=prop("S", "P", p, "H", h))
            for k, (p, h) in pts.items()}


def cycle_figure(r):
    st = states(r)
    pe, pc = r["p_s"], r["p_d"]
    tc_crit = CP.PropsSI("Tcrit", F)
    tt = np.concatenate([np.linspace(233, tc_crit - 3, 150), np.linspace(tc_crit - 3, tc_crit - 0.02, 60)])
    liq = {k: np.array([prop(k, "T", t, "Q", 0) for t in tt]) for k in ("H", "S", "P")}
    vap = {k: np.array([prop(k, "T", t, "Q", 1) for t in tt]) for k in ("H", "S", "P")}
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 4.3))

    a.plot(np.r_[liq["H"], vap["H"][::-1]] / 1e3, np.r_[liq["P"], vap["P"][::-1]] / 1e5, color=MUTED, lw=1.2)
    b.plot(np.r_[liq["S"], vap["S"][::-1]] / 1e3, np.r_[tt, tt[::-1]] - 273.15, color=MUTED, lw=1.2)

    def isobar(p, h0, h1):
        hs = np.linspace(h0, h1, 120)
        return (np.array([prop("S", "P", p, "H", h) for h in hs]) / 1e3,
                np.array([prop("T", "P", p, "H", h) for h in hs]) - 273.15)

    def both(k0, k1, color, ls="-", lw=2.0, kind="isobar"):
        p0, p1 = st[k0], st[k1]
        a.plot([p0["h"] / 1e3, p1["h"] / 1e3], [p0["p"] / 1e5, p1["p"] / 1e5], color=color, lw=lw, ls=ls,
               solid_capstyle="round")
        if kind == "isobar":
            x, y = isobar(p0["p"], p0["h"], p1["h"])
        elif kind == "throttle":
            ps = np.geomspace(p0["p"], p1["p"], 80)
            x = np.array([prop("S", "P", p, "H", p0["h"] + 1) for p in ps]) / 1e3
            y = np.array([prop("T", "P", p, "H", p0["h"] + 1) for p in ps]) - 273.15
        else:
            x, y = [p0["s"] / 1e3, p1["s"] / 1e3], [p0["t"], p1["t"]]
        b.plot(x, y, color=color, lw=lw, ls=ls, solid_capstyle="round")

    both("5", "1", BLUE)
    both("3", "4", BLUE)
    both("4", "5", BLUE, kind="throttle")
    both("1", "2", ORANGE)
    both("2", "3", ORANGE, kind="line")
    both("1", "3s", MUTED, ls=(0, (3, 2)), lw=1.3, kind="line")
    off_a = {"1": (-4, -13), "2": (4, -13), "3": (6, 3), "3s": (-6, 7), "4": (-10, 6), "5": (-10, -12)}
    off_b = {"1": (-13, 0), "2": (7, -4), "3": (6, 2), "3s": (-16, 2), "4": (-12, 4), "5": (-4, -13)}
    for k, d in st.items():
        for ax, x, y, o in ((a, d["h"] / 1e3, d["p"] / 1e5, off_a[k]), (b, d["s"] / 1e3, d["t"], off_b[k])):
            ax.plot(x, y, "o", ms=5.5, color=INK, mec="white", mew=1.2, zorder=5)
            ax.annotate(k, (x, y), xytext=o, textcoords="offset points", fontsize=9, weight="bold")
    a.set_yscale("log")
    a.set(xlabel="Specific enthalpy (kJ/kg)", ylabel="Pressure (bar)", ylim=(1.5, 60), xlim=(180, 860))
    a.set_yticks([2, 5, 10, 20, 50]); a.set_yticklabels(["2", "5", "10", "20", "50"]); a.minorticks_off()
    b.set(xlabel="Specific entropy (kJ/(kg K))", ylabel="Temperature (°C)", ylim=(-30, 142), xlim=(0.6, 3.05))
    for ax, t in ((a, "(a) Pressure–enthalpy"), (b, "(b) Temperature–entropy")):
        ax.grid(color=GRID, lw=0.7); ax.set_axisbelow(True); ax.set_title(t, loc="left", fontsize=10, weight="bold")
    h = [plt.Line2D([], [], color=BLUE, lw=2), plt.Line2D([], [], color=ORANGE, lw=2),
         plt.Line2D([], [], color=MUTED, lw=1.3, ls=(0, (3, 2))), plt.Line2D([], [], color=MUTED, lw=1.2)]
    fig.legend(h, ["Condenser, expansion valve, evaporator", "Compressor: suction heating 1–2, compression 2–3",
                   "Isentropic reference 1–3s", "Saturation line"], loc="lower center", ncol=4, frameon=False,
               fontsize=8.2, bbox_to_anchor=(0.5, -0.055))
    fig.tight_layout()
    save(fig, "fig_cycle")
    return st


def cylinder_figure(c, r):
    th = np.degrees(r["theta"])
    v, p = r["volume"] * 1e6, r["pressure"] / 1e5
    ps, pd = r["p_s"], r["p_d"]
    # ideal loop between the line pressures, isentropic from the cylinder inlet state
    s2 = prop("S", "P", ps, "H", r["h_s"])
    rs, rd = prop("D", "P", ps, "S", s2), prop("D", "P", pd, "S", s2)
    vmax, vmin = v.max(), v.min()
    pr = np.geomspace(ps, pd, 60)
    rho = np.array([prop("D", "P", x, "S", s2) for x in pr])
    comp_v, exp_v = vmax * rs / rho, vmin * rd / rho
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3.9))
    iv = np.r_[comp_v, exp_v[::-1], vmax]
    ip = np.r_[pr, pr[::-1], ps] / 1e5
    a.plot(iv, ip, color=MUTED, lw=1.3, ls=(0, (3, 2)), label="Ideal loop (no valve loss)")
    a.plot(np.r_[v, v[0]], np.r_[p, p[0]], color=BLUE, lw=2, label="Model")
    a.fill_between(*_band(v, p, r["lift_dis"] > 0, pd / 1e5), color=ORANGE, alpha=0.3, lw=0)
    a.fill_between(*_band(v, p, r["lift_suc"] > 0, ps / 1e5), color=AQUA, alpha=0.4, lw=0)
    a.axhline(pd / 1e5, color=GRID, lw=1, zorder=0); a.axhline(ps / 1e5, color=GRID, lw=1, zorder=0)
    a.text(vmax, pd / 1e5 + 0.25, "condensing pressure", ha="right", fontsize=8, color=MUTED)
    a.text(vmax, ps / 1e5 - 1.2, "evaporating pressure", ha="right", fontsize=8, color=MUTED)
    a.annotate("discharge valve loss", (vmin + 0.16 * (vmax - vmin), pd / 1e5 + 0.9), xytext=(0.42, 0.97),
               textcoords="axes fraction", fontsize=8.5, va="top", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    a.annotate("suction valve loss", (vmin + 0.45 * (vmax - vmin), ps / 1e5 - 0.15), xytext=(0.30, 0.30),
               textcoords="axes fraction", fontsize=8.5, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    a.set(xlabel="Cylinder volume (cm³)", ylabel="Cylinder pressure (bar)", ylim=(0, p.max() * 1.15))
    a.legend(frameon=False, fontsize=8.2, loc="center right")
    for k, col in (("lift_suc", AQUA), ("lift_dis", ORANGE)):
        y = r[k] * 100
        near = (y > 0) | (np.roll(y, 1) > 0) | (np.roll(y, -1) > 0)
        b.plot(th, np.where(near, y, np.nan), color=col, lw=2)
    b.text(120, 103, "Suction valve", ha="center", fontsize=8.5)
    b.text(359, 103, "Discharge valve", ha="right", fontsize=8.5)
    b.set(xlabel="Crank angle (°), 0 = top dead centre", ylabel="Valve lift (% of full)", xlim=(0, 360), ylim=(0, 112))
    b.set_xticks(range(0, 361, 60))
    for ax, t in ((a, "(a) Pressure–volume diagram"), (b, "(b) Valve lift")):
        ax.set_title(t, loc="left", fontsize=10, weight="bold"); ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.tight_layout()
    save(fig, "fig_cylinder")


def _band(v, p, mask, line):
    i = np.where(mask)[0]
    o = i[np.argsort(v[i])]
    return v[o], p[o], np.full(len(o), line)


# ------------------------------------------------------------------ drawing helpers
def box(ax, x, y, w, h, title, body="", edge=MUTED, face=PALE, fs=8.6):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.9", fc=face, ec=edge, lw=1.2))
    if body:
        ax.text(x + w / 2, y + h - 1.6, title, ha="center", va="top", fontsize=fs + 0.6, weight="bold")
        ax.text(x + w / 2, y + (h - 3.6) / 2, body, ha="center", va="center", fontsize=fs, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fs, linespacing=1.35)


def arrow(ax, p, q, color=INK, style="-|>", lw=1.3, rad=0.0):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=11, color=color, lw=lw, shrinkA=0, shrinkB=0,
                                 connectionstyle=f"arc3,rad={rad}"))


def canvas(w, h, W, H):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set(xlim=(0, W), ylim=(0, H)); ax.axis("off")
    return fig, ax


def schematic():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 4.4), gridspec_kw=dict(width_ratios=[1.05, 1]))
    for ax in (a, b):
        ax.set(xlim=(0, 100), ylim=(0, 92)); ax.axis("off")
    a.text(0, 91, "(a) Refrigeration circuit and state points", fontsize=10, weight="bold", va="top")
    box(a, 28, 66, 40, 12, "Condenser"); box(a, 28, 8, 40, 12, "Evaporator")
    box(a, 72, 33, 26, 20, "Compressor\n(modelled)", edge=ORANGE, face="#fff3ec")
    box(a, 2, 36, 22, 14, "Expansion\nvalve")
    for pts in (((85, 53), (85, 72), (68, 72)), ((28, 72), (13, 72), (13, 50)), ((13, 36), (13, 14), (28, 14)),
                ((68, 14), (85, 14), (85, 33))):
        a.plot([p[0] for p in pts[:-1]], [p[1] for p in pts[:-1]], color=BLUE, lw=2)
        arrow(a, pts[-2], pts[-1], BLUE, lw=2)
    for k, x, y in (("3", 89, 62), ("4", 9, 62), ("5", 9, 25), ("1", 89, 24)):
        a.text(x, y, k, fontsize=10.5, weight="bold", ha="center", va="center")
    a.text(48, 84, "heat out", ha="center", fontsize=8.5, color=MUTED); arrow(a, (48, 78), (48, 82.5), MUTED)
    a.text(48, -1, "heat in", ha="center", fontsize=8.5, color=MUTED); arrow(a, (48, 2), (48, 8), MUTED)
    a.text(60, 43, "electrical\npower", ha="center", va="center", fontsize=8.5, color=MUTED); arrow(a, (66, 43), (72, 43), MUTED)
    a.text(85, 28.5, "", fontsize=8)

    b.text(0, 91, "(b) Compressor control volume", fontsize=10, weight="bold", va="top")
    b.plot([38, 38], [20, 66], color=INK, lw=3); b.plot([74, 74], [20, 66], color=INK, lw=3)
    b.plot([38, 44], [66, 66], color=INK, lw=3); b.plot([53, 59], [66, 66], color=INK, lw=3); b.plot([68, 74], [66, 66], color=INK, lw=3)
    b.plot([44, 53], [63.5, 63.5], color=AQUA, lw=4); b.plot([59, 68], [68.5, 68.5], color=ORANGE, lw=4)
    b.add_patch(Rectangle((39, 34), 34, 8, fc="#c9d0d8", ec=MUTED))
    b.add_patch(Rectangle((39.3, 42.6), 33.4, 18.6, fill=False, ec=BLUE, lw=1.4, ls=(0, (4, 2))))
    b.text(56, 52, "m, T, p(θ), V(θ)\npropane (CoolProp)", ha="center", va="center", fontsize=8.6)
    b.plot([56, 63], [38, 16], color=INK, lw=2.4); b.plot([56, 63], [8, 16], color=INK, lw=2.4)
    b.plot(56, 38, "o", color=INK, ms=5); b.plot(63, 16, "o", color=INK, ms=5); b.plot(56, 8, "o", color=INK, ms=7)
    b.text(60.5, 8, "crank angle θ", fontsize=8.5, va="center")
    b.plot([2, 48.5], [80, 80], color=AQUA, lw=2); arrow(b, (48.5, 80), (48.5, 65), AQUA, lw=2)
    b.plot([63.5, 63.5], [70, 80], color=ORANGE, lw=2); arrow(b, (63.5, 80), (98, 80), ORANGE, lw=2)
    b.add_patch(FancyBboxPatch((15, 75.5), 20, 9, boxstyle="round,pad=0,rounding_size=0.9", fc="#fff3ec", ec=ORANGE, lw=1.2, zorder=4))
    b.text(25, 80, "motor heat", ha="center", va="center", fontsize=8.6, zorder=5)
    b.text(4, 83, "1", fontsize=10.5, weight="bold"); b.text(40.5, 83, "2", fontsize=10.5, weight="bold"); b.text(92, 83, "3", fontsize=10.5, weight="bold")
    b.text(36, 60, "suction valve\nopens: $p_s-p$\n> cracking", ha="right", va="center", fontsize=8)
    b.text(76, 60, "discharge valve\nopens: $p-p_d$\n> cracking", ha="left", va="center", fontsize=8)
    b.text(36, 46, "control\nvolume", ha="right", va="center", fontsize=8, color=BLUE)
    b.text(36, 37, "piston", ha="right", va="center", fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, "fig_schematic")


def methodology():
    fig, ax = canvas(9.6, 5.6, 100, 60)
    # column heads
    for x, t in ((1, "1  Reference data"), (25, "2  Model"), (55.5, "3  Calibration"), (79, "4  Tests")):
        ax.text(x, 58.5, t, fontsize=10, weight="bold", va="top")
    box(ax, 1, 36, 21, 18, "Secop NLE10CN", "hermetic, 10.09 cm³\n12-point map\n+ 5 rating points", edge=BLUE)
    box(ax, 1, 14, 21, 18, "Bitzer 6G-40.2-40P", "semi-hermetic, 126.8 m³/h\npublished efficiency\nequations, 12 points", edge=BLUE)
    box(ax, 25, 14, 23.5, 40, "Crank-angle model",
        "Slider-crank volume V(θ)\n\nMass balance\n$dm/dt=\\dot m_{in}-\\dot m_{out}$\n\nEnergy balance\n$d(mu)/dt=\\dot m_{in}h_{in}$\n$-\\,\\dot m_{out}h-p\\,dV/dt+\\dot Q_w$\n\nValve flow\n$\\dot m=C_dA\\,x\\sqrt{2\\rho\\Delta p}$\n\nSuction heating,\nelectrical losses", edge=ORANGE, face="#fff3ec")
    box(ax, 55.5, 14, 20.5, 40, "Least squares",
        "Fit 5 parameters:\n\nclearance\nsuction valve area\nsuction heating fraction\nelectro-mech. efficiency\nconstant loss\n\nResiduals: relative errors\nin mass flow and power\n\nFit points only", edge=AQUA, face="#ecfaf6")
    tests = ["Verification: step size,\nmass, energy, ideal limit", "Held-out rating points", "Leave-one-out,\nrandom starts",
             "Extrapolation\nand regressions", "Removing parts, sensitivity,\nvalve losses"]
    for i, t in enumerate(tests):
        box(ax, 79, 46.8 - 8.2 * i, 20, 7.2, t, fs=8.2)
    arrow(ax, (22, 45), (25, 45)); arrow(ax, (22, 23), (25, 23))
    arrow(ax, (48.5, 38), (55.5, 38)); arrow(ax, (55.5, 30), (48.5, 30))
    ax.text(52, 39.2, "simulate", ha="center", fontsize=7.4, color=MUTED)
    ax.text(52, 27.3, "new\nvalues", ha="center", fontsize=7.4, color=MUTED, va="center")
    arrow(ax, (76, 34), (79, 34))
    box(ax, 25, 3.8, 51, 7.4, "Outputs: mass flow, electrical power, capacity, COP, efficiencies,\nP–V diagram, valve lift and valve losses, maps")
    arrow(ax, (65.7, 14), (65.7, 11.2)); arrow(ax, (36.7, 14), (36.7, 11.2))
    ax.plot([11.5, 11.5], [14, 1.6], color=MUTED, lw=1.1, ls=(0, (3, 2)))
    ax.plot([11.5, 88.5], [1.6, 1.6], color=MUTED, lw=1.1, ls=(0, (3, 2)))
    arrow(ax, (88.5, 1.6), (88.5, 14), MUTED, lw=1.1)
    ax.text(87.5, 6.5, "held-out\npoints", fontsize=7.8, color=MUTED, ha="right", va="center")
    save(fig, "fig_methodology")


def solver():
    fig, ax = canvas(7.4, 6.6, 100, 100)
    X, W = 19, 58
    b = [(88, 9, "Input: evaporating, condensing and suction\ntemperature, geometry, parameters", PALE, MUTED),
         (74, 9, "Guess the cylinder inlet enthalpy $h_2$", PALE, MUTED),
         (58, 11, "March one cycle, 720 crank-angle steps (Heun):\nvalve lift, flows, mass and temperature", "#fff3ec", ORANGE),
         (43, 9, "Cycle repeats?\nmass flow change < $10^{-6}$, wall change < 0.01 K", "#eef4fd", BLUE),
         (28, 9, "Indicated work, electrical power,\nnew $h_2=h_1+f\\,P_{el}/\\dot m$", PALE, MUTED),
         (14, 9, "Inlet enthalpy converged?\ndifference < 5 J/kg", "#eef4fd", BLUE),
         (1, 8, "Output: mass flow, power, efficiencies, loop", PALE, MUTED)]
    for y, h, t, f, e in b:
        box(ax, X, y, W, h, t, edge=e, face=f, fs=8.8)
    for (y0, *_), (y1, h1, *_r) in zip(b[:-1], b[1:]):
        arrow(ax, (X + W / 2, y0), (X + W / 2, y1 + h1))
    for y in (40.6, 11.4):
        ax.text(X + W / 2 + 2, y, "yes", fontsize=8.4, color=MUTED, va="center")
    for y0, y1, x, t in ((47.5, 63.5, 84, "no: next cycle"), (18.5, 78.5, 14, "no: update $h_2$\n(secant)")):
        edge = X + W if x > 50 else X
        ax.plot([edge, x, x], [y0, y0, y1], color=INK, lw=1.3); arrow(ax, (x, y1), (edge, y1))
        ax.text(x + (1.5 if x > 50 else -1.5), (y0 + y1) / 2, t, fontsize=8.4, color=MUTED, va="center",
                ha="left" if x > 50 else "right")
    save(fig, "fig_solver")


def main():
    c = secop()
    r = simulate(c, TE, TC, TS, 2880)  # finer than the fit: removes a numerical ripple at discharge closing
    st = cycle_figure(r)
    cylinder_figure(c, r)
    schematic(); methodology(); solver()
    for k, d in st.items():
        print(k, f"p {d['p'] / 1e5:.2f} bar  t {d['t']:.1f} C  h {d['h'] / 1e3:.1f} kJ/kg  s {d['s'] / 1e3:.3f}")


if __name__ == "__main__":
    main()
