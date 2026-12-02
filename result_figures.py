"""Result figures for the paper, from results/results.json. Run: python result_figures.py"""
import json

import matplotlib.pyplot as plt
import numpy as np

from diagrams import AQUA, BLUE, GRID, HERE, INK, MUTED, ORANGE, save

R = json.loads((HERE / "results" / "results.json").read_text())


def style(ax, title, axis="y"):
    ax.set_title(title, loc="left", fontsize=10, weight="bold")
    ax.grid(axis=axis, color=GRID, lw=0.7)
    ax.set_axisbelow(True)


def comparison():
    cases = [("full", "Held-out\nrating points"), ("train45_test55", "45 → 55 °C\ncondensing"),
             ("train55_test45", "55 → 45 °C\ncondensing"), ("trainCold_testWarm", "cold → warm\nevaporating"),
             ("trainWarm_testCold", "warm → cold\nevaporating")]
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))
    x = np.arange(len(cases))
    for ax, k, t in ((axes[0], "m_mean", "(a) Mass flow"), (axes[1], "p_mean", "(b) Electrical power")):
        bars = [("model", BLUE, "Physics model"), ("baseline", ORANGE, "Regression (quadratic efficiency)"),
                ("baseline_linear", AQUA, "Regression (linear efficiency)")]
        if k == "m_mean":
            bars = bars[:2]  # both regressions use the same mass flow fit
        w = 0.8 / len(bars)
        for i, (src, col, lab) in enumerate(bars):
            v = np.array([R["extrapolation"][c][src][k] for c, _ in cases])
            xb = x + (i - (len(bars) - 1) / 2) * w
            ok = v < 20
            ax.bar(xb[ok], v[ok], w - 0.03, color=col, label=lab)
            for xi, a in zip(xb, v):
                if a < 20:
                    ax.text(xi, a + 0.15, f"{a:.1f}", ha="center", fontsize=7.2)
                else:
                    ax.text(xi, 0.3, f"{a:.0f} (off scale)", ha="center", fontsize=7.2, rotation=90, va="bottom")
        ax.set(xticks=x, ylabel="Mean |error| (%)", ylim=(0, 6.4 if k == "m_mean" else 19))
        ax.set_xticklabels([c[1] for c in cases], fontsize=7.4)
        style(ax, t)
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=3, frameon=False, fontsize=8.6,
               bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    save(fig, "fig_extrapolation")


def physics():
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.6))
    a, b, c = axes
    for name, col, lab in (("secop", BLUE, "Secop"), ("bitzer", ORANGE, "Bitzer")):
        rows = [r for r in R["valve_loss"] if r["machine"] == name]
        rp = [r["rp"] for r in rows]
        a.plot(rp, [r["discharge_pct"] for r in rows], "-o", color=col, lw=2, ms=5, label=f"{lab}, discharge")
        a.plot(rp, [r["suction_pct"] for r in rows], "--s", color=col, lw=2, ms=5, label=f"{lab}, suction")
    a.set(xlabel="Pressure ratio", ylabel="Share of indicated work (%)", ylim=(0, 9.5))
    a.legend(frameon=False, fontsize=7.8)
    style(a, "(a) Valve losses", "both")
    f = [r["area_factor"] for r in R["valve_area"]]
    b.plot(f, [r["COP"] for r in R["valve_area"]], "-o", color=BLUE, lw=2, ms=5)
    b.axvline(1, color=MUTED, lw=1, ls=(0, (3, 2)))
    b.text(1.05, 1.66, "calibrated", fontsize=8, color=MUTED)
    b.set(xlabel="Valve area / calibrated area", ylabel="Cooling COP")
    style(b, "(b) Valve area, Secop −10/45 °C", "both")
    for tc, col, mk in ((40, BLUE, "o"), (50, ORANGE, "s")):
        rows = [r for r in R["low_superheat"] if r["tc"] == tc]
        c.plot([r["sh"] for r in rows], [r["dm_pct"] for r in rows], "-" + mk, color=col, lw=2, ms=5, label=f"{tc} °C condensing")
    c.axvspan(21, 35, color=GRID, alpha=0.7, lw=0, zorder=0)
    c.text(28, 8.4, "fitted range", ha="center", fontsize=8, color=MUTED)
    c.axhline(0, color=MUTED, lw=0.8)
    c.set(xlabel="Suction superheat (K)", ylabel="Mass flow error (%)")
    c.legend(frameon=False, fontsize=7.8, loc="lower left")
    style(c, "(c) Bitzer, low superheat", "both")
    fig.tight_layout()
    save(fig, "fig_physics")


def sensitivity():
    names = {"clearance": "Clearance", "a_suc": "Suction valve area", "a_dis": "Discharge valve area",
             "heat_frac": "Suction heating", "eta_em": "Electro-mech. efficiency", "p_loss0": "Constant loss"}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.3), sharey=True)
    for ax, m, t in ((axes[0], "secop", "(a) Secop"), (axes[1], "bitzer", "(b) Bitzer")):
        y = np.arange(len(names))[::-1]
        for yi, k in zip(y, names):
            for fac, col in ((0.8, ORANGE), (1.2, BLUE)):
                v = [r["dCOP_pct"] for r in R["sensitivity"] if r["machine"] == m and r["parameter"] == k and r["factor"] == fac][0]
                ax.barh(yi, v, 0.55, color=col)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set(yticks=y, xlabel="Change in COP (%)")
        ax.set_yticklabels(names.values())
        style(ax, t, "x")
    fig.legend([plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLUE)],
               ["parameter −20 %", "parameter +20 %"], loc="lower center", ncol=2, frameon=False, fontsize=8.6,
               bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, "fig_sensitivity")


def rating():
    names = ["ASHRAE LBP", "CECOMAF LBP", "EN 12900 LBP", "ASHRAE MBP", "EN 12900 MBP"]
    pr = R["prediction"]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.9), sharey=True)
    for ax, k, sp, rm, t in ((axes[0], "m_err", "m_spread", "rmse_m_pct", "(a) Mass flow"),
                             (axes[1], "p_err", "p_spread", "rmse_p_pct", "(b) Electrical power")):
        ax.axvspan(-2 * pr[rm], 2 * pr[rm], color=GRID, alpha=0.6, lw=0, zorder=0)
        for i, q in enumerate(pr["points"]):
            y = len(names) - 1 - i
            ax.plot(np.array(q[sp]) * 100, [y, y], color=ORANGE, lw=5, solid_capstyle="round", alpha=0.6)
            ax.plot(q[k] * 100, y, "o", color=BLUE, ms=7, mec="white", mew=1)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set(yticks=range(len(names)), xlabel="Error (%)", xlim=(-8, 8), ylim=(-0.6, 4.6))
        ax.set_yticklabels(names[::-1])
        style(ax, t, "x")
    h = [plt.Line2D([], [], marker="o", ls="", color=BLUE, ms=7), plt.Line2D([], [], color=ORANGE, lw=5, alpha=0.6),
         plt.Rectangle((0, 0), 1, 1, color=GRID, alpha=0.6)]
    fig.legend(h, ["Model fitted to all 12 points", "Spread of the 12 leave-one-out models", "± 2 leave-one-out RMSE"],
               loc="lower center", ncol=3, frameon=False, fontsize=8.4, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout()
    save(fig, "fig_rating")


def efficiency():
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.7))
    series = [("secop", -25, BLUE, "Secop, −25 °C"), ("secop", -10, ORANGE, "Secop, −10 °C"), ("secop", 5, AQUA, "Secop, 5 °C"),
              ("bitzer", 0, MUTED, "Bitzer, 0 °C")]
    for ax, k, t in ((axes[0], "eta_v", "(a) Volumetric efficiency"), (axes[1], "eta_g", "(b) Global efficiency")):
        for m, te, col, lab in series:
            rows = [r for r in R["efficiency"] if r["machine"] == m and r["te"] == te]
            ax.plot([r["rp"] for r in rows], [r[k] for r in rows], color=col, lw=1.4, ls=(0, (3, 2)))
            inn = [r for r in rows if r["in_range"]]
            ax.plot([r["rp"] for r in inn], [r[k] for r in inn], "-o", color=col, lw=2.2, ms=4.5, label=lab)
        ax.set(xlabel="Pressure ratio", ylabel="Efficiency")
        style(ax, t, "both")
    h, l = axes[0].get_legend_handles_labels()
    h.append(plt.Line2D([], [], color=MUTED, lw=1.4, ls=(0, (3, 2)))); l.append("outside 40 to 55 °C condensing")
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=8.2, bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    save(fig, "fig_efficiency")


def maps():
    te, tc = sorted({r["te"] for r in R["map"]}), sorted({r["tc"] for r in R["map"]})
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.6))
    for ax, k, lab, lev, t in ((axes[0], "Q", "W", [400, 600, 800, 1000, 1200, 1400, 1600], "(a) Cooling capacity (W)"),
                               (axes[1], "COP", "", [1.2, 1.5, 2, 2.5, 3, 3.5], "(b) Cooling COP")):
        z = np.array([[next(r[k] for r in R["map"] if r["te"] == a and r["tc"] == b) for a in te] for b in tc])
        ax.contourf(te, tc, z, levels=24, cmap="Blues")
        cs = ax.contour(te, tc, z, levels=lev, colors=INK, linewidths=0.8)
        ax.clabel(cs, fmt="%g", fontsize=8)
        ax.set(xlabel="Evaporating temperature (°C)", ylabel="Condensing temperature (°C)")
        ax.set_title(t, loc="left", fontsize=10, weight="bold")
    fig.tight_layout()
    save(fig, "fig_map")


if __name__ == "__main__":
    rating()
    efficiency()
    maps()
    comparison()
    physics()
    sensitivity()
