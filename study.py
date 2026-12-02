"""Numerical tests of the compressor model for reporting. Run: python study.py

Writes results/results.json and results/*.csv. Calibrated parameters come from data/calibration.json.
All fits here are repeated from scratch; nothing is tuned on the points it is tested on.
"""
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import CoolProp.CoolProp as CP
import numpy as np
from scipy.optimize import least_squares

from calibrate import HI, LO, X0, build, da_riva_del_col, load_bitzer, load_secop
from model import Compressor, capacity, p_sat, simulate

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
STEPS = 720  # 360 makes the fit objective too rough for the optimiser
KEYS = ("clearance", "a_suc", "heat_frac", "eta_em", "loss")


def calibrated(name):
    return Compressor(**json.loads((HERE / "data" / "calibration.json").read_text())[name]["parameters"])


def errs(c, pts, steps=STEPS):
    out = []
    for d in pts:
        r = simulate(c, d["te"], d["tc"], d["ts"], steps)
        out.append((r["m_dot"] / d["m"] - 1, r["power_el"] / d["p"] - 1))
    return np.array(out)


def fit(name, train, x0=X0, fixed=None, over=None, steps=STEPS):
    """Least-squares fit on train. fixed: {index: value} keeps a parameter constant."""
    fixed = fixed or {}
    free = [i for i in range(5) if i not in fixed]

    def full(z):
        x = np.array(X0, float)
        for i, v in fixed.items():
            x[i] = v
        x[free] = z
        return x

    def res(z):
        try:
            return errs(build(name, full(z), **(over or {})), train, steps).ravel()
        except ValueError:
            return np.full(2 * len(train), 1.0)

    scale = np.array([0.03, 0.04, 0.3, 0.2, 0.2])
    s = least_squares(res, np.array(x0)[free], bounds=(np.array(LO)[free], np.array(HI)[free]),
                      x_scale=scale[free], diff_step=3e-2, max_nfev=80)
    return full(s.x), s


def job_fit(a):
    name, train, test, x0, fixed, tag, *more = a
    over, steps = (list(more) + [{}, STEPS][len(more):])[:2]
    try:
        x, s = fit(name, train, x0, fixed, over, steps)
        c = build(name, x, **over)
        e_tr, e_te = errs(c, train, steps).tolist(), errs(c, test, steps).tolist() if test else []
    except ValueError as exc:
        return dict(tag=tag, failed=str(exc)[:120], x=[float("nan")] * 5, cost=float("nan"), at_bound=[], jac=[], resid=[],
                    train=[[float("nan")] * 2], test=[[float("nan")] * 2])
    at = [KEYS[i] for i in range(5) if i not in (fixed or {}) and
          (x[i] - LO[i] < 1e-3 * (HI[i] - LO[i]) or HI[i] - x[i] < 1e-3 * (HI[i] - LO[i]))]
    return dict(tag=tag, x=x.tolist(), cost=float(s.cost), at_bound=at, jac=s.jac.tolist(), resid=s.fun.tolist(),
                nfev=int(s.nfev), train=e_tr, test=e_te)


def summ(e):
    e = np.abs(np.array(e)) * 100
    return dict(n=len(e), m_mean=round(e[:, 0].mean(), 2), m_max=round(e[:, 0].max(), 2),
                p_mean=round(e[:, 1].mean(), 2), p_max=round(e[:, 1].max(), 2))


# ---------------------------------------------------------------- verification
def verification():
    c = calibrated("secop")
    ref = simulate(c, -10, 45, 32, 5760)
    step = []
    for n in (180, 360, 720, 1440, 2880):
        r = simulate(c, -10, 45, 32, n)
        w = r["power_ind"] * 60 / c.rpm
        step.append(dict(steps=n, dm_pct=100 * (r["m_dot"] / ref["m_dot"] - 1),
                         dP_pct=100 * (r["power_el"] / ref["power_el"] - 1),
                         energy_pct=100 * (r["m_cycle"] * (r["h_out"] - r["h_s"]) / w - 1),
                         mass_pct=100 * (r["m_out"] / r["m_cycle"] - 1), converged=r["converged"]))
    # exact limit: no valve loss, no suction heating -> isentropic closed-form cycle
    limit = []
    for scale in (1, 2, 4, 8):
        z = replace(c, a_suc=0.05 * scale, a_dis=0.05 * scale, crack_suc=0.0, crack_dis=0.0,
                    full_suc=10e3 / scale, full_dis=10e3 / scale, heat_frac=0.0, c_ht=0.0)
        r = simulate(z, -10, 45, 32, 11520)
        ps, pd = r["p_s"], r["p_d"]
        s1 = CP.PropsSI("S", "P", ps, "T", 305.15, "R290")
        rd, hd = CP.PropsSI("D", "P", pd, "S", s1, "R290"), CP.PropsSI("H", "P", pd, "S", s1, "R290")
        ev = 1 - z.clearance * (rd / r["rho1"] - 1)
        w = (hd - r["h1"])
        limit.append(dict(valve_scale=scale, eta_v_model=r["eta_vol"], eta_v_exact=ev,
                          d_eta_pct=100 * (r["eta_vol"] / ev - 1),
                          dw_pct=100 * (r["power_ind"] / r["m_dot"] / w - 1), converged=r["converged"]))
    return dict(step=step, limit=limit)


# ---------------------------------------------------------------- rating tests
def rating():
    c, rows = calibrated("secop"), []
    names = {(-23.3, 54.4): "ASHRAE LBP", (-25, 55): "CECOMAF LBP", (-35, 40): "EN 12900 LBP",
             (-6.7, 54.4): "ASHRAE MBP", (-10, 45): "EN 12900 MBP"}
    for d in load_secop():
        if d["set"] != "rating":
            continue
        r = simulate(c, d["te"], d["tc"], d["ts"])
        q = capacity(r, d["tc"], d["tl"])
        rows.append(dict(test=names[(d["te"], d["tc"])], te=d["te"], tc=d["tc"], t_suc=d["ts"], t_liq=d["tl"],
                         m_ref=d["m"] * 3600, m_model=r["m_dot"] * 3600, P_ref=d["p"], P_model=r["power_el"],
                         Q_ref=d["q"], Q_model=q, COP_ref=d["q"] / d["p"], COP_model=q / r["power_el"],
                         eta_v=r["eta_vol"], eta_g=r["eta_global"]))
    return rows


# ---------------------------------------------------------------- baselines
def baseline(train, test, deg=2):
    """eta_vol linear and eta_global quadratic in pressure ratio, fitted on the same points as the model."""
    vs = np.pi / 4 * calibrated("secop").bore ** 2 * calibrated("secop").stroke * 2900 / 60

    def feats(d):
        p1, p3, t1 = p_sat(d["te"]), p_sat(d["tc"]), d["ts"] + 273.15
        rho = CP.PropsSI("D", "P", p1, "T", t1, "R290")
        h1, s1 = CP.PropsSI("H", "P", p1, "T", t1, "R290"), CP.PropsSI("S", "P", p1, "T", t1, "R290")
        return p3 / p1, rho, CP.PropsSI("H", "P", p3, "S", s1, "R290") - h1

    f = [feats(d) for d in train]
    rp = np.array([a[0] for a in f])
    ev = np.array([d["m"] / (a[1] * vs) for d, a in zip(train, f)])
    eg = np.array([d["m"] * a[2] / d["p"] for d, a in zip(train, f)])
    cv, cg = np.polyfit(rp, ev, 1), np.polyfit(rp, eg, deg)
    fitted, rule = [], []
    for d in test:
        r, rho, w = feats(d)
        m = np.polyval(cv, r) * rho * vs
        fitted.append((m / d["m"] - 1, m * w / np.polyval(cg, r) / d["p"] - 1))
        rule.append(((1 - 0.055 * r) * rho * vs / d["m"] - 1, np.nan))
    return fitted, rule


# ---------------------------------------------------------------- physics studies
def losses(c, r):
    """Split the indicated work per cycle: ideal loop between line pressures, suction and discharge valve loss."""
    p, v = np.append(r["pressure"], r["pressure"][0]), np.append(r["volume"], r["volume"][0])
    pm, dv = 0.5 * (p[1:] + p[:-1]), np.diff(v)
    tot = -np.sum(pm * dv)
    suc = np.sum(np.maximum(r["p_s"] - pm, 0) * dv)
    dis = -np.sum(np.maximum(pm - r["p_d"], 0) * dv)
    return tot, suc, dis


def valve_study():
    rows = []
    for name, (te, tcs, sh) in (("secop", (-10, (35, 40, 45, 50, 55, 60), None)), ("bitzer", (0, (40, 45, 50, 55), 28))):
        c = calibrated(name)
        for tc in tcs:
            r = simulate(c, te, tc, 32 if sh is None else te + sh)
            t, s, d = losses(c, r)
            rows.append(dict(machine=name, te=te, tc=tc, rp=r["pressure_ratio"], suction_pct=100 * s / t,
                             discharge_pct=100 * d / t, ideal_pct=100 * (t - s - d) / t, t_dis=r["t_dis"]))
    c, sweep = calibrated("secop"), []
    for k in (0.5, 0.7, 0.85, 1, 1.25, 1.5, 2, 3):
        r = simulate(replace(c, a_suc=c.a_suc * k, a_dis=c.a_dis * k), -10, 45, 32)
        q = capacity(r, 45, 45)
        sweep.append(dict(area_factor=k, m=r["m_dot"] * 3600, P=r["power_el"], COP=q / r["power_el"],
                          eta_v=r["eta_vol"], eta_g=r["eta_global"]))
    return rows, sweep


def sensitivity():
    out = []
    for name, te, tc, ts in (("secop", -10, 45, 32), ("bitzer", 0, 45, 28)):
        c = calibrated(name)
        b = simulate(c, te, tc, ts)
        for k in ("clearance", "a_suc", "a_dis", "heat_frac", "eta_em", "p_loss0", "crack_suc", "crack_dis",
                  "full_suc", "full_dis"):
            for f in (0.8, 1.2):
                r = simulate(replace(c, **{k: getattr(c, k) * f}), te, tc, ts)
                out.append(dict(machine=name, parameter=k, factor=f, dm_pct=100 * (r["m_dot"] / b["m_dot"] - 1),
                                dP_pct=100 * (r["power_el"] / b["power_el"] - 1),
                                dCOP_pct=100 * ((r["m_dot"] / r["power_el"]) / (b["m_dot"] / b["power_el"]) - 1)))
    return out


def operating_map():
    c, rows = calibrated("secop"), []
    for te in (-30, -20, -10, 0, 10):
        for tc in (40, 45, 50, 55):
            r = simulate(c, te, tc, 32)
            q = capacity(r, tc, tc)
            rows.append(dict(te=te, tc=tc, rp=r["pressure_ratio"], m=r["m_dot"] * 3600, P=r["power_el"], Q=q,
                             COP=q / r["power_el"], eta_v=r["eta_vol"], eta_g=r["eta_global"]))
    return rows


def efficiency_curves():
    rows = []
    for name, te, tcs in (("secop", -10, range(15, 66, 5)), ("secop", 5, range(25, 66, 5)), ("secop", -25, range(5, 61, 5)),
                          ("bitzer", 0, range(15, 61, 5))):
        c = calibrated(name)
        for tc in tcs:
            r = simulate(c, te, tc, te + 28 if name == "bitzer" else 32)
            rows.append(dict(machine=name, te=te, tc=tc, rp=r["pressure_ratio"], eta_v=r["eta_vol"], eta_g=r["eta_global"],
                             in_range=bool(40 <= tc <= 55)))
    return rows


def speed():
    """Model only: no speed data were available, fitted losses are kept constant."""
    rows = []
    for name, te, ts, rpms in (("secop", -10, 32, (1500, 2000, 2500, 2900, 3500)), ("bitzer", 0, 28, (900, 1200, 1450, 1800))):
        for n in rpms:
            c = replace(calibrated(name), rpm=n)
            r = simulate(c, te, 45, ts)
            q = capacity(r, 45, 45)
            rows.append(dict(machine=name, rpm=n, m=r["m_dot"] * 3600, P=r["power_el"], COP=q / r["power_el"],
                             eta_v=r["eta_vol"], eta_g=r["eta_global"]))
    return rows


def discharge_check():
    """Bitzer: discharge superheats reported by Da Riva and Del Col with the internal heat exchanger (SH1 20 -> SH3 35
    at the lowest, SH1 35 -> SH3 50 at the highest condensing pressure). Shell adiabatic to the surroundings."""
    c, rows = calibrated("bitzer"), []
    for tc, sh, sh3 in ((40, 20, 35), (55, 35, 50)):
        r = simulate(c, 0, tc, sh)
        rows.append(dict(tc=tc, sh=sh, t_dis_reported=tc + sh3, t_dis_shell=r["t_dis_shell"], t_dis_cylinder=r["t_dis"]))
    s = calibrated("secop")
    sec = [dict(te=te, tc=tc, shell=simulate(s, te, tc, 32)["t_dis_shell"]) for te, tc in ((-35, 55), (-10, 45), (10, 45))]
    return dict(bitzer=rows, secop=sec)


def verification_bitzer():
    c = calibrated("bitzer")
    ref, rows = simulate(c, 0, 45, 28, 5760), []
    for n in (360, 720, 1440, 2880):
        r = simulate(c, 0, 45, 28, n)
        w = r["power_ind"] * 60 / c.rpm / c.cylinders
        rows.append(dict(steps=n, dm_pct=100 * (r["m_dot"] / ref["m_dot"] - 1), dP_pct=100 * (r["power_el"] / ref["power_el"] - 1),
                         energy_pct=100 * (r["m_cycle"] * (r["h_out"] - r["h_s"]) / w - 1), converged=r["converged"]))
    return rows


def low_superheat():
    """Bitzer: outside the fitted 21-35 K range the paper reports lubricant effects the model does not contain."""
    c, rows = calibrated("bitzer"), []
    for sh in (5, 8, 11, 14, 21, 28, 35):
        for tc in (40, 50):
            m, p = da_riva_del_col(0, tc, sh)
            r = simulate(c, 0, tc, sh)
            rows.append(dict(sh=sh, tc=tc, dm_pct=100 * (r["m_dot"] / m - 1), dP_pct=100 * (r["power_el"] / p - 1)))
    return rows


def save(name, rows):
    with open(OUT / f"{name}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    R = {}
    R["verification"] = verification()
    R["rating"] = rating()
    R["valve_loss"], R["valve_area"] = valve_study()
    R["sensitivity"], R["map"], R["low_superheat"] = sensitivity(), operating_map(), low_superheat()
    R["efficiency"], R["speed"], R["discharge"], R["verification_bitzer"] = (efficiency_curves(), speed(), discharge_check(),
                                                                             verification_bitzer())
    print("physics studies done", flush=True)

    S = load_secop()
    M, H = [d for d in S if d["set"] == "map"], [d for d in S if d["set"] == "rating"]
    lo45, hi55 = [d for d in M if d["tc"] == 45], [d for d in M if d["tc"] == 55]
    cold, warm = [d for d in M if d["te"] <= -20], [d for d in M if d["te"] > -20]
    jobs = [("secop", M, H, X0, None, "full")]
    jobs += [("secop", M[:i] + M[i + 1:], [M[i]], X0, None, f"loo{i}") for i in range(len(M))]
    rng = np.random.default_rng(0)
    for k in range(8):
        x0 = [l + (h - l) * u for l, h, u in zip((0.01, 0.02, 0.1, 0.6, 0.0), (0.06, 0.1, 0.5, 0.9, 0.3), rng.random(5))]
        jobs.append(("secop", M, H, x0, None, f"start{k}"))
    jobs += [("secop", lo45, hi55, X0, None, "train45_test55"), ("secop", hi55, lo45, X0, None, "train55_test45"),
             ("secop", cold, warm, X0, None, "trainCold_testWarm"), ("secop", warm, cold, X0, None, "trainWarm_testCold"),
             ("secop", M, H, X0, None, "no_cylinder_heat", {"c_ht": 0.0}), ("secop", M, H, X0, {2: 0.0}, "no_suction_heating"),
             ("secop", M, H, X0, {4: 0.0}, "no_constant_loss")]
    # no valve loss: valves opened 3 to 4 times wider than calibrated; needs finer steps to stay stable
    for k, x0 in enumerate(([0.016, 0.1, 0.40, 0.67, 0.06], [0.025, 0.1, 0.30, 0.66, 0.05], [0.03, 0.1, 0.25, 0.62, 0.05])):
        jobs.append(("secop", M, H, x0, {1: 0.10}, f"no_valve_loss{k}", {}, 2880))
    B = load_bitzer()
    jobs += [("bitzer", [d for d in B if d["set"] == "map"], [d for d in B if d["set"] != "map"], X0, None, "bitzer_full")]
    with ProcessPoolExecutor(10) as ex:
        F = {}
        for a in ex.map(job_fit, jobs):
            F[a["tag"]] = a
            print(a["tag"], "cost", round(a["cost"], 6), np.round(a["x"], 4).tolist(), "bound", a["at_bound"], flush=True)

    x = np.array(F["full"]["x"])
    J, res = np.array(F["full"]["jac"]), np.array(F["full"]["resid"])
    dof = len(res) - 5
    cov = np.linalg.pinv(J.T @ J) * (res @ res) / dof
    sd = np.sqrt(np.diag(cov))
    R["identifiability"] = dict(parameters=dict(zip(KEYS, x.tolist())), std_error=dict(zip(KEYS, sd.tolist())),
                                rel_std_pct=dict(zip(KEYS, (100 * sd / x).tolist())),
                                correlation=(cov / np.outer(sd, sd)).tolist(),
                                cond_scaled=float(np.linalg.cond(J * x)))
    R["fit_full"] = dict(fit=summ(F["full"]["train"]), held_out=summ(F["full"]["test"]))
    R["loo"] = dict(summary=summ([F[f"loo{i}"]["test"][0] for i in range(12)]),
                    points=[dict(te=M[i]["te"], tc=M[i]["tc"], e=F[f"loo{i}"]["test"][0],
                                 x=F[f"loo{i}"]["x"]) for i in range(12)])
    R["multistart"] = [dict(tag=t, cost=F[t]["cost"], x=F[t]["x"]) for t in ["full"] + [f"start{k}" for k in range(8)]]
    R["ablation"] = {t: dict(fit=summ(F[t]["train"]), held_out=summ(F[t]["test"]), x=F[t]["x"], at_bound=F[t]["at_bound"])
                     for t in ("full", "no_cylinder_heat", "no_suction_heating", "no_constant_loss")}
    nv = [F[f"no_valve_loss{k}"] for k in range(3)]
    R["ablation"]["no_valve_loss_all_starts"] = [dict(cost=f["cost"], x=f["x"], failed=f.get("failed")) for f in nv]
    ok = [f for f in nv if f["cost"] == f["cost"]]
    if ok:
        b = min(ok, key=lambda f: f["cost"])
        R["ablation"]["no_valve_loss"] = dict(fit=summ(b["train"]), held_out=summ(b["test"]), x=b["x"], at_bound=b["at_bound"])
    # prediction error bars: twice the leave-one-out RMSE; spread of the 12 refitted models at the held-out points
    L = np.array([F[f"loo{i}"]["test"][0] for i in range(12)])
    rmse = np.sqrt((L ** 2).mean(axis=0))
    T = np.array([F[f"loo{i}"]["x"] for i in range(12)])
    spread = []
    for d, e in zip(H, F["full"]["test"]):
        E = np.array([errs(build("secop", t), [d])[0] for t in T])
        spread.append(dict(te=d["te"], tc=d["tc"], m_err=e[0], p_err=e[1], m_spread=[E[:, 0].min(), E[:, 0].max()],
                           p_spread=[E[:, 1].min(), E[:, 1].max()]))
    R["prediction"] = dict(rmse_m_pct=100 * rmse[0], rmse_p_pct=100 * rmse[1],
                           inside_2rmse_m=int(sum(abs(q["m_err"]) <= 2 * rmse[0] for q in spread)),
                           inside_2rmse_p=int(sum(abs(q["p_err"]) <= 2 * rmse[1] for q in spread)), points=spread)
    R["extrapolation"] = {}
    for t, tr, te in (("full", M, H), ("train45_test55", lo45, hi55), ("train55_test45", hi55, lo45),
                      ("trainCold_testWarm", cold, warm), ("trainWarm_testCold", warm, cold)):
        bf, rule = baseline(tr, te)
        R["extrapolation"][t] = dict(model=summ(F[t]["test"]), baseline=summ(bf),
                                     baseline_linear=summ(baseline(tr, te, 1)[0]),
                                     rule_m_mean=round(float(np.abs(np.array(rule)[:, 0]).mean() * 100), 2),
                                     at_bound=F[t]["at_bound"], x=F[t]["x"])
    bl = [baseline(M[:i] + M[i + 1:], [M[i]])[0][0] for i in range(12)]
    R["loo"]["baseline_summary"] = summ(bl)
    R["loo"]["baseline_linear_summary"] = summ([baseline(M[:i] + M[i + 1:], [M[i]], 1)[0][0] for i in range(12)])
    R["bitzer"] = dict(fit=summ(F["bitzer_full"]["train"]), held_out=summ(F["bitzer_full"]["test"]), x=F["bitzer_full"]["x"])
    for k in ("efficiency", "speed", "rating", "valve_loss", "valve_area", "sensitivity", "map", "low_superheat"):
        save(k, R[k])
    (OUT / "results.json").write_text(json.dumps(R, indent=1, default=float))
    print("done")


if __name__ == "__main__":
    main()
