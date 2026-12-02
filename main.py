"""Streamlit app: propane reciprocating compressor. Run: streamlit run main.py"""
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from model import Compressor, capacity, p_sat, simulate

HERE = Path(__file__).resolve().parent
PRESETS = {
    "Secop NLE10CN (hermetic, 1 cylinder)": "secop",
    "Bitzer 6G-40.2 (semi-hermetic, 6 cylinders)": "bitzer",
}
RANGES = {"secop": "evaporating -35 to 10 °C, condensing 40 to 55 °C, return gas 20 to 35 °C",
          "bitzer": "evaporating 0 °C, condensing 40 to 55 °C, superheat 21 to 35 K"}
DEFAULTS = {"secop": (-10.0, 45.0, 42.0), "bitzer": (0.0, 45.0, 28.0)}  # te, tc, superheat


@st.cache_data
def calibration():
    return json.loads((HERE / "data" / "calibration.json").read_text())


@st.cache_data(show_spinner=False)
def run(c, te, tc, t_suc):
    return simulate(c, te, tc, t_suc)


@st.cache_data(show_spinner="Computing map...")
def compressor_map(c, te_vals, tc_vals, sh):
    rows = []
    for te in te_vals:
        for tc in tc_vals:
            try:
                r = simulate(c, te, tc, te + sh, steps=360)
                rows.append((te, tc, r["m_dot"] * 3600, r["power_el"] / 1000, capacity(r, tc, tc) / 1000,
                             r["eta_vol"], r["eta_global"]))
            except ValueError:
                rows.append((te, tc) + (np.nan,) * 5)
    return rows


def layout(fig, title, x, y):
    fig.update_layout(title=title, xaxis_title=x, yaxis_title=y, template="plotly_white",
                      margin=dict(l=20, r=20, t=50, b=20))
    return fig


def pv_figure(r):
    v, p = r["volume"] * 1e6, r["pressure"] / 1e5
    fig = go.Figure(go.Scatter(x=np.append(v, v[0]), y=np.append(p, p[0]), mode="lines", name="Cycle",
                               line=dict(width=3, color="#0b3d91")))
    for key, name, col in (("lift_suc", "Suction valve open", "#2a9d5c"), ("lift_dis", "Discharge valve open", "#d1495b")):
        m = r[key] > 0
        fig.add_trace(go.Scatter(x=v[m], y=p[m], mode="markers", name=name, marker=dict(size=5, color=col)))
    for val, name in ((r["p_s"], "Suction line"), (r["p_d"], "Discharge line")):
        fig.add_hline(y=val / 1e5, line=dict(dash="dot", color="#888888"), annotation_text=name)
    return layout(fig, "P-V diagram (one cylinder)", "Volume (cm³)", "Pressure (bar)")


def valve_figure(r):
    th = np.degrees(r["theta"])
    fig = go.Figure()
    for key, name, col in (("lift_suc", "Suction", "#2a9d5c"), ("lift_dis", "Discharge", "#d1495b")):
        fig.add_trace(go.Scatter(x=th, y=r[key] * 100, mode="lines", name=name, line=dict(color=col, width=2),
                                 fill="tozeroy"))
    return layout(fig, "Valve lift", "Crank angle (°)", "Lift (% of full)")


def crank_figure(c, deg):
    """Slider-crank to scale: vertical axis is the cylinder axis, top dead centre at 0°."""
    r, th = c.stroke / 2 * 1e3, np.radians(deg)
    px, py = r * np.sin(th), r * np.cos(th)
    pist = py + np.sqrt((c.rod * 1e3) ** 2 - px ** 2)
    half = c.bore * 1e3 / 2
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, px], y=[0, py], mode="lines+markers", name="Crank", line=dict(width=5, color="#0b3d91")))
    fig.add_trace(go.Scatter(x=[px, 0], y=[py, pist], mode="lines+markers", name="Connecting rod",
                             line=dict(width=4, color="#e08e2b")))
    fig.add_shape(type="rect", x0=-half, x1=half, y0=pist, y1=pist + 0.5 * r, fillcolor="#b0b8c4")
    top = r + c.rod * 1e3 + 0.5 * r + 2 * c.clearance * r
    for x in (-half, half):
        fig.add_shape(type="line", x0=x, x1=x, y0=c.rod * 1e3 - r, y1=top, line=dict(width=3, color="#555555"))
    fig.add_shape(type="line", x0=-half, x1=half, y0=top, y1=top, line=dict(width=3, color="#555555"))
    fig.update_yaxes(scaleanchor="x")
    fig.update_layout(height=520)
    return layout(fig, f"Crank angle {deg:.0f}°", "mm", "mm")


def main():
    st.set_page_config(page_title="Propane Reciprocating Compressor", layout="wide")
    st.title("Propane (R290) reciprocating compressor")
    st.caption("Crank-angle model with CoolProp properties and pressure-driven valves, calibrated on published data.")
    cal = calibration()

    with st.sidebar:
        label = st.selectbox("Compressor", list(PRESETS))
        key = PRESETS[label]
        base = Compressor(**cal[key]["parameters"])
        st.caption(f"Calibrated for: {RANGES[key]}. Outside this the model extrapolates.")
        te0, tc0, sh0 = DEFAULTS[key]
        st.header("Operating point")
        te = st.slider("Evaporating temperature (°C)", -35.0, 15.0, te0, 0.5, key=f"te_{key}")
        tc = st.slider("Condensing temperature (°C)", 30.0, 65.0, tc0, 0.5, key=f"tc_{key}")
        sh = st.slider("Suction superheat (K)", 5.0, 70.0, sh0, 1.0, key=f"sh_{key}")
        rpm = st.slider("Speed (rpm)", 600, 3600, int(base.rpm), 10, key=f"rpm_{key}")
        st.header("Design")
        bore = st.slider("Bore (mm)", 15.0, 100.0, round(base.bore * 1e3, 1), 0.1, key=f"b_{key}")
        stroke = st.slider("Stroke (mm)", 15.0, 100.0, round(base.stroke * 1e3, 1), 0.1, key=f"s_{key}")
        clearance = st.slider("Clearance (%)", 0.5, 15.0, round(base.clearance * 100, 1), 0.1, key=f"c_{key}")
        heat = st.slider("Electrical input heating the suction gas (%)", 0.0, 70.0,
                         round(base.heat_frac * 100, 1), 0.1, key=f"h_{key}")
        st.header("Valves")
        cs = st.slider("Suction cracking pressure (kPa)", 0.0, 50.0, base.crack_suc / 1e3, 0.5, key=f"cs_{key}")
        cd = st.slider("Discharge cracking pressure (kPa)", 0.0, 100.0, base.crack_dis / 1e3, 0.5, key=f"cd_{key}")
        st.header("Low-pressure switch")
        cut_out = st.slider("Cut-out (bar)", 0.5, 8.0, 1.0, 0.1)
        cut_in = st.slider("Cut-in (bar)", 0.6, 10.0, 1.5, 0.1)

    if cut_in <= cut_out:
        st.error("Cut-in must be above cut-out.")
        st.stop()
    # ON above cut-in, OFF below cut-out, hold in between
    ps_bar = p_sat(te) / 1e5
    running = st.session_state.get("running", True)
    running = True if ps_bar >= cut_in else False if ps_bar <= cut_out else running
    st.session_state["running"] = running
    if not running:
        st.warning(f"OFF: suction pressure {ps_bar:.2f} bar is below the switch settings.")
        st.stop()

    try:
        # use the slider value only where it was moved, so presets keep their exact calibrated parameters
        pick = lambda new, old, nd: old if abs(new - round(old, nd)) < 1e-9 else new
        c = replace(base, rpm=rpm, bore=pick(bore, base.bore * 1e3, 1) / 1e3,
                    stroke=pick(stroke, base.stroke * 1e3, 1) / 1e3,
                    clearance=pick(clearance, base.clearance * 100, 1) / 100,
                    heat_frac=pick(heat, base.heat_frac * 100, 1) / 100, crack_suc=cs * 1e3, crack_dis=cd * 1e3)
        r = run(c, te, tc, te + sh)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    if not r["converged"]:
        st.warning("The cycle did not fully converge at this setting.")

    q = capacity(r, tc, tc)
    cols = st.columns(6)
    for col, (name, val) in zip(cols, (
            ("Mass flow", f"{r['m_dot'] * 3600:.2f} kg/h"), ("Electrical power", f"{r['power_el'] / 1e3:.3f} kW"),
            ("Cooling capacity", f"{q / 1e3:.2f} kW"), ("COP (cooling)", f"{q / r['power_el']:.2f}"),
            ("Volumetric efficiency", f"{r['eta_vol'] * 100:.1f} %"), ("Global efficiency", f"{r['eta_global'] * 100:.1f} %"))):
        col.metric(name, val)
    st.caption(f"Pressure ratio {r['pressure_ratio']:.2f} · suction gas at the cylinder {r['t_suc_heated']:.0f} °C · "
               f"cylinder discharge temperature {r['t_dis']:.0f} °C (adiabatic cylinder, not validated) · "
               f"capacity with saturated liquid.")

    t1, t2, t3, t4, t5 = st.tabs(["P-V diagram", "Valves", "Crank", "Map", "Validation"])
    with t1:
        st.plotly_chart(pv_figure(r), use_container_width=True)
    with t2:
        st.plotly_chart(valve_figure(r), use_container_width=True)
        st.write(f"Peak under-pressure in suction: {(r['p_s'] - r['pressure'].min()) / 1e3:.1f} kPa · "
                 f"peak over-pressure in discharge: {(r['pressure'].max() - r['p_d']) / 1e3:.1f} kPa")
    with t3:
        st.plotly_chart(crank_figure(c, st.slider("Crank angle (°)", 0, 360, 45)), use_container_width=True)
    with t4:
        st.write("Map for the current design and superheat, with saturated liquid.")
        if st.button("Compute map"):
            st.session_state["map"] = (label, compressor_map(c, tuple(np.linspace(-30, 10, 5)),
                                                             tuple(np.linspace(35, 60, 6)), sh))
        if "map" in st.session_state:
            made_for, rows = st.session_state["map"]
            names = ["te_C", "tc_C", "m_dot_kg_h", "power_kW", "capacity_kW", "eta_vol", "eta_global"]
            pickm = st.selectbox("Quantity", names[2:])
            a = np.array(rows)
            te_u, tc_u = np.unique(a[:, 0]), np.unique(a[:, 1])
            z = a[:, names.index(pickm)].reshape(len(te_u), len(tc_u))
            fig = go.Figure(go.Contour(x=tc_u, y=te_u, z=z, colorscale="Viridis", colorbar=dict(title=pickm)))
            st.caption(f"Computed for: {made_for}")
            st.plotly_chart(layout(fig, pickm, "Condensing (°C)", "Evaporating (°C)"), use_container_width=True)
            csv = "\n".join([",".join(names)] + [",".join(f"{v:.4f}" for v in row) for row in rows])
            st.download_button("Download CSV", csv, "r290_compressor_map.csv", "text/csv")
    with t5:
        e = cal[key]["errors"]
        st.table({"data": ["used in fit", "held out"], "points": [e["fit"]["n"], e["held_out"]["n"]],
                  "mass flow, mean |error| %": [e[k]["mass_flow_pct"]["mean_abs"] for k in ("fit", "held_out")],
                  "mass flow, max %": [e[k]["mass_flow_pct"]["max_abs"] for k in ("fit", "held_out")],
                  "power, mean |error| %": [e[k]["power_pct"]["mean_abs"] for k in ("fit", "held_out")],
                  "power, max %": [e[k]["power_pct"]["max_abs"] for k in ("fit", "held_out")]})
        img = HERE / "figures" / "validation.png"
        if img.exists():
            st.image(str(img))


if __name__ == "__main__":
    main()
