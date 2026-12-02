import numpy as np
from scipy.integrate import simpson
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px


class ValveModel:
    """Dynamic valve model with pressure-dependent opening/closing."""

    def __init__(self, cracking_pressure, closing_pressure, flow_coeff=0.8):
        """
        Args:
            cracking_pressure: Pressure at which valve starts to open [kPa]
            closing_pressure: Pressure at which valve fully closes [kPa]
            flow_coeff: Flow coefficient (0-1), affects opening compliance
        """
        self.p_crack = float(cracking_pressure)
        self.p_close = float(closing_pressure)
        self.flow_coeff = float(flow_coeff)
        self.is_open = False
        self.lift = 0.0  # Normalized valve lift (0-1)

    def update(self, cylinder_pressure, chamber_pressure, is_suction=True):
        """Update valve state based on pressure differential.

        Args:
            cylinder_pressure: Current cylinder pressure [kPa]
            chamber_pressure: Suction/discharge chamber pressure [kPa]
            is_suction: True for suction valve, False for discharge

        Returns:
            (is_open, lift, flow_rate_factor)
        """
        if is_suction:
            # Suction valve opens when cylinder pressure drops below chamber
            dp = chamber_pressure - cylinder_pressure
            threshold = self.p_crack
        else:
            # Discharge valve opens when cylinder pressure exceeds chamber
            dp = cylinder_pressure - chamber_pressure
            threshold = self.p_crack

        # Smooth opening curve
        if dp >= threshold:
            # Valve opening proportional to pressure difference
            self.lift = min(1.0, (dp - threshold) / (threshold * 0.2))
            self.is_open = True
        else:
            self.lift = 0.0
            self.is_open = False

        # Flow rate factor based on lift
        flow_factor = self.lift ** 2 * self.flow_coeff if self.is_open else 0.0
        return self.is_open, self.lift, flow_factor


class CompressorPhysics:
    """Enhanced physics engine with valve dynamics."""

    def __init__(
        self,
        bore,
        stroke,
        con_rod_length,
        clearance_ratio,
        suction_pressure,
        discharge_pressure,
        suction_temperature,
        polytropic_index,
        motor_power,
        heat_absorption_frac,
        gas_constant=0.287,
        suction_cp=1.005,
        cut_in_pressure=None,
        cut_out_pressure=None,
        initial_running=True,
        cylinders=1,
        points_per_cycle=720,
        suction_valve_crack=15,  # kPa above chamber
        discharge_valve_crack=20,  # kPa above chamber
    ):
        if bore <= 0 or stroke <= 0 or con_rod_length <= 0:
            raise ValueError("Bore, stroke, and connecting rod length must be > 0.")
        if con_rod_length <= stroke / 2:
            raise ValueError("Connecting rod length must be larger than crank radius (stroke/2).")
        if not (0 <= clearance_ratio < 1):
            raise ValueError("clearance_ratio must be in [0, 1).")
        if suction_pressure <= 0 or discharge_pressure <= 0:
            raise ValueError("Suction and discharge pressures must be > 0 kPa.")
        if suction_temperature <= 0:
            raise ValueError("Suction temperature must be > 0 K.")

        self.bore = float(bore)
        self.stroke = float(stroke)
        self.r = self.stroke / 2.0
        self.l = float(con_rod_length)
        self.area = (np.pi / 4.0) * self.bore ** 2

        self.clearance_ratio = float(clearance_ratio)
        self.cylinders = int(cylinders)

        self.P_s = float(suction_pressure)
        self.P_d = float(discharge_pressure)
        self.T_s = float(suction_temperature)
        self.n = float(polytropic_index)
        self.R = float(gas_constant)
        self.cp = float(suction_cp)

        self.motor_power = float(motor_power)
        self.heat_frac = float(heat_absorption_frac)

        self.cut_in_pressure = self.P_s if cut_in_pressure is None else float(cut_in_pressure)
        self.cut_out_pressure = self.P_d if cut_out_pressure is None else float(cut_out_pressure)
        if self.cut_in_pressure >= self.cut_out_pressure:
            raise ValueError("cut_in_pressure must be smaller than cut_out_pressure.")
        self.is_running = bool(initial_running)

        self.V_swept = self.area * self.stroke
        self.V_clearance = self.clearance_ratio * self.V_swept
        self.V_max = self.V_clearance + self.V_swept

        self.theta = np.linspace(0.0, 2.0 * np.pi, int(points_per_cycle) + 1)

        # Valve models
        self.suction_valve = ValveModel(suction_valve_crack, suction_valve_crack * 0.5)
        self.discharge_valve = ValveModel(discharge_valve_crack, discharge_valve_crack * 0.5)

    def volume(self, theta):
        """Instantaneous cylinder volume from slider-crank kinematics."""
        theta = np.asarray(theta, dtype=float)
        root_arg = self.l ** 2 - (self.r * np.sin(theta)) ** 2
        root_arg = np.maximum(root_arg, 0.0)
        x = self.r * (1.0 - np.cos(theta)) + (self.l - np.sqrt(root_arg))
        return self.V_clearance + self.area * x

    def update_control_state(self, control_pressure):
        """Update ON/OFF state."""
        p = float(control_pressure)
        if p <= self.cut_in_pressure:
            self.is_running = True
        elif p >= self.cut_out_pressure:
            self.is_running = False
        return self.is_running

    def valve_event_volumes(self):
        """Compute theoretical valve event volumes."""
        pressure_ratio = self.P_d / self.P_s
        v_suction_open = self.V_clearance * (pressure_ratio ** (1.0 / self.n))
        v_discharge_open = self.V_max * ((self.P_s / self.P_d) ** (1.0 / self.n))
        v_suction_open = float(np.clip(v_suction_open, self.V_clearance, self.V_max))
        v_discharge_open = float(np.clip(v_discharge_open, self.V_clearance, self.V_max))
        return {
            "V_suction_open": v_suction_open,
            "V_discharge_open": v_discharge_open,
            "V_tdc": self.V_clearance,
            "V_bdc": self.V_max,
        }

    def pv_cycle_with_valves(self):
        """Compute P-V cycle with dynamic valve states."""
        theta = self.theta
        volume = self.volume(theta)
        pressure = np.empty_like(volume)
        suction_valve_open = np.zeros_like(volume, dtype=bool)
        discharge_valve_open = np.zeros_like(volume, dtype=bool)
        valve_lift_suction = np.zeros_like(volume)
        valve_lift_discharge = np.zeros_like(volume)

        events = self.valve_event_volumes()
        v_suction_open = events["V_suction_open"]
        v_discharge_open = events["V_discharge_open"]

        downstroke = theta <= np.pi
        upstroke = ~downstroke

        expansion_mask = downstroke & (volume < v_suction_open)
        suction_mask = downstroke & ~expansion_mask

        pressure[expansion_mask] = self.P_d * (self.V_clearance / volume[expansion_mask]) ** self.n
        pressure[suction_mask] = self.P_s
        suction_valve_open[suction_mask] = True

        compression_mask = upstroke & (volume > v_discharge_open)
        discharge_mask = upstroke & ~compression_mask

        pressure[compression_mask] = self.P_s * (self.V_max / volume[compression_mask]) ** self.n
        pressure[discharge_mask] = self.P_d
        discharge_valve_open[discharge_mask] = True

        for i in np.where(suction_mask)[0]:
            s_open, s_lift, _ = self.suction_valve.update(pressure[i], self.P_s, is_suction=True)
            valve_lift_suction[i] = s_lift

        for i in np.where(discharge_mask)[0]:
            d_open, d_lift, _ = self.discharge_valve.update(pressure[i], self.P_d, is_suction=False)
            valve_lift_discharge[i] = d_lift

        pressure = np.clip(pressure, self.P_s, self.P_d)

        return {
            "theta": theta,
            "volume": volume,
            "pressure": pressure,
            "suction_valve_open": suction_valve_open,
            "discharge_valve_open": discharge_valve_open,
            "valve_lift_suction": valve_lift_suction,
            "valve_lift_discharge": valve_lift_discharge,
        }

    def volumetric_efficiency(self):
        """Volumetric efficiency with clearance gas re-expansion."""
        pressure_ratio = self.P_d / self.P_s
        eta_v = 1.0 + self.clearance_ratio - self.clearance_ratio * (pressure_ratio ** (1.0 / self.n))
        return float(max(eta_v, 0.0))

    def _suction_volumetric_flow(self, rpm):
        """Theoretical suction volumetric flow rate."""
        rev_per_sec = float(rpm) / 60.0
        return self.cylinders * self.V_swept * rev_per_sec * self.volumetric_efficiency()

    def adjusted_suction_state(self, rpm=1500):
        """Solve semi-hermetic pre-heating effect."""
        if not self.is_running:
            rho_off = self.P_s / (self.R * self.T_s)
            return self.T_s, rho_off, 0.0

        q_abs = self.motor_power * self.heat_frac
        vdot_suction = self._suction_volumetric_flow(rpm)

        if vdot_suction <= 0.0:
            rho_off = self.P_s / (self.R * self.T_s)
            return self.T_s, rho_off, 0.0

        # Balance: T = T_s + q_abs / (m_dot * cp) with m_dot = P_s * Vdot / (R * T),
        # so T = T_s + a * T, which gives T = T_s / (1 - a) for a < 1.
        a = q_abs * self.R / (self.P_s * vdot_suction * self.cp)
        if a >= 1.0:
            raise ValueError(
                "Motor heat is too large for the suction gas flow: no steady state exists. "
                "Reduce motor power or heat absorption, or increase the flow."
            )
        t_adj = self.T_s / (1.0 - a)

        rho_adj = self.P_s / (self.R * t_adj)
        m_dot_adj = rho_adj * vdot_suction
        return float(t_adj), float(rho_adj), float(m_dot_adj)

    def mass_flow_rate(self, rpm=1500):
        """Mass flow rate."""
        _, _, m_dot = self.adjusted_suction_state(rpm=rpm)
        return float(m_dot)

    def indicated_work_per_cycle(self):
        """Indicated work per cycle."""
        if not self.is_running:
            return 0.0
        cycle = self.pv_cycle_with_valves()
        # The closed P-V integral is negative for a compressor; return the work input.
        return float(-simpson(y=cycle["pressure"], x=cycle["volume"]))

    def indicated_power(self, rpm=1500):
        """Indicated power."""
        if not self.is_running:
            return 0.0
        rev_per_sec = float(rpm) / 60.0
        w_cycle = self.indicated_work_per_cycle()
        return float(w_cycle * rev_per_sec * self.cylinders)

    def discharge_temperature(self, rpm=1500):
        """Estimate discharge temperature from polytropic process."""
        if self.P_s <= 0:
            return self.T_s
        pressure_ratio = self.P_d / self.P_s
        exponent = (self.n - 1) / self.n
        t_adj, _, _ = self.adjusted_suction_state(rpm=rpm)
        return t_adj * (pressure_ratio ** exponent)

    def performance_summary(self, rpm=1500):
        """Return all performance metrics."""
        t_adj, rho_adj, m_dot = self.adjusted_suction_state(rpm=rpm)
        events = self.valve_event_volumes()
        cycle = self.pv_cycle_with_valves()
        t_discharge = self.discharge_temperature(rpm=rpm)

        return {
            "running": self.is_running,
            "volumetric_efficiency": self.volumetric_efficiency(),
            "mass_flow_rate_kg_s": m_dot,
            "indicated_power_kW": self.indicated_power(rpm=rpm),
            "adjusted_suction_temperature_K": t_adj,
            "adjusted_suction_density_kg_m3": rho_adj,
            "discharge_temperature_K": t_discharge,
            "valve_events_m3": events,
            "pv_cycle": cycle,
        }


def build_pv_cycle_figure(cycle_data):
    """Build P-V diagram with valve states."""
    fig = go.Figure()

    # Add P-V curve
    fig.add_trace(
        go.Scatter(
            x=cycle_data["volume"],
            y=cycle_data["pressure"],
            mode="lines",
            line={"width": 3, "color": "#1f77b4"},
            name="P-V Cycle",
            hovertemplate="V: %{x:.6f} m³<br>P: %{y:.1f} kPa<extra></extra>",
        )
    )

    # Mark valve opening regions
    suction_x = cycle_data["volume"][cycle_data["suction_valve_open"]]
    suction_y = cycle_data["pressure"][cycle_data["suction_valve_open"]]
    if len(suction_x) > 0:
        fig.add_trace(
            go.Scatter(
                x=suction_x,
                y=suction_y,
                mode="markers",
                marker={"size": 8, "color": "#2ca02c"},
                name="Suction Valve Open",
            )
        )

    discharge_x = cycle_data["volume"][cycle_data["discharge_valve_open"]]
    discharge_y = cycle_data["pressure"][cycle_data["discharge_valve_open"]]
    if len(discharge_x) > 0:
        fig.add_trace(
            go.Scatter(
                x=discharge_x,
                y=discharge_y,
                mode="markers",
                marker={"size": 8, "color": "#d62728"},
                name="Discharge Valve Open",
            )
        )

    fig.update_layout(
        title="P-V Diagram with Valve States",
        xaxis_title="Volume (m³)",
        yaxis_title="Pressure (kPa)",
        template="plotly_white",
        hovermode="closest",
    )
    return fig


def build_valve_lift_figure(cycle_data):
    """Build valve lift vs. crank angle."""
    theta_deg = np.degrees(cycle_data["theta"])

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=theta_deg,
            y=cycle_data["valve_lift_suction"] * 100,
            mode="lines",
            line={"width": 2, "color": "#2ca02c"},
            name="Suction Valve Lift",
            fill="tozeroy",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=theta_deg,
            y=cycle_data["valve_lift_discharge"] * 100,
            mode="lines",
            line={"width": 2, "color": "#d62728"},
            name="Discharge Valve Lift",
            fill="tozeroy",
        )
    )

    fig.update_layout(
        title="Valve Lift vs. Crank Angle",
        xaxis_title="Crank Angle (°)",
        yaxis_title="Valve Lift (%)",
        template="plotly_white",
        hovermode="x unified",
    )
    return fig


def build_crankshaft_diagram(theta_deg):
    """Build animated crankshaft position diagram."""
    fig = go.Figure()

    # Crank circle
    crank_circle = go.Scatter(
        x=[0, 50 * np.cos(np.radians(theta_deg))],
        y=[0, 50 * np.sin(np.radians(theta_deg))],
        mode="lines+markers",
        line={"width": 3, "color": "#1f77b4"},
        marker={"size": [10, 8]},
        name="Crank Pin",
    )
    fig.add_trace(crank_circle)

    # Piston rod (simplified)
    fig.add_trace(
        go.Scatter(
            x=[50 * np.cos(np.radians(theta_deg)), 100],
            y=[50 * np.sin(np.radians(theta_deg)), 0],
            mode="lines",
            line={"width": 2, "color": "#ff7f0e"},
            name="Connecting Rod",
        )
    )

    # Cylinder block
    fig.add_shape(
        type="rect",
        x0=90,
        x1=110,
        y0=-30,
        y1=30,
        line={"color": "gray", "width": 2},
        fillcolor="lightgray",
    )

    fig.update_layout(
        title=f"Crankshaft Position (θ = {theta_deg:.1f}°)",
        xaxis={"scaleanchor": "y", "scaleratio": 1, "showgrid": True},
        yaxis={"scaleanchor": "x", "scaleratio": 1, "showgrid": True},
        template="plotly_white",
        width=500,
        height=500,
    )
    return fig


def build_gauge_chart(value, min_val, max_val, title, unit=""):
    """Build a gauge chart for metrics."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number+delta",
            value=value,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": title},
            delta={"reference": max_val * 0.5},
            gauge={
                "axis": {"range": [min_val, max_val]},
                "bar": {"color": "darkblue"},
                "steps": [
                    {"range": [min_val, max_val * 0.5], "color": "lightgray"},
                    {"range": [max_val * 0.5, max_val], "color": "gray"},
                ],
                "threshold": {
                    "line": {"color": "red", "width": 4},
                    "thickness": 0.75,
                    "value": max_val * 0.9,
                },
            },
        )
    )
    fig.update_layout(height=300, margin={"l": 10, "r": 10, "t": 50, "b": 10})
    return fig


def run_streamlit_app():
    """Run the advanced interactive dashboard."""
    st.set_page_config(
        page_title="Advanced Compressor Simulator",
        page_icon="⚙️",
        layout="wide",
    )

    st.title("🔧 Advanced Reciprocating Compressor Simulator")
    st.markdown(
        "Interactive thermodynamic engine with **valve dynamics**, **crankshaft visualization**, and real-time metrics."
    )

    with st.sidebar:
        st.header("⚙️ Compressor Geometry")
        bore_mm = st.slider("Bore (mm)", 20.0, 150.0, 65.0, 0.5)
        stroke_mm = st.slider("Stroke (mm)", 20.0, 150.0, 52.0, 0.5)
        rod_mm = st.slider("Connecting Rod (mm)", 40.0, 300.0, 110.0, 1.0)
        cylinders = st.slider("Cylinders", 1, 8, 2, 1)
        clearance_pct = st.slider("Clearance Ratio (%)", 0.0, 25.0, 6.0, 0.5)

        st.header("🌡️ Operating Conditions")
        suction_p = st.slider("Suction Pressure (kPa)", 80.0, 400.0, 180.0, 1.0)
        discharge_p = st.slider("Discharge Pressure (kPa)", 300.0, 2000.0, 900.0, 5.0)
        suction_t = st.slider("Suction Temperature (K)", 250.0, 340.0, 295.0, 1.0)
        polytropic_n = st.slider("Polytropic Index (n)", 1.05, 1.50, 1.22, 0.01)
        rpm = st.slider("Speed (RPM)", 300, 3600, 1450, 10)

        st.header("🔥 Semi-Hermetic Motor")
        motor_kw = st.slider("Motor Power (kW)", 0.0, 80.0, 3.0, 0.5)
        heat_frac_pct = st.slider("Heat Absorption (%)", 0.0, 100.0, 10.0, 1.0)

        st.header("🎮 Valve Cracking Pressures")
        suction_crack = st.slider("Suction Crack (kPa above chamber)", 5.0, 50.0, 15.0, 0.5)
        discharge_crack = st.slider("Discharge Crack (kPa above chamber)", 5.0, 50.0, 20.0, 0.5)

        st.header("🛑 Pressure Control")
        cut_in = st.slider("Cut-In (kPa)", 80.0, 1200.0, 250.0, 1.0)
        cut_out = st.slider("Cut-Out (kPa)", 120.0, 2000.0, 800.0, 1.0)
        control_p = st.slider("Control Pressure (kPa)", 80.0, 2000.0, 300.0, 1.0)

    if cut_in >= cut_out:
        st.error("❌ Cut-in must be lower than cut-out pressure")
        st.stop()
    if discharge_p <= suction_p:
        st.error("❌ Discharge pressure must exceed suction")
        st.stop()
    if rod_mm <= (stroke_mm / 2.0):
        st.error("❌ Connecting rod must be > stroke/2")
        st.stop()

    if "compressor_running" not in st.session_state:
        st.session_state.compressor_running = True

    compressor = CompressorPhysics(
        bore=bore_mm / 1000.0,
        stroke=stroke_mm / 1000.0,
        con_rod_length=rod_mm / 1000.0,
        clearance_ratio=clearance_pct / 100.0,
        suction_pressure=suction_p,
        discharge_pressure=discharge_p,
        suction_temperature=suction_t,
        polytropic_index=polytropic_n,
        motor_power=motor_kw,
        heat_absorption_frac=heat_frac_pct / 100.0,
        cut_in_pressure=cut_in,
        cut_out_pressure=cut_out,
        initial_running=st.session_state.compressor_running,
        cylinders=cylinders,
        suction_valve_crack=suction_crack,
        discharge_valve_crack=discharge_crack,
    )

    running_state = compressor.update_control_state(control_p)
    st.session_state.compressor_running = running_state

    try:
        summary = compressor.performance_summary(rpm=rpm)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    # Key Metrics Row
    st.subheader("📊 Real-Time Metrics")
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        st.metric("Status", "🟢 ON" if summary["running"] else "🔴 OFF")
    with col2:
        st.metric("Suction P", f"{suction_p:.0f} kPa", delta=f"Control: {control_p:.0f}")
    with col3:
        st.metric("Discharge P", f"{discharge_p:.0f} kPa")
    with col4:
        st.metric("Mass Flow", f"{summary['mass_flow_rate_kg_s']:.4f} kg/s")
    with col5:
        st.metric("Power", f"{summary['indicated_power_kW']:.3f} kW")

    # Gauge Row
    st.subheader("🎯 Performance Gauges")
    g1, g2, g3 = st.columns(3)

    with g1:
        fig_gauge1 = build_gauge_chart(
            summary["volumetric_efficiency"] * 100,
            0,
            100,
            "Volumetric Efficiency",
            "%",
        )
        st.plotly_chart(fig_gauge1, use_container_width=True)

    with g2:
        fig_gauge2 = build_gauge_chart(
            summary["adjusted_suction_temperature_K"],
            250,
            340,
            "Suction Temperature",
            "K",
        )
        st.plotly_chart(fig_gauge2, use_container_width=True)

    with g3:
        fig_gauge3 = build_gauge_chart(
            summary["discharge_temperature_K"],
            300,
            450,
            "Discharge Temperature",
            "K",
        )
        st.plotly_chart(fig_gauge3, use_container_width=True)

    # Tabs for detailed views
    tab1, tab2, tab3, tab4 = st.tabs(["P-V Cycle", "Valve Dynamics", "Crankshaft", "Thermodynamics"])

    with tab1:
        st.subheader("Pressure-Volume Cycle")
        fig_pv = build_pv_cycle_figure(summary["pv_cycle"])
        st.plotly_chart(fig_pv, use_container_width=True)

    with tab2:
        col_v1, col_v2 = st.columns(2)
        with col_v1:
            st.subheader("Valve Lift Profile")
            fig_valve = build_valve_lift_figure(summary["pv_cycle"])
            st.plotly_chart(fig_valve, use_container_width=True)

        with col_v2:
            st.subheader("Valve State Summary")
            events = summary["valve_events_m3"]
            st.info(
                f"""
            **Suction Valve Opens at:** {events['V_suction_open']:.7f} m³  
            **Discharge Valve Opens at:** {events['V_discharge_open']:.7f} m³  
            **Clearance Volume (TDC):** {events['V_tdc']:.7f} m³  
            **Max Volume (BDC):** {events['V_bdc']:.7f} m³  
            **Pressure Ratio:** {discharge_p/suction_p:.2f}:1
            """
            )

    with tab3:
        # Interactive crankshaft angle slider
        col_crank_left, col_crank_right = st.columns([2, 1])
        with col_crank_right:
            theta_degrees = st.slider("Crank Angle (°)", 0.0, 360.0, 0.0, 1.0)
        with col_crank_left:
            fig_crank = build_crankshaft_diagram(theta_degrees)
            st.plotly_chart(fig_crank, use_container_width=True)

        # Show instantaneous values at this angle
        theta_rad = np.radians(theta_degrees)
        v_inst = compressor.volume(theta_rad)
        st.write(f"**Instantaneous Volume at {theta_degrees:.1f}°:** {v_inst:.7f} m³")

    with tab4:
        col_t1, col_t2 = st.columns(2)
        with col_t1:
            st.subheader("State Variables")
            st.write(f"**Original Suction Temp:** {suction_t:.2f} K")
            st.write(f"**Adjusted Suction Temp:** {summary['adjusted_suction_temperature_K']:.2f} K")
            st.write(f"**Discharge Temp:** {summary['discharge_temperature_K']:.2f} K")
            st.write(f"**Suction Density:** {summary['adjusted_suction_density_kg_m3']:.6f} kg/m³")

        with col_t2:
            st.subheader("Efficiency Metrics")
            st.write(
                f"**Volumetric Efficiency:** {summary['volumetric_efficiency']*100:.2f}%"
            )
            st.write(f"**Indicated Power:** {summary['indicated_power_kW']:.4f} kW")
            st.write(f"**Mass Flow Rate:** {summary['mass_flow_rate_kg_s']:.6f} kg/s")
            pressure_ratio = discharge_p / suction_p
            st.write(f"**Pressure Ratio (pd/ps):** {pressure_ratio:.2f}")

    st.markdown(
        """
        ---
        **Advanced Features:**
        - ✅ Dynamic valve models with pressure-dependent opening/closing
        - ✅ Crankshaft kinematics with interactive position visualization
        - ✅ Semi-hermetic motor heating from a suction-gas energy balance
        - ✅ Polytropic cycle calculations with clearance gas re-expansion
        - ✅ Real-time gauge displays for key metrics
        - ✅ Valve lift profiles showing opening/closing dynamics
        """
    )


if __name__ == "__main__":
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        if get_script_run_ctx() is not None:
            run_streamlit_app()
        else:
            print("This is a Streamlit application.")
            print("Run it with: streamlit run main_v2.py")
    except ModuleNotFoundError as exc:
        print(f"Missing package: {exc}")
        print("Install: pip install streamlit plotly numpy scipy")
        print("Run: streamlit run main_v2.py")
