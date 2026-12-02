import numpy as np
from scipy.integrate import simpson


class CompressorPhysics:
    """Physics engine for a semi-hermetic pressure-controlled reciprocating compressor.

    Conventions and units:
    - Pressure: kPa
    - Temperature: K
    - Volume: m^3
    - Power: kW
    - Specific heat: kJ/(kg*K)
    - Gas constant: kJ/(kg*K)

    With kPa and m^3, integrated P-V work is directly in kJ.
    """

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
    ):
        # Basic numeric guards for a stable backend.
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
        if polytropic_index <= 0:
            raise ValueError("polytropic_index must be > 0.")
        if not (0 <= heat_absorption_frac <= 1):
            raise ValueError("heat_absorption_frac must be in [0, 1].")
        if gas_constant <= 0 or suction_cp <= 0:
            raise ValueError("gas_constant and suction_cp must be > 0.")
        if cylinders < 1:
            raise ValueError("cylinders must be >= 1.")
        if points_per_cycle < 90:
            raise ValueError("points_per_cycle must be >= 90 for a smooth cycle.")

        # Geometry.
        self.bore = float(bore)
        self.stroke = float(stroke)
        self.r = self.stroke / 2.0
        self.l = float(con_rod_length)
        self.area = (np.pi / 4.0) * self.bore ** 2

        self.clearance_ratio = float(clearance_ratio)
        self.cylinders = int(cylinders)

        # Thermodynamics.
        self.P_s = float(suction_pressure)
        self.P_d = float(discharge_pressure)
        self.T_s = float(suction_temperature)
        self.n = float(polytropic_index)
        self.R = float(gas_constant)
        self.cp = float(suction_cp)

        # Semi-hermetic motor heating.
        self.motor_power = float(motor_power)
        self.heat_frac = float(heat_absorption_frac)

        # Pressure-control (state machine thresholds).
        self.cut_in_pressure = self.P_s if cut_in_pressure is None else float(cut_in_pressure)
        self.cut_out_pressure = self.P_d if cut_out_pressure is None else float(cut_out_pressure)
        if self.cut_in_pressure >= self.cut_out_pressure:
            raise ValueError("cut_in_pressure must be smaller than cut_out_pressure.")
        self.is_running = bool(initial_running)

        # Derived volumes.
        self.V_swept = self.area * self.stroke
        self.V_clearance = self.clearance_ratio * self.V_swept
        self.V_max = self.V_clearance + self.V_swept

        # Crank angle grid (inclusive endpoint for a closed loop in plots).
        self.theta = np.linspace(0.0, 2.0 * np.pi, int(points_per_cycle) + 1)

    def volume(self, theta):
        """Return instantaneous cylinder volume V(theta) from slider-crank kinematics.

        theta can be scalar or array-like and is interpreted in radians.
        """
        theta = np.asarray(theta, dtype=float)

        # Clip tiny floating errors that could make the square-root argument negative.
        root_arg = self.l ** 2 - (self.r * np.sin(theta)) ** 2
        root_arg = np.maximum(root_arg, 0.0)

        # Piston displacement from TDC.
        x = self.r * (1.0 - np.cos(theta)) + (self.l - np.sqrt(root_arg))
        return self.V_clearance + self.area * x

    def update_control_state(self, control_pressure):
        """Update ON/OFF state from pressure-control logic and return the new state.

        Logic:
        - Turn ON at or below cut-in pressure.
        - Turn OFF at or above cut-out pressure.
        - Hold previous state inside the deadband.
        """
        p = float(control_pressure)
        if p <= self.cut_in_pressure:
            self.is_running = True
        elif p >= self.cut_out_pressure:
            self.is_running = False
        return self.is_running

    def valve_event_volumes(self):
        """Compute theoretical valve event volumes for idealized cycle segmentation."""
        pressure_ratio = self.P_d / self.P_s

        # Suction opens during downstroke after clearance gas re-expands to suction pressure.
        v_suction_open = self.V_clearance * (pressure_ratio ** (1.0 / self.n))

        # Discharge opens during upstroke when compressed gas reaches discharge pressure.
        v_discharge_open = self.V_max * ((self.P_s / self.P_d) ** (1.0 / self.n))

        # Keep events physically bounded to [Vc, Vmax] for numerical robustness.
        v_suction_open = float(np.clip(v_suction_open, self.V_clearance, self.V_max))
        v_discharge_open = float(np.clip(v_discharge_open, self.V_clearance, self.V_max))

        return {
            "V_suction_open": v_suction_open,
            "V_discharge_open": v_discharge_open,
            "V_tdc": self.V_clearance,
            "V_bdc": self.V_max,
        }

    def pv_cycle(self):
        """Compute pressure over one full cycle on the crank-angle grid.

        Returns a dict with:
        - theta: crank-angle array [rad]
        - volume: cylinder volume array [m^3]
        - pressure: cylinder pressure array [kPa]
        - phase: string labels for each point (expansion/suction/compression/discharge)
        """
        theta = self.theta
        volume = self.volume(theta)
        pressure = np.empty_like(volume)
        phase = np.empty(volume.shape, dtype="U12")

        events = self.valve_event_volumes()
        v_suction_open = events["V_suction_open"]
        v_discharge_open = events["V_discharge_open"]

        # Index split: downstroke (0..pi) and upstroke (pi..2pi).
        downstroke = theta <= np.pi
        upstroke = ~downstroke

        # Downstroke: expansion then suction.
        expansion_mask = downstroke & (volume < v_suction_open)
        suction_mask = downstroke & ~expansion_mask

        pressure[expansion_mask] = self.P_d * (self.V_clearance / volume[expansion_mask]) ** self.n
        pressure[suction_mask] = self.P_s
        phase[expansion_mask] = "expansion"
        phase[suction_mask] = "suction"

        # Upstroke: compression then discharge.
        compression_mask = upstroke & (volume > v_discharge_open)
        discharge_mask = upstroke & ~compression_mask

        pressure[compression_mask] = self.P_s * (self.V_max / volume[compression_mask]) ** self.n
        pressure[discharge_mask] = self.P_d
        phase[compression_mask] = "compression"
        phase[discharge_mask] = "discharge"

        # Enforce practical pressure bounds to avoid tiny floating overshoot near transitions.
        pressure = np.clip(pressure, self.P_s, self.P_d)

        return {
            "theta": theta,
            "volume": volume,
            "pressure": pressure,
            "phase": phase,
        }

    def volumetric_efficiency(self):
        """Ideal volumetric efficiency with clearance-gas re-expansion."""
        pressure_ratio = self.P_d / self.P_s
        eta_v = 1.0 + self.clearance_ratio - self.clearance_ratio * (pressure_ratio ** (1.0 / self.n))
        return float(max(eta_v, 0.0))

    def _suction_volumetric_flow(self, rpm):
        """Theoretical suction volumetric flow rate [m^3/s] including eta_v and cylinders."""
        rev_per_sec = float(rpm) / 60.0
        return self.cylinders * self.V_swept * rev_per_sec * self.volumetric_efficiency()

    def adjusted_suction_state(self, rpm=1500):
        """Solve semi-hermetic pre-heating effect on suction state.

        The absorbed motor heat raises suction temperature before cylinder entry.
        Because mass flow depends on suction density, and density depends on the
        heated temperature, the balance is solved in closed form.

        Returns:
        - T_s_adj [K]
        - rho_s_adj [kg/m^3]
        - m_dot [kg/s]
        """
        if not self.is_running:
            rho_off = self.P_s / (self.R * self.T_s)
            return self.T_s, rho_off, 0.0

        q_abs = self.motor_power * self.heat_frac  # kJ/s == kW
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
        """Return compressor mass flow rate [kg/s] with semi-hermetic heating adjustment."""
        _, _, m_dot = self.adjusted_suction_state(rpm=rpm)
        return float(m_dot)

    def indicated_work_per_cycle(self):
        """Return indicated work per cycle per cylinder [kJ/cycle]."""
        if not self.is_running:
            return 0.0
        cycle = self.pv_cycle()
        # The closed P-V integral is negative for a compressor; return the work input.
        return float(-simpson(y=cycle["pressure"], x=cycle["volume"]))

    def indicated_power(self, rpm=1500):
        """Return indicated power [kW] for all cylinders."""
        if not self.is_running:
            return 0.0
        rev_per_sec = float(rpm) / 60.0
        w_cycle = self.indicated_work_per_cycle()
        return float(w_cycle * rev_per_sec * self.cylinders)

    def performance_summary(self, rpm=1500):
        """Return key cycle and performance metrics."""
        t_adj, rho_adj, m_dot = self.adjusted_suction_state(rpm=rpm)
        events = self.valve_event_volumes()
        cycle = self.pv_cycle()

        return {
            "running": self.is_running,
            "volumetric_efficiency": self.volumetric_efficiency(),
            "mass_flow_rate_kg_s": m_dot,
            "indicated_power_kW": self.indicated_power(rpm=rpm),
            "adjusted_suction_temperature_K": t_adj,
            "adjusted_suction_density_kg_m3": rho_adj,
            "valve_events_m3": events,
            "pv_cycle": cycle,
        }

    def generate_compressor_map(
        self,
        p_s_range=(100, 500, 10),
        p_d_range=(300, 2500, 50),
        rpm_range=(500, 3600, 200),
    ):
        """Generate a hypothetical compressor map over a grid of operating conditions.

        This uses the physics engine to compute performance at each grid point.
        In production, replace this with real manufacturer data.

        Args:
            p_s_range: (min, max, step) for suction pressure [kPa]
            p_d_range: (min, max, step) for discharge pressure [kPa]
            rpm_range: (min, max, step) for RPM

        Returns:
            dict with keys: P_s, P_d, RPM, mass_flow, eta_v, power, T_discharge
                Each value is a 3D numpy array indexed as [i_ps, i_pd, i_rpm]
        """
        p_s_arr = np.arange(p_s_range[0], p_s_range[1] + 1e-6, p_s_range[2])
        p_d_arr = np.arange(p_d_range[0], p_d_range[1] + 1e-6, p_d_range[2])
        rpm_arr = np.arange(rpm_range[0], rpm_range[1] + 1e-6, rpm_range[2])

        n_ps = len(p_s_arr)
        n_pd = len(p_d_arr)
        n_rpm = len(rpm_arr)

        # Initialize output arrays.
        mass_flow = np.zeros((n_ps, n_pd, n_rpm))
        eta_v = np.zeros((n_ps, n_pd, n_rpm))
        power = np.zeros((n_ps, n_pd, n_rpm))
        t_discharge = np.zeros((n_ps, n_pd, n_rpm))

        # Grid sweep: evaluate each operating point.
        for i, ps in enumerate(p_s_arr):
            for j, pd in enumerate(p_d_arr):
                # Skip physically impossible points.
                if pd <= ps:
                    continue

                # Temporarily update compressor state.
                old_ps, old_pd = self.P_s, self.P_d
                self.P_s, self.P_d = float(ps), float(pd)

                for k, rpm in enumerate(rpm_arr):
                    try:
                        summary = self.performance_summary(rpm=rpm)
                        mass_flow[i, j, k] = summary["mass_flow_rate_kg_s"]
                        eta_v[i, j, k] = summary["volumetric_efficiency"]
                        power[i, j, k] = summary["indicated_power_kW"]
                        t_discharge[i, j, k] = (
                            summary["adjusted_suction_temperature_K"]
                            * (self.P_d / self.P_s) ** ((self.n - 1.0) / self.n)
                        )
                    except Exception:
                        # Mark invalid points as NaN.
                        mass_flow[i, j, k] = np.nan
                        eta_v[i, j, k] = np.nan
                        power[i, j, k] = np.nan
                        t_discharge[i, j, k] = np.nan

                # Restore original state.
                self.P_s, self.P_d = old_ps, old_pd

        return {
            "P_s_kPa": p_s_arr,
            "P_d_kPa": p_d_arr,
            "RPM": rpm_arr,
            "mass_flow_kg_s": mass_flow,
            "volumetric_efficiency": eta_v,
            "indicated_power_kW": power,
            "discharge_temperature_K": t_discharge,
        }


def _build_pv_figure(cycle_data):
    """Build a Plotly P-V figure with one trace per cycle phase."""
    import plotly.graph_objects as go

    phase_colors = {
        "suction": "#1f77b4",
        "compression": "#d62728",
        "discharge": "#2ca02c",
        "expansion": "#9467bd",
    }

    volume = cycle_data["volume"]
    pressure = cycle_data["pressure"]
    phase = cycle_data["phase"]

    fig = go.Figure()
    for phase_name in ["suction", "compression", "discharge", "expansion"]:
        mask = phase == phase_name
        fig.add_trace(
            go.Scatter(
                x=volume[mask],
                y=pressure[mask],
                mode="lines",
                line={"width": 3, "color": phase_colors[phase_name]},
                name=phase_name.title(),
            )
        )

    fig.update_layout(
        title="Reciprocating Compressor P-V Diagram",
        xaxis_title="Volume (m^3)",
        yaxis_title="Pressure (kPa)",
        template="plotly_white",
        legend_title="Stroke",
        margin={"l": 20, "r": 20, "t": 60, "b": 20},
    )
    return fig


def _build_compressor_map_figure(map_data, metric="mass_flow_kg_s", rpm_slice=1500):
    """Build a Plotly contour plot for a specific metric at a fixed RPM.

    Args:
        map_data: output from CompressorPhysics.generate_compressor_map()
        metric: one of 'mass_flow_kg_s', 'volumetric_efficiency', 'indicated_power_kW'
        rpm_slice: RPM value to slice the 3D map for 2D visualization

    Returns:
        Plotly figure object
    """
    import plotly.graph_objects as go

    p_s_arr = map_data["P_s_kPa"]
    p_d_arr = map_data["P_d_kPa"]
    rpm_arr = map_data["RPM"]
    z_data = map_data[metric]

    # Find closest RPM index.
    rpm_idx = np.argmin(np.abs(rpm_arr - rpm_slice))
    actual_rpm = rpm_arr[rpm_idx]

    # Slice 2D data at the selected RPM.
    z_slice = z_data[:, :, rpm_idx]

    metric_label = metric.replace("_", " ").title()

    fig = go.Figure(
        data=go.Contour(
            x=p_d_arr,
            y=p_s_arr,
            z=z_slice,
            colorscale="Viridis",
            colorbar={"title": metric_label},
        )
    )

    fig.update_layout(
        title=f"Compressor Map: {metric_label} at {actual_rpm:.0f} RPM",
        xaxis_title="Discharge Pressure (kPa)",
        yaxis_title="Suction Pressure (kPa)",
        template="plotly_white",
        width=800,
        height=600,
    )

    return fig


def _export_map_as_csv(map_data):
    """Export compressor map as CSV string."""
    import io

    p_s_arr = map_data["P_s_kPa"]
    p_d_arr = map_data["P_d_kPa"]
    rpm_arr = map_data["RPM"]
    mass_flow = map_data["mass_flow_kg_s"]
    eta_v = map_data["volumetric_efficiency"]
    power = map_data["indicated_power_kW"]

    output = io.StringIO()
    output.write("Hypothetical Compressor Map Data (Physics-based Model)\n")
    output.write("Data will be replaced with real compressor manufacturer data\n\n")

    # Flatten all data into a table format.
    lines = ["P_s_kPa,P_d_kPa,RPM,mass_flow_kg_s,volumetric_efficiency,indicated_power_kW"]
    for i, ps in enumerate(p_s_arr):
        for j, pd in enumerate(p_d_arr):
            for k, rpm in enumerate(rpm_arr):
                lines.append(
                    f"{ps:.1f},{pd:.1f},{rpm:.0f},"
                    f"{mass_flow[i, j, k]:.6f},{eta_v[i, j, k]:.4f},{power[i, j, k]:.4f}"
                )

    output.write("\n".join(lines))
    return output.getvalue()


def run_streamlit_app():
    """Run the interactive Streamlit dashboard."""
    import streamlit as st

    st.set_page_config(
        page_title="Reciprocating Compressor Simulator",
        page_icon="⚙️",
        layout="wide",
    )

    st.title("Semi-Hermetic Reciprocating Compressor Simulator")
    st.caption(
        "Interactive thermodynamic cycle model with pressure-control state logic and semi-hermetic suction heating."
    )

    with st.sidebar:
        st.header("Operating Conditions")
        suction_pressure = st.slider("Suction Pressure (kPa)", 80.0, 400.0, 180.0, 1.0)
        discharge_pressure = st.slider("Discharge Pressure (kPa)", 300.0, 2000.0, 900.0, 5.0)
        polytropic_index = st.slider("Polytropic Index (n)", 1.05, 1.50, 1.22, 0.01)
        suction_temperature = st.slider("Suction Temperature (K)", 250.0, 340.0, 295.0, 1.0)

        st.header("Compressor Settings")
        clearance_ratio_pct = st.slider("Clearance Ratio (%)", 0.0, 25.0, 6.0, 0.5)
        motor_power = st.slider("Motor Power (kW)", 0.0, 80.0, 3.0, 0.5)
        heat_absorption_pct = st.slider("Heat Absorption Factor (%)", 0.0, 100.0, 10.0, 1.0)
        rpm = st.slider("Speed (RPM)", 300, 3600, 1450, 10)

        st.header("Pressure Control")
        cut_in_pressure = st.slider("Cut-In Pressure (kPa)", 80.0, 1200.0, 250.0, 1.0)
        cut_out_pressure = st.slider("Cut-Out Pressure (kPa)", 120.0, 2000.0, 800.0, 1.0)
        control_pressure = st.slider("Control Pressure (kPa)", 80.0, 2000.0, 300.0, 1.0)

        st.header("Geometry")
        bore_mm = st.slider("Bore (mm)", 20.0, 150.0, 65.0, 0.5)
        stroke_mm = st.slider("Stroke (mm)", 20.0, 150.0, 52.0, 0.5)
        rod_mm = st.slider("Connecting Rod Length (mm)", 40.0, 300.0, 110.0, 1.0)
        cylinders = st.slider("Number of Cylinders", 1, 8, 2, 1)

    # Maintain compressor ON/OFF memory in session state to preserve hysteresis behavior.
    if "compressor_running" not in st.session_state:
        st.session_state.compressor_running = True

    if cut_in_pressure >= cut_out_pressure:
        st.error("Cut-in pressure must be lower than cut-out pressure.")
        st.stop()
    if discharge_pressure <= suction_pressure:
        st.error("Discharge pressure must be greater than suction pressure.")
        st.stop()
    if rod_mm <= (stroke_mm / 2.0):
        st.error("Connecting rod length must be greater than stroke/2.")
        st.stop()

    compressor = CompressorPhysics(
        bore=bore_mm / 1000.0,
        stroke=stroke_mm / 1000.0,
        con_rod_length=rod_mm / 1000.0,
        clearance_ratio=clearance_ratio_pct / 100.0,
        suction_pressure=suction_pressure,
        discharge_pressure=discharge_pressure,
        suction_temperature=suction_temperature,
        polytropic_index=polytropic_index,
        motor_power=motor_power,
        heat_absorption_frac=heat_absorption_pct / 100.0,
        cut_in_pressure=cut_in_pressure,
        cut_out_pressure=cut_out_pressure,
        initial_running=st.session_state.compressor_running,
        cylinders=cylinders,
        points_per_cycle=720,
    )

    running_state = compressor.update_control_state(control_pressure)
    st.session_state.compressor_running = running_state

    try:
        summary = compressor.performance_summary(rpm=rpm)
    except ValueError as exc:
        st.error(str(exc))
        st.stop()
    cycle_data = summary["pv_cycle"]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Compressor State", "ON" if summary["running"] else "OFF")
    col2.metric("Volumetric Efficiency", f"{summary['volumetric_efficiency'] * 100:.2f}%")
    col3.metric("Mass Flow", f"{summary['mass_flow_rate_kg_s']:.4f} kg/s")
    col4.metric("Indicated Power", f"{summary['indicated_power_kW']:.3f} kW")

    # Tabbed interface: Cycle vs. Map
    tab_cycle, tab_map = st.tabs(["P-V Cycle", "Compressor Map"])

    with tab_cycle:
        fig = _build_pv_figure(cycle_data)
        st.plotly_chart(fig, use_container_width=True)

        left, right = st.columns(2)
        with left:
            st.subheader("Adjusted Suction State")
            st.write(f"Temperature: {summary['adjusted_suction_temperature_K']:.2f} K")
            st.write(f"Density: {summary['adjusted_suction_density_kg_m3']:.4f} kg/m^3")

        with right:
            events = summary["valve_events_m3"]
            st.subheader("Valve Event Volumes")
            st.write(f"Suction Opens at V = {events['V_suction_open']:.7f} m^3")
            st.write(f"Discharge Opens at V = {events['V_discharge_open']:.7f} m^3")
            st.write(f"Clearance Volume (TDC): {events['V_tdc']:.7f} m^3")
            st.write(f"Maximum Volume (BDC): {events['V_bdc']:.7f} m^3")

    with tab_map:
        st.subheader("Hypothetical Compressor Performance Map")
        st.info("This map is generated from the physics model with hypothetical parameters. "
                "Replace with real compressor manufacturer data when available.")

        # Map generation settings.
        col_gen_left, col_gen_right = st.columns(2)
        with col_gen_left:
            ps_min = st.number_input("Suction P Min (kPa)", 80.0, 200.0, 100.0)
            ps_max = st.number_input("Suction P Max (kPa)", 200.0, 500.0, 450.0)
        with col_gen_right:
            rpm_min = st.number_input("RPM Min", 300, 1000, 500)
            rpm_max = st.number_input("RPM Max", 2000, 5000, 3600)

        if st.button("Generate Compressor Map"):
            with st.spinner("Computing map grid..."):
                try:
                    map_data = compressor.generate_compressor_map(
                        p_s_range=(ps_min, ps_max, 20),
                        p_d_range=(300, 2500, 100),
                        rpm_range=(rpm_min, rpm_max, 200),
                    )
                    st.session_state.compressor_map = map_data
                    st.success("Map generated successfully!")
                except Exception as e:
                    st.error(f"Error generating map: {str(e)}")

        if "compressor_map" in st.session_state:
            map_data = st.session_state.compressor_map

            # Metric selection.
            metric_choice = st.selectbox(
                "Select Metric",
                [
                    ("Mass Flow (kg/s)", "mass_flow_kg_s"),
                    ("Volumetric Efficiency (%)", "volumetric_efficiency"),
                    ("Indicated Power (kW)", "indicated_power_kW"),
                ],
                format_func=lambda x: x[0],
            )
            metric_key = metric_choice[1]

            # RPM slice selection.
            rpm_slice = st.slider(
                "RPM Slice",
                int(map_data["RPM"].min()),
                int(map_data["RPM"].max()),
                int(np.mean(map_data["RPM"])),
            )

            fig_map = _build_compressor_map_figure(map_data, metric=metric_key, rpm_slice=rpm_slice)
            st.plotly_chart(fig_map, use_container_width=True)

            # Export option.
            csv_data = _export_map_as_csv(map_data)
            st.download_button(
                label="📥 Download Map as CSV",
                data=csv_data,
                file_name="compressor_map_hypothetical.csv",
                mime="text/csv",
            )
        else:
            st.info("Click 'Generate Compressor Map' to create a performance map.")

    st.markdown(
        """
        **Notes**
        - Semi-hermetic heating is solved from an energy balance using motor heat absorbed by suction gas.
        - ON/OFF control uses a deadband: ON at cut-in, OFF at cut-out, hold state in between.
        - P-V area is integrated numerically to estimate indicated power.
        - The compressor map uses hypothetical data and will be replaced with real manufacturer data.
        """
    )


if __name__ == "__main__":
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx

        # Launch app only when started through Streamlit runtime.
        if get_script_run_ctx() is not None:
            run_streamlit_app()
        else:
            print("This is a Streamlit application.")
            print("Run it with:")
            print("streamlit run main.py")
    except ModuleNotFoundError as exc:
        missing = str(exc)
        print("Required package is missing:", missing)
        print("Install dependencies with:")
        print("pip install streamlit plotly numpy scipy")
        print("Then run:")
        print("streamlit run main.py")