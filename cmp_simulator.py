import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

# ============================================================
# CMP Slurry Flow Web Simulator - FINAL UPGRADED VERSION
# ============================================================

st.set_page_config(
    page_title="CMP Lubrication Simulator",
    layout="wide"
)

st.title("CMP Slurry Flow Web Simulator - Upgraded Version")
st.markdown(
    """
    This simulator analyzes CMP slurry flow using Reynolds lubrication theory.
    It calculates pressure distribution, film thickness, hydrodynamic lift force,
    wall shear stress, flow rate, and Preston material removal rate.
    """
)

# ============================================================
# Sidebar inputs
# ============================================================

st.sidebar.header("Input Parameters")

U = st.sidebar.slider(
    "Relative velocity U [m/s]",
    min_value=0.1,
    max_value=2.0,
    value=0.5,
    step=0.1
)

eta_mPa = st.sidebar.slider(
    "Slurry viscosity eta [mPa s]",
    min_value=1.0,
    max_value=20.0,
    value=5.0,
    step=0.5
)

L_cm = st.sidebar.slider(
    "Contact length L [cm]",
    min_value=1.0,
    max_value=10.0,
    value=5.0,
    step=0.5
)

h1_um = st.sidebar.slider(
    "Inlet gap height h1 [micrometer]",
    min_value=50.0,
    max_value=200.0,
    value=100.0,
    step=5.0
)

h2_um = st.sidebar.slider(
    "Outlet gap height h2 [micrometer]",
    min_value=20.0,
    max_value=150.0,
    value=50.0,
    step=5.0
)

rho = st.sidebar.slider(
    "Slurry density rho [kg/m^3]",
    min_value=800.0,
    max_value=1500.0,
    value=1000.0,
    step=50.0
)

preston_k = st.sidebar.number_input(
    "Preston coefficient k",
    min_value=1e-16,
    max_value=1e-10,
    value=1e-13,
    format="%.1e"
)

st.sidebar.subheader("Optional Shear-Thinning Correction")
use_shear_thinning = st.sidebar.checkbox(
    "Enable shear-thinning correction",
    value=False
)

n_index = st.sidebar.slider(
    "Flow behavior index n",
    min_value=0.50,
    max_value=1.00,
    value=1.00,
    step=0.05,
    disabled=not use_shear_thinning
)

# ============================================================
# Unit conversion
# ============================================================

eta = eta_mPa * 1e-3
L = L_cm * 1e-2
h1 = h1_um * 1e-6
h2 = h2_um * 1e-6

if h1 <= h2:
    st.error("For hydrodynamic pressure generation, h1 must be larger than h2.")
    st.stop()

# ============================================================
# Computational grid
# ============================================================

N = 500
x = np.linspace(0.0, L, N)
h = h1 - (h1 - h2) * x / L

# ============================================================
# Analytical Reynolds pressure solution
# ============================================================

p_newtonian = (
    6.0 * eta * U * L
    / (h1**2 - h2**2)
    * ((h1 - h) * (h - h2))
    / (h**2)
)

# Optional qualitative shear-thinning correction
if use_shear_thinning:
    shear_rate_ref = U / np.mean(h)
    shear_rate_local = U / h
    eta_eff = eta * (shear_rate_local / shear_rate_ref) ** (n_index - 1.0)
    p = p_newtonian * (eta_eff / eta)
else:
    eta_eff = eta * np.ones_like(h)
    p = p_newtonian

p = np.maximum(p, 0.0)

# ============================================================
# Derived quantities
# ============================================================

dpdx = np.gradient(p, x)

# Wall shear stress at moving wafer surface.
# u = U(1-z/h) - (1/(2 eta)) dp/dx z(h-z)
# tau_w = eta du/dz at z=0
tau_wall = eta_eff * (-U / h) - (h / 2.0) * dpdx

# Flow rate per unit width
q = U * h / 2.0 - (h**3 / (12.0 * eta_eff)) * dpdx
q_mean = np.mean(q)

# Hydrodynamic lift force per unit width
try:
    W = np.trapezoid(p, x)
except AttributeError:
    W = np.trapz(p, x)

# Preston material removal rate
MRR = preston_k * p * U

# Reynolds number
h_mean = np.mean(h)
Re = rho * U * h_mean / eta

# Dimensionless maximum pressure
pressure_scale = eta * U * L / (h_mean**2)
p_star_max = np.max(p) / pressure_scale

# ============================================================
# Summary metrics
# ============================================================

st.subheader("Summary Results")

c1, c2, c3, c4 = st.columns(4)
c1.metric("Maximum Pressure", f"{np.max(p):.2f} Pa")
c2.metric("Lift Force / Width", f"{W:.3f} N/m")
c3.metric("Mean |Wall Shear|", f"{np.mean(np.abs(tau_wall)):.2f} Pa")
c4.metric("Reynolds Number", f"{Re:.2f}")

c5, c6, c7, c8 = st.columns(4)
c5.metric("Mean Flow Rate", f"{q_mean:.3e} m^2/s")
c6.metric("Maximum MRR", f"{np.max(MRR):.3e} m/s")
c7.metric("Mean Film Thickness", f"{h_mean*1e6:.2f} micrometer")
c8.metric("Max Dimensionless Pressure", f"{p_star_max:.3f}")

# ============================================================
# Figures
# ============================================================

st.subheader("Real-Time Visualization")

left, right = st.columns(2)

with left:
    fig_p = go.Figure()
    fig_p.add_trace(go.Scatter(x=x*1000, y=p, mode="lines", name="Pressure"))
    fig_p.update_layout(
        title="Pressure Distribution",
        xaxis_title="x [mm]",
        yaxis_title="Pressure p - pa [Pa]",
        height=420
    )
    st.plotly_chart(fig_p, use_container_width=True)

with right:
    fig_h = go.Figure()
    fig_h.add_trace(go.Scatter(x=x*1000, y=h*1e6, mode="lines", name="Film thickness"))
    fig_h.update_layout(
        title="Film Thickness Profile",
        xaxis_title="x [mm]",
        yaxis_title="h(x) [micrometer]",
        height=420
    )
    st.plotly_chart(fig_h, use_container_width=True)

left2, right2 = st.columns(2)

with left2:
    fig_tau = go.Figure()
    fig_tau.add_trace(go.Scatter(x=x*1000, y=tau_wall, mode="lines", name="Wall shear stress"))
    fig_tau.update_layout(
        title="Wall Shear Stress Distribution",
        xaxis_title="x [mm]",
        yaxis_title="Wall shear stress [Pa]",
        height=420
    )
    st.plotly_chart(fig_tau, use_container_width=True)

with right2:
    fig_mrr = go.Figure()
    fig_mrr.add_trace(go.Scatter(x=x*1000, y=MRR, mode="lines", name="MRR"))
    fig_mrr.update_layout(
        title="Material Removal Rate Prediction",
        xaxis_title="x [mm]",
        yaxis_title="MRR [m/s]",
        height=420
    )
    st.plotly_chart(fig_mrr, use_container_width=True)

# ============================================================
# Validation view
# ============================================================

st.subheader("Validation View")

fig_val = go.Figure()
fig_val.add_trace(
    go.Scatter(
        x=x*1000,
        y=p_newtonian,
        mode="lines",
        name="Analytical Newtonian solution"
    )
)
fig_val.add_trace(
    go.Scatter(
        x=x*1000,
        y=p,
        mode="lines",
        name="Current simulator result"
    )
)
fig_val.update_layout(
    title="Analytical Solution vs Current Simulator Result",
    xaxis_title="x [mm]",
    yaxis_title="Pressure [Pa]",
    height=430
)
st.plotly_chart(fig_val, use_container_width=True)

# ============================================================
# Data table
# ============================================================

st.subheader("Calculated Data")

df = pd.DataFrame({
    "x_mm": x * 1000,
    "film_thickness_micrometer": h * 1e6,
    "effective_viscosity_Pa_s": eta_eff,
    "pressure_Pa": p,
    "dpdx_Pa_per_m": dpdx,
    "wall_shear_stress_Pa": tau_wall,
    "flow_rate_m2_per_s": q,
    "MRR_m_per_s": MRR
})

st.dataframe(df, use_container_width=True)

csv = df.to_csv(index=False).encode("utf-8")
st.download_button(
    label="Download simulation data as CSV",
    data=csv,
    file_name="cmp_simulation_results.csv",
    mime="text/csv"
)

# ============================================================
# Model explanation
# ============================================================

st.subheader("Model Equations")

st.markdown(
    """
    **Film thickness**

    `h(x) = h1 - (h1 - h2) x / L`

    **Reynolds lubrication equation**

    `d/dx [ h^3/(12 eta) dp/dx ] = (U/2) dh/dx`

    **Analytical pressure solution**

    `p(x) - pa = [6 eta U L / (h1^2 - h2^2)] * [(h1 - h)(h - h2)] / h^2`

    **Hydrodynamic lift force**

    `W = integral of p(x) dx`

    **Preston material removal rate**

    `MRR = k P V`

    The optional shear-thinning correction is included for qualitative design exploration.
    """
)
