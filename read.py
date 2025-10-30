import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

# =============================
# 1️⃣ SETUP
# =============================
st.set_page_config(page_title="Rail Proximity vs Capacity", layout="wide")
st.title("🚆 GB Waste & Biomass Plants — Rail Proximity & Capacity Correlation Dashboard")

# =============================
# 2️⃣ LOAD DATA
# =============================
df = pd.read_excel("plants_with_active_rail_distance.xlsx")

# Ensure numeric
df["Capacity (MW)"] = pd.to_numeric(df["Capacity (MW)"], errors="coerce")
df["Distance to rail (m)"] = pd.to_numeric(df["Distance to rail (m)"], errors="coerce")
df = df.dropna(subset=["Capacity (MW)", "Distance to rail (m)"])

# =============================
# 3️⃣ SIDEBAR CONTROLS
# =============================
st.sidebar.header("⚙️ Controls")

plot_type = st.sidebar.radio(
    "Select plot type:",
    ["Histogram (Number of Plants)", "Histogram (Total Capacity per Bin)", "Scatter Plot (Correlation)"]
)

bin_width = st.sidebar.slider("Bin width (m):", 10, 1000, 100, step=10)
gap = st.sidebar.slider("Bar gap (0 = touching, 1 = spaced):", 0.0, 1.0, 0.05, step=0.01)

# Axis ranges
x_min, x_max = st.sidebar.slider(
    "X-axis Range (Distance to Rail, m):",
    int(df["Distance to rail (m)"].min()),
    int(df["Distance to rail (m)"].max()),
    (0, int(df["Distance to rail (m)"].max())),
    step=50
)

y_min, y_max = st.sidebar.slider(
    "Y-axis Range (Capacity, MW):",
    0,
    int(df["Capacity (MW)"].max()),
    (0, int(df["Capacity (MW)"].max())),
    step=10
)

show_cumulative = st.sidebar.checkbox("Show Cumulative % Curve (for histograms)")
show_trendline = st.sidebar.checkbox("Show Regression Line (for scatter)")

# =============================
# 4️⃣ PLOT TYPES
# =============================

if "Histogram" in plot_type:
    nbins = int((df["Distance to rail (m)"].max() - df["Distance to rail (m)"].min()) / bin_width)
    bins = np.arange(df["Distance to rail (m)"].min(), df["Distance to rail (m)"].max() + bin_width, bin_width)

    if "Total Capacity" in plot_type:
        # Capacity-weighted histogram
        df["bin"] = pd.cut(df["Distance to rail (m)"], bins=bins, include_lowest=True)
        cap_by_bin = df.groupby("bin")["Capacity (MW)"].sum().reset_index()
        cap_by_bin["bin_mid"] = [b.mid for b in cap_by_bin["bin"]]

        fig = px.bar(
            cap_by_bin,
            x="bin_mid",
            y="Capacity (MW)",
            template="plotly_white",
            opacity=0.9
        )
        fig.update_layout(
            title=f"Total Installed Capacity per Distance Bin (Bin width: {bin_width} m)",
            xaxis_title="Distance to Railway (m)",
            yaxis_title="Total Capacity (MW)",
            bargap=gap,
            xaxis=dict(range=[x_min, x_max])
        )

    else:
        # Normal histogram (number of plants)
        fig = px.histogram(
            df,
            x="Distance to rail (m)",
            nbins=nbins,
            template="plotly_white",
            opacity=0.85
        )
        fig.update_layout(
            title=f"Distribution of Plants by Distance to Rail (Bin width: {bin_width} m)",
            xaxis_title="Distance to Railway (m)",
            yaxis_title="Number of Plants",
            bargap=gap,
            xaxis=dict(range=[x_min, x_max])
        )

    # Add cumulative % curve if toggled
    if show_cumulative:
        counts, edges = np.histogram(df["Distance to rail (m)"], bins=nbins)
        cumulative = (counts.cumsum() / counts.sum()) * 100
        midpoints = 0.5 * (edges[1:] + edges[:-1])

        fig.add_trace(
            go.Scatter(
                x=midpoints,
                y=cumulative,
                mode="lines+markers",
                name="Cumulative %",
                yaxis="y2",
                line=dict(color="firebrick", width=2)
            )
        )
        fig.update_layout(
            yaxis2=dict(
                title="Cumulative %",
                overlaying="y",
                side="right",
                range=[0, 100]
            )
        )

else:
    # Scatter plot (Capacity vs Distance)
    trendline_mode = "ols" if show_trendline else None
    fig = px.scatter(
        df,
        x="Distance to rail (m)",
        y="Capacity (MW)",
        trendline=trendline_mode,
        template="plotly_white",
        opacity=0.8
    )

    fig.update_layout(
        title="Correlation Between Plant Capacity and Distance to Railway",
        xaxis_title="Distance to Railway (m)",
        yaxis_title="Capacity (MW)",
        xaxis=dict(range=[x_min, x_max]),
        yaxis=dict(range=[y_min, y_max])
    )

# =============================
# 5️⃣ DISPLAY CHART
# =============================
st.plotly_chart(fig, use_container_width=True)

# =============================
# 6️⃣ CORRELATION METRICS
# =============================
corr = np.corrcoef(df["Distance to rail (m)"], df["Capacity (MW)"])[0, 1]
st.markdown(f"### 📊 Pearson Correlation (Capacity vs Distance): **{corr:.3f}**")

if abs(corr) > 0.5:
    st.success("Strong correlation detected — larger plants are systematically closer to or farther from rail lines.")
elif abs(corr) > 0.2:
    st.info("Moderate correlation — some trend between capacity and distance.")
else:
    st.warning("Weak correlation — little evidence of systematic clustering by capacity.")

# ============================================
# 📊 SUMMARY STATISTICS SECTION
# ============================================

st.markdown("---")
st.subheader("📏 Statistical Summary: Distance to Railway")

distances = df["Distance to rail (m)"]
capacities = df["Capacity (MW)"]

# Basic statistics
mean_dist = distances.mean()
median_dist = distances.median()
q1 = distances.quantile(0.25)
q3 = distances.quantile(0.75)
iqr = q3 - q1

# Capacity-weighted average distance
weighted_mean_dist = np.average(distances, weights=capacities)

# Display nicely
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("Average Distance (m)", f"{mean_dist:,.1f}")
    st.metric("Capacity-Weighted Avg (m)", f"{weighted_mean_dist:,.1f}")
with col2:
    st.metric("Median Distance (m)", f"{median_dist:,.1f}")
    st.metric("Q1 (25th percentile, m)", f"{q1:,.1f}")
with col3:
    st.metric("Q3 (75th percentile, m)", f"{q3:,.1f}")
    st.metric("IQR (m)", f"{iqr:,.1f}")

# ============================================
# 📦 BOXPLOT: Distribution of Distances to Railway
# ============================================

st.markdown("### 📦 Distribution of Plant Distances to Railway")

fig_box = px.box(
    df,
    x="Distance to rail (m)",             # horizontal orientation
    template="plotly_white",
    points="all",                         # show all data points
)

fig_box.update_traces(
    marker=dict(size=6, color="rgba(0, 102, 204, 0.6)", line=dict(width=1, color="darkblue")),
    line=dict(width=2, color="darkblue"),
    boxmean=True
)

# ✅ Crop the x-axis at 10 000 m
fig_box.update_layout(
    title="Distribution of Distances Between Plants and Nearest Railway",
    xaxis_title="Distance to Railway (m)",
    yaxis_title="",
    xaxis=dict(showgrid=True, zeroline=False, range=[0, 10000]),  # 👈 crop here
    yaxis=dict(showticklabels=False),
    margin=dict(l=40, r=40, t=60, b=60),
    height=300
)

st.plotly_chart(fig_box, use_container_width=True)


# =============================
# 7️⃣ INTERPRETATION
# =============================
with st.expander("ℹ️ Interpretation Guide"):
    st.write("""
    **Histogram (Number of Plants):**  
    Shows how many facilities lie within each distance bin.  

    **Histogram (Total Capacity):**  
    Shows cumulative installed MW in each distance bin — highlights where *energy output* is concentrated near rail.  

    **Scatter Plot:**  
    Visualizes the correlation between capacity and distance. Use the “Show Regression Line” option to view the fitted trend.  

    **Correlation Value (r):**
    - Near **–1** → Larger plants are much closer to rail.  
    - Near **0** → No clear relationship.  
    - Near **+1** → Larger plants are farther away.
    """)
