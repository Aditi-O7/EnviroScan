import streamlit as st
import pandas as pd
import joblib
import folium
from folium.plugins import HeatMap
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="AI-EnviroScan Dashboard", layout="wide")

# =========================
# LOAD MODEL + ENCODER
# =========================
@st.cache_resource
def load_model():
    model = joblib.load("models/source_classifier_balanced_rf.pkl", mmap_mode="r")
    encoder = joblib.load("models/label_encoder.pkl")
    return model, encoder

model, label_encoder = load_model()

# =========================
# LOAD DATA
# =========================
@st.cache_data
def load_data():
    return pd.read_csv("data/india_states/osm_enriched_dataset.csv")

df = load_data()

# =========================
# FEATURES
# =========================
feature_cols = [
    'value','hour','month','weekday',
    'recent_spike','pm_trend_mean_3h','pm_trend_mean_6h',
    'near_road','near_industry','near_farmland',
    'near_dumpyard','near_landfill','latitude','longitude'
]

# =========================
# HEADER
# =========================
st.title("🌍 AI-EnviroScan — Pollution Source Intelligence Dashboard")
st.markdown("---")

# =========================
# SIDEBAR INPUTS
# =========================
st.sidebar.header("🧠 Source Prediction Input")

value = st.sidebar.number_input("Pollutant Value", value=50.0)
hour = st.sidebar.slider("Hour of Day", 0, 23, 10)
month = st.sidebar.slider("Month", 1, 12, 6)
weekday = st.sidebar.slider("Weekday (0 = Mon)", 0, 6, 2)

recent_spike = st.sidebar.selectbox("Recent Spike Detected?", [0,1])
trend3 = st.sidebar.number_input("PM Trend (3h avg)", value=0.0)
trend6 = st.sidebar.number_input("PM Trend (6h avg)", value=0.0)

near_road = st.sidebar.selectbox("Near Road?", [0,1])
near_industry = st.sidebar.selectbox("Near Industry?", [0,1])
near_farmland = st.sidebar.selectbox("Near Farmland?", [0,1])
near_dumpyard = st.sidebar.selectbox("Near Dumpyard?", [0,1])
near_landfill = st.sidebar.selectbox("Near Landfill?", [0,1])

lat = st.sidebar.number_input("Latitude", value=float(df['latitude'].mean()))
lon = st.sidebar.number_input("Longitude", value=float(df['longitude'].mean()))

user_features = pd.DataFrame([[value,hour,month,weekday,
    recent_spike,trend3,trend6,
    near_road,near_industry,near_farmland,
    near_dumpyard,near_landfill,
    lat,lon]], columns=feature_cols).astype(float)

# =========================
# PREDICTION
# =========================
if st.sidebar.button("🔮 Predict Pollution Source", type="primary"):
    with st.spinner("Predicting..."):
        probs = model.predict_proba(user_features)[0]
        pred_idx = np.argmax(probs)
        pred_label = label_encoder.inverse_transform([pred_idx])[0]

        st.success(f"Predicted Source: **{pred_label}**")

        prob_df = pd.DataFrame({
    "Class": label_encoder.classes_,
    "Probability": np.round(probs, 3) }).sort_values("Probability",ascending=False).reset_index(drop=True)

        st.write("📊 **Prediction Confidence**")
        st.dataframe(prob_df, use_container_width=True)

st.markdown("---")

# =========================
# 🗺️ STYLED POLLUTION HEATMAP + USER LOCATION
# =========================
st.subheader("🔥 Pollution Heatmap & Sources")

@st.cache_data
def styled_heatmap(lat, lon, value, predicted_source="Unknown"):

    # Base map
    m = folium.Map(
        location=[lat, lon],
        zoom_start=6,
        tiles=None
    )

    # Map styles
    folium.TileLayer("OpenStreetMap", name="OpenStreetMap").add_to(m)
    folium.TileLayer("CartoDB positron", name="Light Map").add_to(m)
    folium.TileLayer("CartoDB dark_matter", name="Dark Map").add_to(m)

    # Existing pollution heatmap
    heat_df = df[['latitude','longitude','value']].dropna()
    # Sample data for smoother rendering
    heat_df = heat_df.sample(
        min(len(heat_df), 5000),
        random_state=42
    )

    HeatMap(
        data=heat_df.values.tolist(),
        name="Pollution Heatmap",

        # Bigger spread
        radius=30,

        # Smooth blending
        blur=35,

        # Better visibility
        min_opacity=0.4,

        # Better zoom rendering
        max_zoom=12,

        # AQI-style gradient
        gradient={
            0.1: "#00ff00",
            0.3: "#adff2f",
            0.5: "#ffff00",
            0.7: "#ff9900",
            0.9: "#ff0000",
            1.0: "#800080"
        }
    ).add_to(m)

    # =========================
    # AQI COLOR LOGIC
    # =========================
    if value <= 50:
        marker_color = "green"
    elif value <= 100:
        marker_color = "yellow"
    elif value <= 150:
        marker_color = "orange"
    elif value <= 200:
        marker_color = "red"
    else:
        marker_color = "purple"

    # =========================
    # USER LOCATION MARKER
    # =========================
    folium.CircleMarker(
        location=[lat, lon],
        radius=12,
        popup=f"""
        <b>Predicted Source:</b> {predicted_source}<br>
        <b>Pollution Value:</b> {value}
        """,
        color=marker_color,
        fill=True,
        fill_color=marker_color,
        fill_opacity=0.9
    ).add_to(m)

    # =========================
    # LEGEND
    # =========================
    m.get_root().html.add_child(folium.Element("""
    <div style='position: fixed; bottom: 40px; right: 40px; z-index:9999;
         background:white; padding:12px 15px; border-radius:8px;
         width:180px; box-shadow:0 2px 10px rgba(0,0,0,0.25); font-size:13px'>
         <b>AQI Severity</b><br><br>
         <span style='color:green'>●</span> Low<br>
         <span style='color:yellow'>●</span> Moderate<br>
         <span style='color:orange'>●</span> High<br>
         <span style='color:red'>●</span> Very High<br>
         <span style='color:purple'>●</span> Extreme
    </div>
    """))

    folium.LayerControl(collapsed=False).add_to(m)

    return m._repr_html_()


# If prediction not done yet
predicted_source = "Not Predicted"

try:
    predicted_source = pred_label
except:
    pass

map_html = styled_heatmap(lat, lon, value, predicted_source)

st.components.v1.html(
    map_html,
    height=600,
    scrolling=False
)

st.info("💡 Tip: You can switch models by changing the model path in load_model().")
