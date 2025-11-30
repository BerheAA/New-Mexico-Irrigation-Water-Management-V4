import streamlit as st
import pandas as pd
import numpy as np
import requests
import datetime as dt
import pydeck as pdk
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor

# -----------------------------------------------------
# BASIC CONFIG
# -----------------------------------------------------
st.set_page_config(
    page_title="New Mexico Irrigation & ML Yield Dashboard",
    layout="wide"
)

# Language toggle (basic EN/ES for Extension text)
language = st.sidebar.radio("Language / Idioma", ["English", "Español"], index=0)

if language == "English":
    st.title("New Mexico Irrigation Water Management Dashboard (Crop-Specific ML Yield)")
else:
    st.title("Tablero de Manejo de Riego en Nuevo México (Rendimiento con ML por Cultivo)")

# -----------------------------------------------------
# NEW MEXICO COUNTY CENTROIDS (approximate)
# -----------------------------------------------------
NM_COUNTIES = [
    {"county": "Bernalillo",      "lat": 35.0844, "lon": -106.6504},
    {"county": "Catron",          "lat": 33.8123, "lon": -108.4039},
    {"county": "Chaves",          "lat": 33.3623, "lon": -104.4710},
    {"county": "Cibola",          "lat": 35.0600, "lon": -107.9666},
    {"county": "Colfax",          "lat": 36.5466, "lon": -104.9080},
    {"county": "Curry",           "lat": 34.5635, "lon": -103.2259},
    {"county": "De Baca",         "lat": 34.3598, "lon": -104.1890},
    {"county": "Doña Ana",        "lat": 32.3500, "lon": -106.8000},
    {"county": "Eddy",            "lat": 32.4270, "lon": -104.2288},
    {"county": "Grant",           "lat": 32.7790, "lon": -108.2630},
    {"county": "Guadalupe",       "lat": 34.8928, "lon": -104.8065},
    {"county": "Harding",         "lat": 35.8860, "lon": -103.8160},
    {"county": "Hidalgo",         "lat": 31.9168, "lon": -108.7220},
    {"county": "Lea",             "lat": 32.7920, "lon": -103.4120},
    {"county": "Lincoln",         "lat": 33.6400, "lon": -105.4560},
    {"county": "Los Alamos",      "lat": 35.8817, "lon": -106.3031},
    {"county": "Luna",            "lat": 32.2620, "lon": -107.7580},
    {"county": "McKinley",        "lat": 35.5740, "lon": -108.2690},
    {"county": "Mora",            "lat": 35.9750, "lon": -105.3350},
    {"county": "Otero",           "lat": 32.8000, "lon": -105.8000},
    {"county": "Quay",            "lat": 35.1042, "lon": -103.5490},
    {"county": "Rio Arriba",      "lat": 36.5099, "lon": -106.6940},
    {"county": "Roosevelt",       "lat": 34.0200, "lon": -103.3470},
    {"county": "San Juan",        "lat": 36.7281, "lon": -108.2187},
    {"county": "San Miguel",      "lat": 35.4790, "lon": -104.9380},
    {"county": "Sandoval",        "lat": 35.6850, "lon": -106.7570},
    {"county": "Santa Fe",        "lat": 35.6870, "lon": -105.9378},
    {"county": "Sierra",          "lat": 33.1250, "lon": -107.1920},
    {"county": "Socorro",         "lat": 34.0584, "lon": -106.8910},
    {"county": "Taos",            "lat": 36.4072, "lon": -105.5730},
    {"county": "Torrance",        "lat": 34.7010, "lon": -105.9490},
    {"county": "Union",           "lat": 36.4890, "lon": -103.3460},
    {"county": "Valencia",        "lat": 34.7260, "lon": -106.8060},
]
county_df = pd.DataFrame(NM_COUNTIES)

# Simple demo "SSURGO-like" dominant soil per county (can be replaced with real SDA query)
COUNTY_SOIL_DEMO = {
    "Bernalillo": "Loam",
    "Catron": "Loamy sand",
    "Chaves": "Sandy loam",
    "Cibola": "Loam",
    "Colfax": "Silt loam",
    "Curry": "Sandy loam",
    "De Baca": "Sandy loam",
    "Doña Ana": "Sandy loam",
    "Eddy": "Sandy loam",
    "Grant": "Loam",
    "Guadalupe": "Sandy loam",
    "Harding": "Loam",
    "Hidalgo": "Loamy sand",
    "Lea": "Sandy loam",
    "Lincoln": "Loam",
    "Los Alamos": "Loam",
    "Luna": "Loamy sand",
    "McKinley": "Loam",
    "Mora": "Loam",
    "Otero": "Loamy sand",
    "Quay": "Sandy loam",
    "Rio Arriba": "Loam",
    "Roosevelt": "Sandy loam",
    "San Juan": "Loam",
    "San Miguel": "Loam",
    "Sandoval": "Loam",
    "Santa Fe": "Loam",
    "Sierra": "Loam",
    "Socorro": "Loam",
    "Taos": "Loam",
    "Torrance": "Loam",
    "Union": "Sandy loam",
    "Valencia": "Loam",
}

# -----------------------------------------------------
# PARAMETERS
# -----------------------------------------------------
CROP_PARAMS = {
    "Alfalfa (hay)": {"root_depth_m": 1.5, "readily_available_fraction": 0.5, "kc": 1.15},
    "Corn (grain)": {"root_depth_m": 1.2, "readily_available_fraction": 0.5, "kc": 1.15},
    "Small grains (wheat/barley)": {"root_depth_m": 1.0, "readily_available_fraction": 0.45, "kc": 1.05},
    "Pasture / mixed grass": {"root_depth_m": 0.8, "readily_available_fraction": 0.4, "kc": 0.95},
    "Vegetables (generic)": {"root_depth_m": 0.6, "readily_available_fraction": 0.35, "kc": 1.05}
}

IRRIGATION_EFF_DEFAULT = {
    "Flood / surface": 0.55,
    "Center pivot": 0.75,
    "Drip / micro": 0.90
}

SOIL_TAW_MM = {
    "Sand": 80, "Loamy sand": 100, "Sandy loam": 120,
    "Loam": 150, "Silt loam": 170, "Clay loam": 180, "Clay": 200
}

# -----------------------------------------------------
# CLIMATE FUNCTIONS
# -----------------------------------------------------
@st.cache_data(show_spinner=False)
def fetch_daily_climate_open_meteo(lat, lon, start_date, end_date):
    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": lat,
        "longitude": lon,
        "daily": "precipitation_sum,et0_fao_evapotranspiration",
        "timezone": "America/Denver",
        "start_date": start_date.strftime("%Y-%m-%d"),
        "end_date": end_date.strftime("%Y-%m-%d")
    }
    r = requests.get(url, params=params, timeout=30)
    r.raise_for_status()
    data = r.json()
    df = pd.DataFrame({
        "date": pd.to_datetime(data["daily"]["time"]),
        "precip_mm": data["daily"]["precipitation_sum"],
        "et0_mm": data["daily"]["et0_fao_evapotranspiration"]
    })
    return df

def build_simple_et0_pattern(start_date, end_date, seed=123):
    dates = pd.date_range(start_date, end_date, freq="D")
    t = np.linspace(0, 2*np.pi, len(dates))
    et0 = 5.0 + 1.5*np.sin(t)
    rng = np.random.default_rng(seed)
    precip = rng.choice([0,0,0,3,5,8], size=len(dates), p=[0.6,0.2,0.05,0.1,0.03,0.02])
    return pd.DataFrame({"date": dates, "precip_mm": precip, "et0_mm": et0})

def read_climate_csv(file, start_date, end_date):
    df = pd.read_csv(file)
    if "date" not in df.columns:
        raise ValueError("CSV must contain a 'date' column.")
    if "precip_mm" not in df.columns or "et0_mm" not in df.columns:
        raise ValueError("CSV must contain 'precip_mm' and 'et0_mm' columns.")
    df["date"] = pd.to_datetime(df["date"])
    mask = (df["date"] >= start_date) & (df["date"] <= end_date)
    if mask.any():
        df = df.loc[mask]
    return df.reset_index(drop=True)

def get_climate_df(option, lat, lon, start_date, end_date, uploaded):
    if option.startswith("Open-Meteo"):
        return fetch_daily_climate_open_meteo(lat, lon, start_date, end_date)
    if option.startswith("Simple"):
        return build_simple_et0_pattern(start_date, end_date)
    if uploaded is None:
        raise ValueError("Upload a CSV file.")
    return read_climate_csv(uploaded, start_date, end_date)

# -----------------------------------------------------
# WATER BALANCE
# -----------------------------------------------------
def run_water_balance(climate_df, crop, soil, irr_eff, rain_eff, strategy):
    p = CROP_PARAMS[crop]
    root_depth = p["root_depth_m"]
    RAW_frac = p["readily_available_fraction"]
    kc = p["kc"]

    TAW = SOIL_TAW_MM[soil] * root_depth
    RAW = TAW * RAW_frac

    if "Full" in strategy:
        trigger = RAW
    elif "mild" in strategy:
        trigger = RAW * 1.4
    else:
        trigger = RAW * 1.8

    df = climate_df.copy().reset_index(drop=True)
    sw = TAW
    irr_list = []
    sw_list = []
    dep_list = []

    for _, r in df.iterrows():
        et_c = r["et0_mm"] * kc
        precip = r["precip_mm"] * rain_eff
        sw += precip - et_c
        sw = min(sw, TAW)

        depletion = TAW - sw
        irrigation = 0.0

        if depletion > trigger:
            net = depletion
            irrigation = net / max(irr_eff, 1e-9)
            sw += net
            depletion = TAW - sw

        irr_list.append(irrigation)
        sw_list.append(sw)
        dep_list.append(depletion)

    df["et_c_mm"] = df["et0_mm"] * kc
    df["soil_water_mm"] = sw_list
    df["depletion_mm"] = dep_list
    df["irrigation_mm"] = irr_list
    return df

# -----------------------------------------------------
# SYNTHETIC ML MODELS
# -----------------------------------------------------
@st.cache_resource(show_spinner=False)
def build_synthetic_ml_models():
    models = {}
    rng = np.random.default_rng(45)

    for crop in CROP_PARAMS.keys():
        n = 600
        irr = rng.uniform(0,800,n)
        rain = rng.uniform(0,450,n)
        et0 = rng.uniform(700,1400,n)
        deficit = rng.uniform(0,1,n)

        if "Alfalfa" in crop:
            base, ic, rc = 10, 0.004, 0.003
        elif "Corn" in crop:
            base, ic, rc = 8, 0.005, 0.004
        elif "Small grains" in crop:
            base, ic, rc = 5, 0.0035, 0.0035
        elif "Pasture" in crop:
            base, ic, rc = 6, 0.003, 0.003
        else:
            base, ic, rc = 15, 0.006, 0.0045

        y = base + ic*irr + rc*rain - 3*deficit + rng.normal(0,0.5,n)
        y = np.maximum(y,0.1)

        X = np.column_stack([irr,rain,et0,deficit])
        rf = RandomForestRegressor(n_estimators=120,random_state=45,max_depth=12,min_samples_leaf=3)
        rf.fit(X,y)
        models[crop] = rf

    return models

def build_user_ml_models(file):
    # Build crop-specific ML models from uploaded trial data.
    # Expected columns: crop, total_irr_mm, total_precip_mm, seasonal_et0_mm, deficit_index, yield_t_ha
    df = pd.read_csv(file)
    required = ["crop","total_irr_mm","total_precip_mm","seasonal_et0_mm","deficit_index","yield_t_ha"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in trial CSV: {missing}")

    models = {}
    for crop, sub in df.groupby("crop"):
        if len(sub) < 20:
            continue
        X = sub[["total_irr_mm","total_precip_mm","seasonal_et0_mm","deficit_index"]]
        y = sub["yield_t_ha"]
        rf = RandomForestRegressor(n_estimators=160,random_state=7,max_depth=16,min_samples_leaf=2)
        rf.fit(X,y)
        models[crop] = rf
    return models

def predict_yield(models_synth, models_user, crop, wb):
    irr = wb["irrigation_mm"].sum()
    rain = wb["precip_mm"].sum()
    et0 = wb["et0_mm"].sum()
    deficit = (wb["depletion_mm"] > wb["depletion_mm"].max()*0.5).mean()

    # prefer user-trained model if available
    if models_user is not None and crop in models_user:
        model = models_user[crop]
    else:
        model = models_synth[crop]

    y = model.predict([[irr,rain,et0,deficit]])[0]
    return {
        "pred_yield_t_ha":float(y),
        "total_irr_mm":float(irr),
        "total_precip_mm":float(rain),
        "seasonal_et0_mm":float(et0),
        "deficit_index":float(deficit)
    }

# -----------------------------------------------------
# SIDEBAR (LEFT PANEL)
# -----------------------------------------------------
st.sidebar.markdown("### 1. Location & Crop Setup")

state = st.sidebar.selectbox("Select state", ["New Mexico"], index=0)

county_choice = st.sidebar.selectbox("County (New Mexico)", county_df["county"])
county_row = county_df[county_df["county"] == county_choice].iloc[0]

lat = st.sidebar.number_input("Latitude (°N)", value=float(county_row["lat"]), format="%.4f")
lon = st.sidebar.number_input("Longitude (°E)", value=float(county_row["lon"]), format="%.4f")

season_year = st.sidebar.slider("Season year", 2020, 2035, 2024)
planting_date = st.sidebar.date_input("Planting / emergence date", dt.date(season_year,4,15))

crop_choice = st.sidebar.selectbox("Crop", list(CROP_PARAMS.keys()), index=1)

st.sidebar.markdown("---")
st.sidebar.markdown("### 2. Soil & SSURGO (beta)")

soil_choice = st.sidebar.selectbox("Dominant soil type (manual)", list(SOIL_TAW_MM.keys()), index=3)

if st.sidebar.button("Lookup SSURGO-dominant soil (demo)"):
    suggested = COUNTY_SOIL_DEMO.get(county_choice, None)
    if suggested is not None:
        if language == "English":
            st.sidebar.info(f"SSURGO (demo) suggests: **{suggested}** for {county_choice}. Adjust the dropdown above if desired.")
        else:
            st.sidebar.info(f"SSURGO (demo) sugiere: **{suggested}** para {county_choice}. Ajuste el menú superior si lo desea.")
    else:
        st.sidebar.warning("No SSURGO demo soil available for this county.")

st.sidebar.markdown("---")
st.sidebar.markdown("### 3. Climate Data / ETo options")

climate_option = st.sidebar.radio(
    "Climate / ET₀ source",
    ["Open-Meteo (automatic)", "Simple ET₀ pattern (demo)", "Upload daily climate CSV"],
    index=0
)
climate_mode = st.sidebar.radio(
    "Climate period",
    ["Single season", "Multi-year demo (Simple ET₀ only)"],
    index=0
)

multi_years = 5
if climate_mode.startswith("Multi"):
    multi_years = st.sidebar.slider("Number of years (demo)", 3, 30, 10, 1)

uploaded_climate = None
if climate_option.startswith("Upload"):
    uploaded_climate = st.sidebar.file_uploader(
        "Upload CSV with date, precip_mm, et0_mm",
        type=["csv"]
    )

st.sidebar.markdown("---")
st.sidebar.markdown("### 4. Irrigation system & strategy")

irr_sys = st.sidebar.selectbox("Irrigation system", list(IRRIGATION_EFF_DEFAULT.keys()), index=1)
default_eff = IRRIGATION_EFF_DEFAULT[irr_sys]

irr_strategy = st.sidebar.selectbox(
    "Irrigation strategy",
    [
        "Full irrigation (no intentional stress)",
        "Allow mild deficit (demo)",
        "Severe deficit (demo)"
    ],
    index=0
)

irr_eff = st.sidebar.slider("Irrigation application efficiency", 0.40, 0.95, float(default_eff), 0.01)
rain_eff = st.sidebar.slider("Rainfall effectiveness", 0.0, 1.0, 0.80, 0.05)
season_length = st.sidebar.slider("Season length (days)", 60, 250, 140, 10)

st.sidebar.markdown("---")
st.sidebar.markdown("### 5. ML training from trial data (optional)")

trial_file = st.sidebar.file_uploader(
    "Upload crop trial CSV (crop, total_irr_mm, total_precip_mm, seasonal_et0_mm, deficit_index, yield_t_ha)",
    type=["csv"],
    key="trial_uploader"
)

if language == "English":
    st.sidebar.caption("If provided, crop-specific ML yield models will use your trial data instead of synthetic data.")
else:
    st.sidebar.caption("Si se proporciona, los modelos de rendimiento usarán sus datos de ensayo en lugar de datos sintéticos.")

run_sim = st.sidebar.button("Run irrigation simulation")

# -----------------------------------------------------
# MAIN UI: BIG MAP + SCENARIO SUMMARY
# -----------------------------------------------------
map_col, info_col = st.columns([1.8,1])

with map_col:
    map_df = county_df.copy()
    map_df["selected"] = map_df["county"] == county_choice
    map_df["color_r"] = np.where(map_df["selected"],255,0)
    map_df["color_g"] = np.where(map_df["selected"],140,100)
    map_df["color_b"] = np.where(map_df["selected"],0,200)
    map_df["radius"] = np.where(map_df["selected"],15000,10000)

    layer = pdk.Layer(
        "ScatterplotLayer",
        data=map_df,
        get_position="[lon, lat]",
        get_fill_color="[color_r, color_g, color_b]",
        get_radius="radius",
        pickable=True
    )

    view = pdk.ViewState(latitude=34.5, longitude=-106.0, zoom=6)
    deck = pdk.Deck(
        layers=[layer],
        initial_view_state=view,
        map_style=None,
        tooltip={"text":"{county}"}
    )

    st.pydeck_chart(deck, use_container_width=True, height=550)

    if language == "English":
        st.markdown(
            """
This prototype dashboard is designed for **New Mexico Extension** and other stakeholders.  

- Select a county or enter GPS coordinates.  
- Choose crop, soil, irrigation system, and planting date.  
- The app retrieves climate data, runs a soil-water balance, and predicts yield using crop-specific ML models.  
- Extension agents can use this in the field with GPS coordinates or county selection.
"""
        )
    else:
        st.markdown(
            """
Este tablero prototipo está diseñado para **Extensión de Nuevo México** y otros actores.  

- Seleccione un condado o use coordenadas GPS.  
- Elija cultivo, suelo, sistema de riego y fecha de siembra.  
- La aplicación obtiene datos climáticos, ejecuta un balance hídrico y predice el rendimiento usando modelos de ML específicos por cultivo.  
- Los agentes de extensión pueden usarlo en el campo con GPS o selección de condado.
"""
        )

with info_col:
    if language == "English":
        st.subheader("Scenario summary (inputs)")
    else:
        st.subheader("Resumen del escenario (entradas)")

    st.markdown(
        f"""
- **Crop / Cultivo:** {crop_choice}  
- **Soil / Suelo:** {soil_choice}  
- **Irrigation system / Sistema de riego:** {irr_sys}  
- **Strategy / Estrategia:** {irr_strategy}  
- **Season year / Año del ciclo:** {season_year}  
- **Planting date / Fecha de siembra:** {planting_date}  
- **Season length / Duración del ciclo:** {season_length} días  
- **Location / Ubicación:** {lat:.3f}°N, {lon:.3f}°E  
- **County / Condado:** {county_choice}
"""
    )

# -----------------------------------------------------
# SIMULATION
# -----------------------------------------------------
if run_sim:
    start = planting_date
    end = planting_date + dt.timedelta(days=season_length)

    synth_models = build_synthetic_ml_models()
    user_models = None
    if trial_file is not None:
        try:
            user_models = build_user_ml_models(trial_file)
            if language == "English":
                st.success("Custom ML models trained from uploaded trial data.")
            else:
                st.success("Modelos de ML personalizados entrenados con datos de ensayo cargados.")
        except Exception as e:
            st.error(f"Error in trial data: {e}")
            user_models = None

    if climate_mode == "Single season" or not climate_option.startswith("Simple"):
        # Single run
        try:
            climate_df = get_climate_df(climate_option, lat, lon, start, end, uploaded_climate)
        except Exception as e:
            st.error(f"Climate data error: {e}")
            st.stop()

        wb = run_water_balance(climate_df, crop_choice, soil_choice, irr_eff, rain_eff, irr_strategy)
        ml = predict_yield(synth_models, user_models, crop_choice, wb)

        st.markdown("---")
        if language == "English":
            st.header("Irrigation & yield results")
        else:
            st.header("Resultados de riego y rendimiento")

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Predicted yield (t/ha)", f"{ml['pred_yield_t_ha']:.1f}")
        c2.metric("Total irrigation (mm)", f"{ml['total_irr_mm']:.0f}")
        c3.metric("Total rainfall (mm)", f"{ml['total_precip_mm']:.0f}")
        c4.metric("Seasonal ET₀ (mm)", f"{ml['seasonal_et0_mm']:.0f}")

        if language == "English":
            st.markdown(f"**Deficit index (0 = no stress, 1 = severe):** {ml['deficit_index']:.2f}")
        else:
            st.markdown(f"**Índice de déficit (0 = sin estrés, 1 = severo):** {ml['deficit_index']:.2f}")

        st.subheader("Daily irrigation & rainfall / Riego y lluvia diarios")
        fig1 = px.bar(wb, x="date", y=["irrigation_mm","precip_mm"])
        st.plotly_chart(fig1, use_container_width=True)

        st.subheader("Soil water & depletion / Agua en el suelo y agotamiento")
        fig2 = px.line(wb, x="date", y=["soil_water_mm","depletion_mm"])
        st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Irrigation events / Eventos de riego")
        irr = wb[wb["irrigation_mm"]>0][["date","irrigation_mm","precip_mm","et0_mm","et_c_mm"]].copy()
        irr["date"] = irr["date"].dt.date
        st.dataframe(irr, use_container_width=True)

    else:
        # Multi-year demo: Simple ET0 pattern only
        yields = []
        all_runs = []

        for i in range(multi_years):
            climate_df = build_simple_et0_pattern(start, end, seed=123+i)
            wb_i = run_water_balance(climate_df, crop_choice, soil_choice, irr_eff, rain_eff, irr_strategy)
            ml_i = predict_yield(synth_models, user_models, crop_choice, wb_i)
            ml_i["year_index"] = i+1
            yields.append(ml_i)
            wb_i = wb_i.copy()
            wb_i["year_index"] = i+1
            all_runs.append(wb_i)

        yields_df = pd.DataFrame(yields)
        all_runs_df = pd.concat(all_runs, ignore_index=True)

        st.markdown("---")
        if language == "English":
            st.header("Multi-year climate demo results")
            st.markdown("Simple ET₀ pattern re-simulated for multiple years (demo ensemble).")
        else:
            st.header("Resultados demo de clima multi-anual")
            st.markdown("Patrón simple de ET₀ re-simulado por varios años (conjunto demostrativo).")

        c1,c2,c3,c4 = st.columns(4)
        c1.metric("Mean yield (t/ha)", f"{yields_df['pred_yield_t_ha'].mean():.1f}")
        c2.metric("Min yield (t/ha)", f"{yields_df['pred_yield_t_ha'].min():.1f}")
        c3.metric("Max yield (t/ha)", f"{yields_df['pred_yield_t_ha'].max():.1f}")
        c4.metric("Std dev (t/ha)", f"{yields_df['pred_yield_t_ha'].std():.2f}")

        st.subheader("Yield distribution across years / Distribución del rendimiento entre años")
        fig_hist = px.histogram(yields_df, x="pred_yield_t_ha", nbins=15, labels={"pred_yield_t_ha":"Yield (t/ha)"})
        st.plotly_chart(fig_hist, use_container_width=True)

        st.subheader("Example year time series (Year 1) / Serie temporal año 1")
        wb1 = all_runs_df[all_runs_df["year_index"]==1]
        fig1 = px.bar(wb1, x="date", y=["irrigation_mm","precip_mm"])
        st.plotly_chart(fig1, use_container_width=True)

        fig2 = px.line(wb1, x="date", y=["soil_water_mm","depletion_mm"])
        st.plotly_chart(fig2, use_container_width=True)

else:
    if language == "English":
        st.info("Fill sidebar inputs and click **Run irrigation simulation**.")
    else:
        st.info("Complete las entradas en la barra lateral y haga clic en **Run irrigation simulation**.")
