# New Mexico Irrigation Water Management Dashboard (Crop-Specific ML Yield)

This Streamlit app is a prototype irrigation water management and yield forecasting dashboard
for New Mexico Extension and other stakeholders.

It mirrors the functionality of the Nevada dashboard but is configured for New Mexico counties.

## Key Features

- **Location & crop setup**
  - Select New Mexico county or manually edit GPS (lat/lon)
  - Choose season year and planting/emergence date
  - Select crop (alfalfa, corn, small grains, pasture, vegetables)

- **Soil & SSURGO (beta)**
  - Manual selection of dominant soil texture
  - Demo "SSURGO-like" lookup that suggests a dominant soil per county
    (can later be replaced with a real USDA SSURGO/SDA query)

- **Climate / ET₀ options**
  - Open-Meteo (daily precipitation and FAO ET₀, timezone America/Denver)
  - Simple ET₀ pattern (demo, synthetic climate)
  - Upload daily climate CSV (`date, precip_mm, et0_mm`)
  - Single-season run, or multi-year demo ensemble (for Simple ET₀)

- **Irrigation system & strategy**
  - System: Flood/surface, center pivot, drip/micro
  - Application efficiency and rainfall effectiveness sliders
  - Strategy: full irrigation, mild deficit, or severe deficit
  - Daily soil-water balance with crop-specific Kc and TAW/RAW

- **Crop-specific ML yield prediction**
  - Built-in synthetic Random Forest models per crop
  - Optional upload of real trial CSV data to train user-specific ML models:
    - Required columns:
      - `crop`
      - `total_irr_mm`
      - `total_precip_mm`
      - `seasonal_et0_mm`
      - `deficit_index`
      - `yield_t_ha`
  - If trial data is provided, the model for that crop is replaced by
    the user-trained model.

- **Multi-year climate demo**
  - For the Simple ET₀ pattern option, you can simulate multiple years
    with different random seeds to approximate an ensemble.
  - Outputs mean/min/max/std of yield and a histogram of yield distribution.

- **Bilingual Extension UI**
  - Sidebar toggle: English / Español
  - Titles, explanations, and scenario summary text shown in both languages.

## How to Run

1. Create and activate a Python environment (optional but recommended):

   ```bash
   python -m venv venv
   source venv/bin/activate  # on Windows: venv\Scripts\activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run the Streamlit app:

   ```bash
   streamlit run NewMexico.py
   ```

4. Open the URL shown in your terminal (usually `http://localhost:8501/`).

## Notes

- The SSURGO lookup is a **demo only**, using a simple county-to-soil map.
  You can later replace `COUNTY_SOIL_DEMO` and the lookup button with a real
  SDA/SSURGO API query.
- Multi-year climate simulations are also a demo based on synthetic ET₀ and
  rainfall patterns; you can plug in real historical or projected climate
  series if available.
- The map uses pydeck with no basemap style to avoid Mapbox token issues.
  County centroids are still visible as medium dots and the tooltip shows
  county names.

## Trial Data Template

You can prepare a CSV like:

```csv
crop,total_irr_mm,total_precip_mm,seasonal_et0_mm,deficit_index,yield_t_ha
Corn (grain),450,220,980,0.12,10.5
Corn (grain),380,240,960,0.25,8.9
Alfalfa (hay),650,180,1200,0.10,12.3
...
```

Upload this file in the sidebar section
**"ML training from trial data (optional)"**.

