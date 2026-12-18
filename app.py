from pathlib import Path
import re
import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore", category=UserWarning)

# ---------------------------------------------------------
# Page setup
# ---------------------------------------------------------
st.set_page_config(
    page_title="India Nutrition Dashboard",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

ROOT = Path(__file__).resolve().parent
MASTER_FILE = ROOT / "outputs" / "NFHS_Master_Dataset.xlsx"
MAP_FOLDER = ROOT / "outputs" / "lisa_maps"

ROUND_OPTIONS = ["NFHS-4", "NFHS-5", "NFHS-6"]
INDICATORS = ["Stunting", "Wasting", "Underweight", "Anaemia"]

# Minimal Government Dashboard palette
GREEN = "#245B43"
DARK_GREEN = "#173F32"
CREAM = "#F5F1E5"
SAGE = "#DCE8DD"
INK = "#29332E"
MUTED = "#66736B"

# LISA palette matched to the reference map supplied by the user.
# High-High = red; Low-Low = vivid blue; outliers use lighter shades.
LISA_COLORS = {
    "High-High": "#ED1C24",
    "Low-Low": "#252BE8",
    "High-Low": "#F2A09B",
    "Low-High": "#9DB8E8",
    "Not Significant": "#FFFFFF",
    "NA": "#D9D9D9",
    "Not available": "#D9D9D9",
}

# ---------------------------------------------------------
# Helpers
# ---------------------------------------------------------
def clean_text(value):
    if pd.isna(value):
        return ""
    value = str(value).replace("\n", " ").replace("\r", " ")
    value = re.sub(r"\s+", " ", value).strip().lower()
    return value


def normalise_state(value):
    value = clean_text(value)
    aliases = {
        "jammu and kashmir": "jammu & kashmir",
        "jammu & kashmir": "jammu & kashmir",
        "daman and diu": "daman & diu",
        "daman & diu": "daman & diu",
        "dadra & nagar have": "dadra and nagar haveli",
        "dadra and nagar haveli": "dadra and nagar haveli",
        "dadra and nagar haveli and daman and diu": "dadra and nagar haveli and daman and diu",
    }
    return aliases.get(value, value)


def make_key(state, district):
    return normalise_state(state) + "|" + clean_text(district)


def normalise_lisa_category(value):
    """Standardise category labels found in NFHS-4/5/6 LISA source files."""
    if pd.isna(value):
        return "NA"
    raw = str(value).strip()
    token = re.sub(r"[\s_-]+", "", raw.lower())
    aliases = {
        "highhigh": "High-High",
        "lowlow": "Low-Low",
        "highlow": "High-Low",
        "lowhigh": "Low-High",
        "notsignificant": "Not Significant",
        "notsighnificant": "Not Significant",  # source typo in some NFHS-6 files
        "na": "NA",
        "": "NA",
    }
    return aliases.get(token, "Not available")


@st.cache_data(show_spinner="Loading the master dataset...")
def load_master(path, modified):
    data = pd.read_excel(path, sheet_name="Master_District_Data")
    required = [
        "NFHS_Round", "District_ID", "District", "State",
        "Stunting", "Wasting", "Underweight", "Anaemia",
    ]
    missing = [c for c in required if c not in data.columns]
    if missing:
        raise ValueError(f"Master dataset is missing columns: {missing}")

    data["NFHS_Round"] = data["NFHS_Round"].astype(str).str.strip()
    data["State_Display"] = data["State"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    data["District_Display"] = data["District"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    data["_join_key"] = data.apply(
        lambda r: make_key(r["State_Display"], r["District_Display"]), axis=1
    )

    for col in INDICATORS:
        data[col] = pd.to_numeric(data[col], errors="coerce")

    return data


@st.cache_data(show_spinner="Loading district map...")
def load_geojson(round_name, indicator, modified):
    path = MAP_FOLDER / f"{round_name}_{indicator}.geojson"
    if not path.exists():
        return None, f"Map file not found: {path}"

    gdf = gpd.read_file(path)
    if gdf.empty:
        return None, f"The map file is empty: {path}"

    # Reduce GeoJSON payload size for faster Plotly rendering.
    gdf = gdf.copy()
    if gdf.geometry is not None:
        gdf.geometry = gdf.geometry.simplify(0.0025, preserve_topology=True)

    # Simplify district boundaries once when loading. This substantially
    # reduces the GeoJSON payload sent to Plotly while retaining topology.
    # Tolerance is in longitude/latitude degrees (roughly a few hundred metres).
    if gdf.geometry is not None and not gdf.geometry.is_empty.all():
        gdf = gdf.copy()
        gdf.geometry = gdf.geometry.simplify(0.0025, preserve_topology=True)

    if round_name == "NFHS-4":
        district_col, state_col = "DISTRICT", "ST_NM"
    elif round_name == "NFHS-5":
        district_col, state_col = "NAME1_", "NAME2_"
    else:
        district_col, state_col = "dtname", "stname"

    if district_col not in gdf.columns or state_col not in gdf.columns:
        return None, f"Expected district/state columns not found in {path.name}"

    gdf = gdf.copy()
    gdf["_district"] = gdf[district_col].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    gdf["_state"] = gdf[state_col].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    gdf["_join_key"] = gdf.apply(
        lambda r: make_key(r["_state"], r["_district"]), axis=1
    )
    gdf["_map_key"] = [f"feature_{i}" for i in range(len(gdf))]

    # NFHS-6 source files use the misspelled field name "Catogory".
    # Accept it as a fallback in case the GeoJSON was exported without the
    # standardised LISA_Category field.
    if "LISA_Category" not in gdf.columns:
        if "Catogory" in gdf.columns:
            gdf["LISA_Category"] = gdf["Catogory"]
        elif "Category" in gdf.columns:
            gdf["LISA_Category"] = gdf["Category"]
        else:
            gdf["LISA_Category"] = "Not available"

    gdf["LISA_Category"] = gdf["LISA_Category"].apply(normalise_lisa_category)
    return gdf, None


def map_figure(gdf, mode, indicator, height=620):
    """Build a lightweight choropleth; LISA uses discrete categories only."""
    if gdf is None or gdf.empty:
        return None

    map_df = gdf.copy()
    geojson = map_df[["_map_key", "geometry"]].__geo_interface__

    if mode == "Prevalence":
        value_col = "_prevalence"
        map_df = map_df[map_df[value_col].notna()].copy()
        if map_df.empty:
            return None
        geojson = map_df[["_map_key", "geometry"]].__geo_interface__
        # Use the actual minimum and maximum of the currently displayed
        # districts, rather than a fixed 0-100 scale. Split that range into
        # five equal intervals for a readable legend.
        min_value = float(map_df[value_col].min())
        max_value = float(map_df[value_col].max())

        # Handle the rare case where every visible district has the same value.
        if np.isclose(min_value, max_value):
            padding = max(abs(min_value) * 0.01, 0.5)
            color_min, color_max = min_value - padding, max_value + padding
        else:
            color_min, color_max = min_value, max_value

        tick_values = np.linspace(color_min, color_max, 6)
        tick_labels = [f"{v:.1f}" for v in tick_values]

        fig = px.choropleth_map(
            map_df, geojson=geojson, locations="_map_key",
            featureidkey="properties._map_key", color=value_col,
            color_continuous_scale=[[0, "#252BE8"], [0.5, "#FFFFFF"], [1, "#ED1C24"]],
            range_color=(color_min, color_max), hover_name="_district",
            hover_data={"_state": True, value_col: ":.1f", "_map_key": False},
            labels={value_col: f"{indicator} (%)", "_state": "State"},
            opacity=0.88,
        )
        fig.update_coloraxes(
            cmin=color_min,
            cmax=color_max,
            colorbar={
                "title": f"{indicator} (%)",
                "tickmode": "array",
                "tickvals": tick_values.tolist(),
                "ticktext": tick_labels,
            },
        )
    else:
        categories = ["High-High", "Low-Low", "High-Low", "Low-High",
                      "Not Significant", "NA", "Not available"]
        map_df["LISA_Category"] = map_df["LISA_Category"].apply(normalise_lisa_category)
        map_df["LISA_Category"] = pd.Categorical(
            map_df["LISA_Category"], categories=categories, ordered=True
        )
        fig = px.choropleth_map(
            map_df, geojson=geojson, locations="_map_key",
            featureidkey="properties._map_key", color="LISA_Category",
            category_orders={"LISA_Category": categories},
            color_discrete_map=LISA_COLORS, hover_name="_district",
            hover_data={"_state": True, "LISA_Category": True, "_map_key": False},
            labels={"_state": "State", "LISA_Category": "LISA cluster"},
            opacity=0.90,
        )
        fig.update_layout(coloraxis_showscale=False)

    fig.update_layout(
        map={"style": "carto-positron", "zoom": 3.2, "center": {"lat": 22.8, "lon": 79.0}},
        margin={"r": 0, "t": 8, "l": 0, "b": 0}, height=height,
        paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF",
        font={"family": "Arial, sans-serif", "color": INK},
        legend_title_text="LISA category" if mode != "Prevalence" else None,
    )
    return fig


def prepare_round_map(round_name, indicator, state_name="All India"):
    """Load round-specific boundaries and attach the selected round's prevalence."""
    if round_name == "NFHS-6" and indicator == "Anaemia":
        return None, "NFHS-6 Anaemia is unavailable in the source dataset."
    path = MAP_FOLDER / f"{round_name}_{indicator}.geojson"
    if not path.exists():
        return None, f"Map file not found: {path}"
    geo, error = load_geojson(round_name, indicator, path.stat().st_mtime)
    if error:
        return None, error
    values = master.loc[master["NFHS_Round"] == round_name, ["_join_key", indicator]].copy()
    values = values.rename(columns={indicator: "_master_prevalence"}).drop_duplicates("_join_key")
    geo = geo.drop(columns=["_master_prevalence", "_prevalence"], errors="ignore")
    geo = geo.merge(values, on="_join_key", how="left")
    geo["_prevalence"] = pd.to_numeric(geo["_master_prevalence"], errors="coerce")
    if state_name != "All India":
        geo = geo[geo["_state"].map(normalise_state) == normalise_state(state_name)].copy()
    return geo, None


# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------
st.markdown("# India Nutrition Insights")
st.caption("District-level nutrition prevalence and spatial patterns | NFHS-4, NFHS-5 and NFHS-6")
st.markdown(
    "<div style='height:4px;background:linear-gradient(90deg,#173F32,#8BAF91);border-radius:4px;margin:0 0 18px 0'></div>",
    unsafe_allow_html=True,
)

if not MASTER_FILE.exists():
    st.error(
        "Master dataset not found. Expected file: "
        "`outputs/NFHS_Master_Dataset.xlsx`. Keep this app.py in your Dashboard project folder."
    )
    st.stop()

try:
    master = load_master(str(MASTER_FILE), MASTER_FILE.stat().st_mtime)
except Exception as exc:
    st.error(f"Could not read the master dataset: {exc}")
    st.stop()

# ---------------------------------------------------------
# Minimal Government Dashboard styling
# ---------------------------------------------------------
st.markdown(
    """
    <style>
    :root { --green:#245B43; --deep-green:#173F32; --cream:#F5F1E5; --sage:#DCE8DD; }
    .stApp { background: #F8F7F1; color: #29332E; }
    [data-testid="stSidebar"] { background: #F1EFE4; border-right: 1px solid #E1E2D8; }
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 { color:#173F32; }
    h1, h2, h3 { color:#173F32; letter-spacing:-0.02em; }
    [data-testid="stMetric"] { background:#FFFFFF; border:1px solid #E5E8DF; padding:16px 18px; border-radius:12px; box-shadow:0 1px 3px rgba(23,63,50,.04); }
    [data-testid="stMetricLabel"] { color:#66736B; }
    [data-testid="stMetricValue"] { color:#245B43; }
    div[data-testid="stTabs"] button[aria-selected="true"] { color:#245B43; border-bottom-color:#245B43; }
    .block-container { padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1500px; }
    div[data-testid="stAlert"] { border-radius:10px; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------
st.sidebar.markdown("## Dashboard filters")
st.sidebar.caption("Choose a survey round, geography and indicator.")

selected_round = st.sidebar.selectbox("NFHS round", ROUND_OPTIONS, index=1)

round_data = master[master["NFHS_Round"] == selected_round].copy()
state_values = sorted(
    [s for s in round_data["State_Display"].dropna().unique() if s and s.lower() != "nan"]
)
state_options = ["All India"] + state_values
selected_state = st.sidebar.selectbox("State / UT", state_options)

selected_indicator = st.sidebar.selectbox("Nutrition indicator", INDICATORS)
map_mode = st.sidebar.radio("Map view", ["Prevalence", "LISA clusters"], index=0)
st.sidebar.divider()
st.sidebar.caption("Source: NFHS district-level datasets and spatial analysis outputs.")
st.sidebar.caption("App build: fast-map-fix-2026-12-18")

if selected_round == "NFHS-6" and selected_indicator == "Anaemia":
    st.warning("Anaemia data are not available in the NFHS-6 dataset. This indicator will not be displayed as zero.")

filtered = round_data.copy()
if selected_state != "All India":
    filtered = filtered[filtered["State_Display"] == selected_state]

available_values = filtered[selected_indicator].dropna()
overall_values = round_data[selected_indicator].dropna()

# ---------------------------------------------------------
# KPI row
# ---------------------------------------------------------
st.subheader(f"{selected_round} | {selected_indicator}")

k1, k2, k3, k4 = st.columns(4)
k1.metric("District records", f"{len(filtered):,}")
k2.metric("Available values", f"{len(available_values):,}")
mean_value = available_values.mean() if len(available_values) else np.nan
median_value = available_values.median() if len(available_values) else np.nan
k3.metric("Mean district prevalence", "NA" if pd.isna(mean_value) else f"{mean_value:.1f}%")
k4.metric("Median district prevalence", "NA" if pd.isna(median_value) else f"{median_value:.1f}%")

st.caption(
    "Mean and median are unweighted summaries of district-level prevalence; "
    "they are not population-weighted state or national prevalence estimates."
)
st.download_button(
    "Download filtered district data (CSV)",
    data=filtered.to_csv(index=False).encode("utf-8"),
    file_name=f"{selected_round}_{selected_indicator}_{selected_state.replace(' ', '_')}.csv",
    mime="text/csv",
)

# ---------------------------------------------------------
# Main tabs
# ---------------------------------------------------------
tab_map, tab_state, tab_district, tab_compare, tab_quality = st.tabs(
    ["🗺️ District map", "📍 State analysis", "🔎 District profile", "📈 NFHS comparison", "🧪 Data quality"]
)

with tab_map:
    st.markdown(f"### {map_mode} map — {selected_indicator}")
    if selected_round == "NFHS-6" and selected_indicator == "Anaemia":
        st.info("No NFHS-6 Anaemia map is available.")
    else:
        try:
            with st.spinner(f"Loading {selected_round} {selected_indicator} map..."):
                geo, error = load_geojson(
                    selected_round,
                    selected_indicator,
                    (MAP_FOLDER / f"{selected_round}_{selected_indicator}.geojson").stat().st_mtime,
                )
        except FileNotFoundError:
            geo, error = None, "The required GeoJSON file is missing."
        except Exception as exc:
            geo, error = None, str(exc)

        if error:
            st.error(error)
        else:
            # Keep master prevalence separate from same-named fields already
            # present in the GeoJSON (e.g. NFHS-5 also has a Stunting column).
            join_values = filtered[["_join_key", selected_indicator]].copy()
            join_values = join_values.rename(columns={selected_indicator: "_master_prevalence"})
            join_values = join_values.drop_duplicates("_join_key", keep="first")

            # Remove any stale internal field if the map is re-used in a rerun.
            geo = geo.drop(columns=["_master_prevalence", "_prevalence"], errors="ignore")
            geo = geo.merge(join_values, on="_join_key", how="left")
            geo["_prevalence"] = pd.to_numeric(geo["_master_prevalence"], errors="coerce")

            if selected_state != "All India":
                geo = geo[geo["_state"].map(normalise_state) == normalise_state(selected_state)].copy()

            if map_mode == "Prevalence":
                fig = map_figure(geo, "Prevalence", selected_indicator)
            else:
                fig = map_figure(geo, "LISA", selected_indicator)

            if fig is not None:
                st.plotly_chart(fig, width="stretch")
            else:
                st.info("No prevalence values are available for the selected filter.")

            map_count = len(geo)
            mapped_count = int(geo["_prevalence"].notna().sum())
            st.caption(
                f"Map boundary features: {map_count:,} | Features with matched prevalence values: {mapped_count:,}. "
                "Unmatched or missing values are left blank, not treated as zero."
            )

with tab_state:
    st.markdown("### State-wise district prevalence")
    state_summary = (
        round_data.groupby("State_Display", dropna=False)[selected_indicator]
        .agg(Districts="count", Mean="mean", Median="median")
        .reset_index()
        .rename(columns={"State_Display": "State"})
    )
    state_summary = state_summary.dropna(subset=["Mean"]).sort_values("Mean", ascending=False)

    if selected_indicator == "Anaemia" and selected_round == "NFHS-6":
        st.info("NFHS-6 Anaemia is unavailable.")
    elif state_summary.empty:
        st.info("No values are available for this selection.")
    else:
        fig_state = px.bar(
            state_summary,
            x="State",
            y="Mean",
            hover_data=["Districts", "Median"],
            labels={"Mean": "Mean district prevalence (%)"},
            title=f"Mean district {selected_indicator.lower()} prevalence by state",
        )
        fig_state.update_layout(xaxis_tickangle=-55, height=550, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font_color=INK)
        fig_state.update_traces(marker_color=GREEN)
        st.plotly_chart(fig_state, width="stretch")
        st.dataframe(
            state_summary.rename(columns={"Mean": "Mean district prevalence (%)", "Median": "Median district prevalence (%)"}),
            width="stretch",
            hide_index=True,
        )

with tab_district:
    st.markdown("### District profile")
    district_names = sorted(filtered["District_Display"].dropna().unique())
    if not district_names:
        st.info("No district records are available for this selection.")
    else:
        chosen_district = st.selectbox("Choose district", district_names, key="district_profile_select")
        district_row = filtered[filtered["District_Display"] == chosen_district].head(1)
        if not district_row.empty:
            row = district_row.iloc[0]
            a, b, c, d = st.columns(4)
            for col, indicator in zip([a, b, c, d], INDICATORS):
                value = row[indicator]
                col.metric(indicator, "NA" if pd.isna(value) else f"{value:.1f}%")
            st.markdown("**LISA cluster categories**")
            lisa_fields = {
                "Stunting": "LISA_Stunting",
                "Wasting": "LISA_Wasting",
                "Underweight": "LISA_Underweight",
                "Anaemia": "LISA_Anaemia",
            }
            lisa_data = pd.DataFrame(
                [{"Indicator": name, "LISA category": row.get(field, "Not available")} for name, field in lisa_fields.items()]
            )
            st.dataframe(lisa_data, width="stretch", hide_index=True)
            st.caption(f"District ID: {row['District_ID']} | State: {row['State_Display']}")

with tab_compare:
    st.markdown("### NFHS round comparison")
    st.caption(
        "Round-level summaries are unweighted district averages. Side-by-side maps use each round's own district boundaries; "
        "they are visual comparisons, not matched-district change estimates."
    )

    compare_rows = []
    for rnd in ROUND_OPTIONS:
        subset = master[master["NFHS_Round"] == rnd]
        vals = subset[selected_indicator].dropna()
        compare_rows.append({
            "NFHS round": rnd,
            "Districts with data": len(vals),
            "Mean district prevalence (%)": vals.mean() if len(vals) else np.nan,
            "Median district prevalence (%)": vals.median() if len(vals) else np.nan,
        })
    compare_df = pd.DataFrame(compare_rows)

    if selected_indicator == "Anaemia":
        st.info("NFHS-6 Anaemia is unavailable; no value is shown for that round.")

    fig_compare = px.bar(
        compare_df,
        x="NFHS round",
        y="Mean district prevalence (%)",
        hover_data=["Districts with data", "Median district prevalence (%)"],
        title=f"Unweighted district mean — {selected_indicator}",
        text_auto=".1f",
        color_discrete_sequence=[GREEN],
    )
    fig_compare.update_layout(height=390, paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF", font_color=INK)
    st.plotly_chart(fig_compare, width="stretch")
    st.dataframe(compare_df, width="stretch", hide_index=True)

    st.markdown("#### Side-by-side district maps")
    c1, c2 = st.columns(2)
    comparison_rounds = [("NFHS-4", "NFHS-5"), ("NFHS-5", "NFHS-6"), ("NFHS-4", "NFHS-6")]
    comparison_label = st.selectbox(
        "Select comparison", ["NFHS-4 vs NFHS-5", "NFHS-5 vs NFHS-6", "NFHS-4 vs NFHS-6"],
        index=0, key="map_comparison_choice"
    )
    round_pair = comparison_rounds[["NFHS-4 vs NFHS-5", "NFHS-5 vs NFHS-6", "NFHS-4 vs NFHS-6"].index(comparison_label)]
    for col, rnd in zip([c1, c2], round_pair):
        with col:
            st.markdown(f"**{rnd}**")
            geo_compare, map_error = prepare_round_map(rnd, selected_indicator, selected_state)
            if map_error:
                st.info(map_error)
            else:
                compare_mode = "Prevalence" if map_mode == "Prevalence" else "LISA"
                compare_fig = map_figure(geo_compare, compare_mode, selected_indicator, height=470)
                if compare_fig is not None:
                    st.plotly_chart(compare_fig, width="stretch")
                else:
                    st.info("No mapped values available for this selection.")

    st.caption("District boundaries differ between NFHS rounds. Do not interpret visual differences as validated district-level change without an approved crosswalk.")

with tab_quality:
    st.markdown("### Data availability and matching")
    quality_rows = []
    for rnd in ROUND_OPTIONS:
        subset = master[master["NFHS_Round"] == rnd]
        quality_rows.append({
            "NFHS round": rnd,
            "Nutrition records": len(subset),
            "Unique district IDs": subset["District_ID"].nunique(),
            "Stunting available": int(subset["Stunting"].notna().sum()),
            "Wasting available": int(subset["Wasting"].notna().sum()),
            "Underweight available": int(subset["Underweight"].notna().sum()),
            "Anaemia available": int(subset["Anaemia"].notna().sum()),
        })
    st.dataframe(pd.DataFrame(quality_rows), width="stretch", hide_index=True)

    if "Match_Status" in master.columns:
        st.markdown("**LISA matching status in master dataset**")
        match_summary = (
            master.groupby(["NFHS_Round", "Match_Status"], dropna=False)
            .size().reset_index(name="Records")
        )
        st.dataframe(match_summary, width="stretch", hide_index=True)

    st.markdown("**Important interpretation notes**")
    st.write(
        "- NFHS-4 LISA matches are candidate name-and-state matches; they are not independently verified historical boundary matches.\n"
        "- Missing nutrition values and unmatched map features are not converted to zero.\n"
        "- NFHS-6 Anaemia is unavailable in the source dataset.\n"
        "- LISA categories are categorical, not numeric scores.\n"
        "- State and round means are unweighted district averages."
    )

st.divider()
st.caption("India Nutrition Insights | District averages are unweighted. Missing values are not treated as zero. Use caution when comparing geographies across survey rounds.")
