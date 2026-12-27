
import base64
import html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from catboost import CatBoostRegressor


# ==========================================================
# 1. CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="AgriLanka | Vegetable Price Prediction",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "raw"
    / "keppetipola_wholesale_vegetable_prices_2024_2026.csv"
)

MODEL_PATH = (
    BASE_DIR / "models"
    / "agrilanka_catboost_ordered.cbm"
)

HEADER_IMAGE = (
    BASE_DIR / "assets" / "AgriLanka Fresh Fields Banner.png"
)


# ==========================================================
# 2. CUSTOM CSS
# ==========================================================

st.markdown("""
<style>

@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Outfit:wght@400;500;600;700;800&family=Material+Symbols+Rounded:opsz,wght,FILL,GRAD@24,500,1,0');

:root {
    --green-dark: #14532d;
    --green-primary: #198044;
    --green-light: #e9f5eb;
    --green-border: #d8e9dc;
    --text-dark: #1e3528;
    --text-muted: #587061;
    --white: #ffffff;
}

/* Force light canvas */
.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stMain"] {
    background: #f4f8f5 !important;
    color: var(--text-dark) !important;
    font-family: 'DM Sans', sans-serif !important;
    color-scheme: light !important;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
    color: var(--text-dark);
}

[data-testid="stMarkdownContainer"],
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span {
    color: var(--text-dark);
}

h1, h2, h3, h4 {
    font-family: 'Outfit', sans-serif !important;
    color: #183d2a !important;
    font-weight: 700 !important;
    margin-bottom: 0.2rem !important;
}

p {
    color: #405b49;
}

.main .block-container {
    max-width: 1460px;
    padding: 1rem 2rem 2rem 2rem;
}

header[data-testid="stHeader"] {
    background: transparent !important;
}

/* Google Material Symbols */
.material-symbol {
    font-family: 'Material Symbols Rounded';
    font-weight: normal;
    font-style: normal;
    font-size: 24px;
    line-height: 1;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    white-space: nowrap;
    direction: ltr;
    -webkit-font-smoothing: antialiased;
}

/* Compact Header Banner */
.banner-wrapper {
    width: 100%;
    height: 210px;
    border-radius: 16px;
    overflow: hidden;
    border: 1px solid #cce3d0;
    margin-bottom: 18px;
    box-shadow: 0 3px 12px rgba(25, 90, 45, 0.06);
    background: #eaf6eb;
}

.banner-wrapper img {
    width: 100%;
    height: 100%;
    object-fit: cover;
    object-position: center;
    display: block;
}

.hero {
    background: linear-gradient(110deg, #eaf6eb, #c4e3c8, #eff8ef);
    border: 1px solid #c9e2ce;
    border-radius: 16px;
    padding: 24px 32px;
    margin-bottom: 18px;
}

.hero-title {
    font-family: 'Outfit', sans-serif;
    font-size: 38px;
    font-weight: 800;
    color: #176334 !important;
    line-height: 1.1;
}

.hero-subtitle {
    font-size: 15px;
    font-weight: 600;
    color: #426b4e !important;
    margin-top: 6px;
}

/* Summary cards */
.summary-card {
    display: flex;
    align-items: center;
    gap: 16px;
    background: linear-gradient(120deg, #ffffff, #edf7ef);
    border: 1px solid var(--green-border);
    border-radius: 13px;
    padding: 15px 18px;
    min-height: 84px;
    box-sizing: border-box;
    box-shadow: 0 2px 8px rgba(30, 70, 40, 0.03);
}

.summary-icon {
    width: 46px;
    height: 46px;
    min-width: 46px;
    border-radius: 12px;
    background: #dff1e3;
    color: #188044 !important;
    display: flex;
    align-items: center;
    justify-content: center;
}

.summary-icon .material-symbol {
    font-size: 27px;
}

.summary-label {
    font-size: 12.5px;
    color: #5b7364 !important;
    font-weight: 600;
    margin-bottom: 4px;
}

.summary-value {
    font-family: 'Outfit', sans-serif;
    font-size: 22px;
    font-weight: 800;
    color: #174d2d !important;
    line-height: 1.2;
}

/* Main panels */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #ffffff !important;
    border: 1px solid #d9e8dc !important;
    border-radius: 15px !important;
    box-shadow: 0 3px 12px rgba(30, 70, 40, 0.04) !important;
    padding: 4px;
}


/* ===================================================
   SELECT VEGETABLE - LIGHT GREEN BACKGROUND
   =================================================== */

/* Selectbox widget */
div[data-testid="stSelectbox"] {
    background: transparent !important;
    color-scheme: light !important;
}

/* Main visible select control */
div[data-testid="stSelectbox"] div[data-baseweb="select"] {
    background: #e9f5eb !important;
    background-color: #e9f5eb !important;
    border-radius: 9px !important;
    color-scheme: light !important;
}

/* Main control surface */
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background: #e9f5eb !important;
    background-color: #e9f5eb !important;
    border: 1px solid #c2dcc7 !important;
    border-radius: 9px !important;
    box-shadow: none !important;
    min-height: 42px !important;
}

/* Inner value container */
div[data-testid="stSelectbox"] div[data-baseweb="select"] [class*="value-container"],
div[data-testid="stSelectbox"] div[data-baseweb="select"] [class*="ValueContainer"] {
    background: #e9f5eb !important;
    background-color: #e9f5eb !important;
}

/* Selected value text background - e.g. Beans */
div[data-testid="stSelectbox"] div[data-baseweb="select"] [class*="singleValue"],
div[data-testid="stSelectbox"] div[data-baseweb="select"] [class*="SingleValue"] {
    background: #e9f5eb !important;
    background-color: #e9f5eb !important;
    color: #183d2a !important;
    -webkit-text-fill-color: #183d2a !important;
}

/* All text inside the selected value */
div[data-testid="stSelectbox"] div[data-baseweb="select"] span,
div[data-testid="stSelectbox"] div[data-baseweb="select"] input {
    background: transparent !important;
    background-color: transparent !important;
    color: #183d2a !important;
    -webkit-text-fill-color: #183d2a !important;
}

/* Nested selectbox div backgrounds */
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div > div,
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div > div > div {
    background-color: #e9f5eb !important;
}

/* Dropdown arrow */
div[data-testid="stSelectbox"] div[data-baseweb="select"] svg {
    background: transparent !important;
    fill: #198044 !important;
    color: #198044 !important;
}

/* Hover and focus */
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div:hover,
div[data-testid="stSelectbox"] div[data-baseweb="select"] > div:focus-within {
    background: #f2faf3 !important;
    background-color: #f2faf3 !important;
    border-color: #198044 !important;
}

/* Dropdown menu */
div[data-baseweb="popover"],
div[data-baseweb="popover"] > div,
div[data-baseweb="menu"],
ul[role="listbox"] {
    background-color: #ffffff !important;
    border: 1px solid #d2e4d6 !important;
    border-radius: 10px !important;
}

ul[role="listbox"] li,
div[data-baseweb="menu"] li {
    background-color: #ffffff !important;
    color: #1e3528 !important;
}

ul[role="listbox"] li:hover,
div[data-baseweb="menu"] li:hover,
ul[role="listbox"] li[aria-selected="true"] {
    background-color: #e6f4e9 !important;
    color: #14532d !important;
}

/* Date input wrapper & field - unchanged */
div[data-testid="stDateInput"] > div,
div[data-testid="stDateInput"] div[data-baseweb="input"],
div[data-testid="stDateInput"] div[data-baseweb="base-input"] {
    background-color: #f6faf7 !important;
    border-color: #c2dcc7 !important;
    border-radius: 9px !important;
}

div[data-testid="stDateInput"] input {
    background-color: transparent !important;
    color: #183d2a !important;
    -webkit-text-fill-color: #183d2a !important;
}

div[data-testid="stDateInput"] svg {
    fill: #198044 !important;
    color: #198044 !important;
}

/* Input labels */
[data-testid="stWidgetLabel"] p,
[data-testid="stWidgetLabel"] label,
label[data-testid="stWidgetLabel"] {
    color: #294c36 !important;
    font-weight: 600 !important;
    font-size: 13.5px !important;
}

/* Prediction card */
.prediction-card {
    background: linear-gradient(115deg, #0b5a30, #198044);
    border-radius: 14px;
    padding: 20px 22px;
    margin: 14px 0 14px 0;
    display: flex;
    align-items: center;
    gap: 18px;
    min-height: 130px;
    box-sizing: border-box;
}

.prediction-icon {
    width: 84px;
    min-width: 84px;
    display: flex;
    justify-content: center;
    align-items: center;
    border-right: 1.5px solid rgba(255, 255, 255, 0.4);
    padding-right: 16px;
    color: #ffffff !important;
}

.prediction-icon .material-symbol {
    font-size: 56px;
}

.prediction-content {
    flex: 1;
    min-width: 0;
}

.prediction-label {
    font-size: 13.5px;
    font-weight: 600;
    color: #dcf2e1 !important;
}

.prediction-price {
    font-family: 'Outfit', sans-serif;
    font-size: clamp(26px, 2.8vw, 36px);
    font-weight: 800;
    color: #ffffff !important;
    line-height: 1.2;
    margin-top: 4px;
    overflow-wrap: anywhere;
}

.prediction-name {
    font-size: 13.5px;
    font-weight: 600;
    color: #e2f5e6 !important;
    margin-top: 4px;
}

/* Prediction detail cards */
.detail-card {
    background: #f3f8f4;
    border: 1px solid #deebe0;
    border-radius: 11px;
    padding: 12px 11px;
    min-height: 82px;
    height: 100%;
    box-sizing: border-box;
    display: flex;
    align-items: center;
    gap: 10px;
}

.detail-icon {
    width: 34px;
    min-width: 34px;
    height: 34px;
    border-radius: 9px;
    background: #e0f0e3;
    color: #198044 !important;
    display: flex;
    align-items: center;
    justify-content: center;
}

.detail-icon .material-symbol {
    font-size: 20px;
}

.detail-content {
    min-width: 0;
    flex: 1;
}

.detail-label {
    font-size: 11px;
    font-weight: 600;
    color: #5b7263 !important;
    line-height: 1.3;
    margin-bottom: 4px;
}

.detail-value {
    font-family: 'Outfit', sans-serif;
    font-size: 14.5px;
    font-weight: 800;
    color: #174d2d !important;
    line-height: 1.25;
}

/* Custom Light Table */
.custom-table-container {
    max-height: 365px;
    overflow-y: auto;
    border: 1px solid #d8e9dc;
    border-radius: 10px;
    background: #ffffff;
}

.custom-table {
    width: 100%;
    border-collapse: collapse;
    font-family: 'DM Sans', sans-serif;
    font-size: 13.5px;
    text-align: left;
}

.custom-table thead th {
    position: sticky;
    top: 0;
    background: #e7f4e9;
    color: #174d2d !important;
    font-family: 'Outfit', sans-serif;
    font-weight: 700;
    padding: 11px 14px;
    border-bottom: 1px solid #cde2d2;
    z-index: 1;
}

.custom-table tbody td {
    padding: 10px 14px;
    color: #264231 !important;
    border-bottom: 1px solid #edf4ee;
    background: #ffffff;
}

.custom-table tbody tr:nth-child(even) td {
    background: #f8fbf8;
}

.custom-table tbody tr:hover td {
    background: #eef7ef;
}

.custom-table td.price-col {
    font-weight: 700;
    color: #176334 !important;
    text-align: right;
}

.custom-table th.price-col {
    text-align: right;
}

/* Model information */
.info-heading {
    background: #e8f4e9;
    border: 1px solid #d5e9d9;
    padding: 9px 12px;
    border-radius: 8px;
    font-family: 'Outfit', sans-serif;
    font-weight: 700;
    color: #1d5732 !important;
    margin-bottom: 10px;
    font-size: 14px;
}

.model-line {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 6px 2px;
    font-size: 13.5px;
    color: #2f4f3b !important;
    line-height: 1.4;
}

.model-line .material-symbol {
    color: #198044 !important;
    font-size: 18px;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: #f6faf7;
    border: 1px solid #dfece1;
    border-radius: 10px;
    padding: 12px 14px;
    margin-bottom: 10px;
}

div[data-testid="stMetricLabel"] p {
    color: #556f5e !important;
    font-weight: 600 !important;
    font-size: 12.5px !important;
}

div[data-testid="stMetricValue"] {
    color: #174d2d !important;
    font-family: 'Outfit', sans-serif !important;
    font-weight: 800 !important;
}

/* Plain Footer */
.footer-plain {
    margin-top: 26px;
    padding-top: 14px;
    border-top: 1px solid #d8e9dc;
    text-align: center;
    color: #55705f !important;
    font-size: 13px;
}

.footer-plain strong {
    color: #175b32 !important;
}

.stCaption,
[data-testid="stCaptionContainer"] p {
    color: #5d7465 !important;
}

/* Responsive layout */
@media (max-width: 850px) {
    .main .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
    }

    .banner-wrapper {
        height: 120px;
    }

    .hero-title {
        font-size: 30px;
    }

    .prediction-card {
        gap: 12px;
        padding: 16px;
    }

    .prediction-icon {
        width: 60px;
        min-width: 60px;
        padding-right: 10px;
    }

    .prediction-icon .material-symbol {
        font-size: 40px;
    }
}

</style>
""", unsafe_allow_html=True)


# ==========================================================
# 3. HELPER FUNCTIONS
# ==========================================================

def material_icon(name):
    return (
        '<span class="material-symbol">'
        + html.escape(name)
        + '</span>'
    )


def summary_card(icon, label, value):
    return f"""
    <div class="summary-card">
        <div class="summary-icon">
            {material_icon(icon)}
        </div>
        <div>
            <div class="summary-label">{html.escape(str(label))}</div>
            <div class="summary-value">{html.escape(str(value))}</div>
        </div>
    </div>
    """


def detail_card(icon, label, value):
    return f"""
    <div class="detail-card">
        <div class="detail-icon">
            {material_icon(icon)}
        </div>
        <div class="detail-content">
            <div class="detail-label">{html.escape(str(label))}</div>
            <div class="detail-value">{html.escape(str(value))}</div>
        </div>
    </div>
    """


def render_banner(image_path):
    """Render banner image as a compact, cropped header."""
    if image_path.exists():
        img_bytes = image_path.read_bytes()
        encoded = base64.b64encode(img_bytes).decode()
        st.markdown(
            f"""
            <div class="banner-wrapper">
                <img src="data:image/png;base64,{encoded}" alt="AgriLanka Banner" />
            </div>
            """,
            unsafe_allow_html=True
        )
    else:
        st.markdown("""
        <div class="hero">
            <div class="hero-title">AgriLanka</div>
            <div class="hero-subtitle">
                Sri Lankan Wholesale Vegetable Price Prediction System
            </div>
        </div>
        """, unsafe_allow_html=True)


def render_recent_table(dataframe):
    """Render a clean, light-themed scrollable HTML table."""
    rows_html = []

    for _, row in dataframe.iterrows():
        obs_date = html.escape(str(row["Observation Date"]))
        veg_name = html.escape(str(row["Vegetable Name"]))
        price = f"{float(row['Price (LKR/kg)']):,.2f}"

        rows_html.append(
            f"<tr>"
            f"<td>{obs_date}</td>"
            f"<td>{veg_name}</td>"
            f"<td class='price-col'>Rs. {price}</td>"
            f"</tr>"
        )

    table_html = f"""
    <div class="custom-table-container">
        <table class="custom-table">
            <thead>
                <tr>
                    <th>Observation Date</th>
                    <th>Vegetable Name</th>
                    <th class="price-col">Price (LKR/kg)</th>
                </tr>
            </thead>
            <tbody>
                {"".join(rows_html)}
            </tbody>
        </table>
    </div>
    """

    st.markdown(table_html, unsafe_allow_html=True)


# ==========================================================
# 4. LOAD DATA AND MODEL
# ==========================================================

@st.cache_data
def load_data():
    data = pd.read_csv(DATA_PATH)

    data["Date"] = pd.to_datetime(
        data["Date"],
        errors="coerce"
    )

    data["Price_Clean_LKR"] = pd.to_numeric(
        data["Price_Clean_LKR"],
        errors="coerce"
    )

    data = data[
        data["Data_Quality_Flag"] == "Observed"
    ].copy()

    data = data.dropna(
        subset=["Date", "Vegetable", "Price_Clean_LKR"]
    )

    data = data.sort_values(
        ["Date", "Vegetable"]
    ).reset_index(drop=True)

    return data


@st.cache_resource
def load_model():
    trained_model = CatBoostRegressor()
    trained_model.load_model(str(MODEL_PATH))
    return trained_model


try:
    df = load_data()
    model = load_model()

except Exception as error:
    st.error(f"Unable to load dataset or model: {error}")
    st.stop()


# ==========================================================
# 5. PREDICTION FUNCTION
# ==========================================================

FEATURE_COLUMNS = [
    "Vegetable",
    "Lag_1",
    "Lag_2",
    "Lag_3",
    "Lag_7",
    "Price_Change_1",
    "Rolling_Mean_7",
    "Rolling_Mean_30",
    "Rolling_Std_7",
    "Year",
    "Month",
    "DayOfYear",
    "Quarter",
    "Month_Sin",
    "Month_Cos"
]


def predict_next_observation(vegetable, forecast_date):

    vegetable_df = df[
        df["Vegetable"] == vegetable
    ].sort_values("Date")

    prices = (
        vegetable_df["Price_Clean_LKR"]
        .astype(float)
        .tolist()
    )

    if len(prices) < 30:
        raise ValueError(
            "Insufficient historical records for prediction."
        )

    latest_date = vegetable_df["Date"].max()
    forecast_date = pd.Timestamp(forecast_date)

    if forecast_date.date() <= latest_date.date():
        raise ValueError(
            "Select a date after the latest observation."
        )

    price_series = pd.Series(prices)
    month = forecast_date.month

    input_data = pd.DataFrame([{
        "Vegetable": vegetable,
        "Lag_1": prices[-1],
        "Lag_2": prices[-2],
        "Lag_3": prices[-3],
        "Lag_7": prices[-7],
        "Price_Change_1": prices[-1] - prices[-2],
        "Rolling_Mean_7": price_series.tail(7).mean(),
        "Rolling_Mean_30": price_series.tail(30).mean(),
        "Rolling_Std_7": price_series.tail(7).std(),
        "Year": forecast_date.year,
        "Month": month,
        "DayOfYear": forecast_date.dayofyear,
        "Quarter": forecast_date.quarter,
        "Month_Sin": np.sin(2 * np.pi * month / 12),
        "Month_Cos": np.cos(2 * np.pi * month / 12)
    }])

    prediction = float(
        model.predict(input_data[FEATURE_COLUMNS])[0]
    )

    return prediction, latest_date, prices[-1]


# ==========================================================
# 6. HEADER
# ==========================================================

render_banner(HEADER_IMAGE)


# ==========================================================
# 7. SUMMARY CARDS
# ==========================================================

total_records = len(df)
total_vegetables = df["Vegetable"].nunique()
latest_market_date = df["Date"].max()

summary1, summary2, summary3 = st.columns(
    3,
    gap="medium"
)

with summary1:
    st.markdown(
        summary_card(
            "database",
            "Historical Records",
            f"{total_records:,}"
        ),
        unsafe_allow_html=True
    )

with summary2:
    st.markdown(
        summary_card(
            "eco",
            "Vegetable Categories",
            total_vegetables
        ),
        unsafe_allow_html=True
    )

with summary3:
    st.markdown(
        summary_card(
            "calendar_month",
            "Latest Market Observation",
            latest_market_date.strftime("%d %b %Y")
        ),
        unsafe_allow_html=True
    )


# ==========================================================
# 8. MAIN DASHBOARD
# ==========================================================

st.write("")

left_column, right_column = st.columns(
    [1, 1.12],
    gap="medium"
)


# ==========================================================
# 9. PRICE PREDICTION PANEL
# ==========================================================

with left_column:

    with st.container(border=True):

        st.markdown("## Price Prediction")

        st.caption(
            "Select a vegetable and choose the expected next market observation date."
        )

        vegetables = sorted(df["Vegetable"].unique())

        selected_vegetable = st.selectbox(
            "Select Vegetable",
            vegetables,
            key="vegetable_selection"
        )

        vegetable_history = df[
            df["Vegetable"] == selected_vegetable
        ].sort_values("Date")

        vegetable_latest_date = vegetable_history["Date"].max()

        minimum_date = (
            vegetable_latest_date + pd.Timedelta(days=1)
        ).date()

        selected_date = st.date_input(
            "Next Observation Date",
            value=minimum_date,
            min_value=minimum_date,
            key="next_observation_date"
        )

        try:

            prediction, last_date, latest_price = (
                predict_next_observation(
                    selected_vegetable,
                    selected_date
                )
            )

            price_difference = prediction - latest_price

            if price_difference >= 0:
                change_icon = "trending_up"
                change_text = (
                    f"Increase of Rs. {price_difference:,.2f}"
                )
            else:
                change_icon = "trending_down"
                change_text = (
                    f"Decrease of Rs. {abs(price_difference):,.2f}"
                )

            st.markdown(
                f"""
                <div class="prediction-card">
                    <div class="prediction-icon">
                        {material_icon("monitoring")}
                    </div>
                    <div class="prediction-content">
                        <div class="prediction-label">
                            Predicted Next Observation Price
                        </div>
                        <div class="prediction-price">
                            Rs. {prediction:,.2f} / kg
                        </div>
                        <div class="prediction-name">
                            Vegetable: {html.escape(selected_vegetable)}
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            detail1, detail2, detail3 = st.columns(
                [1, 1, 1],
                gap="small"
            )

            with detail1:
                st.markdown(
                    detail_card(
                        "sell",
                        "Latest Observed Price",
                        f"Rs. {latest_price:,.2f} / kg"
                    ),
                    unsafe_allow_html=True
                )

            with detail2:
                st.markdown(
                    detail_card(
                        "event",
                        "Last Observation Date",
                        last_date.strftime("%d %b %Y")
                    ),
                    unsafe_allow_html=True
                )

            with detail3:
                st.markdown(
                    detail_card(
                        "event_available",
                        "Selected Forecast Date",
                        pd.Timestamp(selected_date).strftime("%d %b %Y")
                    ),
                    unsafe_allow_html=True
                )

            st.write("")

            st.markdown(
                f"""
                <div style="
                    background:#eef7ef;
                    border:1px solid #d9ebdc;
                    border-radius:9px;
                    padding:11px 13px;
                    display:flex;
                    align-items:center;
                    gap:9px;
                    color:#205a34;
                    font-size:13px;
                    font-weight:600;">
                    {material_icon(change_icon)}
                    <span style="color:#205a34 !important;">
                        {html.escape(change_text)} compared with the latest observed price
                    </span>
                </div>
                """,
                unsafe_allow_html=True
            )

            st.caption(
                "The selected date supplies calendar features. "
                "Historical price features use the latest available observations. "
                "This is an estimate, not a guaranteed market price."
            )

        except Exception as error:
            st.error(f"Prediction error: {error}")


# ==========================================================
# 10. HISTORICAL PRICE CHART
# ==========================================================

with right_column:

    with st.container(border=True):

        st.markdown("## Historical Price Trends")

        chart_data = df[
            df["Vegetable"] == selected_vegetable
        ].sort_values("Date")

        fig = px.line(
            chart_data,
            x="Date",
            y="Price_Clean_LKR",
            title=f"{selected_vegetable} - Historical Wholesale Prices",
            labels={
                "Date": "Date",
                "Price_Clean_LKR": "Price (LKR/kg)"
            },
            markers=True
        )

        fig.update_traces(
            line=dict(
                color="#198044",
                width=2.5
            ),
            marker=dict(
                color="#198044",
                size=6,
                line=dict(
                    color="#ffffff",
                    width=1
                )
            ),
            hovertemplate=(
                "Date: %{x|%d %b %Y}<br>"
                "Price: Rs. %{y:,.2f}/kg"
                "<extra></extra>"
            )
        )

        fig.update_layout(
            template="plotly_white",
            height=410,
            margin=dict(
                l=20,
                r=20,
                t=60,
                b=25
            ),
            title=dict(
                text=f"{selected_vegetable} - Historical Wholesale Prices",
                font=dict(
                    family="Outfit",
                    size=17,
                    color="#183d2a"
                )
            ),
            font=dict(
                family="DM Sans",
                color="#1e3528"
            ),
            hovermode="x unified",
            hoverlabel=dict(
                bgcolor="#ffffff",
                bordercolor="#198044",
                font=dict(
                    color="#183d2a",
                    family="DM Sans",
                    size=13
                )
            ),
            plot_bgcolor="#ffffff",
            paper_bgcolor="#ffffff",
            xaxis=dict(
                showgrid=True,
                gridcolor="#e4ede6",
                linecolor="#c9dcd0",
                title=dict(
                    text="Date",
                    font=dict(
                        size=13,
                        color="#1e3528",
                        family="DM Sans"
                    )
                ),
                tickfont=dict(
                    size=12,
                    color="#2e4a38",
                    family="DM Sans"
                )
            ),
            yaxis=dict(
                showgrid=True,
                gridcolor="#e4ede6",
                linecolor="#c9dcd0",
                title=dict(
                    text="Price (LKR/kg)",
                    font=dict(
                        size=13,
                        color="#1e3528",
                        family="DM Sans"
                    )
                ),
                tickfont=dict(
                    size=12,
                    color="#2e4a38",
                    family="DM Sans"
                )
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
            config={"displayModeBar": False}
        )


# ==========================================================
# 11. BOTTOM DASHBOARD
# ==========================================================

st.write("")

bottom_left, bottom_right = st.columns(
    [1, 1.18],
    gap="medium"
)


# ==========================================================
# 12. RECENT HISTORICAL PRICES
# ==========================================================

with bottom_left:

    with st.container(border=True):

        st.markdown("## Recent Historical Prices")

        st.caption(
            "Latest recorded wholesale prices across all vegetable categories."
        )

        recent_prices = (
            df.sort_values("Date", ascending=False)
            .head(20)
            [["Date", "Vegetable", "Price_Clean_LKR"]]
            .copy()
        )

        recent_prices["Date"] = (
            recent_prices["Date"].dt.strftime("%d %b %Y")
        )

        recent_prices = recent_prices.rename(
            columns={
                "Date": "Observation Date",
                "Vegetable": "Vegetable Name",
                "Price_Clean_LKR": "Price (LKR/kg)"
            }
        )

        recent_prices["Price (LKR/kg)"] = (
            recent_prices["Price (LKR/kg)"].round(2)
        )

        render_recent_table(recent_prices)


# ==========================================================
# 13. MODEL INFORMATION
# ==========================================================

with bottom_right:

    with st.container(border=True):

        st.markdown("## Model Information")

        st.caption(
            "AgriLanka uses CatBoost Regression with Ordered Boosting."
        )

        algorithm_column, performance_column = st.columns(
            [1, 1]
        )

        with algorithm_column:

            st.markdown(
                '<div class="info-heading">Algorithm Details</div>',
                unsafe_allow_html=True
            )

            model_details = [
                ("check_circle", "Model: CatBoost Regressor"),
                ("check_circle", "Boosting: Ordered Boosting"),
                ("check_circle", "Task: Regression"),
                ("check_circle", "Loss Function: RMSE"),
                ("check_circle", "Tree Depth: 5"),
                ("check_circle", "Learning Rate: 0.03"),
                ("check_circle", "L2 Regularization: 5")
            ]

            for icon, description in model_details:

                st.markdown(
                    f"""
                    <div class="model-line">
                        {material_icon(icon)}
                        <span style="color:#2f4f3b !important;">
                            {description}
                        </span>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        with performance_column:

            st.markdown(
                '<div class="info-heading">Test Set Performance</div>',
                unsafe_allow_html=True
            )

            st.metric(
                "R² Score",
                "90.55%"
            )

            st.metric(
                "Mean Absolute Error (MAE)",
                "Rs. 23.68 / kg"
            )

            st.metric(
                "Root Mean Squared Error (RMSE)",
                "Rs. 35.27 / kg"
            )


# ==========================================================
# 14. FOOTER
# ==========================================================

st.markdown("""
<div class="footer-plain">
    <strong>AgriLanka</strong> &nbsp;|&nbsp; Machine Learning Project &nbsp;•&nbsp; Sri Lankan Wholesale Vegetable Price Analysis and Prediction
</div>
""", unsafe_allow_html=True)
