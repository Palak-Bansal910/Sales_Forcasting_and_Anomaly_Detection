"""

Run with: streamlit run app.py
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Sales Intelligence Hub", page_icon="◆", layout="wide")

COLORS = {"navy": "#12355B", "orange": "#E97B3C", "cream": "#FFF8EE", "gold": "#F4B860", "teal": "#0E7C7B", "red": "#C0392B", "ink": "#1B2733", "slate": "#41505F"}
PLOTLY_LAYOUT = dict(
    template="plotly_white",
    paper_bgcolor="white",
    plot_bgcolor="white",
    font=dict(color="#1B2733", family="Arial, Helvetica, sans-serif", size=14),
    title_font=dict(color="#12355B", size=20, family="Arial, Helvetica, sans-serif"),
    legend=dict(font=dict(color="#1B2733", size=13), bgcolor="rgba(255,255,255,0.9)", bordercolor="#D8DEE4", borderwidth=1),
    hoverlabel=dict(bgcolor="#12355B", font_color="white", font_size=13, font_family="Arial, Helvetica, sans-serif", bordercolor="#12355B"),
    margin=dict(l=30, r=30, t=64, b=40),
)

st.markdown("""<style>
    html, body, .stApp { background: #FBF6EC; }
    .stApp { color: #1B2733; }
    [data-testid="stSidebar"] { background: linear-gradient(180deg, #0E2540 0%, #164066 100%); }
    [data-testid="stSidebar"] * { color: #F4F7FA !important; }
    [data-testid="stSidebar"] .stCaption, [data-testid="stSidebar"] small { color: #B9C7D6 !important; }
    .block-container { padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1560px; }
    h1, h2, h3 { color: #0E2540; letter-spacing: -.02em; font-weight: 800; }
    h2 { font-size: 1.5rem; margin-top: .3rem; }
    h3 { font-size: 1.18rem; }
    p, span, label, div { color: #1B2733; }
    .stMarkdown p { color: #1B2733; }

    /* Hero banner */
    .hero { background: linear-gradient(115deg, #0E2540, #1B4B78 60%, #E97B3C 160%); border-radius: 20px; padding: 28px 34px; color: white; margin-bottom: 22px; box-shadow: 0 14px 32px rgba(14,37,64,.22); }
    .hero h1 { color: #FFFFFF !important; margin: 0; font-size: 2rem; font-weight: 800; }
    .hero p { color: #EAF1F8 !important; margin: 6px 0 0 0; font-size: 1.02rem; font-weight: 500; }

    /* KPI / metric cards */
    .metric-card { background: #FFFFFF; border-radius: 16px; padding: 20px 22px; border: 1px solid #ECE4D4; border-left: 6px solid #E97B3C; box-shadow: 0 8px 20px rgba(20,30,45,.09); min-height: 120px; transition: transform .12s ease, box-shadow .12s ease; }
    .metric-card:hover { transform: translateY(-2px); box-shadow: 0 12px 26px rgba(20,30,45,.14); }
    .metric-label { color: #41505F; font-size: .84rem; font-weight: 800; text-transform: uppercase; letter-spacing: .06em; display:flex; align-items:center; gap:6px; }
    .metric-value { color: #0E2540; font-size: 1.85rem; font-weight: 800; margin-top: 10px; letter-spacing: -.01em; }
    .metric-icon-badge { display:inline-flex; align-items:center; justify-content:center; width:26px; height:26px; border-radius:8px; background:rgba(233,123,60,.14); font-size:1rem; }

    .section-note { color: #41505F; margin-top: -8px; margin-bottom: 16px; font-size: .95rem; }

    /* Data tables */
    div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border: 1px solid #ECE4D4; box-shadow: 0 6px 18px rgba(20,30,45,.07); }

    /* Info cards */
    .recommendation { background:#FFFFFF; border-radius:14px; padding:18px; border: 1px solid #ECE4D4; border-top:5px solid #F4B860; box-shadow:0 6px 16px rgba(20,30,45,.08); min-height:150px; color:#1B2733; }
    .insight-card { background:#FFFFFF; border-radius:14px; padding:16px 20px; border: 1px solid #ECE4D4; border-left:5px solid #0E7C7B; box-shadow:0 6px 16px rgba(20,30,45,.08); margin-bottom:14px; color:#1B2733; font-size:.98rem; line-height:1.5; }
    .interpretation-card { background:#FFFFFF; border-radius:14px; padding:20px 24px; border: 1px solid #ECE4D4; border-left:6px solid #0E2540; box-shadow:0 6px 16px rgba(20,30,45,.08); margin-bottom:12px; color:#1B2733; line-height:1.6; font-size:1rem; }
    .metric-icon { font-size:1.15rem; }
    .footer-note { text-align:center; color:#57606B; margin-top:32px; padding-top:16px; border-top:1px solid #E4DCC9; font-size:.9rem; }

    /* Buttons */
    .stButton > button, .stDownloadButton > button { background: linear-gradient(120deg, #E97B3C, #D9642A); color: #FFFFFF !important; border: none; border-radius: 10px; font-weight: 700; padding: .55rem 1.1rem; box-shadow: 0 6px 16px rgba(217,100,42,.28); }
    .stButton > button:hover, .stDownloadButton > button:hover { filter: brightness(1.06); box-shadow: 0 8px 20px rgba(217,100,42,.36); }
    .stButton > button p, .stDownloadButton > button p { color: #FFFFFF !important; }

    /* Filters / inputs */
    [data-testid="stWidgetLabel"] p { color: #0E2540 !important; font-weight: 700 !important; font-size: .92rem; }

    /* Sidebar navigation */
    [data-testid="stSidebar"] .stRadio > div { gap: 6px; margin-top: 4px; }
    [data-testid="stSidebar"] .stRadio label { padding: 11px 14px; border-radius: 11px; transition: background .15s ease, transform .1s ease; cursor: pointer; margin-bottom: 2px; }
    [data-testid="stSidebar"] .stRadio label:hover { background: rgba(255,255,255,.10); }
    [data-testid="stSidebar"] .stRadio label:has(input:checked) { background: linear-gradient(120deg, #E97B3C, #D9642A); box-shadow: 0 6px 16px rgba(0,0,0,.25); }
    [data-testid="stSidebar"] .stRadio label:has(input:checked) p { color: #0E2540 !important; font-weight: 800 !important; }
    [data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.18); }
</style>""", unsafe_allow_html=True)


def metric_card(label, value, icon=""):
    icon_html = f'<span class="metric-icon-badge">{icon}</span>' if icon else ""
    st.markdown(f'<div class="metric-card"><div class="metric-label">{icon_html}{label}</div><div class="metric-value">{value}</div></div>', unsafe_allow_html=True)


def download_csv_button(df, label, filename):
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), filename, "text/csv", use_container_width=True)


def apply_layout(fig, title):
    """Consistent, high-contrast Plotly styling: darker text, clearer gridlines, readable hover labels."""
    fig.update_layout(title=dict(text=f"<b>{title}</b>"), **PLOTLY_LAYOUT)
    fig.update_xaxes(showgrid=False, showline=True, linecolor="#B9C2CC", linewidth=1.4, tickfont=dict(color="#1B2733", size=12.5), title_font=dict(color="#0E2540", size=14))
    fig.update_yaxes(gridcolor="#D8DEE4", gridwidth=1, zeroline=False, tickfont=dict(color="#1B2733", size=12.5), title_font=dict(color="#0E2540", size=14))
    return fig


@st.cache_data(show_spinner=False)
def load_sales_data():
    path = Path(__file__).parent / "train.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "Postal Code" in df and df["Postal Code"].isna().any():
        df["Postal Code"] = df["Postal Code"].fillna(df["Postal Code"].mode().iloc[0])
    df["Order Date"] = pd.to_datetime(df["Order Date"], format="%d/%m/%Y", errors="coerce")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], format="%d/%m/%Y", errors="coerce")
    df["Year"] = df["Order Date"].dt.year
    df["Month"] = df["Order Date"].dt.month
    df["Month Name"] = df["Order Date"].dt.month_name()
    df["Quarter"] = df["Order Date"].dt.quarter
    df["Shipping Days"] = (df["Ship Date"] - df["Order Date"]).dt.days
    return df


@st.cache_data(show_spinner=False)
def load_games_data():
    path = Path(__file__).parent / "vgsales.csv"
    if not path.exists():
        return None
    vg = pd.read_csv(path).dropna().copy()
    features = vg[["NA_Sales", "EU_Sales", "JP_Sales", "Other_Sales", "Global_Sales"]]
    # Notebook methodology: IsolationForest(contamination=0.02, random_state=42).
    vg["Anomaly"] = IsolationForest(contamination=0.02, random_state=42).fit_predict(features)
    return vg


@st.cache_data(show_spinner=False)
def demand_segments(df):
    monthly = df.groupby([pd.Grouper(key="Order Date", freq="ME"), "Sub-Category"])["Sales"].sum().reset_index()
    rows = []
    for subcat in monthly["Sub-Category"].unique():
        temp = monthly[monthly["Sub-Category"] == subcat].sort_values("Order Date")
        first = temp["Sales"].iloc[0]
        rows.append({"Sub-category": subcat, "Total Sales": temp["Sales"].sum(), "Growth": (temp["Sales"].iloc[-1] - first) / first if first else 0,
                     "Volatility": temp["Sales"].std(), "Average Order Value": temp["Sales"].mean()})
    result = pd.DataFrame(rows).fillna(0)
    scaled = StandardScaler().fit_transform(result[["Total Sales", "Growth", "Volatility", "Average Order Value"]])
    result["Cluster"] = KMeans(n_clusters=4, random_state=42, n_init=10).fit_predict(scaled)
    pca = PCA(n_components=2).fit_transform(scaled)
    result["PCA1"], result["PCA2"] = pca[:, 0], pca[:, 1]
    labels = {0: "High Volume Stable Demand", 1: "Growing Demand", 2: "Low Volume High Volatility", 3: "Declining Demand"}
    result["Demand Segment"] = result["Cluster"].map(labels)
    return result


def monthly_series(df):
    return df.groupby(pd.Grouper(key="Order Date", freq="ME"))["Sales"].sum().reset_index().rename(columns={"Order Date": "Date"})


def mape(actual, predicted):
    actual, predicted = np.asarray(actual), np.asarray(predicted)
    mask = actual != 0
    return np.mean(np.abs((actual[mask] - predicted[mask]) / actual[mask])) * 100 if mask.any() else 0


def sales_insights(df):
    """Auto-generated business insights for the Sales Overview page."""
    top_region = df.groupby("Region")["Sales"].sum().idxmax()
    top_category = df.groupby("Category")["Sales"].sum().idxmax()
    top_product = df.groupby("Product Name")["Sales"].sum().idxmax()
    avg_ship = df["Shipping Days"].mean()
    pace = "fast" if avg_ship <= 3 else "moderate" if avg_ship <= 5 else "slow"
    return [
        ("🌍", f"<b>{top_region}</b> is the highest performing region by total sales."),
        ("🏷️", f"<b>{top_category}</b> is the highest selling category in the current selection."),
        ("⭐", f"<b>{top_product}</b> is the best-selling product for the applied filters."),
        ("🚚", f"Average shipping takes <b>{avg_ship:.1f} days</b>, a {pace} turnaround for this business."),
    ]


def forecast_interpretation(history, projection):
    """Business-facing interpretation of a forecast run: direction of change and an inventory recommendation."""
    last_actual = history["Sales"].iloc[-1]
    forecast_avg = projection["Forecast Sales"].mean()
    change = (forecast_avg - last_actual) / last_actual * 100 if last_actual else 0
    if change > 3:
        trend = f"📈 Sales are expected to <b>increase by roughly {change:.1f}%</b> over the forecast horizon."
        rec = "Increase inventory levels and coordinate with suppliers to prepare for the anticipated growth in demand."
    elif change < -3:
        trend = f"📉 Sales are expected to <b>decline by roughly {abs(change):.1f}%</b> over the forecast horizon."
        rec = "Scale back procurement and consider promotional pricing to manage the anticipated slowdown."
    else:
        trend = "➖ Sales are expected to <b>remain relatively stable</b> over the forecast horizon."
        rec = "Maintain current inventory levels and continue monitoring demand signals for early shifts."
    return trend, rec


def anomaly_interpretation(anomalies):
    """Explains why anomalies occur, highlighting blockbuster products where relevant."""
    if anomalies.empty:
        return "No anomalies were detected for the current filter selection."
    blockbusters = anomalies.nlargest(min(3, len(anomalies)), "Global Sales")["Game Name"].tolist()
    names = ", ".join(f"<b>{n}</b>" for n in blockbusters)
    return (
        "The Isolation Forest model flags titles whose combined regional sales pattern deviates sharply from the "
        f"rest of the catalogue. Most flagged anomalies are blockbuster products with unusually high global sales, "
        f"such as {names}. These outliers typically reflect breakout hits or major regional launches rather than data errors."
    )


def cluster_interpretation(segments):
    """Narrative summary of the demand-segmentation clusters."""
    counts = segments["Demand Segment"].value_counts()
    dominant = counts.idxmax()
    growing = segments.loc[segments["Demand Segment"] == "Growing Demand", "Sub-category"].tolist()
    declining = segments.loc[segments["Demand Segment"] == "Declining Demand", "Sub-category"].tolist()
    text = f"Most sub-categories fall into the <b>{dominant}</b> segment ({counts[dominant]} of {len(segments)}). "
    if growing:
        text += f"Sub-categories showing growth momentum include <b>{', '.join(growing[:5])}</b>, which may warrant expanded inventory investment. "
    if declining:
        text += f"Sub-categories in decline include <b>{', '.join(declining[:5])}</b>, suggesting reduced inventory and clearance promotions."
    return text


def forecast_data(data, model_name, horizon):
    """Notebook model settings, adapted only to allow a selectable horizon."""
    series = monthly_series(data)
    if len(series) < 18:
        raise ValueError("Not enough monthly data for forecasting.")
    test_n = min(3, max(1, len(series) // 5))
    train, test = series.iloc[:-test_n].copy(), series.iloc[-test_n:].copy()
    future_dates = pd.date_range(series["Date"].max() + pd.offsets.MonthEnd(1), periods=horizon, freq="ME")
    if model_name == "SARIMA":
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        model = SARIMAX(train.set_index("Date")["Sales"], order=(1, 1, 1), seasonal_order=(1, 1, 1, 12), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        evaluation = model.get_forecast(steps=test_n).predicted_mean.values
        final = SARIMAX(series.set_index("Date")["Sales"], order=(1, 1, 1), seasonal_order=(1, 1, 1, 12), enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
        prediction = final.get_forecast(steps=horizon).predicted_mean.values
    elif model_name == "Prophet":
        from prophet import Prophet
        train_p = train.rename(columns={"Date": "ds", "Sales": "y"})
        model = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False).fit(train_p)
        evaluation = model.predict(model.make_future_dataframe(periods=test_n, freq="ME"))["yhat"].tail(test_n).values
        all_p = series.rename(columns={"Date": "ds", "Sales": "y"})
        final = Prophet(yearly_seasonality=True, weekly_seasonality=False, daily_seasonality=False).fit(all_p)
        prediction = final.predict(final.make_future_dataframe(periods=horizon, freq="ME"))["yhat"].tail(horizon).values
    else:
        from xgboost import XGBRegressor
        def features(frame):
            x = pd.DataFrame({"Year": frame["Date"].dt.year, "Month": frame["Date"].dt.month, "Quarter": frame["Date"].dt.quarter})
            return x
        model = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
        model.fit(features(train), train["Sales"])
        evaluation = model.predict(features(test))
        final = XGBRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
        final.fit(features(series), series["Sales"])
        prediction = final.predict(features(pd.DataFrame({"Date": future_dates})))
    metrics = {"MAE": mean_absolute_error(test["Sales"], evaluation), "RMSE": np.sqrt(mean_squared_error(test["Sales"], evaluation)), "MAPE": mape(test["Sales"], evaluation)}
    return series, pd.DataFrame({"Forecast Month": future_dates, "Forecast Sales": prediction}), metrics


sales_df, games_df = load_sales_data(), load_games_data()
with st.sidebar:
    st.markdown("## ◆ Sales Intelligence")
    st.caption("Business analytics & demand planning")
    page = st.radio("Navigate", ["Sales Overview", "Forecast Explorer", "Anomaly Detection", "Product Demand Segmentation", "About"], label_visibility="collapsed")
    st.markdown("---")
    st.caption("Superstore & video game market intelligence")

if page in {"Sales Overview", "Forecast Explorer", "Product Demand Segmentation"} and sales_df is None:
    st.error("Missing `train.csv`. Place the Superstore dataset beside app.py and reload.")
    st.stop()
if page == "Anomaly Detection" and games_df is None:
    st.error("Missing `vgsales.csv`. Place the video-game dataset beside app.py and reload.")
    st.stop()

if page == "Sales Overview":
    st.markdown('<div class="hero"><h1>Sales Overview</h1><p>Performance intelligence across the Superstore portfolio</p></div>', unsafe_allow_html=True)
    f1, f2, f3, f4 = st.columns(4)
    years = sorted(sales_df["Year"].dropna().astype(int).unique())
    year = f1.multiselect("Year", years, default=years)
    region = f2.multiselect("Region", sorted(sales_df["Region"].unique()), default=sorted(sales_df["Region"].unique()))
    category = f3.multiselect("Category", sorted(sales_df["Category"].unique()), default=sorted(sales_df["Category"].unique()))
    segment = f4.multiselect("Segment", sorted(sales_df["Segment"].unique()), default=sorted(sales_df["Segment"].unique()))
    filtered = sales_df[sales_df["Year"].isin(year) & sales_df["Region"].isin(region) & sales_df["Category"].isin(category) & sales_df["Segment"].isin(segment)]
    if filtered.empty:
        st.warning("No records match the selected filters."); st.stop()
    kpis = st.columns(5)
    top_category = filtered.groupby("Category")["Sales"].sum().idxmax()
    kpi_data = [
        ("💰", "Total Sales", f"${filtered.Sales.sum():,.0f}"),
        ("📊", "Average Sales", f"${filtered.Sales.mean():,.2f}"),
        ("🧾", "Total Orders", f"{filtered['Order ID'].nunique():,}"),
        ("🚚", "Avg. Shipping Days", f"{filtered['Shipping Days'].mean():.1f} days"),
        ("🏆", "Highest Selling Category", top_category),
    ]
    for col, (icon, label, value) in zip(kpis, kpi_data):
        with col: metric_card(label, value, icon)
    yearly = filtered.groupby("Year", as_index=False)["Sales"].sum()
    monthly = filtered.groupby(pd.Grouper(key="Order Date", freq="ME"))["Sales"].sum().reset_index()
    c1, c2 = st.columns(2)
    with c1: st.plotly_chart(apply_layout(px.bar(yearly, x="Year", y="Sales", color_discrete_sequence=[COLORS["orange"]]), "Yearly Sales"), use_container_width=True)
    with c2: st.plotly_chart(apply_layout(px.line(monthly, x="Order Date", y="Sales", markers=True, color_discrete_sequence=[COLORS["navy"]]), "Monthly Sales Trend"), use_container_width=True)
    region_sales = filtered.groupby("Region", as_index=False)["Sales"].sum().sort_values("Sales")
    cat_sales = filtered.groupby("Category", as_index=False)["Sales"].sum().sort_values("Sales")
    c1, c2 = st.columns(2)
    with c1: st.plotly_chart(apply_layout(px.bar(region_sales, x="Sales", y="Region", orientation="h", color="Sales", color_continuous_scale="Oranges"), "Sales by Region"), use_container_width=True)
    with c2: st.plotly_chart(apply_layout(px.bar(cat_sales, x="Category", y="Sales", color="Category", color_discrete_sequence=[COLORS["navy"], COLORS["orange"], COLORS["gold"]]), "Sales by Category"), use_container_width=True)
    sub = filtered.groupby("Sub-Category", as_index=False)["Sales"].sum().sort_values("Sales")
    products = filtered.groupby("Product Name", as_index=False)["Sales"].sum().nlargest(10, "Sales").sort_values("Sales")
    c1, c2 = st.columns(2)
    with c1: st.plotly_chart(apply_layout(px.bar(sub, x="Sales", y="Sub-Category", orientation="h", color_discrete_sequence=[COLORS["teal"]]), "Sales by Sub-category"), use_container_width=True)
    with c2: st.plotly_chart(apply_layout(px.bar(products, x="Sales", y="Product Name", orientation="h", color_discrete_sequence=[COLORS["orange"]]), "Top 10 Products"), use_container_width=True)
    st.plotly_chart(apply_layout(px.histogram(filtered, x="Shipping Days", nbins=12, color_discrete_sequence=[COLORS["navy"]]), "Shipping Days Distribution"), use_container_width=True)

    st.subheader("Business Insights")
    insight_cols = st.columns(2)
    for i, (icon, text) in enumerate(sales_insights(filtered)):
        with insight_cols[i % 2]:
            st.markdown(f'<div class="insight-card">{icon} &nbsp; {text}</div>', unsafe_allow_html=True)

    st.subheader("Export")
    download_csv_button(filtered, "⬇ Download Filtered Sales Dataset (CSV)", "filtered_sales_data.csv")

elif page == "Forecast Explorer":
    st.markdown('<div class="hero"><h1>Forecast Explorer</h1><p>Compare forecasting scenarios using the notebook’s validated model configurations</p></div>', unsafe_allow_html=True)
    a, b, c, d = st.columns(4)
    model_name = a.selectbox("Forecast Model", ["XGBoost", "SARIMA", "Prophet"])
    cat = b.selectbox("Category", ["All Categories"] + sorted(sales_df["Category"].unique()))
    reg = c.selectbox("Region", ["All Regions"] + sorted(sales_df["Region"].unique()))
    horizon = d.select_slider("Forecast Horizon", options=[1, 2, 3], value=3, format_func=lambda x: f"{x} Month" if x == 1 else f"{x} Months")
    scoped = sales_df.copy()
    if cat != "All Categories": scoped = scoped[scoped["Category"] == cat]
    if reg != "All Regions": scoped = scoped[scoped["Region"] == reg]
    with st.spinner(f"Training {model_name} with the selected data..."):
        try: history, projection, metrics = forecast_data(scoped, model_name, horizon)
        except ImportError: st.error(f"{model_name} is not installed in this environment. Install its package and restart Streamlit."); st.stop()
        except Exception as exc: st.error(f"Forecast could not be generated: {exc}"); st.stop()
    st.info("★ **XGBoost is the best-performing model** in the notebook evaluation, with the lowest MAE, RMSE, and MAPE.")
    chart = go.Figure()
    chart.add_trace(go.Scatter(x=history["Date"], y=history["Sales"], mode="lines", name="Historical sales", line=dict(color=COLORS["navy"], width=3)))
    chart.add_trace(go.Scatter(x=projection["Forecast Month"], y=projection["Forecast Sales"], mode="lines+markers", name=f"{model_name} forecast", line=dict(color=COLORS["orange"], width=3, dash="dash")))
    st.plotly_chart(apply_layout(chart, f"{model_name} Sales Forecast"), use_container_width=True)
    m1, m2, m3 = st.columns(3)
    for col, label in zip([m1, m2, m3], ["MAE", "RMSE", "MAPE"]):
        with col: metric_card(label, f"{metrics[label]:,.2f}" + ("%" if label == "MAPE" else ""))
    st.subheader("Forecast Output")
    shown = projection.copy(); shown["Forecast Month"] = shown["Forecast Month"].dt.strftime("%b %Y"); shown["Forecast Sales"] = shown["Forecast Sales"].map(lambda x: f"${x:,.2f}")
    st.dataframe(shown, use_container_width=True, hide_index=True)
    download_csv_button(projection, "⬇ Download Forecast (CSV)", f"{model_name.lower()}_forecast.csv")

    st.subheader("Business Interpretation")
    trend, rec = forecast_interpretation(history, projection)
    st.markdown(f'<div class="interpretation-card">{trend}<br><br><b>Inventory recommendation:</b> {rec}</div>', unsafe_allow_html=True)

elif page == "Anomaly Detection":
    st.markdown('<div class="hero"><h1>Anomaly Detection</h1><p>Isolation Forest identifies unusual video-game sales patterns</p></div>', unsafe_allow_html=True)
    a, b, c = st.columns(3)
    pub = a.multiselect("Publisher", sorted(games_df["Publisher"].unique()))
    genre = b.multiselect("Genre", sorted(games_df["Genre"].unique()))
    platform = c.multiselect("Platform", sorted(games_df["Platform"].unique()))
    vg = games_df.copy()
    if pub: vg = vg[vg["Publisher"].isin(pub)]
    if genre: vg = vg[vg["Genre"].isin(genre)]
    if platform: vg = vg[vg["Platform"].isin(platform)]
    if vg.empty:
        st.warning("No records match the selected filters."); st.stop()
    vg["Status"] = np.where(vg["Anomaly"] == -1, "Anomaly", "Normal")
    fig = px.scatter(vg, x="Global_Sales", y="NA_Sales", color="Status", hover_data=["Name", "Platform", "Genre", "Publisher"], color_discrete_map={"Anomaly": COLORS["red"], "Normal": COLORS["teal"]}, opacity=.72)
    st.plotly_chart(apply_layout(fig, "Global vs North America Sales — Anomaly Map"), use_container_width=True)
    anomalies = vg[vg["Anomaly"] == -1][["Name", "Platform", "Genre", "Publisher", "Global_Sales"]].rename(columns={"Name": "Game Name", "Global_Sales": "Global Sales"}).sort_values("Global Sales", ascending=False)
    st.subheader(f"Detected Anomalies ({len(anomalies):,})")
    st.dataframe(anomalies, use_container_width=True, hide_index=True, column_config={"Global Sales": st.column_config.NumberColumn(format="%.2f M")})
    download_csv_button(anomalies, "⬇ Download Anomaly Report (CSV)", "anomaly_report.csv")

    st.subheader("Business Interpretation")
    st.markdown(f'<div class="interpretation-card">{anomaly_interpretation(anomalies)}</div>', unsafe_allow_html=True)

elif page == "Product Demand Segmentation":
    st.markdown('<div class="hero"><h1>Product Demand Segmentation</h1><p>KMeans demand clusters to guide inventory decisions</p></div>', unsafe_allow_html=True)
    with st.spinner("Building demand segments from monthly product sales..."): segments = demand_segments(sales_df)
    fig = px.scatter(segments, x="PCA1", y="PCA2", color="Demand Segment", text="Sub-category", size="Total Sales", size_max=55, color_discrete_sequence=[COLORS["navy"], COLORS["orange"], COLORS["teal"], COLORS["red"]])
    fig.update_traces(textposition="top center")
    st.plotly_chart(apply_layout(fig, "PCA Cluster Plot"), use_container_width=True)
    summary = segments.groupby("Demand Segment", as_index=False).agg(**{"Sub-categories": ("Sub-category", "count"), "Average Sales": ("Total Sales", "mean"), "Average Growth": ("Growth", "mean")})
    st.subheader("Cluster Summary")
    st.dataframe(summary, use_container_width=True, hide_index=True, column_config={"Average Sales": st.column_config.NumberColumn(format="$%.0f"), "Average Growth": st.column_config.NumberColumn(format="%.1%")})
    st.subheader("Demand Segment Detail")
    st.dataframe(segments[["Sub-category", "Demand Segment", "Growth", "Volatility", "Average Order Value", "Total Sales"]].sort_values("Demand Segment"), use_container_width=True, hide_index=True, column_config={"Growth": st.column_config.NumberColumn(format="%.1%"), "Volatility": st.column_config.NumberColumn(format="$%.2f"), "Average Order Value": st.column_config.NumberColumn(format="$%.2f"), "Total Sales": st.column_config.NumberColumn(format="$%.2f")})
    st.subheader("Stocking Recommendations")
    recommendations = {"High Volume Stable Demand": "Maintain high inventory levels and ensure continuous stock availability.", "Growing Demand": "Gradually increase inventory and closely monitor future demand trends.", "Low Volume High Volatility": "Keep limited inventory and replenish based on actual demand.", "Declining Demand": "Reduce inventory levels and use promotional strategies to clear stock."}
    cols = st.columns(4)
    for col, (name, rec) in zip(cols, recommendations.items()):
        with col: st.markdown(f'<div class="recommendation"><b>{name}</b><br><br><span style="color:#657484">{rec}</span></div>', unsafe_allow_html=True)

    download_csv_button(segments, "⬇ Download Cluster Report (CSV)", "demand_segmentation_report.csv")

    st.subheader("Business Interpretation")
    st.markdown(f'<div class="interpretation-card">{cluster_interpretation(segments)}</div>', unsafe_allow_html=True)

else:
    st.markdown('<div class="hero"><h1>About the Project</h1><p>A decision-support dashboard for commercial and supply-chain teams</p></div>', unsafe_allow_html=True)
    st.header("Project Objective")
    st.write("Transform historical Superstore transactions and video-game sales into clear business insight: performance monitoring, demand forecasting, anomaly discovery, and inventory segmentation.")

    st.header("Business Problem")
    st.write("Retail and e-commerce teams struggle to convert raw transactional data into timely, actionable decisions. This dashboard consolidates sales performance, demand forecasts, unusual selling patterns, and product-level segmentation into a single decision-support tool for merchandising, supply-chain, and commercial planning teams.")

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Datasets Used")
        st.write("• Superstore Sales dataset\n\n• Video Game Sales dataset")
        st.subheader("Forecasting Models")
        st.write("• SARIMA\n\n• Prophet\n\n• XGBoost")
    with c2:
        st.subheader("Machine Learning Algorithms")
        st.write("• Isolation Forest anomaly detection\n\n• KMeans clustering\n\n• PCA visualisation")
        st.subheader("Technology Stack")
        st.write("Python · Pandas · NumPy · Scikit-learn · Statsmodels · Prophet · XGBoost · Streamlit · Plotly")

    st.header("Business Applications")
    st.write("• Monitoring regional and category-level sales performance in real time\n\n• Forecast-driven inventory and procurement planning\n\n• Early detection of unusual sales spikes or data-quality issues\n\n• Segmenting products by demand behaviour to guide stocking strategy")

    st.header("Future Improvements")
    st.write("• Automated model retraining on a scheduled cadence\n\n• Additional forecasting models and ensemble blending\n\n• Deeper drill-down by store, channel, and customer segment\n\n• Alerting when live data breaches forecast or anomaly thresholds")

    st.markdown('<div class="footer-note">Developed as part of Week 3 &amp; Week 4 Internship Project</div>', unsafe_allow_html=True)