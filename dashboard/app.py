import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import textwrap
from datetime import timedelta

# Apply the same premium dark palette to Streamlit's canvas-rendered data tables.
try:
    st.config.set_option("theme.base", "dark")
    st.config.set_option("theme.backgroundColor", "#071126")
    st.config.set_option("theme.secondaryBackgroundColor", "#101E3B")
    st.config.set_option("theme.textColor", "#F4F7FF")
    st.config.set_option("theme.primaryColor", "#087BFF")
except Exception:
    # CSS fallbacks still apply if the installed Streamlit version does not expose these options.
    pass


# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="Energy Consumption Forecasting",
    page_icon="âš¡",
    layout="wide",
    initial_sidebar_state="auto",
)


# ============================================================
# PROJECT PATHS
# ============================================================
BASE_DIR = Path(__file__).resolve().parent.parent
DASHBOARD_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
STYLES_FILE = DASHBOARD_DIR / "styles.css"

HOURLY_FILE = PROCESSED_DIR / "hourly_consumption.csv"
MODEL_RESULTS_FILE = PROCESSED_DIR / "model_results.csv"
PREDICTIONS_FILE = PROCESSED_DIR / "model_predictions.csv"
RF_IMPORTANCE_FILE = PROCESSED_DIR / "random_forest_feature_importance.csv"
GB_IMPORTANCE_FILE = PROCESSED_DIR / "gradient_boosting_feature_importance.csv"

PAGES = [
    "Overview",
    "Consumption Analysis",
    "Model Performance",
    "Feature Importance",
    "Prediction Analysis",
]

PAGE_HEADERS = {
    "Consumption Analysis": "Consumption Analysis",
    "Model Performance": "Model Performance Comparison",
    "Feature Importance": "Feature Importance Analysis",
    "Prediction Analysis": "Prediction Analysis",
}

COLORS = {
    "bg": "#071126",
    "sidebar": "#0B1635",
    "card": "#101E3B",
    "blue": "#087BFF",
    "cyan": "#00D9F5",
    "purple": "#A020F0",
    "teal": "#00D6A0",
    "orange": "#FF9D24",
    "text": "#F4F7FF",
    "muted": "#9BAAC5",
}

PLOTLY_CONFIG = {
    "displayModeBar": "hover",
    "displaylogo": False,
    "scrollZoom": True,
    "responsive": True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
}

PLOTLY_FONT = "Inter, Segoe UI, system-ui, sans-serif"


# ============================================================
# THEME
# ============================================================
def load_styles():
    if STYLES_FILE.exists():
        st.markdown(
            f"<style>{STYLES_FILE.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )


load_styles()


# ============================================================
# HELPER FUNCTIONS
# ============================================================
def format_number(value, decimals=2):
    if value is None or pd.isna(value):
        return "N/A"
    return f"{value:,.{decimals}f}"


def get_column_name(df, possible_names):
    """Find a column using case-insensitive matching."""
    if df is None or df.empty:
        return None

    column_map = {str(column).strip().lower(): column for column in df.columns}
    for name in possible_names:
        if name.strip().lower() in column_map:
            return column_map[name.strip().lower()]
    return None


def load_csv_file(file_path):
    if not file_path.exists():
        return pd.DataFrame()

    try:
        return pd.read_csv(file_path)
    except Exception:
        return pd.DataFrame()


def convert_datetime_column(df, column="datetime"):
    if df.empty or column not in df.columns:
        return df

    df = df.copy()
    df[column] = pd.to_datetime(df[column], errors="coerce")
    df = df.dropna(subset=[column])
    df = df.sort_values(column)
    return df


@st.cache_data(show_spinner=False)
def load_data():
    hourly_data = load_csv_file(HOURLY_FILE)
    model_results = load_csv_file(MODEL_RESULTS_FILE)
    predictions = load_csv_file(PREDICTIONS_FILE)
    rf_importance = load_csv_file(RF_IMPORTANCE_FILE)
    gb_importance = load_csv_file(GB_IMPORTANCE_FILE)

    hourly_data = convert_datetime_column(hourly_data, "datetime")
    predictions = convert_datetime_column(predictions, "datetime")

    return hourly_data, model_results, predictions, rf_importance, gb_importance


def filter_data_by_range(df, date_range, min_date, max_date):
    """Apply the native Streamlit date range with an inclusive final day."""
    if isinstance(date_range, (tuple, list)):
        if len(date_range) == 2:
            start_date = pd.Timestamp(date_range[0])
            end_date_exclusive = pd.Timestamp(date_range[1]) + timedelta(days=1)
        elif len(date_range) == 1:
            start_date = pd.Timestamp(date_range[0])
            end_date_exclusive = start_date + timedelta(days=1)
        else:
            start_date = pd.Timestamp(min_date)
            end_date_exclusive = pd.Timestamp(max_date) + timedelta(days=1)
    elif date_range is None:
        start_date = pd.Timestamp(min_date)
        end_date_exclusive = pd.Timestamp(max_date) + timedelta(days=1)
    else:
        start_date = pd.Timestamp(date_range)
        end_date_exclusive = start_date + timedelta(days=1)

    filtered = df[
        (df["datetime"] >= start_date) & (df["datetime"] < end_date_exclusive)
    ].copy()
    return filtered, start_date, end_date_exclusive


def tick_format_for_range(start_date, end_date_exclusive):
    span_days = max((end_date_exclusive - start_date).days, 1)
    if span_days > 400:
        return "%b %Y"
    if span_days > 40:
        return "%d %b"
    return "%d %b %H:%M"


# ============================================================
# HTML / SVG BUILDERS
# ============================================================
BRAND_HTML = """
<div class="sidebar-brand">
    <div class="brand-mark">
        <svg viewBox="0 0 24 24" aria-hidden="true">
            <defs>
                <linearGradient id="brandBoltGradient" x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0%" stop-color="#FFE08A"/>
                    <stop offset="55%" stop-color="#FF9D24"/>
                    <stop offset="100%" stop-color="#FFC44D"/>
                </linearGradient>
            </defs>
            <path d="M13.2 2 4.6 13.4h5.2L8.6 22l8.8-12.1h-5.3L13.2 2Z"
                  fill="url(#brandBoltGradient)"/>
        </svg>
    </div>
    <div class="brand-title">Energy<br>Intelligence</div>
</div>
<div class="brand-subtitle">Electricity Consumption<br>Forecasting</div>
<div class="brand-rule"></div>
"""

SIDEBAR_ART_HTML = """
<div class="sidebar-art" aria-hidden="true">
    <svg class="sidebar-house" viewBox="0 0 200 130" fill="none">
        <defs>
            <linearGradient id="houseLineGradient" x1="0" y1="0" x2="1" y2="1">
                <stop offset="0%" stop-color="#00D9F5" stop-opacity="0.75"/>
                <stop offset="100%" stop-color="#A020F0" stop-opacity="0.55"/>
            </linearGradient>
        </defs>
        <circle cx="100" cy="88" r="48" stroke="rgba(0,217,245,0.10)" stroke-dasharray="3 7"/>
        <path d="M38 68 100 22l62 46" stroke="url(#houseLineGradient)" stroke-width="2"
              stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M50 62v50h100V62" stroke="url(#houseLineGradient)" stroke-width="2"
              stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M86 112V84h28v28" stroke="url(#houseLineGradient)" stroke-width="2"
              stroke-linecap="round" stroke-linejoin="round"/>
        <path d="M98 50 88 70h10l-4 16 16-22h-10l4-14Z" fill="#FFD166"/>
    </svg>
    <svg class="sidebar-waves" viewBox="0 0 300 120" preserveAspectRatio="none">
        <defs>
            <linearGradient id="sidebarWaveA" x1="0" y1="0" x2="1" y2="0">
                <stop offset="0%" stop-color="#A020F0" stop-opacity="0.42"/>
                <stop offset="100%" stop-color="#087BFF" stop-opacity="0.30"/>
            </linearGradient>
            <linearGradient id="sidebarWaveB" x1="0" y1="0" x2="1" y2="0">
                <stop offset="0%" stop-color="#00D9F5" stop-opacity="0.24"/>
                <stop offset="100%" stop-color="#A020F0" stop-opacity="0.22"/>
            </linearGradient>
        </defs>
        <path d="M0 64 C 44 34, 84 88, 134 62 S 228 28, 300 60 V120 H0 Z"
              fill="url(#sidebarWaveA)"/>
        <path d="M0 88 C 54 58, 104 110, 164 82 S 254 52, 300 88 V120 H0 Z"
              fill="url(#sidebarWaveB)"/>
    </svg>
</div>
"""

HERO_HTML = """
<div class="overview-hero">
    <div class="hero-icon">
        <svg viewBox="0 0 24 24" aria-hidden="true">
            <defs>
                <linearGradient id="heroBoltGradient" x1="0" y1="0" x2="1" y2="1">
                    <stop offset="0%" stop-color="#FFE08A"/>
                    <stop offset="50%" stop-color="#FF9D24"/>
                    <stop offset="100%" stop-color="#FFD166"/>
                </linearGradient>
            </defs>
            <path d="M13.2 2 4.6 13.4h5.2L8.6 22l8.8-12.1h-5.3L13.2 2Z"
                  fill="url(#heroBoltGradient)"/>
        </svg>
    </div>
    <div class="hero-copy">
        <h1>Energy Consumption <span class="accent">Forecasting Dashboard</span></h1>
        <p>AI-powered analysis and machine-learning forecasting of household electricity consumption.</p>
    </div>
</div>
<div class="hero-rule"></div>
"""

ICON_TOTAL = """
<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"
     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path d="M13 2 4.5 13.5H10l-1 8.5 9-12h-5.5L13 2Z"/>
</svg>
"""

ICON_AVERAGE = """
<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"
     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <circle cx="12" cy="12" r="8.5"/>
    <path d="M12 12 16 8"/>
    <path d="M12 3.5v1.8M20.5 12h-1.8M12 20.5v-1.8M3.5 12h1.8"/>
</svg>
"""

ICON_MAXIMUM = """
<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"
     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path d="M4 20V11"/>
    <path d="M10 20V4"/>
    <path d="M16 20v-6"/>
    <path d="M22 20H2"/>
</svg>
"""

ICON_POINTS = """
<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"
     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <ellipse cx="12" cy="5" rx="8" ry="3"/>
    <path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/>
    <path d="M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/>
</svg>
"""

ICON_TREND = """
<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"
     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path d="M3 3v18h18"/>
    <path d="m7 14 4-4 3 3 5-6"/>
</svg>
"""

ICON_CALENDAR = """
<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"
     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <rect x="3" y="4" width="18" height="18" rx="2"/>
    <path d="M16 2v4M8 2v4M3 10h18"/>
</svg>
"""

ICON_CLOCK = """
<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"
     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <circle cx="12" cy="12" r="9"/>
    <path d="M12 7v5l3 2"/>
</svg>
"""

ICON_MODEL = """
<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"
     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <rect x="7" y="7" width="10" height="10" rx="2"/>
    <path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>
</svg>
"""

ICON_IMPORTANCE = """
<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"
     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/><circle cx="18" cy="19" r="3"/>
    <line x1="8.59" y1="13.51" x2="15.42" y2="17.49"/><line x1="15.41" y1="6.51" x2="8.59" y2="10.49"/>
</svg>
"""

ICON_PREDICTION = """
<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"
     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <circle cx="12" cy="12" r="9"/>
    <path d="m12 7 3 5-3 5-3-5 3-5Z"/>
</svg>
"""

ICON_DISTRIBUTION = """
<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"
     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <path d="M3 3v18h18"/>
    <path d="M7 17v-3M11 17V9M15 17v-6M19 17v-4"/>
</svg>
"""

ICON_WEEK = """
<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"
     stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
    <rect x="3" y="4" width="18" height="18" rx="2"/>
    <path d="M16 2v4M8 2v4M3 10h18M8 14h.01M12 14h.01M16 14h.01M8 18h.01M12 18h.01"/>
</svg>
"""

FOOTER_HTML = """
<div class="dash-footer">
    <div class="footer-item">
        <span class="footer-icon">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"
                 stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <ellipse cx="12" cy="5" rx="8" ry="3"/>
                <path d="M4 5v6c0 1.7 3.6 3 8 3s8-1.3 8-3V5"/>
                <path d="M4 11v6c0 1.7 3.6 3 8 3s8-1.3 8-3v-6"/>
            </svg>
        </span>
        <span><strong>Dataset:</strong> Household Electricity Consumption</span>
    </div>
    <div class="footer-divider"></div>
    <div class="footer-item">
        <span class="footer-icon">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8"
                 stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <rect x="7" y="7" width="10" height="10" rx="2"/>
                <path d="M9 2v3M15 2v3M9 19v3M15 19v3M2 9h3M2 15h3M19 9h3M19 15h3"/>
            </svg>
        </span>
        <span><strong>Models:</strong> Linear Regression, Random Forest, Gradient Boosting</span>
    </div>
    <div class="footer-divider"></div>
    <div class="footer-item">
        <span class="footer-icon">
            <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.9"
                 stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
                <path d="m8 7-5 5 5 5M16 7l5 5-5 5M14 4l-4 16"/>
            </svg>
        </span>
        <span><strong>Frameworks:</strong> Python, Pandas, Scikit-learn, Plotly, Streamlit</span>
    </div>
</div>
"""


def build_sparkline(values, color, uid):
    """Build a small data-driven SVG sparkline (no hardcoded chart values)."""
    cleaned = pd.Series(values).dropna().astype(float).tolist()
    if not cleaned:
        cleaned = [0.0, 0.0]
    if len(cleaned) == 1:
        cleaned = [cleaned[0], cleaned[0]]

    if len(cleaned) > 48:
        indices = np.linspace(0, len(cleaned) - 1, 48).astype(int)
        cleaned = [cleaned[index] for index in indices]

    width, height, pad = 240, 44, 3
    count = len(cleaned)
    minimum = min(cleaned)
    maximum = max(cleaned)
    span = maximum - minimum

    points = []
    for index, value in enumerate(cleaned):
        x = pad + index * (width - 2 * pad) / (count - 1)
        if span == 0:
            y = height / 2
        else:
            y = height - pad - ((value - minimum) / span) * (height - 2 * pad)
        points.append((x, y))

    line_path = "M " + " L ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    area_path = (
        line_path
        + f" L {width - pad:.1f},{height - pad:.1f} L {pad:.1f},{height - pad:.1f} Z"
    )

    # Keep this SVG compact: indented multi-line HTML inside st.markdown is
    # interpreted as a Markdown code block by Streamlit.
    return (
        f'<svg class="spark" viewBox="0 0 {width} {height}" '
        'preserveAspectRatio="none" aria-hidden="true">'
        f'<defs><linearGradient id="spark-{uid}" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="{color}" stop-opacity="0.42"/>'
        f'<stop offset="100%" stop-color="{color}" stop-opacity="0"/>'
        '</linearGradient></defs>'
        f'<path d="{area_path}" fill="url(#spark-{uid})"/>'
        f'<path d="{line_path}" fill="none" stroke="{color}" stroke-width="2" '
        'stroke-linecap="round" stroke-linejoin="round" '
        'vector-effect="non-scaling-stroke"/>'
        '</svg>'
    )


def build_kpi_card(title, value, unit, accent, icon, sparkline):
    unit_html = f'<span class="kpi-unit">{unit}</span>' if unit else ""
    return textwrap.dedent(
        f"""
        <div class="kpi-card kpi-{accent}">
            <div class="kpi-top">
                <div class="kpi-icon">{icon}</div>
                <div class="kpi-title">{title}</div>
            </div>
            <div class="kpi-value">{value}{unit_html}</div>
            {sparkline}
        </div>
        """
    ).strip()


def build_kpi_grid(daily_consumption, total_consumption, average_consumption,
                   maximum_consumption, total_points):
    cards = [
        build_kpi_card(
            "Total Energy<br>Consumption",
            format_number(total_consumption, 2),
            "kWh",
            "purple",
            ICON_TOTAL,
            build_sparkline(daily_consumption["Total"], "#A020F0", "total"),
        ),
        build_kpi_card(
            "Average Hourly<br>Consumption",
            format_number(average_consumption, 2),
            "kWh",
            "cyan",
            ICON_AVERAGE,
            build_sparkline(daily_consumption["Average"], "#00D9F5", "average"),
        ),
        build_kpi_card(
            "Maximum Hourly<br>Consumption",
            format_number(maximum_consumption, 2),
            "kWh",
            "orange",
            ICON_MAXIMUM,
            build_sparkline(daily_consumption["Maximum"], "#FF9D24", "maximum"),
        ),
        build_kpi_card(
            "Total Data Points",
            f"{total_points:,}",
            "",
            "green",
            ICON_POINTS,
            build_sparkline(daily_consumption["Count"], "#00D6A0", "points"),
        ),
    ]
    return '<div class="kpi-grid">' + "".join(cards) + "</div>"


def chart_head(title, icon):
    return (
        '<div class="chart-head">'
        f'<span class="chart-head-icon">{icon}</span>'
        f'<span class="chart-head-title">{title}</span>'
        "</div>"
    )


def apply_dark_figure(fig, height=400, x_title=None, y_title=None,
                      hovermode="closest", uirevision=None):
    """Apply the premium dark Plotly treatment without discarding axis settings."""
    fig.update_layout(
        template=None,
        title_text=None,
        height=height,
        margin={"l": 14, "r": 18, "t": 14, "b": 14},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": PLOTLY_FONT, "size": 11, "color": COLORS["muted"]},
        hovermode=hovermode,
        hoverlabel={
            "bgcolor": "#0B1635",
            "bordercolor": "rgba(0,217,245,0.45)",
            "font": {"family": PLOTLY_FONT, "size": 12, "color": COLORS["text"]},
        },
        legend={
            "bgcolor": "rgba(0,0,0,0)",
            "bordercolor": "rgba(155,170,197,0.18)",
            "font": {"family": PLOTLY_FONT, "size": 10.5, "color": COLORS["text"]},
        },
        colorway=[
            COLORS["cyan"],
            COLORS["blue"],
            COLORS["purple"],
            COLORS["teal"],
            COLORS["orange"],
            "#C084FC",
            "#7DD3FC",
        ],
        dragmode="zoom",
        uirevision=uirevision,
    )
    fig.update_xaxes(
        showgrid=False,
        zeroline=False,
        linecolor="rgba(155,170,197,0.18)",
        tickfont={"size": 10, "color": COLORS["muted"]},
        title_font={"size": 10.5, "color": COLORS["muted"]},
        automargin=True,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="rgba(155,170,197,0.12)",
        gridwidth=1,
        zeroline=False,
        linecolor="rgba(155,170,197,0.18)",
        tickfont={"size": 10, "color": COLORS["muted"]},
        title_font={"size": 10.5, "color": COLORS["muted"]},
        automargin=True,
    )
    if x_title is not None:
        fig.update_xaxes(title_text=x_title)
    if y_title is not None:
        fig.update_yaxes(title_text=y_title)
    return fig


def render_chart_card(title, fig, key, icon=ICON_TREND, height=400,
                      x_title=None, y_title=None, hovermode="closest"):
    """Render a dark bordered card like the Overview chart cards."""
    with st.container(key=key, border=True):
        st.markdown(chart_head(title, icon), unsafe_allow_html=True)
        fig = apply_dark_figure(
            fig,
            height=height,
            x_title=x_title,
            y_title=y_title,
            hovermode=hovermode,
            uirevision=key,
        )
        st.plotly_chart(
            fig,
            width="stretch",
            theme=None,
            config=PLOTLY_CONFIG,
        )


# ============================================================
# PLOTLY FIGURES
# ============================================================
def dark_axis(title, show_grid=False):
    return {
        "title": {"text": title, "font": {"size": 10.5, "color": COLORS["muted"]}},
        "showgrid": show_grid,
        "gridcolor": "rgba(155,170,197,0.12)",
        "gridwidth": 1,
        "zeroline": False,
        "linecolor": "rgba(155,170,197,0.18)",
        "tickfont": {"size": 10, "color": COLORS["muted"]},
        "automargin": True,
    }


def base_figure_layout(fig, height, xaxis, yaxis, hovermode="x unified", uirevision=None):
    fig.update_layout(
        height=height,
        margin={"l": 4, "r": 12, "t": 5, "b": 5},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": PLOTLY_FONT, "size": 11, "color": COLORS["muted"]},
        hovermode=hovermode,
        hoverlabel={
            "bgcolor": "#0B1635",
            "bordercolor": "rgba(0,217,245,0.45)",
            "font": {"family": PLOTLY_FONT, "size": 12, "color": COLORS["text"]},
        },
        showlegend=False,
        xaxis=xaxis,
        yaxis=yaxis,
        uirevision=uirevision,
        dragmode="zoom",
    )
    return fig


def create_main_chart(filtered_data, energy_column, start_date, end_date_exclusive):
    tick_format = tick_format_for_range(start_date, end_date_exclusive)

    fig = go.Figure()

    # Main cyan line with an electric-blue gradient area fill. The hourly data
    # is dense, so a thin line lets the blue-to-cyan fill remain visible.
    fig.add_trace(
        go.Scatter(
            x=filtered_data["datetime"],
            y=filtered_data[energy_column],
            mode="lines",
            name="Hourly consumption",
            line={"color": "rgba(0,217,245,0.45)", "width": 0.7},
            fill="tozeroy",
            fillcolor="rgba(8,123,255,0.40)",
            fillgradient={
                "type": "vertical",
                "colorscale": [
                    [0.0, "rgba(8,80,220,0.55)"],
                    [0.45, "rgba(8,123,255,0.70)"],
                    [1.0, "rgba(0,217,245,0.95)"],
                ],
            },
            hovertemplate=(
                "<b>%{x|%b %d, %Y Â· %H:%M}</b>"
                "<br>%{y:.2f} kWh<extra></extra>"
            ),
        )
    )

    xaxis = {
        **dark_axis("Date and Time"),
        "tickformat": tick_format,
        "nticks": 8,
        "showspikes": True,
        "spikecolor": "rgba(0,217,245,0.38)",
        "spikethickness": 1,
        "spikedash": "dot",
        "spikemode": "across",
    }
    yaxis = {
        **dark_axis("Energy Consumption (kWh)", show_grid=True),
        "rangemode": "tozero",
    }
    return base_figure_layout(
        fig,
        height=350,
        xaxis=xaxis,
        yaxis=yaxis,
        hovermode="x unified",
        uirevision=f"main-{start_date.date()}-{end_date_exclusive.date()}",
    )


def create_daily_chart(daily_consumption, start_date, end_date_exclusive):
    tick_format = tick_format_for_range(start_date, end_date_exclusive)
    if (end_date_exclusive - start_date).days <= 40:
        tick_format = "%d %b"

    fig = go.Figure(
        go.Bar(
            x=daily_consumption["Date"],
            y=daily_consumption["Total"],
            name="Daily consumption",
            marker={
                "color": daily_consumption["Total"],
                "colorscale": [
                    [0.0, "#3B1D6E"],
                    [0.35, "#6D28D9"],
                    [0.70, "#A020F0"],
                    [1.0, "#D8B4FE"],
                ],
                "showscale": False,
                "line": {"width": 0},
            },
            hovertemplate=(
                "<b>%{x|%b %d, %Y}</b>"
                "<br>%{y:.2f} kWh<extra></extra>"
            ),
        )
    )
    fig.update_layout(bargap=0.08)
    xaxis = {**dark_axis("Date"), "tickformat": tick_format, "nticks": 7}
    yaxis = {
        **dark_axis("Daily Consumption (kWh)", show_grid=True),
        "rangemode": "tozero",
    }
    return base_figure_layout(
        fig,
        height=280,
        xaxis=xaxis,
        yaxis=yaxis,
        hovermode="x unified",
        uirevision=f"daily-{start_date.date()}-{end_date_exclusive.date()}",
    )


def create_hourly_chart(hourly_average):
    fig = go.Figure(
        go.Bar(
            x=hourly_average["Hour"],
            y=hourly_average["Average"],
            name="Average consumption",
            marker={
                "color": hourly_average["Average"],
                "colorscale": [
                    [0.0, "#00D9F5"],
                    [0.55, "#00E0D0"],
                    [1.0, "#00D6A0"],
                ],
                "showscale": False,
                "line": {"width": 0},
            },
            hovertemplate=(
                "<b>Hour %{x}:00</b>"
                "<br>%{y:.2f} kWh<extra></extra>"
            ),
        )
    )
    fig.update_layout(bargap=0.28)
    xaxis = {
        **dark_axis("Hour of Day"),
        "tickmode": "array",
        "tickvals": list(range(0, 24, 2)),
        "ticktext": [str(hour) for hour in range(0, 24, 2)],
        "range": [-0.5, 23.5],
    }
    yaxis = {
        **dark_axis("Average Consumption (kWh)", show_grid=True),
        "rangemode": "tozero",
    }
    return base_figure_layout(
        fig,
        height=280,
        xaxis=xaxis,
        yaxis=yaxis,
        hovermode="closest",
        uirevision="hourly-pattern",
    )


# ============================================================
# OVERVIEW RENDERING
# ============================================================
def render_overview_header():
    st.markdown(HERO_HTML, unsafe_allow_html=True)


def render_date_filter(min_date, max_date):
    with st.container(key="date_filter_row"):
        return st.date_input(
            "Date Range",
            value=(min_date, max_date),
            min_value=min_date,
            max_value=max_date,
            format="MM/DD/YYYY",
            key="energy_date_range",
        )


def render_overview(filtered_data, energy_column, start_date, end_date_exclusive):
    if filtered_data.empty:
        st.warning("No consumption data available for the selected date range.")
        st.stop()

    total_consumption = filtered_data[energy_column].sum()
    average_consumption = filtered_data[energy_column].mean()
    maximum_consumption = filtered_data[energy_column].max()
    total_points = len(filtered_data)

    daily_consumption = (
        filtered_data.assign(Date=filtered_data["datetime"].dt.date)
        .groupby("Date")[energy_column]
        .agg(Total="sum", Average="mean", Maximum="max", Count="count")
        .reset_index()
    )

    hourly_average = (
        filtered_data.assign(Hour=filtered_data["datetime"].dt.hour)
        .groupby("Hour")[energy_column]
        .mean()
        .reindex(range(24))
        .reset_index()
    )
    hourly_average.columns = ["Hour", "Average"]

    st.markdown(
        build_kpi_grid(
            daily_consumption,
            total_consumption,
            average_consumption,
            maximum_consumption,
            total_points,
        ),
        unsafe_allow_html=True,
    )

    with st.container(key="overview_main_chart", border=True):
        st.markdown(
            chart_head("Electricity Consumption Over Time", ICON_TREND),
            unsafe_allow_html=True,
        )
        st.plotly_chart(
            create_main_chart(
                filtered_data, energy_column, start_date, end_date_exclusive
            ),
            width="stretch",
            theme=None,
            config=PLOTLY_CONFIG,
        )

    with st.container(key="overview_bottom_row"):
        left_column, right_column = st.columns(2, gap="medium")

        with left_column:
            with st.container(key="overview_daily_chart", border=True):
                st.markdown(
                    chart_head("Daily Energy Consumption", ICON_CALENDAR),
                    unsafe_allow_html=True,
                )
                st.plotly_chart(
                    create_daily_chart(
                        daily_consumption, start_date, end_date_exclusive
                    ),
                    width="stretch",
                    theme=None,
                    config=PLOTLY_CONFIG,
                )

        with right_column:
            with st.container(key="overview_hourly_chart", border=True):
                st.markdown(
                    chart_head("Average Consumption by Hour", ICON_CLOCK),
                    unsafe_allow_html=True,
                )
                st.plotly_chart(
                    create_hourly_chart(hourly_average),
                    width="stretch",
                    theme=None,
                    config=PLOTLY_CONFIG,
                )

    st.markdown(FOOTER_HTML, unsafe_allow_html=True)


# ============================================================
# LOAD DATA
# ============================================================
(
    hourly_data,
    model_results,
    predictions,
    rf_importance,
    gb_importance,
) = load_data()


# ============================================================
# SIDEBAR â€” brand + native Streamlit navigation
# ============================================================
with st.sidebar:
    st.markdown(BRAND_HTML, unsafe_allow_html=True)
    page = st.radio(
        "Navigation",
        PAGES,
        label_visibility="collapsed",
        key="main_navigation",
    )
    st.markdown(SIDEBAR_ART_HTML, unsafe_allow_html=True)


# ============================================================
# DATA VALIDATION
# ============================================================
if hourly_data.empty:
    st.error("Hourly consumption data could not be loaded.")
    st.info("Ensure hourly_consumption.csv exists in data/processed/.")
    st.stop()

ENERGY_COLUMN = get_column_name(
    hourly_data,
    [
        "Hourly_Energy_kWh",
        "Energy_kWh",
        "energy",
        "Global_active_power",
        "Consumption",
    ],
)

if ENERGY_COLUMN is None:
    st.error("The energy consumption column could not be identified.")
    st.write("Available columns:", list(hourly_data.columns))
    st.stop()


# ============================================================
# HEADER + DATE FILTER
# ============================================================
if page == "Overview":
    render_overview_header()
else:
    st.header(PAGE_HEADERS[page])

min_date = hourly_data["datetime"].min().date()
max_date = hourly_data["datetime"].max().date()

date_range = render_date_filter(min_date, max_date)
filtered_data, start_date, end_date_exclusive = filter_data_by_range(
    hourly_data, date_range, min_date, max_date
)


# ============================================================
# OVERVIEW PAGE
# ============================================================
if page == "Overview":
    render_overview(filtered_data, ENERGY_COLUMN, start_date, end_date_exclusive)


# ============================================================
# CONSUMPTION ANALYSIS PAGE
# ============================================================
elif page == "Consumption Analysis":
    if filtered_data.empty:
        st.warning("No data available for the selected date range.")
        st.stop()

    # Hourly consumption — full-width dark card, dynamic on the date range.
    fig = px.line(
        filtered_data,
        x="datetime",
        y=ENERGY_COLUMN,
        labels={"datetime": "Date and Time", ENERGY_COLUMN: "Consumption (kWh)"},
    )
    render_chart_card(
        "Hourly Consumption",
        fig,
        key="ei-chart-consumption-hourly",
        icon=ICON_TREND,
        height=430,
        x_title="Date and Time",
        y_title="Consumption (kWh)",
        hovermode="x unified",
    )

    daily_data = filtered_data.copy()
    daily_data["Date"] = daily_data["datetime"].dt.date
    daily_consumption = daily_data.groupby("Date")[ENERGY_COLUMN].agg(
        ["sum", "mean", "max"]
    ).reset_index()
    daily_consumption.columns = [
        "Date", "Total Consumption", "Average Consumption", "Maximum Consumption"
    ]

    fig = px.line(
        daily_consumption,
        x="Date",
        y="Total Consumption",
        markers=True,
        labels={"Date": "Date", "Total Consumption": "Total Consumption (kWh)"},
    )
    render_chart_card(
        "Daily Consumption Statistics",
        fig,
        key="ei-chart-consumption-daily-stats",
        icon=ICON_CALENDAR,
        height=380,
        x_title="Date",
        y_title="Total Consumption (kWh)",
        hovermode="x unified",
    )

    weekly_data = filtered_data.copy()
    weekly_data["Week"] = weekly_data["datetime"].dt.to_period("W").astype(str)
    weekly_consumption = weekly_data.groupby("Week")[ENERGY_COLUMN].sum().reset_index()

    fig = px.bar(
        weekly_consumption,
        x="Week",
        y=ENERGY_COLUMN,
        labels={"Week": "Week", ENERGY_COLUMN: "Consumption (kWh)"},
    )
    render_chart_card(
        "Weekly Consumption",
        fig,
        key="ei-chart-consumption-weekly",
        icon=ICON_WEEK,
        height=380,
        x_title="Week",
        y_title="Consumption (kWh)",
    )

    fig = px.histogram(
        filtered_data,
        x=ENERGY_COLUMN,
        nbins=50,
        labels={ENERGY_COLUMN: "Consumption (kWh)"},
    )
    render_chart_card(
        "Consumption Distribution",
        fig,
        key="ei-chart-consumption-distribution",
        icon=ICON_DISTRIBUTION,
        height=380,
        x_title="Consumption (kWh)",
        y_title="Count",
    )

    hourly_analysis = filtered_data.copy()
    hourly_analysis["Hour"] = hourly_analysis["datetime"].dt.hour
    hourly_average = hourly_analysis.groupby("Hour")[ENERGY_COLUMN].mean().reset_index()

    fig = px.line(
        hourly_average,
        x="Hour",
        y=ENERGY_COLUMN,
        markers=True,
        labels={"Hour": "Hour of Day", ENERGY_COLUMN: "Consumption (kWh)"},
    )
    render_chart_card(
        "Average Hourly Consumption Pattern",
        fig,
        key="ei-chart-consumption-hourly-pattern",
        icon=ICON_CLOCK,
        height=380,
        x_title="Hour of Day",
        y_title="Average Consumption (kWh)",
    )

    weekday_data = filtered_data.copy()
    weekday_data["DayOfWeek"] = weekday_data["datetime"].dt.day_name()
    weekday_average = weekday_data.groupby("DayOfWeek")[ENERGY_COLUMN].mean().reset_index()
    weekday_order = [
        "Monday", "Tuesday", "Wednesday", "Thursday",
        "Friday", "Saturday", "Sunday",
    ]
    weekday_average["DayOfWeek"] = pd.Categorical(
        weekday_average["DayOfWeek"], categories=weekday_order, ordered=True
    )
    weekday_average = weekday_average.sort_values("DayOfWeek")

    fig = px.bar(
        weekday_average,
        x="DayOfWeek",
        y=ENERGY_COLUMN,
        labels={"DayOfWeek": "Day", ENERGY_COLUMN: "Average Consumption (kWh)"},
    )
    render_chart_card(
        "Consumption by Day of the Week",
        fig,
        key="ei-chart-consumption-weekday",
        icon=ICON_WEEK,
        height=380,
        x_title="Day",
        y_title="Average Consumption (kWh)",
    )

    with st.container(key="ei-table-daily", border=True):
        st.markdown(
            chart_head("Daily Statistics Table", ICON_CALENDAR),
            unsafe_allow_html=True,
        )
        
        st.dataframe(daily_consumption, width="stretch", hide_index=True)


# ============================================================
# MODEL PERFORMANCE PAGE
# ============================================================
elif page == "Model Performance":
    if model_results.empty:
        st.warning("Model results file could not be loaded.")
        st.stop()

    with st.container(key="ei-table-model-results", border=True):
        st.markdown(
            chart_head("Model Evaluation Results", ICON_MODEL),
            unsafe_allow_html=True,
        )
        st.dataframe(model_results, width="stretch", hide_index=True)

    model_column = get_column_name(model_results, ["Model", "Model_Name"])
    mae_column = get_column_name(model_results, ["MAE", "Mean Absolute Error"])
    rmse_column = get_column_name(model_results, ["RMSE", "Root Mean Squared Error"])
    r2_column = get_column_name(model_results, ["R2", "R2_Score", "R2 Score", "R_squared"])

    if model_column is None:
        st.warning("Could not identify the model-name column.")
        st.write("Available columns:", list(model_results.columns))
        st.stop()

    # Model evaluation values are read from the existing model_results.csv;
    # no model-evaluation calculation is changed here.
    if mae_column is not None:
        fig = px.bar(
            model_results,
            x=model_column,
            y=mae_column,
            color=model_column,
            labels={model_column: "Model", mae_column: "MAE"},
        )
        render_chart_card(
            "Mean Absolute Error (MAE)",
            fig,
            key="ei-chart-model-mae",
            icon=ICON_MODEL,
            height=380,
            x_title="Model",
            y_title="MAE",
        )

    if rmse_column is not None:
        fig = px.bar(
            model_results,
            x=model_column,
            y=rmse_column,
            color=model_column,
            labels={model_column: "Model", rmse_column: "RMSE"},
        )
        render_chart_card(
            "Root Mean Squared Error (RMSE)",
            fig,
            key="ei-chart-model-rmse",
            icon=ICON_MODEL,
            height=380,
            x_title="Model",
            y_title="RMSE",
        )

    if r2_column is not None:
        fig = px.bar(
            model_results,
            x=model_column,
            y=r2_column,
            color=model_column,
            labels={model_column: "Model", r2_column: "R² Score"},
        )
        render_chart_card(
            "R² Score Comparison",
            fig,
            key="ei-chart-model-r2",
            icon=ICON_MODEL,
            height=380,
            x_title="Model",
            y_title="R² Score",
        )

    if mae_column is not None:
        best_model_row = model_results.loc[model_results[mae_column].idxmin()]
        st.success(f"Best Model based on MAE: {best_model_row[model_column]}")
        st.metric("Best Model MAE", format_number(best_model_row[mae_column], 4))


# ============================================================
# FEATURE IMPORTANCE PAGE
# ============================================================
elif page == "Feature Importance":
    feature_files = [
        ("Random Forest", rf_importance),
        ("Gradient Boosting", gb_importance),
    ]

    for model_name, importance_data in feature_files:
        if importance_data.empty:
            st.warning(f"{model_name} feature importance file could not be loaded.")
            continue

        feature_column = get_column_name(
            importance_data, ["Feature", "Feature_Name"]
        )
        importance_column = get_column_name(
            importance_data, ["Importance", "Feature Importance"]
        )

        if feature_column is None or importance_column is None:
            st.warning("Feature and importance columns could not be identified.")
            st.write("Available columns:", list(importance_data.columns))
            continue

        # Existing feature-importance CSVs are used as-is; ordering is only for display.
        sorted_data = importance_data.sort_values(importance_column, ascending=True)
        fig = px.bar(
            sorted_data,
            x=importance_column,
            y=feature_column,
            orientation="h",
            labels={feature_column: "Feature", importance_column: "Importance"},
        )
        render_chart_card(
            f"{model_name} Feature Importance",
            fig,
            key=f"ei-chart-importance-{model_name.lower().replace(' ', '-')}",
            icon=ICON_IMPORTANCE,
            height=560,
            x_title="Importance",
            y_title="Feature",
        )

        with st.container(
            key=f"ei-table-importance-{model_name.lower().replace(' ', '-')}",
            border=True,
        ):
            st.markdown(
                chart_head(f"{model_name} Feature Rankings", ICON_IMPORTANCE),
                unsafe_allow_html=True,
            )
            st.dataframe(
                importance_data.sort_values(importance_column, ascending=False),
                width="stretch",
                hide_index=True,
            )


# ============================================================
# PREDICTION ANALYSIS PAGE
# ============================================================
elif page == "Prediction Analysis":
    if predictions.empty:
        st.warning("Model predictions file could not be loaded.")
        st.stop()

    # Confirmed prediction CSV columns:
    # datetime, Actual_Energy_kWh, Linear_Regression_Prediction,
    # Random_Forest_Prediction, Gradient_Boosting_Prediction
    timestamp_column = "datetime"
    actual_column = "Actual_Energy_kWh"

    prediction_columns = [
        column for column in predictions.columns
        if column not in [timestamp_column, actual_column]
        and pd.api.types.is_numeric_dtype(predictions[column])
    ]

    if actual_column not in predictions.columns or not prediction_columns:
        st.warning("Could not identify actual values or prediction columns.")
        st.write("Available columns:", list(predictions.columns))
        st.stop()

    # Display filtering only; prediction columns and error formulas are unchanged.
    prediction_data = predictions.copy()
    if timestamp_column in prediction_data.columns:
        prediction_data = prediction_data[
            (prediction_data[timestamp_column] >= start_date)
            & (prediction_data[timestamp_column] < end_date_exclusive)
        ].copy()

    with st.container(key="ei-table-prediction-dataset", border=True):
        st.markdown(chart_head("Prediction Dataset", ICON_PREDICTION), unsafe_allow_html=True)
        st.dataframe(prediction_data.head(20), width="stretch")

    if prediction_data.empty:
        st.warning("No model predictions available for the selected date range.")
        st.stop()

    selected_model = st.selectbox("Select Model", prediction_columns)
    x_axis = prediction_data[timestamp_column]

    # Actual vs predicted — existing prediction columns; no prediction recalculation.
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=prediction_data[actual_column],
            mode="lines",
            name="Actual Consumption",
            line={"color": COLORS["cyan"], "width": 1.4},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=prediction_data[selected_model],
            mode="lines",
            name="Predicted Consumption",
            line={"color": COLORS["purple"], "width": 1.3},
        )
    )
    render_chart_card(
        "Actual vs Predicted Consumption",
        fig,
        key="ei-chart-prediction-actual",
        icon=ICON_PREDICTION,
        height=500,
        x_title="Date and Time",
        y_title="Energy Consumption (kWh)",
        hovermode="x unified",
    )

    prediction_error = prediction_data[actual_column] - prediction_data[selected_model]

    error_data = pd.DataFrame({"Error": prediction_error})
    fig = px.histogram(error_data, x="Error", nbins=50, labels={"Error": "Error (kWh)"})
    render_chart_card(
        "Prediction Error Analysis",
        fig,
        key="ei-chart-prediction-error-distribution",
        icon=ICON_DISTRIBUTION,
        height=400,
        x_title="Error (kWh)",
        y_title="Count",
    )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=x_axis,
            y=prediction_error,
            mode="lines",
            name="Prediction Error",
            line={"color": COLORS["orange"], "width": 1.3},
        )
    )
    fig.add_hline(y=0, line_dash="dash", line_color=COLORS["muted"])
    render_chart_card(
        "Prediction Error Over Time",
        fig,
        key="ei-chart-prediction-error-time",
        icon=ICON_TREND,
        height=400,
        x_title="Date and Time",
        y_title="Error (kWh)",
    )

    # Existing prediction-error calculations; inputs follow the displayed date filter.
    mae = np.mean(np.abs(prediction_error))
    rmse = np.sqrt(np.mean(prediction_error ** 2))
    average_error = prediction_error.mean()

    col1, col2, col3 = st.columns(3)
    col1.metric("MAE", format_number(mae, 4))
    col2.metric("RMSE", format_number(rmse, 4))
    col3.metric("Average Error", format_number(average_error, 4))


# ============================================================
# FOOTER
# ============================================================
if page != "Overview":
    st.markdown("---")
    st.caption(
        "AI-Based Household Electricity Consumption Forecasting System | "
        "Developed using Python, Pandas, Scikit-learn, Plotly and Streamlit."
    )



