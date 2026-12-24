import os
import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px

from preprocessing import (
    add_engineered_feature,
    drop_all_null_columns,
    evaluate_logistic_comparison,
    find_family_size_columns,
    impute_missing_values,
    select_k_best_features,
    split_train_test,
)

# Page Configuration & Clean Human Styling
st.set_page_config(
    page_title="EDA & Data Visualizations | M.Tech Data Science",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    html, body, [class*="css"] {
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
    }
    
    footer {
        visibility: hidden;
    }
    
    .dashboard-header {
        margin-bottom: 1.25rem;
    }
    
    .dashboard-header h1 {
        font-size: 1.85rem;
        font-weight: 700;
        color: var(--text-color, inherit) !important;
        margin-bottom: 0.25rem;
        letter-spacing: -0.02em;
    }
    
    .dashboard-header p {
        font-size: 0.92rem;
        color: var(--text-color, inherit) !important;
        opacity: 0.75;
        margin: 0;
    }
    
    /* Clean adaptive metric cards */
    div[data-testid="stMetric"] {
        background-color: var(--secondary-background-color, rgba(128, 128, 128, 0.1)) !important;
        border: 1px solid rgba(128, 128, 128, 0.2) !important;
        border-radius: 8px !important;
        padding: 0.8rem 1rem !important;
    }
    
    div[data-testid="stMetric"] label {
        font-size: 0.78rem !important;
        font-weight: 600 !important;
        color: var(--text-color, inherit) !important;
        opacity: 0.75 !important;
        text-transform: uppercase !important;
        letter-spacing: 0.04em !important;
    }
    
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
        font-size: 1.55rem !important;
        font-weight: 700 !important;
        color: var(--text-color, inherit) !important;
    }
    
    section[data-testid="stSidebar"] {
        border-right: 1px solid rgba(128, 128, 128, 0.2) !important;
    }

    /* Concept reference card */
    .concept-card {
        background-color: var(--secondary-background-color, rgba(128, 128, 128, 0.08)) !important;
        border: 1px solid rgba(128, 128, 128, 0.2) !important;
        border-radius: 8px !important;
        padding: 14px 18px !important;
        margin-bottom: 16px !important;
        color: var(--text-color, inherit) !important;
    }
    .concept-card h3, .concept-card div {
        color: var(--text-color, inherit) !important;
    }

    /* Popover header card */
    .popover-header-card {
        background-color: var(--secondary-background-color, rgba(128, 128, 128, 0.15)) !important;
        color: var(--text-color, inherit) !important;
        border: 1px solid rgba(128, 128, 128, 0.25) !important;
        border-radius: 8px !important;
        padding: 12px 14px !important;
        margin-bottom: 12px !important;
        display: flex !important;
        align-items: center !important;
        gap: 10px !important;
    }
    .popover-header-card div {
        color: var(--text-color, inherit) !important;
    }

    /* Floating 'Ask Data Bot 🤓' Pill in Right Corner */
    div[data-testid="stPopover"],
    div.stPopover {
        position: fixed !important;
        bottom: 24px !important;
        right: 24px !important;
        left: auto !important;
        top: auto !important;
        width: auto !important;
        max-width: fit-content !important;
        z-index: 999999 !important;
        display: inline-block !important;
        margin: 0 !important;
        padding: 0 !important;
    }

    div[data-testid="stPopover"] > button,
    div.stPopover > button {
        border-radius: 20px !important;
        width: auto !important;
        height: auto !important;
        min-width: unset !important;
        min-height: unset !important;
        padding: 8px 18px !important;
        border: 1px solid rgba(128, 128, 128, 0.35) !important;
        background-color: var(--secondary-background-color, #1e293b) !important;
        color: var(--text-color, inherit) !important;
        box-shadow: 0 4px 14px rgba(0, 0, 0, 0.25) !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
        cursor: pointer !important;
        transition: all 0.2s ease !important;
    }

    div[data-testid="stPopover"] > button p,
    div.stPopover > button p {
        font-size: 0.9rem !important;
        font-weight: 600 !important;
        color: var(--text-color, inherit) !important;
        margin: 0 !important;
        line-height: 1.4 !important;
        white-space: nowrap !important;
    }

    div[data-testid="stPopover"] > button:hover,
    div.stPopover > button:hover {
        border-color: rgba(128, 128, 128, 0.6) !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 6px 16px rgba(0, 0, 0, 0.35) !important;
    }

    /* Popover Content Window as a Clean Chat Card */
    div[data-testid="stPopoverBody"] {
        width: 450px !important;
        max-width: 90vw !important;
        max-height: 80vh !important;
        border-radius: 12px !important;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.4) !important;
        border: 1px solid rgba(128, 128, 128, 0.3) !important;
        background-color: var(--background-color, #ffffff) !important;
        color: var(--text-color, inherit) !important;
        overflow-y: auto !important;
    }

    /* Explicit Dark Mode Overrides for 100% Theme Visibility */
    @media (prefers-color-scheme: dark) {
        .dashboard-header h1 {
            color: #f8fafc !important;
        }
        .dashboard-header p {
            color: #94a3b8 !important;
        }
        div[data-testid="stMetric"] {
            background-color: #1e293b !important;
            border-color: #334155 !important;
        }
        div[data-testid="stMetric"] label {
            color: #94a3b8 !important;
        }
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            color: #f8fafc !important;
        }
        div[data-testid="stPopover"] > button,
        div.stPopover > button {
            background-color: #1e293b !important;
            color: #f8fafc !important;
            border-color: #475569 !important;
        }
        div[data-testid="stPopover"] > button p,
        div.stPopover > button p {
            color: #f8fafc !important;
        }
        div[data-testid="stPopoverBody"] {
            background-color: #0f172a !important;
            border-color: #334155 !important;
            color: #f8fafc !important;
        }
        .concept-card {
            background-color: #1e293b !important;
            border-color: #334155 !important;
            color: #f8fafc !important;
        }
        .concept-card h3, .concept-card div {
            color: #f8fafc !important;
        }
        .popover-header-card {
            background-color: #1e293b !important;
            border-color: #334155 !important;
            color: #f8fafc !important;
        }
        .popover-header-card div {
            color: #f8fafc !important;
        }
    }

    /* Explicit Light Mode Overrides */
    @media (prefers-color-scheme: light) {
        .dashboard-header h1 {
            color: #0f172a !important;
        }
        .dashboard-header p {
            color: #64748b !important;
        }
        div[data-testid="stMetric"] {
            background-color: #f8fafc !important;
            border-color: #e2e8f0 !important;
        }
        div[data-testid="stMetric"] label {
            color: #64748b !important;
        }
        div[data-testid="stMetric"] div[data-testid="stMetricValue"] {
            color: #0f172a !important;
        }
        div[data-testid="stPopover"] > button,
        div.stPopover > button {
            background-color: #ffffff !important;
            color: #0f172a !important;
            border-color: #cbd5e1 !important;
        }
        div[data-testid="stPopover"] > button p,
        div.stPopover > button p {
            color: #0f172a !important;
        }
        div[data-testid="stPopoverBody"] {
            background-color: #ffffff !important;
            border-color: #e2e8f0 !important;
            color: #0f172a !important;
        }
        .concept-card {
            background-color: #f8fafc !important;
            border-color: #e2e8f0 !important;
            color: #0f172a !important;
        }
        .concept-card h3, .concept-card div {
            color: #0f172a !important;
        }
        .popover-header-card {
            background-color: #f1f5f9 !important;
            border-color: #e2e8f0 !important;
            color: #0f172a !important;
        }
        .popover-header-card div {
            color: #0f172a !important;
        }
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="dashboard-header">
    <h1>📊 Exploratory Data Analysis & Visualization Dashboard</h1>
    <p>M.Tech Data Science • Course Assignment (PU02) • Built with Seaborn & Plotly</p>
</div>
""", unsafe_allow_html=True)

# Knowledge Base for Data Science Explainer Assistant
BOT_KNOWLEDGE = {
    "Scatter Plot": {
        "title": "Scatter Plot (Bivariate Feature Correlation & Cluster Analysis)",
        "summary": "Plots observations on Cartesian coordinates (X vs. Y) to evaluate directional correlation, covariance, point density, and potential non-linear relationships between two continuous variables.",
        "how_to_read": "- Directionality: An upward trajectory signals positive correlation; a downward trajectory signals negative correlation.\n- Linearity: Identifies whether the association follows a linear, polynomial, or exponential trend.\n- Dispersion: Tight point clustering reflects high correlation; widespread dispersion indicates weak association.\n- Anomalies: Isolated bivariate points lying distant from the primary point cloud represent multidimensional outliers.",
        "industry_uses": [
            "Pricing Analytics: Evaluating square footage vs. listing price in property appraisal models.",
            "Growth Marketing: Benchmarking Customer Acquisition Cost (CAC) against Customer Lifetime Value (LTV).",
            "E-Commerce: Measuring correlation between markdown discount depth and sales velocity.",
            "Biostatistics: Assessing dosage concentrations against patient physiological response metrics."
        ],
        "student_tip": "When high sample density leads to overplotting, apply transparency (alpha) or compute Pearson's r to quantitatively substantiate the visual trend."
    },
    "Bar Chart": {
        "title": "Bar Chart (Categorical Aggregation & Metric Comparison)",
        "summary": "Displays aggregated numerical metrics (such as mean, median, or sum) partitioned across discrete categorical segments to benchmark relative group performance.",
        "how_to_read": "- Bar Length / Height: Directly reflects the magnitude of the aggregated metric per discrete category.\n- Categorical Ordering: Sorting categories in descending order exposes Pareto distributions (the 80/20 rule).\n- Zero Baseline: Essential to preserve accurate visual proportionality and prevent distorted comparative perceptions.",
        "industry_uses": [
            "Geographic Valuation: Benchmarking average listing yields across distinct municipal boroughs.",
            "Retail Inventory: Comparing gross margin and revenue contributions across product classifications.",
            "Financial Reporting: Visualizing departmental operating expenditures against quarterly budget allocations.",
            "Workforce Analytics: Analyzing employee retention indices and compensation benchmarks across job families."
        ],
        "student_tip": "Reserve bar charts for discrete categorical comparisons; continuous sequential or temporal data should be visualized with line charts."
    },
    "Histogram": {
        "title": "Histogram (Univariate Frequency Distribution & Binning)",
        "summary": "Partitions a continuous feature into discrete, contiguous intervals (bins) to reveal empirical probability distribution, dispersion, and skewness.",
        "how_to_read": "- Central Tendency: Identifies the modal peak where observations concentrate most densely.\n- Skewness: Right-skewed (positive) indicates a long upper tail; left-skewed (negative) indicates a long lower tail.\n- Modality: Unimodal distributions reflect a single homogeneous population; bimodal patterns indicate mixed subpopulations.",
        "industry_uses": [
            "Credit Risk: Profiling customer credit utilization rates to calibrate default probability models.",
            "Supply Chain: Evaluating fulfillment lead-time distributions to identify logistics bottlenecks.",
            "Transaction Monitoring: Establishing baseline transaction amounts to flag high-variance deviations.",
            "Manufacturing Quality: Verifying component measurement tolerances against strict engineering thresholds."
        ],
        "student_tip": "Bin count directly governs visual granularity; test between 20 and 40 bins to balance statistical noise against over-smoothing."
    },
    "Line Chart": {
        "title": "Line Chart (Sequential & Time-Series Trend Analysis)",
        "summary": "Connects chronologically or sequentially ordered data points to illustrate trajectories, cyclic fluctuations, and long-term trends over continuous dimensions.",
        "how_to_read": "- Overall Trend: Slope reveals sustained expansion, contraction, or stationary stability.\n- Volatility: High-frequency oscillations indicate high temporal variance.\n- Seasonality: Periodic, repeating wave patterns expose calendar or operational cycles.\n- Structural Shifts: Sudden level discontinuities pinpoint exogenous events or policy changes.",
        "industry_uses": [
            "Capital Markets: Tracking asset pricing, indices, and macroeconomic yield curves over time.",
            "Systems Infrastructure: Monitoring telemetry metrics including CPU load, memory utilization, and latency percentiles.",
            "Hospitality Operations: Tracking occupancy rate fluctuations across fiscal calendar cycles.",
            "Product Analytics: Measuring Monthly Active Users (MAU), recurring revenue, and user churn rates."
        ],
        "student_tip": "Ensure the X-axis possesses an intrinsic chronological or sequential order; unordered categorical labels must never be connected with lines."
    },
    "Correlation Heatmap": {
        "title": "Correlation Matrix (Multivariate Linear Association & Multicollinearity)",
        "summary": "Computes a symmetric pairwise matrix of Pearson correlation coefficients (r in [-1, 1]) to quantify bivariate linear relationships and detect feature redundancy.",
        "how_to_read": "- Values near +1.0: Strong positive linear association (both variables increase proportionally).\n- Values near -1.0: Strong negative linear association (one variable increases as the other decreases).\n- Values near 0.0: Absence of linear relationship (note: complex non-linear associations may still exist).\n- Main Diagonal: Fixed at 1.0 (representing exact self-correlation).",
        "industry_uses": [
            "Feature Selection: Eliminating highly collinear predictors (|r| > 0.8) to prevent regression coefficient instability.",
            "Portfolio Construction: Assembling low-correlation asset classes to minimize systematic risk exposure.",
            "Predictive Maintenance: Monitoring cross-sensor covariance across temperature, vibration, and pressure readings.",
            "Healthcare Informatics: Screening biometric indicators linked with patient diagnostic outcomes."
        ],
        "student_tip": "Correlation measures linear association only, not causality. Always investigate potential confounding variables before inferring causal relationships."
    },
    "Box Plot": {
        "title": "Box Plot (Tukey 5-Number Summary & Outlier Detection)",
        "summary": "Visualizes non-parametric distributional properties using the Interquartile Range (IQR): Minimum, First Quartile (Q1), Median (Q2), Third Quartile (Q3), and Maximum.",
        "how_to_read": "- Median (Q2): The 50th percentile, providing a robust measure of central tendency resistant to extreme values.\n- Interquartile Range (Box): Represents the central 50% of the distribution (IQR = Q3 - Q1).\n- Whiskers: Extend to extreme data points within 1.5 * IQR from the quartiles.\n- Outliers (Fliers): Individual points plotted beyond the whiskers, designating statistical anomalies.",
        "industry_uses": [
            "Asset Valuation: Detecting extreme luxury outliers or valuation data entry errors in property listings.",
            "Fraud Surveillance: Establishing statistical spending envelopes to trigger automated transaction alerts.",
            "Clinical Trials: Benchmarking patient biomarker distributions across control and experimental treatment cohorts.",
            "SLA Monitoring: Evaluating ticket resolution duration percentiles across enterprise customer support tiers."
        ],
        "student_tip": "In heavily skewed datasets, the sample Mean is easily distorted by extreme values, whereas the Box Plot Median remains statistically robust."
    },
    "Histogram with KDE": {
        "title": "Histogram with KDE (Parametric & Non-Parametric Density Estimation)",
        "summary": "Overlays a non-parametric Kernel Density Estimate (KDE) curve atop empirical histogram bins to model the continuous probability density function (PDF).",
        "how_to_read": "- Density Curve: Smooths discrete bin boundaries to uncover underlying population shape characteristics.\n- Density Peaks: Primary and secondary modes signify dominant cohorts or latent subgroup clusters.\n- Tail Asymmetry: Asymmetric tail extensions quantify distributional skewness and kurtosis.",
        "industry_uses": [
            "Pharmacology: Modeling drug clearance rates and therapeutic absorption windows across patient populations.",
            "Autonomous Driving: Probabilistic modeling of sensor-detected stopping distances and time-to-collision buffers.",
            "Telecommunications: Characterizing network packet latency distributions and jitter variance.",
            "Actuarial Science: Estimating insurance loss severity curves and extreme event return periods."
        ],
        "student_tip": "The kernel bandwidth controls smoothing fidelity; excessive bandwidth obscures multimodal clusters, while insufficient bandwidth overfits noise."
    },
    "Geographic Map": {
        "title": "Geographic Map (Spatial Distribution & Geospatial Clustering)",
        "summary": "Projects geographic coordinates (latitude and longitude) onto interactive cartographic projections to analyze spatial density, clustering, and regional market stratification.",
        "how_to_read": "- Spatial Density: Concentrated marker clusters identify commercial urban epicenters and high-liquidity zones.\n- Categorical Segregation: Categorical color encoding exposes geographic zoning of accommodation or property types.\n- Spatial Outliers: Isolated peripheral points delineate fringe listings with unique logistical parameters.",
        "industry_uses": [
            "Urban Planning: Evaluating spatial property density, transit network accessibility, and municipal zoning impact.",
            "Logistics Operations: Optimizing regional fulfillment center placement based on localized demand clusters.",
            "Telecommunications: Planning 5G small-cell infrastructure density based on mobile user geospatial heatmaps.",
            "Emergency Response: Positioning ambulance and emergency service dispatch hubs to minimize transit latency."
        ],
        "student_tip": "For extensive spatial datasets (N > 10,000), utilize spatial sampling or hexbin aggregation to preserve rendering responsiveness."
    },
    "Dataset Overview": {
        "title": "Dataset Overview (Data Profiling, Imputation & Feature Selection Pipeline)",
        "summary": "Performs systematic data quality auditing, derived feature engineering, mean/median/mode imputation (fillna), Chi-Square SelectKBest feature selection, and train/test splitting for production ML readiness.",
        "how_to_read": "- Completeness Ratio: Proportional metric evaluating non-null field presence across all features.\n- Mean Imputation (fillna(mean)): Replaces missing numeric entries with feature means instead of discarding entire records.\n- Feature Engineering: Combines domain columns (e.g., FamilySize = sibsp + parch + 1) to expose latent signal.\n- SelectKBest (chi2): Ranks and selects the top-k statistically significant features relative to a target variable.",
        "industry_uses": [
            "Data Engineering: Implementing automated schema validation and imputation checks in production ETL/ELT pipelines.",
            "Regulatory Compliance: Enforcing data completeness and audit governance standards (BCBS 239, GDPR).",
            "Health Informatics: Ensuring zero null rates across critical diagnostic and biometric record fields.",
            "Machine Learning Operations (MLOps): Selecting high-signal features and exporting reproducible 80/20 train/test splits."
        ],
        "student_tip": "Prefer mean/median/mode imputation and SelectKBest feature screening over unconditional dropna(), which can erase sparse datasets."
    },
    "Descriptive Statistics": {
        "title": "Descriptive Statistics (Parametric & Non-Parametric Summary Metrics)",
        "summary": "Computes univariate summary statistics characterizing central tendency (Mean, Median), dispersion (Standard Deviation, Variance), and percentile spreads (25%, 50%, 75%).",
        "how_to_read": "- Mean vs. Median: Substantial divergence signals skewness; Mean > Median indicates positive skew driven by high-value outliers.\n- Standard Deviation & IQR: High relative dispersion indicates broad variance and heterogeneous observations.\n- Inter-Percentile Ranges: Compares spread across quartiles to diagnose tail weight and distribution symmetry.",
        "industry_uses": [
            "Compensation Benchmarking: Establishing reliable salary bands that remain resistant to executive compensation skew.",
            "Manufacturing QA: Calculating process capability indices (Cp, Cpk) using mean tolerance and standard deviation.",
            "Asset Risk Management: Estimating Value-at-Risk (VaR) percentiles across investment asset classes.",
            "Operational Performance: Benchmarking Mean Time Between Failures (MTBF) and 95th-percentile recovery times."
        ],
        "student_tip": "When reporting metrics for skewed financial or pricing distributions, always prioritize the Median and IQR alongside parametric figures."
    }
}

# Helper to Render In-Place Guidance Under Charts
def render_bot_guidance(key: str):
    if key in BOT_KNOWLEDGE:
        info = BOT_KNOWLEDGE[key]
        st.markdown("---")
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(f"**📊 Analytical Interpretation: {info['title']}**")
            st.write(info["summary"])
            with st.expander("📖 Detailed Statistical Interpretation & Enterprise Applications"):
                st.markdown(f"**Interpretation Guidelines:**\n{info['how_to_read']}")
                st.markdown("**Enterprise & Industry Applications:**")
                for u in info["industry_uses"]:
                    st.markdown(f"- {u}")
                st.info(f"💡 **Practitioner Note:** {info['student_tip']}")

# Technical Query Engine for Data Science Assistant
def get_bot_response(user_text: str) -> str:
    query = user_text.lower()
    
    if any(k in query for k in ["scatter", "bivariate", "x vs y"]):
        info = BOT_KNOWLEDGE["Scatter Plot"]
        return (f"### 🤖 Data Assistant: Scatter Plot Analysis\n\n"
                f"**Analytical Objective:** {info['summary']}\n\n"
                f"**Interpretation Guidelines:**\n{info['how_to_read']}\n\n"
                f"**Enterprise & Industry Applications:**\n" + "\n".join([f"- {u}" for u in info['industry_uses']]) + "\n\n"
                f"💡 **Practitioner Note:** {info['student_tip']}")
    
    elif any(k in query for k in ["box", "outlier", "whisker", "iqr", "quartile"]):
        info = BOT_KNOWLEDGE["Box Plot"]
        return (f"### 🤖 Data Assistant: Box Plot & Outlier Detection\n\n"
                f"**Analytical Objective:** {info['summary']}\n\n"
                f"**Tukey Five-Number Summary & IQR Bounds:**\n{info['how_to_read']}\n\n"
                f"**Enterprise & Industry Applications:**\n" + "\n".join([f"- {u}" for u in info['industry_uses']]) + "\n\n"
                f"💡 **Practitioner Note:** {info['student_tip']}")
    
    elif any(k in query for k in ["heatmap", "correlation", "pearson", "multicollinear", "matrix"]):
        info = BOT_KNOWLEDGE["Correlation Heatmap"]
        return (f"### 🤖 Data Assistant: Correlation Matrix & Multicollinearity Screening\n\n"
                f"**Analytical Objective:** {info['summary']}\n\n"
                f"**Coefficient Interpretation (r in [-1, 1]):**\n{info['how_to_read']}\n\n"
                f"**Enterprise & Industry Applications:**\n" + "\n".join([f"- {u}" for u in info['industry_uses']]) + "\n\n"
                f"💡 **Practitioner Note:** {info['student_tip']}")
    
    elif any(k in query for k in ["kde", "density", "kernel"]):
        info = BOT_KNOWLEDGE["Histogram with KDE"]
        return (f"### 🤖 Data Assistant: Kernel Density Estimation (KDE) Analysis\n\n"
                f"**Analytical Objective:** {info['summary']}\n\n"
                f"**Probability Density Interpretation:**\n{info['how_to_read']}\n\n"
                f"**Enterprise & Industry Applications:**\n" + "\n".join([f"- {u}" for u in info['industry_uses']]) + "\n\n"
                f"💡 **Practitioner Note:** {info['student_tip']}")
    
    elif any(k in query for k in ["histogram", "skew", "distribution", "bins", "frequency"]):
        info = BOT_KNOWLEDGE["Histogram"]
        return (f"### 🤖 Data Assistant: Univariate Frequency Distribution\n\n"
                f"**Analytical Objective:** {info['summary']}\n\n"
                f"**Distribution & Modality Diagnostics:**\n{info['how_to_read']}\n\n"
                f"**Enterprise & Industry Applications:**\n" + "\n".join([f"- {u}" for u in info['industry_uses']]) + "\n\n"
                f"💡 **Practitioner Note:** {info['student_tip']}")
    
    elif any(k in query for k in ["bar", "category", "compare", "aggregate"]):
        info = BOT_KNOWLEDGE["Bar Chart"]
        return (f"### 🤖 Data Assistant: Categorical Aggregation & Metric Comparison\n\n"
                f"**Analytical Objective:** {info['summary']}\n\n"
                f"**Comparative Analysis Guidelines:**\n{info['how_to_read']}\n\n"
                f"**Enterprise & Industry Applications:**\n" + "\n".join([f"- {u}" for u in info['industry_uses']]) + "\n\n"
                f"💡 **Practitioner Note:** {info['student_tip']}")
    
    elif any(k in query for k in ["line", "trend", "time", "temporal", "series"]):
        info = BOT_KNOWLEDGE["Line Chart"]
        return (f"### 🤖 Data Assistant: Sequential & Time-Series Trend Analysis\n\n"
                f"**Analytical Objective:** {info['summary']}\n\n"
                f"**Temporal Diagnostics:**\n{info['how_to_read']}\n\n"
                f"**Enterprise & Industry Applications:**\n" + "\n".join([f"- {u}" for u in info['industry_uses']]) + "\n\n"
                f"💡 **Practitioner Note:** {info['student_tip']}")
    
    elif any(k in query for k in ["map", "globe", "lat", "lon", "geographic", "spatial", "gis"]):
        info = BOT_KNOWLEDGE["Geographic Map"]
        return (f"### 🤖 Data Assistant: Geospatial Distribution & Spatial Clustering\n\n"
                f"**Analytical Objective:** {info['summary']}\n\n"
                f"**Spatial Interpretation:**\n{info['how_to_read']}\n\n"
                f"**Enterprise & Industry Applications:**\n" + "\n".join([f"- {u}" for u in info['industry_uses']]) + "\n\n"
                f"💡 **Practitioner Note:** {info['student_tip']}")
    
    elif any(k in query for k in ["clean", "missing", "null", "drop", "sanitize", "duplicate", "hygiene", "imput", "fillna", "selectkbest", "chi2", "feature engineering", "preprocess", "split", "familysize"]):
        info = BOT_KNOWLEDGE["Dataset Overview"]
        return (f"### 🤖 Data Assistant: Data Hygiene, Profiling & Preprocessing Pipeline\n\n"
                f"**Analytical Objective:** {info['summary']}\n\n"
                f"**Data Quality Audit Criteria:**\n{info['how_to_read']}\n\n"
                f"**Enterprise & Production Impact:**\n" + "\n".join([f"- {u}" for u in info['industry_uses']]) + "\n\n"
                f"💡 **Practitioner Note:** {info['student_tip']}")
    
    elif any(k in query for k in ["stat", "mean", "median", "std", "describe", "descriptive"]):
        info = BOT_KNOWLEDGE["Descriptive Statistics"]
        return (f"### 🤖 Data Assistant: Parametric & Non-Parametric Summary Statistics\n\n"
                f"**Analytical Objective:** {info['summary']}\n\n"
                f"**Central Tendency & Dispersion Diagnostics:**\n{info['how_to_read']}\n\n"
                f"**Enterprise & Industry Applications:**\n" + "\n".join([f"- {u}" for u in info['industry_uses']]) + "\n\n"
                f"💡 **Practitioner Note:** {info['student_tip']}")
    
    elif any(k in query for k in ["real estate", "airbnb", "property", "hotel"]):
        return ("### 🤖 Data Assistant: Real Estate & Property Valuation Analytics\n\n"
                "In property economics and hospitality management, exploratory data analysis drives core valuation algorithms:\n\n"
                "- **Geospatial Density Modeling:** Evaluates rental liquidity and micro-market pricing gradients based on proximity to transit corridors and commercial districts.\n"
                "- **Hedonic Pricing Functions (Scatter Analysis):** Assesses the marginal contribution of physical capacity (bedrooms, accommodating guests) relative to baseline nightly rates.\n"
                "- **Outlier Detection via Tukey Fences (Box Plots):** Isolates luxury mega-estates and mispriced listings to prevent distortion in median market appraisal indices.\n"
                "- **Submarket Segmentation (Bar Charts):** Benchmarks average revenue per available room (RevPAR) across administrative boroughs.")
    
    elif any(k in query for k in ["finance", "banking", "fraud", "fintech"]):
        return ("### 🤖 Data Assistant: Financial Analytics & Anomaly Detection\n\n"
                "Financial institutions deploy exploratory statistical baselines to safeguard payment networks and underwrite credit:\n\n"
                "- **Statistical Outlier Thresholds:** Anomaly engines compute dynamic Interquartile Range (IQR) spending envelopes per cardholder account. Out-of-profile velocity or transaction values exceeding Q3 + 3 * IQR trigger real-time authorization suspensions.\n"
                "- **Temporal Volatility Tracking (Line Charts):** Tracks capital market liquidity, implied volatility, and treasury yield shifts to evaluate market regime changes.\n"
                "- **Feature Correlation Screening:** Mitigates multicollinearity among macro indicators (inflation, unemployment, interest rates) before estimating probability of default (PD) models.")
    
    elif any(k in query for k in ["health", "medical", "clinical", "pharma"]):
        return ("### 🤖 Data Assistant: Clinical Research & Biostatistical Diagnostics\n\n"
                "Biomedical data science enforces rigorous exploratory standards to validate clinical efficacy and diagnostic accuracy:\n\n"
                "- **Continuous Density Estimation (KDE):** Models patient clearance kinetics and biomarker distributions, validating therapeutic dosage windows.\n"
                "- **Bivariate Association (Scatter Plots):** Evaluates pharmacokinetic dosage response curves against clinical symptom reduction indices.\n"
                "- **Reference Interval Verification (Box Plots):** Defines non-parametric 95% reference ranges (2.5th to 97.5th percentiles) for diagnostic laboratory assays, isolating pathological anomalies.")
    
    elif any(k in query for k in ["why", "difference", "versus", "vs", "which"]):
        return ("### 🤖 Data Assistant: Visualization Selection Decision Framework\n\n"
                "Select chart types based on the underlying scale of measurement and analytical objective:\n\n"
                "1. **Categorical Comparison:** Use a **Bar Chart** to compare aggregated metrics across discrete groups with an authentic zero baseline.\n"
                "2. **Bivariate Numerical Association:** Use a **Scatter Plot** to examine correlation, slope direction, and bivariate clusters between continuous variables.\n"
                "3. **Univariate Continuous Distribution:** Use a **Histogram / KDE** to analyze modality, central tendency, variance, and skewness.\n"
                "4. **Non-Parametric Outlier Screening:** Use a **Box Plot** to compute Tukey 5-number summaries and identify data anomalies exceeding 1.5 * IQR.\n"
                "5. **Temporal & Sequential Trajectories:** Use a **Line Chart** exclusively when the independent variable represents an ordered, continuous dimension.\n"
                "6. **Spatial & Geospatial Density:** Use a **Geographic Map** to evaluate spatial clustering, autocorrelation, and localized geographical gradients.")
    
    else:
        return ("### 🤖 Data Assistant: Exploratory Data Analysis & Statistical Modeling\n\n"
                "I provide technical consultation regarding exploratory data analysis, distribution fitting, outlier detection, and visualization standards.\n\n"
                "**Recommended Technical Inquiries:**\n"
                "- *'When should the Median and IQR supersede the Mean and Standard Deviation?'*\n"
                "- *'How does severe multicollinearity affect linear regression model stability?'*\n"
                "- *'What mathematical criteria define an anomalous outlier in box plots?'*\n"
                "- *'Why is Kernel Density Estimation preferred over raw histogram binning for continuous data?'*\n"
                "- *'How do we handle missing data mechanisms (MCAR vs MAR vs MNAR)?'*")

# Dataset Selection & Drag-and-Drop Uploader
st.sidebar.markdown("### 📁 Dataset Selection")

uploaded_file = st.sidebar.file_uploader(
    "Drag and drop a new dataset (.csv or .xlsx):",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:
    file_path = os.path.join(".", uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.sidebar.success(f"✅ Added `{uploaded_file.name}` to list!")

files_in_folder = os.listdir(".")
dataset_files = sorted([f for f in files_in_folder if f.endswith(".csv") or f.endswith(".xlsx")])

df = None
selected_file = None

if len(dataset_files) > 0:
    default_idx = 0
    if uploaded_file is not None and uploaded_file.name in dataset_files:
        default_idx = dataset_files.index(uploaded_file.name)
    
    selected_file = st.sidebar.selectbox(
        "Active Dataset:",
        options=dataset_files,
        index=default_idx
    )
    
    if selected_file.endswith(".csv"):
        try:
            df = pd.read_csv(selected_file)
        except UnicodeDecodeError:
            df = pd.read_csv(selected_file, encoding="latin-1")
    else:
        df = pd.read_excel(selected_file)
else:
    st.info("👋 Please drag and drop a dataset (.csv or .xlsx) in the sidebar to begin.")
    st.stop()

if df is None:
    st.info("Please select or upload a dataset to continue.")
    st.stop()

# Auto-clean currency columns
for col in df.columns:
    if df[col].dtype == "object" or pd.api.types.is_string_dtype(df[col]):
        sample_str = df[col].dropna().astype(str).head(30)
        if len(sample_str) > 0 and sample_str.str.contains(r"^[$£€]?\s*\d+", regex=True).mean() > 0.5:
            try:
                df[col] = df[col].astype(str).str.replace(r"[$£€,]", "", regex=True).str.strip().astype(float)
            except Exception:
                pass

total_rows = df.shape[0]

# Filter for Chart-Capable Columns Only
excluded_keywords = ["id", "url", "image", "picture", "description", "summary", "notes", "transit", "comments", "amenities"]

def is_chartable_column(col_name: str) -> bool:
    col_lower = col_name.lower().strip()
    if col_lower == "id" or col_lower.endswith("_id") or col_lower.startswith("id_"):
        return False
    if any(k in col_lower for k in excluded_keywords):
        return False
    return True

numeric_cols = [
    col for col in df.select_dtypes(include=["number"]).columns
    if is_chartable_column(col) and df[col].nunique() > 1
]

categorical_cols = [
    col for col in df.select_dtypes(include=["str", "category", "bool"]).columns
    if is_chartable_column(col) and 1 < df[col].nunique() <= 40
]

all_chartable_cols = numeric_cols + categorical_cols

# Dashboard View Selector (Includes Dedicated AI Explainer Bot Mode)
st.sidebar.markdown("---")
st.sidebar.markdown("### 📌 Navigation Mode")

dashboard_mode = st.sidebar.radio(
    "Select View:",
    [
        "📈 Interactive Plots (Plotly)",
        "🎨 Statistical Plots (Seaborn)",
        "🗺️ Geographic Map (Plotly)",
        "📋 Dataset Overview",
        "💡 Concept Explainer & Industry Guide"
    ]
)

# Determine if filters must be locked
is_filters_locked = dashboard_mode in ["🗺️ Geographic Map (Plotly)", "📋 Dataset Overview", "💡 Concept Explainer & Industry Guide"]

# Optional Dataset Filters (Locked on Geographic View, Data Overview, and Bot)
with st.sidebar.expander("🔍 Optional Dataset Filters", expanded=False):
    if is_filters_locked:
        st.info("🔒 Filters are disabled for this view.")
        
    if len(numeric_cols) > 0:
        selected_num_col = st.selectbox(
            "Filter by Numeric Range:",
            ["None"] + numeric_cols,
            disabled=is_filters_locked
        )
        
        if not is_filters_locked and selected_num_col != "None":
            col_min = float(df[selected_num_col].min())
            col_max = float(df[selected_num_col].max())
            
            if pd.notna(col_min) and pd.notna(col_max) and col_min < col_max:
                range_values = st.slider(
                    f"Range for {selected_num_col}:",
                    min_value=col_min,
                    max_value=col_max,
                    value=(col_min, col_max),
                    disabled=is_filters_locked
                )
                df = df[(df[selected_num_col] >= range_values[0]) & (df[selected_num_col] <= range_values[1])]
                st.caption(f"Active Range: **{range_values[0]:.2f}** to **{range_values[1]:.2f}**")

    if len(categorical_cols) > 0:
        cat_filter = st.selectbox(
            "Filter by Category:",
            ["None"] + categorical_cols,
            disabled=is_filters_locked
        )
        
        if not is_filters_locked and cat_filter != "None":
            unique_vals = df[cat_filter].dropna().unique().tolist()
            selected_vals = st.multiselect(
                f"Select {cat_filter} values:",
                options=unique_vals,
                default=unique_vals,
                disabled=is_filters_locked
            )
            if selected_vals:
                df = df[df[cat_filter].isin(selected_vals)]

st.sidebar.caption(f"📊 Showing **{df.shape[0]:,}** of **{total_rows:,}** rows")

if len(df) == 0:
    st.warning("⚠️ No data matches the selected filters. Please adjust the sidebar filters.")
    st.stop()

st.sidebar.markdown("---")

# Variable to track active chart for Data Assistant
active_chart_for_bot = "Scatter Plot"

# View 1: Interactive Plots (Plotly)
if dashboard_mode == "📈 Interactive Plots (Plotly)":
    plotly_choice = st.sidebar.selectbox(
        "Select Chart Type:",
        ["Scatter Plot", "Bar Chart", "Histogram", "Line Chart"]
    )
    active_chart_for_bot = plotly_choice
    
    st.subheader(f"📈 Interactive Visualization: {plotly_choice}")
    
    if plotly_choice == "Scatter Plot":
        col_x_opts = numeric_cols if len(numeric_cols) > 0 else all_chartable_cols
        col_y_opts = numeric_cols if len(numeric_cols) > 1 else all_chartable_cols
        
        if len(col_x_opts) > 0 and len(col_y_opts) > 0:
            c1, c2, c3 = st.columns(3)
            with c1:
                col_x = st.selectbox("Select X-Axis:", col_x_opts, index=0)
            with c2:
                default_y_idx = 1 if len(col_y_opts) > 1 else 0
                col_y = st.selectbox("Select Y-Axis:", col_y_opts, index=default_y_idx)
            with c3:
                color_option = st.selectbox("Color / Hue (Optional):", [None] + categorical_cols)
            
            fig = px.scatter(
                df,
                x=col_x,
                y=col_y,
                color=color_option,
                title=f"Scatter Analysis: {col_x} vs {col_y}",
                color_discrete_sequence=px.colors.qualitative.Prism
            )
            fig.update_layout(margin=dict(l=20, r=20, t=50, b=20), height=520)
            st.plotly_chart(fig, width="stretch")
            render_bot_guidance("Scatter Plot")
        else:
            st.warning("No chartable columns available in this dataset for a scatter plot.")

    elif plotly_choice == "Bar Chart":
        if len(categorical_cols) > 0 and len(numeric_cols) > 0:
            c1, c2 = st.columns(2)
            with c1:
                cat_x = st.selectbox("Categorical Column (X):", categorical_cols)
            with c2:
                num_y = st.selectbox("Numeric Column (Y - Average):", numeric_cols)
            
            grouped_df = df.groupby(cat_x)[num_y].mean().reset_index()
            fig = px.bar(
                grouped_df,
                x=cat_x,
                y=num_y,
                title=f"Average {num_y} grouped by {cat_x}",
                color=num_y,
                color_continuous_scale="Blues"
            )
            fig.update_layout(margin=dict(l=20, r=20, t=50, b=20), height=520)
            st.plotly_chart(fig, width="stretch")
            render_bot_guidance("Bar Chart")
        else:
            st.warning("Requires at least 1 categorical and 1 numeric feature.")

    elif plotly_choice == "Histogram":
        if len(all_chartable_cols) > 0:
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                hist_x = st.selectbox("Select X-Axis:", all_chartable_cols, index=0)
            with c2:
                hist_y = st.selectbox("Select Y-Axis (Optional):", [None] + numeric_cols)
            with c3:
                hist_color = st.selectbox("Color / Hue (Optional):", [None] + categorical_cols)
            with c4:
                bins_count = st.slider("Number of bins:", 5, 50, 25)
            
            histfunc = "avg" if hist_y is not None else "count"
            
            fig = px.histogram(
                df,
                x=hist_x,
                y=hist_y,
                color=hist_color,
                nbins=bins_count,
                histfunc=histfunc,
                title=f"Distribution Histogram: {hist_x}" + (f" vs {hist_y} ({histfunc})" if hist_y else " (Frequency)"),
                barmode="overlay",
                color_discrete_sequence=px.colors.qualitative.Prism
            )
            fig.update_layout(margin=dict(l=20, r=20, t=50, b=20), height=520)
            st.plotly_chart(fig, width="stretch")
            render_bot_guidance("Histogram")
        else:
            st.warning("No chartable columns available in this dataset for a histogram.")

    elif plotly_choice == "Line Chart":
        col_x_opts = numeric_cols if len(numeric_cols) > 0 else all_chartable_cols
        col_y_opts = numeric_cols if len(numeric_cols) > 1 else all_chartable_cols
        
        if len(col_x_opts) > 0 and len(col_y_opts) > 0:
            c1, c2 = st.columns(2)
            with c1:
                line_x = st.selectbox("Select X-Axis:", col_x_opts, index=0)
            with c2:
                default_y = 1 if len(col_y_opts) > 1 else 0
                line_y = st.selectbox("Select Y-Axis:", col_y_opts, index=default_y)
            
            fig = px.line(
                df,
                x=line_x,
                y=line_y,
                title=f"Trend Line: {line_x} vs {line_y}"
            )
            fig.update_layout(margin=dict(l=20, r=20, t=50, b=20), height=520)
            st.plotly_chart(fig, width="stretch")
            render_bot_guidance("Line Chart")
        else:
            st.warning("No chartable columns available in this dataset for a line chart.")

# View 2: Statistical Plots (Seaborn)
elif dashboard_mode == "🎨 Statistical Plots (Seaborn)":
    seaborn_choice = st.sidebar.selectbox(
        "Select Chart Type:",
        ["Correlation Heatmap", "Box Plot", "Histogram with KDE"]
    )
    active_chart_for_bot = seaborn_choice
    
    st.subheader(f"🎨 Statistical Analysis: {seaborn_choice}")
    sns.set_theme(style="whitegrid", rc={"axes.edgecolor": "#CBD5E1", "grid.color": "#F1F5F9"})
    
    if seaborn_choice == "Correlation Heatmap":
        if len(numeric_cols) >= 2:
            palette = st.sidebar.selectbox("Color Palette:", ["coolwarm", "viridis", "mako", "Blues"])
            fig, ax = plt.subplots(figsize=(10, 5.5))
            corr = df[numeric_cols].corr()
            sns.heatmap(corr, annot=True, cmap=palette, fmt=".2f", ax=ax, linewidths=0.5, cbar_kws={'shrink': 0.8})
            ax.set_title("Pearson Correlation Matrix", fontsize=14, weight='bold', pad=12)
            st.pyplot(fig)
            plt.close(fig)
            render_bot_guidance("Correlation Heatmap")
        else:
            st.warning("Correlation requires at least 2 numeric columns.")

    elif seaborn_choice == "Box Plot":
        if len(numeric_cols) > 0:
            c1, c2 = st.columns(2)
            with c1:
                box_num = st.selectbox("Select Numeric Column (Y):", numeric_cols)
            with c2:
                box_cat = st.selectbox("Select Grouping Column (X, optional):", [None] + categorical_cols)
            
            fig, ax = plt.subplots(figsize=(10, 5))
            if box_cat is None:
                sns.boxplot(y=df[box_num], ax=ax, color="#3B82F6", width=0.4)
                ax.set_title(f"Box Plot Distribution of {box_num}", fontsize=13, weight='bold')
            else:
                sns.boxplot(x=df[box_cat], y=df[box_num], hue=df[box_cat], ax=ax, palette="Set2", legend=False)
                ax.set_title(f"{box_num} Distribution Across {box_cat}", fontsize=13, weight='bold')
                plt.xticks(rotation=40, ha='right')
            sns.despine()
            st.pyplot(fig)
            plt.close(fig)
            render_bot_guidance("Box Plot")
        else:
            st.warning("No numeric features available.")

    elif seaborn_choice == "Histogram with KDE":
        if len(all_chartable_cols) > 0:
            c1, c2, c3 = st.columns(3)
            with c1:
                col_x = st.selectbox("Select X-Axis:", all_chartable_cols, index=0)
            with c2:
                col_y = st.selectbox("Select Y-Axis (Optional):", [None] + numeric_cols)
            with c3:
                hue_opt = st.selectbox("Color / Hue (Optional):", [None] + categorical_cols)
            
            fig, ax = plt.subplots(figsize=(10, 5))
            if col_y is None:
                sns.histplot(data=df, x=col_x, hue=hue_opt, kde=True, ax=ax, palette="Set2" if hue_opt else None, alpha=0.6)
                ax.set_title(f"Kernel Density & Histogram of {col_x}", fontsize=13, weight='bold')
            else:
                sns.histplot(data=df, x=col_x, y=col_y, hue=hue_opt, ax=ax, cbar=True)
                ax.set_title(f"2D Density Distribution: {col_x} vs {col_y}", fontsize=13, weight='bold')
            sns.despine()
            st.pyplot(fig)
            plt.close(fig)
            render_bot_guidance("Histogram with KDE")
        else:
            st.warning("No chartable columns available in this dataset for KDE histogram analysis.")

# View 3: Geographic Map (Plotly)
elif dashboard_mode == "🗺️ Geographic Map (Plotly)":
    active_chart_for_bot = "Geographic Map"
    st.sidebar.markdown("### ⚙️ Map Settings")
    
    lat_cols = [c for c in df.columns if c.lower() in ["latitude", "lat"]]
    lon_cols = [c for c in df.columns if c.lower() in ["longitude", "lon", "lng"]]
    room_type_cols = [c for c in categorical_cols if any(k in c.lower() for k in ["room_type", "room", "property", "type"])]

    map_style = st.sidebar.radio(
        "Choose Map Type:",
        ["Fast City Map (Instant)", "World Geographic Map (3D Globe)"]
    )

    default_color = room_type_cols[0] if len(room_type_cols) > 0 else (categorical_cols[0] if len(categorical_cols) > 0 else None)
    color_options = [None] + categorical_cols
    default_idx = color_options.index(default_color) if default_color in color_options else 0
    selected_color = st.sidebar.selectbox("Category Column for Color:", color_options, index=default_idx)

    if len(lat_cols) > 0 and len(lon_cols) > 0:
        lat_col = lat_cols[0]
        lon_col = lon_cols[0]
        sample_df = df.dropna(subset=[lat_col, lon_col])
        if len(sample_df) > 1000:
            sample_df = sample_df.sample(1000, random_state=42)
            st.caption("⚡ Showing 1,000 sampled listings for smooth performance.")
    else:
        lat_col = "Latitude"
        lon_col = "Longitude"
        selected_color = "Room Type"
        sample_df = pd.DataFrame({
            "Name": ["Cosy Flat London", "Spacious Room Camden", "Shared Studio Soho"],
            "Latitude": [51.5074, 51.5150, 51.4980],
            "Longitude": [-0.1278, -0.1410, -0.1150],
            "Price": ["£120", "£65", "£35"],
            "Neighbourhood": ["Westminster", "Camden", "Soho"],
            "Minimum Nights": [2, 1, 3],
            "Number of Reviews": [45, 12, 8],
            "Room Type": ["Entire home/apt", "Private room", "Shared room"]
        })

    name_candidates = [c for c in sample_df.columns if c.lower() in ["name", "listing_name", "title", "property_name"]]
    hover_name_col = name_candidates[0] if len(name_candidates) > 0 else None

    hover_dict = {
        lat_col: False,
        lon_col: False
    }

    for col in sample_df.columns:
        if "group" in col.lower():
            hover_dict[col] = False

    for field in ["room_type", "price", "neighbourhood", "minimum_nights", "number_of_reviews"]:
        exact = [c for c in sample_df.columns if c.lower() == field]
        if exact:
            hover_dict[exact[0]] = True
        elif field == "neighbourhood":
            n_match = [c for c in sample_df.columns if "neighbourhood" in c.lower() and "group" not in c.lower()]
            if n_match:
                hover_dict[n_match[0]] = True
        elif field == "number_of_reviews":
            r_match = [c for c in sample_df.columns if "review" in c.lower() and "score" not in c.lower() and "per" not in c.lower()]
            if r_match:
                hover_dict[r_match[0]] = True

    color_palette = [
        ("🔴", "#EF4444"),
        ("🔵", "#2563EB"),
        ("🟢", "#10B981"),
        ("🟣", "#8B5CF6"),
        ("🟠", "#F97316"),
        ("🟡", "#FBBF24"),
    ]

    unique_types = []
    color_mapping = {}

    if selected_color and selected_color in sample_df.columns:
        st.sidebar.markdown(f"**Filter {selected_color}:**")
        unique_types = sample_df[selected_color].dropna().unique().tolist()
        
        for idx, r_type in enumerate(unique_types):
            emoji, hex_code = color_palette[idx % len(color_palette)]
            color_mapping[r_type] = hex_code

        selected_types = []
        for i, r_type in enumerate(unique_types):
            emoji, _ = color_palette[i % len(color_palette)]
            checked = st.sidebar.checkbox(f"{emoji} {r_type}", value=True, key=f"chk_side_{r_type}")
            if checked:
                selected_types.append(r_type)
        
        sample_df = sample_df[sample_df[selected_color].isin(selected_types)]

    if len(sample_df) == 0:
        st.warning("⚠️ No room types selected. Please check at least one box in the sidebar.")
        st.stop()

    center_lat = float(sample_df[lat_col].median())
    center_lon = float(sample_df[lon_col].median())
    map_title = f"London Property Map ({len(sample_df):,} properties)"

    st.subheader(f"🗺️ {map_title}")
    st.caption("Hover over points to see: room_type, price, neighbourhood, minimum_nights, and number_of_reviews.")

    if map_style.startswith("Fast"):
        if hasattr(px, "scatter_map"):
            fig_map = px.scatter_map(
                sample_df,
                lat=lat_col,
                lon=lon_col,
                color=selected_color,
                hover_name=hover_name_col,
                hover_data=hover_dict,
                zoom=10,
                center=dict(lat=center_lat, lon=center_lon),
                map_style="open-street-map",
                title=map_title,
                color_discrete_map=color_mapping
            )
        elif hasattr(px, "scatter_mapbox"):
            fig_map = px.scatter_mapbox(
                sample_df,
                lat=lat_col,
                lon=lon_col,
                color=selected_color,
                hover_name=hover_name_col,
                hover_data=hover_dict,
                zoom=10,
                center=dict(lat=center_lat, lon=center_lon),
                mapbox_style="open-street-map",
                title=map_title,
                color_discrete_map=color_mapping
            )
        else:
            fig_map = px.scatter_geo(
                sample_df,
                lat=lat_col,
                lon=lon_col,
                color=selected_color,
                hover_name=hover_name_col,
                hover_data=hover_dict,
                scope="europe",
                title=map_title,
                color_discrete_map=color_mapping
            )

        fig_map.update_traces(marker=dict(size=8, opacity=0.85))
        fig_map.update_layout(showlegend=False, margin=dict(l=0, r=0, t=40, b=0), height=550)
        st.plotly_chart(fig_map, width="stretch")

    else:
        fig_map = px.scatter_geo(
            sample_df,
            lat=lat_col,
            lon=lon_col,
            color=selected_color,
            hover_name=hover_name_col,
            hover_data=hover_dict,
            projection="orthographic",
            title=f"3D World Globe ({len(sample_df):,} properties)",
            color_discrete_map=color_mapping
        )
        fig_map.update_traces(marker=dict(size=6, opacity=0.85))
        fig_map.update_geos(
            showcoastlines=True,
            showcountries=True,
            showocean=True,
            oceancolor="#EAF2F8",
            landcolor="#F4F6F7",
            showlakes=True,
            lakecolor="#EAF2F8"
        )
        fig_map.update_layout(showlegend=False, margin=dict(l=0, r=0, t=40, b=0), height=550)
        st.plotly_chart(fig_map, width="stretch")

    render_bot_guidance("Geographic Map")

# View 4: Dataset Overview (Whole Dataset & Cleaned Data Pipeline)
elif dashboard_mode == "📋 Dataset Overview":
    active_chart_for_bot = "Dataset Overview"
    st.subheader(f"📋 Dataset Inspection & Hygiene: {selected_file}")
    
    is_missing_row = df.isnull().any(axis=1)
    missing_rows_df = df[is_missing_row]
    clean_count_preview = len(df.dropna())
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", f"{len(df):,}")
    with col2:
        st.metric("Total Attributes", f"{df.shape[1]}")
    with col3:
        st.metric("Rows with Nulls", f"{len(missing_rows_df):,}")
    with col4:
        st.metric("Complete Records", f"{clean_count_preview:,}")

    st.markdown("---")
    
    tab_all, tab_missing, tab_clean, tab_stats = st.tabs([
        "📋 Whole Dataset",
        f"⚠️ Rows with Missing Values ({len(missing_rows_df):,})",
        "✅ Cleaned Data Pipeline",
        "📊 Descriptive Statistics"
    ])
    
    with tab_all:
        st.markdown(f"**Full Dataset View ({len(df):,} rows × {df.shape[1]} columns):**")
        st.dataframe(df, width="stretch")
        render_bot_guidance("Dataset Overview")
    
    with tab_missing:
        st.markdown(f"**All Rows Containing Missing (Null) Values ({len(missing_rows_df):,} rows):**")
        if len(missing_rows_df) > 0:
            st.dataframe(missing_rows_df, width="stretch")
            
            st.markdown("---")
            st.markdown("#### Missing Values Count per Feature:")
            null_summary = df.isnull().sum()
            null_summary_df = pd.DataFrame({
                "Feature": null_summary.index,
                "Missing Values Count": null_summary.values,
                "Percentage (%)": (null_summary.values / len(df) * 100).round(2)
            })
            st.dataframe(null_summary_df[null_summary_df["Missing Values Count"] > 0], width="stretch")
        else:
            st.success("🎉 No missing values found in this dataset! All rows are 100% complete.")
        render_bot_guidance("Dataset Overview")
            
    with tab_clean:
        st.markdown("### 🧹 Cleaned & Preprocessed Data Pipeline")
        st.caption(
            "Implements column hygiene, derived feature engineering, missing-value imputation (`fillna(mean)`), "
            "`SelectKBest (chi2)` feature selection, and `train_test_split`."
        )

        # Stage 1: Structural Hygiene & Column Subsetting
        st.markdown("#### 1. Structural Hygiene & Column Subsetting")
        c_opt1, c_opt2, c_opt3 = st.columns(3)
        with c_opt1:
            drop_empty_cols = st.checkbox("Drop 100%-Empty Columns", value=True, key="clean_drop_empty_cols")
        with c_opt2:
            drop_dups = st.checkbox("Purge Duplicate Rows", value=True, key="clean_drop_dups")
        with c_opt3:
            reset_index = st.checkbox("Reset Row Index", value=True, key="clean_reset_index")

        cleaned_df = df.copy()
        dropped_empty_cols = []
        if drop_empty_cols:
            cleaned_df, dropped_empty_cols = drop_all_null_columns(cleaned_df)
            if dropped_empty_cols:
                st.info(f"Dropped {len(dropped_empty_cols)} all-null column(s): `{', '.join(dropped_empty_cols)}`")

        dup_count = int(cleaned_df.duplicated().sum())
        if drop_dups and dup_count > 0:
            cleaned_df = cleaned_df.drop_duplicates()

        # Stage 2: Feature Engineering (e.g., FamilySize = sibsp + parch + 1)
        st.markdown("#### 2. Feature Engineering (Derived Features)")
        eng_state_key = f"engineered_features_{selected_file}"
        if eng_state_key not in st.session_state:
            st.session_state[eng_state_key] = []

        family_cols = find_family_size_columns(cleaned_df)
        if family_cols is not None:
            sibsp_col, parch_col = family_cols
            already_added = any(spec["name"] == "FamilySize" for spec in st.session_state[eng_state_key])
            if not already_added and "FamilySize" not in cleaned_df.columns:
                if st.button(
                    f"➕ Create `FamilySize = {sibsp_col} + {parch_col} + 1` (Lab 05 Preset)",
                    key="btn_add_familysize",
                ):
                    st.session_state[eng_state_key].append({
                        "name": "FamilySize",
                        "col_a": sibsp_col,
                        "op": "+",
                        "col_b": parch_col,
                        "offset": 1.0,
                    })
                    st.rerun()

        num_for_eng = cleaned_df.select_dtypes(include=["number"]).columns.tolist()
        if len(num_for_eng) >= 2:
            with st.expander("🛠️ Build Custom Derived Feature (`col_a <op> col_b + offset`)", expanded=False):
                fe_c1, fe_c2, fe_c3, fe_c4, fe_c5 = st.columns([1.4, 1.2, 0.7, 1.2, 0.9])
                with fe_c1:
                    new_feat_name = st.text_input("New Column Name", value="CombinedFeature", key="fe_name")
                with fe_c2:
                    fe_col_a = st.selectbox("Column A", num_for_eng, index=0, key="fe_col_a")
                with fe_c3:
                    fe_op = st.selectbox("Op", ["+", "-", "*", "/"], index=0, key="fe_op")
                with fe_c4:
                    fe_col_b = st.selectbox("Column B", num_for_eng, index=1, key="fe_col_b")
                with fe_c5:
                    fe_offset = st.number_input("Offset", value=0.0, step=1.0, key="fe_offset")

                b1, b2 = st.columns([1, 1])
                with b1:
                    if st.button("➕ Add Engineered Feature", key="btn_add_custom_fe"):
                        clean_name = new_feat_name.strip()
                        if not clean_name:
                            st.warning("Provide a non-empty feature name.")
                        else:
                            st.session_state[eng_state_key] = [
                                s for s in st.session_state[eng_state_key] if s["name"] != clean_name
                            ]
                            st.session_state[eng_state_key].append({
                                "name": clean_name,
                                "col_a": fe_col_a,
                                "op": fe_op,
                                "col_b": fe_col_b,
                                "offset": float(fe_offset),
                            })
                            st.rerun()
                with b2:
                    if st.session_state[eng_state_key] and st.button("🗑️ Clear Engineered Features", key="btn_clear_fe"):
                        st.session_state[eng_state_key] = []
                        st.rerun()

        for spec in st.session_state[eng_state_key]:
            if spec["col_a"] in cleaned_df.columns and spec["col_b"] in cleaned_df.columns:
                cleaned_df = add_engineered_feature(
                    cleaned_df,
                    new_col=spec["name"],
                    col_a=spec["col_a"],
                    col_b=spec["col_b"],
                    operator=spec["op"],
                    offset=spec["offset"],
                )

        if st.session_state[eng_state_key]:
            applied_desc = ", ".join(
                f"`{s['name']} = {s['col_a']} {s['op']} {s['col_b']}" + (f" + {s['offset']:g}`" if s["offset"] != 0 else "`")
                for s in st.session_state[eng_state_key]
            )
            st.success(f"Applied engineered features: {applied_desc}")

        # Column subset selector (matching df[['age', 'fare', ...]])
        all_available_cols = list(cleaned_df.columns)
        retained_cols = st.multiselect(
            "Retain Columns (Feature & Target Subset):",
            options=all_available_cols,
            default=all_available_cols,
            key=f"clean_retain_cols_{selected_file}",
        )
        if retained_cols:
            cleaned_df = cleaned_df[retained_cols].copy()
        else:
            st.warning("⚠️ Please select at least one column to retain; showing all columns.")

        # Stage 3: Missing Value Imputation (Mean Imputation default from Lab 05)
        st.markdown("#### 3. Missing Value Handling & Imputation (`fillna`)")
        imp_c1, imp_c2 = st.columns(2)
        numeric_strategy_labels = {
            "Mean Imputation — fillna(mean) [Lab 05]": "mean",
            "Median Imputation — fillna(median)": "median",
            "Zero Imputation — fillna(0)": "zero",
            "Drop Rows with Null Numeric Values": "drop_rows",
            "Keep Numeric Nulls As-Is": "none",
        }
        categorical_strategy_labels = {
            "Mode Imputation (Most Frequent)": "mode",
            "Fill with 'Missing'": "missing_label",
            "Drop Rows with Null Categorical Values": "drop_rows",
            "Keep Categorical Nulls As-Is": "none",
        }
        with imp_c1:
            num_strat_label = st.selectbox(
                "Numeric Missing Value Strategy:",
                list(numeric_strategy_labels.keys()),
                index=0,
                key="clean_num_imputation",
            )
        with imp_c2:
            cat_strat_label = st.selectbox(
                "Categorical Missing Value Strategy:",
                list(categorical_strategy_labels.keys()),
                index=0,
                key="clean_cat_imputation",
            )

        cleaned_df, imputation_logs = impute_missing_values(
            cleaned_df,
            numeric_strategy=numeric_strategy_labels[num_strat_label],
            categorical_strategy=categorical_strategy_labels[cat_strat_label],
        )
        if imputation_logs:
            with st.expander(f"📋 Imputation Audit Log ({len(imputation_logs)} column action(s))", expanded=False):
                st.dataframe(pd.DataFrame(imputation_logs), width="stretch")

        # Stage 4: Statistical Feature Selection (SelectKBest with chi2)
        st.markdown("#### 4. Statistical Feature Selection (`SelectKBest`)")
        clean_num_cols = [
            c for c in cleaned_df.select_dtypes(include=["number"]).columns
            if not pd.api.types.is_bool_dtype(cleaned_df[c])
        ]
        all_clean_cols = list(cleaned_df.columns)

        enable_fs = st.checkbox(
            "Run SelectKBest Feature Selection (`chi2` / ANOVA)",
            value=False,
            key="clean_enable_selectkbest",
        )

        selected_target_col = None
        fs_result = None
        if enable_fs:
            if len(clean_num_cols) < 1 or len(all_clean_cols) < 2:
                st.warning("Feature selection requires at least 1 numeric feature column and 1 target column.")
            else:
                fs_c1, fs_c2, fs_c3 = st.columns(3)
                with fs_c1:
                    default_target = next(
                        (c for c in all_clean_cols if c.lower() in {"survived", "target", "label", "class"}),
                        all_clean_cols[-1],
                    )
                    selected_target_col = st.selectbox(
                        "Target Column (y):",
                        options=all_clean_cols,
                        index=all_clean_cols.index(default_target),
                        key=f"fs_target_{selected_file}",
                    )
                candidate_features = [c for c in clean_num_cols if c != selected_target_col]
                with fs_c2:
                    score_method = st.selectbox(
                        "Score Function:",
                        options=["chi2", "f_classif", "f_regression"],
                        index=0,
                        key="fs_score_method",
                    )
                with fs_c3:
                    max_k = len(candidate_features)
                    if max_k > 1:
                        k_features = st.slider(
                            "Top k Features:",
                            min_value=1,
                            max_value=max_k,
                            value=min(3, max_k),
                            key=f"fs_k_{selected_file}_{max_k}",
                        )
                    else:
                        k_features = 1
                        st.number_input(
                            "Top k Features:",
                            min_value=1,
                            max_value=1,
                            value=1,
                            disabled=True,
                            key=f"fs_k_single_{selected_file}",
                        )

                fs_features = st.multiselect(
                    "Candidate Numeric Features (X):",
                    options=candidate_features,
                    default=candidate_features,
                    key=f"fs_features_{selected_file}_{selected_target_col}",
                )
                apply_fs_filter = st.checkbox(
                    "Filter Output Dataset to Selected Top-k Features (+ Target)",
                    value=True,
                    key="fs_apply_filter",
                )

                if fs_features:
                    try:
                        fs_result = select_k_best_features(
                            cleaned_df[fs_features],
                            cleaned_df[selected_target_col],
                            k=k_features,
                            score_method=score_method,
                            make_non_negative=True,
                            bin_continuous_target=True,
                        )
                        for note in fs_result["notes"]:
                            st.info(note)
                        st.success(f"Selected Top-{len(fs_result['selected_features'])} Features: `{fs_result['selected_features']}`")
                        st.dataframe(fs_result["scores_df"], width="stretch")

                        # Optional LogisticRegression comparison from Lab 05 (Cells 9-17)
                        if score_method in {"chi2", "f_classif"}:
                            model_cmp = evaluate_logistic_comparison(
                                cleaned_df[fs_features],
                                fs_result["X_selected"],
                                cleaned_df[selected_target_col],
                            )
                            if model_cmp is not None:
                                with st.expander("📈 Preprocessing Validation: Logistic Regression (All vs. Selected Features)", expanded=False):
                                    mc1, mc2, mc3 = st.columns(3)
                                    mc1.metric("All Features Accuracy", f"{model_cmp['accuracy_all']:.4f}")
                                    mc2.metric("Selected Features Accuracy", f"{model_cmp['accuracy_selected']:.4f}")
                                    mc3.metric("Split (Train / Test)", f"{model_cmp['train_rows']} / {model_cmp['test_rows']}")

                        if apply_fs_filter:
                            cleaned_df = pd.concat(
                                [fs_result["X_selected"], fs_result["y_clean"].rename(selected_target_col)],
                                axis=1,
                            )
                    except ValueError as err:
                        st.warning(f"Feature selection skipped: {err}")
                else:
                    st.warning("Select at least one numeric feature for `SelectKBest`.")

        if reset_index:
            cleaned_df = cleaned_df.reset_index(drop=True)

        # Stage 5: Train / Test Split & Export
        st.markdown("#### 5. Final Output & Train/Test Split")
        enable_split = st.checkbox(
            "Generate 80/20 Train/Test Split (`train_test_split`, random_state=42)",
            value=False,
            key="clean_enable_split",
        )
        test_ratio = 0.2
        if enable_split:
            test_ratio = st.slider("Test Split Ratio:", min_value=0.1, max_value=0.4, value=0.2, step=0.05, key="clean_test_ratio")

        m1, m2, m3, m4 = st.columns(4)
        with m1:
            st.metric("Cleaned Rows", f"{len(cleaned_df):,}")
        with m2:
            st.metric("Retained Columns", f"{cleaned_df.shape[1]}")
        with m3:
            st.metric("Duplicates Dropped", f"{dup_count if drop_dups else 0:,}")
        with m4:
            st.metric("Remaining Nulls", f"{int(cleaned_df.isnull().sum().sum()):,}")

        st.markdown("---")
        st.dataframe(cleaned_df, width="stretch")

        if enable_split and len(cleaned_df) < 5:
            st.warning("⚠️ At least 5 rows are required to perform a train/test split.")
        if enable_split and len(cleaned_df) >= 5:
            train_df, test_df = split_train_test(cleaned_df, test_size=test_ratio, random_state=42)
            sp1, sp2 = st.columns(2)
            sp1.metric("Training Rows", f"{len(train_df):,}")
            sp2.metric("Test Rows", f"{len(test_df):,}")

            dl1, dl2, dl3 = st.columns(3)
            with dl1:
                st.download_button(
                    label="📥 Download Cleaned Dataset (CSV)",
                    data=cleaned_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"cleaned_{selected_file}",
                    mime="text/csv",
                )
            with dl2:
                st.download_button(
                    label="📥 Download Train Split (CSV)",
                    data=train_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"train_{selected_file}",
                    mime="text/csv",
                )
            with dl3:
                st.download_button(
                    label="📥 Download Test Split (CSV)",
                    data=test_df.to_csv(index=False).encode("utf-8"),
                    file_name=f"test_{selected_file}",
                    mime="text/csv",
                )
        else:
            csv_file = cleaned_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Cleaned Dataset (CSV)",
                data=csv_file,
                file_name=f"cleaned_{selected_file}",
                mime="text/csv",
            )
        render_bot_guidance("Dataset Overview")

    with tab_stats:
        st.markdown("#### Mathematical & Statistical Distribution Summary:")
        if len(numeric_cols) > 0:
            st.dataframe(df[numeric_cols].describe(), width="stretch")
        else:
            st.dataframe(df.describe(), width="stretch")
        render_bot_guidance("Descriptive Statistics")

# View 5: Concept Explainer & Industry Guide
elif dashboard_mode == "💡 Concept Explainer & Industry Guide":
    st.subheader("💡 Visualizations & Concepts Guide")
    st.caption("Plain-language explanations, intuition, and industrial applications for all visualizations.")
    
    st.markdown("""
    <div class="concept-card">
        <div style="display: flex; align-items: center; gap: 12px;">
            <span style="font-size: 26px;">📊</span>
            <div>
                <div style="font-size: 1.05rem; font-weight: 600;">Data Science Methodology & Concept Reference</div>
                <div style="font-size: 0.85rem; opacity: 0.8; margin-top: 2px;">Comprehensive statistical foundations, interpretation standards, and enterprise applications.</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("### 📚 Statistical & Visualization Concept Reference")
    
    concept_list = list(BOT_KNOWLEDGE.keys())
    selected_concept = st.selectbox(
        "Select a Visualization or Analysis Methodology to Inspect:",
        concept_list,
        index=0
    )
    
    c_info = BOT_KNOWLEDGE[selected_concept]
    
    st.markdown(f"#### 📊 {c_info['title']}")
    st.info(f"🎯 **Core Objective:** {c_info['summary']}")
    
    col_a, col_b = st.columns([1.1, 0.9])
    with col_a:
        st.markdown("**📈 Statistical Interpretation Guidelines:**")
        st.write(c_info["how_to_read"])
        st.markdown(f"💡 **Practitioner Best Practice:** {c_info['student_tip']}")
    
    with col_b:
        st.markdown("**🏢 Enterprise & Industry Use Cases:**")
        for u in c_info["industry_uses"]:
            st.markdown(f"- {u}")
            
    st.markdown("---")
    st.markdown("### 💬 Data Science Assistant")
    st.caption("Interactive technical consultation on statistical methodology, distribution diagnostics, and exploratory data analysis.")
    
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {"role": "assistant", "content": "Welcome. I am your Data Science Assistant. Ask any technical question regarding statistical properties, outlier detection criteria, multicollinearity screening, or visualization selection."}
        ]
        
    st.markdown("**Recommended Technical Queries:**")
    p1, p2, p3, p4 = st.columns(4)
    quick_query = None
    if p1.button("📦 Outlier Detection & IQR"):
        quick_query = "Explain Box Plots and Outliers"
    if p2.button("🔥 Correlation & Multicollinearity"):
        quick_query = "Explain Correlation Matrix and Heatmaps"
    if p3.button("🏢 Real Estate Valuation Models"):
        quick_query = "How is exploratory data analysis used in real estate and property valuation?"
    if p4.button("🧹 Data Quality & Imputation Standards"):
        quick_query = "Why is systematic data cleaning and null handling critical in production ML?"
        
    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"], avatar="🤖" if msg["role"] == "assistant" else "👤"):
            st.markdown(msg["content"])
            
    user_prompt = st.chat_input("Enter your technical question here (e.g., When should Median replace Mean?)...")
    active_prompt = quick_query if quick_query else user_prompt
    
    if active_prompt:
        st.session_state.chat_messages.append({"role": "user", "content": active_prompt})
        with st.chat_message("user", avatar="👤"):
            st.markdown(active_prompt)
            
        bot_reply = get_bot_response(active_prompt)
        st.session_state.chat_messages.append({"role": "assistant", "content": bot_reply})
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(bot_reply)

# Right-Corner Floating 'Ask Data Assistant' Button & Real Popup Chat
with st.popover("💬 Ask Data Assistant", help="Open Data Science Assistant for technical guidance"):
    st.markdown("""
    <div class="popover-header-card">
        <span style="font-size: 22px;">🤖</span>
        <div>
            <div style="font-weight: 600; font-size: 0.95rem;">Data Science Assistant</div>
            <div style="font-size: 0.76rem; opacity: 0.8;">Statistical analysis & exploratory interpretation</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Context notification showing which chart the user is on
    st.info(f"📍 **Active Visualization:** **{active_chart_for_bot}**")

    if "popup_chat_messages" not in st.session_state:
        st.session_state.popup_chat_messages = [
            {"role": "assistant", "content": f"Welcome. I am your Data Science Assistant. You are currently analyzing **{active_chart_for_bot}**.\n\nInquire about statistical properties, distribution characteristics, or enterprise applications."}
        ]

    # Quick prompt buttons
    st.markdown("**⚡ Quick Analysis Topics:**")
    btn_c1, btn_c2 = st.columns(2)
    selected_quick_q = None
    with btn_c1:
        if st.button(f"📊 Interpret {active_chart_for_bot}", key="popup_btn_active"):
            selected_quick_q = f"Explain {active_chart_for_bot}"
        if st.button("📦 Outliers & IQR Bounds", key="popup_btn_box"):
            selected_quick_q = "Explain Box Plots and Outliers"
        if st.button("🧹 Data Quality & Hygiene", key="popup_btn_clean"):
            selected_quick_q = "Why is systematic data cleaning and null handling critical in production ML?"
    with btn_c2:
        if st.button("🔥 Correlation Matrix", key="popup_btn_corr"):
            selected_quick_q = "Explain Correlation Matrix and Heatmaps"
        if st.button("🔢 Central Tendency & Dispersion", key="popup_btn_stats"):
            selected_quick_q = "Explain Mean vs Median"
        if st.button("🎯 Visualization Selection", key="popup_btn_select"):
            selected_quick_q = "Which chart should I pick for my analysis?"

    # Chat history display container
    for msg in st.session_state.popup_chat_messages:
        with st.chat_message(msg["role"], avatar="🤖" if msg["role"] == "assistant" else "👤"):
            st.markdown(msg["content"])

    if len(st.session_state.popup_chat_messages) > 1:
        if st.button("🔄 Clear History", key="popup_btn_clear"):
            st.session_state.popup_chat_messages = [
                {"role": "assistant", "content": f"Welcome. I am your Data Science Assistant. You are currently analyzing **{active_chart_for_bot}**.\n\nSelect an analytical topic above for technical guidance."}
            ]
            st.rerun()

    if selected_quick_q:
        st.session_state.popup_chat_messages.append({"role": "user", "content": selected_quick_q})
        bot_ans = get_bot_response(selected_quick_q)
        st.session_state.popup_chat_messages.append({"role": "assistant", "content": bot_ans})
        st.rerun()

st.markdown("---")
st.caption("M.Tech Data Science — Exploratory Data Analysis & Visualization Assignment | Seaborn & Plotly")


"""
Use this command to run the project , make sure you type this command in the terminal:
python -m streamlit run app.py
"""