import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st


# ------------------------------------------------------------
# Page configuration
# ------------------------------------------------------------
st.set_page_config(
    page_title="Acacus MNVR Relocation Sensitivity Simulator",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ------------------------------------------------------------
# Styling
# ------------------------------------------------------------
st.markdown(
    """
    <style>
        .main {background-color: #F7F9FB;}
        .block-container {padding-top: 1.8rem; padding-bottom: 3rem;}
        h1, h2, h3 {color: #0B1F33;}
        .small-note {font-size: 0.86rem; color: #5D6D7E; margin-top: -0.3rem;}
        .metric-card {
            background: white;
            border: 1px solid #E6EBF1;
            border-radius: 16px;
            padding: 18px 20px;
            min-height: 122px;
            box-shadow: 0 3px 12px rgba(16, 24, 40, 0.05);
        }
        .metric-label {font-size: 0.84rem; color: #5D6D7E; font-weight: 600; text-transform: uppercase; letter-spacing: .04em;}
        .metric-value {font-size: 1.75rem; font-weight: 800; color: #0B1F33; margin-top: 0.4rem;}
        .metric-sub {font-size: 0.85rem; color: #74879A; margin-top: 0.3rem;}
        .status-pill {
            display: inline-block;
            padding: 0.45rem 0.85rem;
            border-radius: 999px;
            color: white;
            font-weight: 800;
            letter-spacing: .02em;
        }
        .section-card {
            background: white;
            border: 1px solid #E6EBF1;
            border-radius: 18px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 3px 12px rgba(16, 24, 40, 0.04);
            margin-bottom: 1.2rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ------------------------------------------------------------
# Formatting helpers
# ------------------------------------------------------------
def usd(value: float, decimals: int = 0) -> str:
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return "N/A"
    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.{decimals}f}"


def pct(value: float, decimals: int = 1) -> str:
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return "N/A"
    return f"{100 * value:.{decimals}f}%"


def units(value: float) -> str:
    if value is None or (isinstance(value, float) and (math.isnan(value) or math.isinf(value))):
        return "N/A"
    return f"{value:,.0f} units"


def payback_text(value: float) -> str:
    if value is None or math.isnan(value) or math.isinf(value):
        return "No payback in 5 years"
    return f"{value:.2f} years"


def safe_div(numerator: float, denominator: float, fallback=np.nan) -> float:
    return numerator / denominator if denominator not in (0, None) else fallback


# ------------------------------------------------------------
# Financial model
# ------------------------------------------------------------
@dataclass
class ModelInputs:
    selling_price: float = 800.0
    variable_cogs: float = 450.0
    annual_units: float = 10000.0
    annual_growth: float = 0.10
    fixed_overhead: float = 420000.0
    sga: float = 270000.0
    phase_a_capex: float = 1100000.0
    phase_b_capex: float = 700000.0
    phase_c_capex: float = 350000.0
    tax_rate: float = 0.21
    discount_rate: float = 0.12
    useful_life: int = 5
    working_days: int = 220
    gross_margin_input: float = 350.0
    phase_selection: str = "Phase A + Phase B"


def active_capex_schedule(inputs: ModelInputs) -> Dict[int, float]:
    """Capex schedule by model year. Year 0 is upfront; years 1-5 are operating years."""
    schedule = {0: inputs.phase_a_capex, 1: 0.0, 2: 0.0}
    if "Phase B" in inputs.phase_selection:
        schedule[1] += inputs.phase_b_capex
    if "Phase C" in inputs.phase_selection:
        schedule[2] += inputs.phase_c_capex
    return schedule


def annual_depreciation_by_year(inputs: ModelInputs) -> Dict[int, float]:
    """Straight-line depreciation begins in the year the capex is placed in service."""
    capex = active_capex_schedule(inputs)
    dep = {year: 0.0 for year in range(1, 6)}
    life = max(1, int(inputs.useful_life))
    for placed_year, amount in capex.items():
        start_year = max(1, placed_year)
        for year in range(start_year, min(5, start_year + life - 1) + 1):
            dep[year] += amount / life
    return dep


def compute_irr(cash_flows: List[float]) -> float:
    """Robust IRR by scanning for a discount-rate sign change and bisection."""
    if not cash_flows or all(abs(cf) < 1e-9 for cf in cash_flows):
        return np.nan
    if not (any(cf < 0 for cf in cash_flows) and any(cf > 0 for cf in cash_flows)):
        return np.nan

    def npv_at(rate: float) -> float:
        if rate <= -0.999999:
            return np.inf
        return sum(cf / ((1 + rate) ** i) for i, cf in enumerate(cash_flows))

    grid = np.concatenate([
        np.linspace(-0.95, -0.01, 200),
        np.linspace(0.0, 1.0, 400),
        np.linspace(1.05, 5.0, 250),
    ])
    prev_r = grid[0]
    prev_v = npv_at(prev_r)
    for r in grid[1:]:
        v = npv_at(r)
        if not (np.isfinite(prev_v) and np.isfinite(v)):
            prev_r, prev_v = r, v
            continue
        if abs(v) < 1e-8:
            return float(r)
        if prev_v * v < 0:
            lo, hi = prev_r, r
            for _ in range(90):
                mid = (lo + hi) / 2
                mv = npv_at(mid)
                if npv_at(lo) * mv <= 0:
                    hi = mid
                else:
                    lo = mid
            return float((lo + hi) / 2)
        prev_r, prev_v = r, v
    return np.nan


def calculate_financials(inputs: ModelInputs) -> Tuple[pd.DataFrame, Dict[str, float]]:
    gm_per_unit = inputs.selling_price - inputs.variable_cogs
    dep_by_year = annual_depreciation_by_year(inputs)
    capex_schedule = active_capex_schedule(inputs)
    records = []
    initial_cf = -capex_schedule.get(0, 0.0)
    cumulative = initial_cf
    cash_flows = [initial_cf]

    for year in range(1, 6):
        annual_units = max(0, inputs.annual_units * ((1 + inputs.annual_growth) ** (year - 1)))
        revenue = inputs.selling_price * annual_units
        variable_cost = inputs.variable_cogs * annual_units
        gross_profit = revenue - variable_cost
        fixed_cost = inputs.fixed_overhead + inputs.sga
        ebitda = gross_profit - fixed_cost
        depreciation = dep_by_year.get(year, 0.0)
        ebit = ebitda - depreciation
        tax = max(0, ebit * inputs.tax_rate)
        profit_after_tax = ebit - tax
        operating_cash_flow = profit_after_tax + depreciation
        capex = capex_schedule.get(year, 0.0)
        free_cash_flow = operating_cash_flow - capex
        cumulative += free_cash_flow
        cash_flows.append(free_cash_flow)

        records.append({
            "Year": year,
            "Units": annual_units,
            "Revenue": revenue,
            "Variable Cost": variable_cost,
            "Gross Profit": gross_profit,
            "Fixed Manufacturing Overhead": inputs.fixed_overhead,
            "SG&A": inputs.sga,
            "EBITDA": ebitda,
            "Depreciation": depreciation,
            "EBIT": ebit,
            "Tax": tax,
            "Profit After Tax": profit_after_tax,
            "Operating Cash Flow": operating_cash_flow,
            "Capex": capex,
            "Free Cash Flow": free_cash_flow,
            "Cumulative Cash Flow": cumulative,
        })

    df = pd.DataFrame(records)
    npv = sum(cf / ((1 + inputs.discount_rate) ** i) for i, cf in enumerate(cash_flows))
    irr = compute_irr(cash_flows)
    payback = simple_payback(cash_flows)
    fixed_annual_cost = inputs.fixed_overhead + inputs.sga
    gm_for_be = inputs.gross_margin_input if inputs.gross_margin_input > 0 else gm_per_unit
    break_even_units = safe_div(fixed_annual_cost, gm_for_be)

    outputs = {
        "npv": npv,
        "irr": irr,
        "payback": payback,
        "break_even_units": break_even_units,
        "gross_margin_per_unit": gm_per_unit,
        "fixed_annual_cost": fixed_annual_cost,
        "cash_flows": cash_flows,
        "year_1_units_per_day": safe_div(df.loc[0, "Units"], inputs.working_days),
        "recommendation": recommendation(npv, irr, payback, inputs.discount_rate),
    }
    return df, outputs


def simple_payback(cash_flows: List[float]) -> float:
    cumulative = cash_flows[0]
    if cumulative >= 0:
        return 0.0
    for year in range(1, len(cash_flows)):
        previous = cumulative
        cumulative += cash_flows[year]
        if cumulative >= 0:
            if cash_flows[year] == 0:
                return float(year)
            fraction = abs(previous) / cash_flows[year]
            return (year - 1) + fraction
    return np.nan


def recommendation(npv: float, irr: float, payback: float, discount_rate: float) -> str:
    irr_ok = np.isfinite(irr) and irr >= discount_rate + 0.03
    payback_ok = np.isfinite(payback) and payback <= 3.5
    if npv > 0 and irr_ok and payback_ok:
        return "Attractive"
    if npv > 0 or (np.isfinite(irr) and irr >= discount_rate):
        return "Borderline"
    return "Not Attractive"


def status_color(status: str) -> str:
    return {"Attractive": "#1F9D55", "Borderline": "#B7791F", "Not Attractive": "#C53030"}.get(status, "#64748B")


# ------------------------------------------------------------
# Sensitivity and scenarios
# ------------------------------------------------------------
def clone_with(base: ModelInputs, **kwargs) -> ModelInputs:
    values = asdict(base)
    values.update(kwargs)
    return ModelInputs(**values)


def tornado_analysis(base: ModelInputs) -> pd.DataFrame:
    tests = [
        ("Selling price", "selling_price", "pct"),
        ("Variable COGS/unit", "variable_cogs", "pct"),
        ("Annual demand volume", "annual_units", "pct"),
        ("Fixed manufacturing overhead", "fixed_overhead", "pct"),
        ("SG&A", "sga", "pct"),
        ("Phase A capex", "phase_a_capex", "pct"),
        ("Phase B capex", "phase_b_capex", "pct"),
        ("Corporate tax rate", "tax_rate", "tax"),
        ("Discount rate", "discount_rate", "rate"),
    ]
    _, base_outputs = calculate_financials(base)
    base_npv = base_outputs["npv"]
    rows = []
    for label, field, mode in tests:
        current = getattr(base, field)
        if field == "phase_b_capex" and "Phase B" not in base.phase_selection:
            low_npv = high_npv = base_npv
            low_value = high_value = current
        elif mode == "pct":
            low_value, high_value = current * 0.8, current * 1.2
            _, low_out = calculate_financials(clone_with(base, **{field: low_value}))
            _, high_out = calculate_financials(clone_with(base, **{field: high_value}))
            low_npv, high_npv = low_out["npv"], high_out["npv"]
        elif mode == "rate":
            low_value, high_value = max(0.0, current - 0.04), min(0.60, current + 0.04)
            _, low_out = calculate_financials(clone_with(base, **{field: low_value}))
            _, high_out = calculate_financials(clone_with(base, **{field: high_value}))
            low_npv, high_npv = low_out["npv"], high_out["npv"]
        else:  # tax comparison: incentive case vs conservative case
            low_value, high_value = 0.05, min(0.35, max(current, 0.28))
            _, low_out = calculate_financials(clone_with(base, tax_rate=low_value))
            _, high_out = calculate_financials(clone_with(base, tax_rate=high_value))
            low_npv, high_npv = low_out["npv"], high_out["npv"]

        rows.append({
            "Input": label,
            "Low Case Value": low_value,
            "High Case Value": high_value,
            "Low Case NPV": low_npv,
            "High Case NPV": high_npv,
            "Downside NPV": min(low_npv, high_npv),
            "Upside NPV": max(low_npv, high_npv),
            "Impact Range": abs(high_npv - low_npv),
            "Downside Impact vs Base": min(low_npv, high_npv) - base_npv,
            "Upside Impact vs Base": max(low_npv, high_npv) - base_npv,
        })
    return pd.DataFrame(rows).sort_values("Impact Range", ascending=True)


def build_scenario_inputs(base: ModelInputs, name: str) -> ModelInputs:
    if name == "Conservative case":
        return clone_with(
            base,
            selling_price=base.selling_price * 0.92,
            variable_cogs=base.variable_cogs * 1.10,
            annual_units=base.annual_units * 0.80,
            annual_growth=max(0.0, base.annual_growth - 0.05),
            fixed_overhead=base.fixed_overhead * 1.08,
            sga=base.sga * 1.05,
            phase_a_capex=base.phase_a_capex * 1.10,
            phase_b_capex=base.phase_b_capex * 1.10,
            tax_rate=min(0.35, max(base.tax_rate, 0.28)),
            discount_rate=min(0.50, base.discount_rate + 0.04),
        )
    if name == "Optimistic case":
        return clone_with(
            base,
            selling_price=base.selling_price * 1.07,
            variable_cogs=base.variable_cogs * 0.90,
            annual_units=base.annual_units * 1.25,
            annual_growth=base.annual_growth + 0.05,
            fixed_overhead=base.fixed_overhead * 0.95,
            sga=base.sga * 0.95,
            phase_a_capex=base.phase_a_capex * 0.95,
            phase_b_capex=base.phase_b_capex * 0.95,
            tax_rate=0.05,
            discount_rate=max(0.0, base.discount_rate - 0.02),
        )
    return base


def scenario_table(base: ModelInputs) -> pd.DataFrame:
    rows = []
    for scenario in ["Conservative case", "Base case", "Optimistic case"]:
        s_inputs = build_scenario_inputs(base, scenario)
        _, out = calculate_financials(s_inputs)
        rows.append({
            "Scenario": scenario,
            "NPV": out["npv"],
            "IRR": out["irr"],
            "Payback": out["payback"],
            "Break-even units": out["break_even_units"],
            "Recommendation": out["recommendation"],
        })
    return pd.DataFrame(rows)


# ------------------------------------------------------------
# Plot builders
# ------------------------------------------------------------
def fig_cash_flow(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=df["Year"], y=df["Free Cash Flow"], name="Annual free cash flow", marker_color="#0E7490"))
    fig.update_layout(
        title="Annual Free Cash Flow",
        xaxis_title="Year",
        yaxis_title="USD",
        template="plotly_white",
        height=390,
        margin=dict(l=20, r=20, t=55, b=20),
    )
    fig.update_yaxes(tickprefix="$", separatethousands=True)
    return fig


def fig_cumulative_cash_flow(df: pd.DataFrame, initial_cf: float) -> go.Figure:
    x = [0] + df["Year"].tolist()
    y = [initial_cf] + df["Cumulative Cash Flow"].tolist()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name="Cumulative cash flow", line=dict(width=4)))
    fig.add_hline(y=0, line_dash="dash", line_color="#64748B")
    fig.update_layout(
        title="Cumulative Cash Flow and Payback Path",
        xaxis_title="Year",
        yaxis_title="USD",
        template="plotly_white",
        height=390,
        margin=dict(l=20, r=20, t=55, b=20),
    )
    fig.update_yaxes(tickprefix="$", separatethousands=True)
    return fig


def fig_tornado(tornado_df: pd.DataFrame, base_npv: float) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(
        y=tornado_df["Input"],
        x=tornado_df["Downside Impact vs Base"],
        orientation="h",
        name="Downside",
        marker_color="#C53030",
        hovertemplate="%{y}<br>Downside impact: $%{x:,.0f}<extra></extra>",
    ))
    fig.add_trace(go.Bar(
        y=tornado_df["Input"],
        x=tornado_df["Upside Impact vs Base"],
        orientation="h",
        name="Upside",
        marker_color="#1F9D55",
        hovertemplate="%{y}<br>Upside impact: $%{x:,.0f}<extra></extra>",
    ))
    fig.add_vline(x=0, line_width=2, line_color="#0B1F33")
    fig.update_layout(
        title=f"Tornado Sensitivity to 5-Year NPV — Base NPV {usd(base_npv)}",
        xaxis_title="Change in NPV versus base case",
        yaxis_title="",
        barmode="relative",
        template="plotly_white",
        height=500,
        margin=dict(l=20, r=20, t=70, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    fig.update_xaxes(tickprefix="$", separatethousands=True)
    return fig


def fig_break_even(inputs: ModelInputs, outputs: Dict[str, float]) -> go.Figure:
    max_units = max(inputs.annual_units * 1.4, outputs["break_even_units"] * 1.6, 1000)
    unit_range = np.linspace(0, max_units, 100)
    revenue = inputs.selling_price * unit_range
    total_cost = (inputs.variable_cogs * unit_range) + outputs["fixed_annual_cost"]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=unit_range, y=revenue, mode="lines", name="Revenue", line=dict(width=4)))
    fig.add_trace(go.Scatter(x=unit_range, y=total_cost, mode="lines", name="Total cost", line=dict(width=4)))
    if np.isfinite(outputs["break_even_units"]):
        fig.add_vline(x=outputs["break_even_units"], line_dash="dash", line_color="#0B1F33")
        fig.add_annotation(x=outputs["break_even_units"], y=max(revenue.max(), total_cost.max()) * 0.72,
                           text=f"Break-even: {units(outputs['break_even_units'])}", showarrow=True, arrowhead=2)
    fig.update_layout(
        title="Break-even Visualization",
        xaxis_title="Annual units",
        yaxis_title="USD",
        template="plotly_white",
        height=410,
        margin=dict(l=20, r=20, t=55, b=20),
    )
    fig.update_yaxes(tickprefix="$", separatethousands=True)
    fig.update_xaxes(separatethousands=True)
    return fig


def fig_contract_mix(small_count: int, medium_count: int, large_count: int, small_units: int, medium_units: int, large_units: int) -> go.Figure:
    values = [small_count * small_units, medium_count * medium_units, large_count * large_units]
    labels = ["Small contracts", "Medium contracts", "Large contracts"]
    fig = go.Figure(data=[go.Pie(labels=labels, values=values, hole=0.55, textinfo="label+percent")])
    fig.update_layout(
        title="Contract Mix by Annual Unit Demand",
        template="plotly_white",
        height=390,
        margin=dict(l=20, r=20, t=55, b=20),
        showlegend=True,
    )
    return fig


def fig_scenario_comparison(scenarios: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Bar(x=scenarios["Scenario"], y=scenarios["NPV"], name="NPV", marker_color="#0E7490"))
    fig.update_layout(
        title="Scenario Comparison — 5-Year NPV",
        xaxis_title="Scenario",
        yaxis_title="USD",
        template="plotly_white",
        height=390,
        margin=dict(l=20, r=20, t=55, b=20),
    )
    fig.update_yaxes(tickprefix="$", separatethousands=True)
    return fig


def metric_card(label: str, value: str, sub: str = ""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------
# Sidebar input panel
# ------------------------------------------------------------
st.sidebar.header("Input Control Panel")
st.sidebar.caption("Adjust assumptions live to stress-test the MNVR Jordan relocation case.")

phase_selection = st.sidebar.selectbox(
    "Relocation phase selection",
    ["Phase A only", "Phase A + Phase B", "Phase A + Phase B + Phase C"],
    index=1,
)

st.sidebar.subheader("Commercial assumptions")
selling_price = st.sidebar.number_input("Selling price per MNVR system (USD)", 0.0, 5000.0, 800.0, 25.0)
variable_cogs = st.sidebar.number_input("Variable COGS per unit (USD)", 0.0, 3000.0, 450.0, 25.0)
manual_units = st.sidebar.number_input("Annual unit volume — manual override", 0, 250000, 10000, 500)
annual_growth = st.sidebar.slider("Annual demand growth rate", -20.0, 60.0, 10.0, 1.0) / 100

st.sidebar.subheader("Contract-tier simulator")
small_units = st.sidebar.number_input("Small contract annual units", 0, 10000, 500, 100)
medium_units = st.sidebar.number_input("Medium contract annual units", 0, 25000, 2500, 250)
large_units = st.sidebar.number_input("Large contract annual units", 0, 75000, 7500, 500)
small_count = st.sidebar.number_input("Small contracts count", 0, 50, 0, 1)
medium_count = st.sidebar.number_input("Medium contracts count", 0, 30, 1, 1)
large_count = st.sidebar.number_input("Large contracts count", 0, 20, 1, 1)
contract_units = small_count * small_units + medium_count * medium_units + large_count * large_units
use_contract_demand = st.sidebar.toggle("Use contract-tier demand", value=True)
annual_units = contract_units if use_contract_demand else manual_units
st.sidebar.info(f"Modelled annual demand: {annual_units:,.0f} units")

st.sidebar.subheader("Operating cost assumptions")
fixed_overhead = st.sidebar.number_input("Fixed manufacturing overhead (USD/year)", 0.0, 5000000.0, 420000.0, 10000.0)
sga = st.sidebar.number_input("SG&A (USD/year)", 0.0, 5000000.0, 270000.0, 10000.0)
gross_margin_input = st.sidebar.number_input("Gross margin per unit for break-even (USD)", -1000.0, 3000.0, 350.0, 10.0)
working_days = st.sidebar.number_input("Working days per year", 1, 365, 220, 1)

st.sidebar.subheader("Capital and finance assumptions")
phase_a_capex = st.sidebar.number_input("Phase A capex (USD)", 0.0, 10000000.0, 1100000.0, 50000.0)
phase_b_capex = st.sidebar.number_input("Phase B capex (USD)", 0.0, 10000000.0, 700000.0, 50000.0)
phase_c_capex = 0.0
if "Phase C" in phase_selection:
    phase_c_capex = st.sidebar.number_input("Phase C capex (USD)", 0.0, 10000000.0, 350000.0, 50000.0)
tax_rate = st.sidebar.slider("Corporate tax rate", 0.0, 40.0, 21.0, 0.5) / 100
discount_rate = st.sidebar.slider("Discount rate", 0.0, 40.0, 12.0, 0.5) / 100
useful_life = st.sidebar.number_input("Useful life for depreciation (years)", 1, 15, 5, 1)

inputs = ModelInputs(
    selling_price=selling_price,
    variable_cogs=variable_cogs,
    annual_units=annual_units,
    annual_growth=annual_growth,
    fixed_overhead=fixed_overhead,
    sga=sga,
    phase_a_capex=phase_a_capex,
    phase_b_capex=phase_b_capex,
    phase_c_capex=phase_c_capex,
    tax_rate=tax_rate,
    discount_rate=discount_rate,
    useful_life=useful_life,
    working_days=working_days,
    gross_margin_input=gross_margin_input,
    phase_selection=phase_selection,
)

financial_df, outputs = calculate_financials(inputs)
tornado_df = tornado_analysis(inputs)
scenarios = scenario_table(inputs)
main_driver = tornado_df.sort_values("Impact Range", ascending=False).iloc[0]
most_dangerous = tornado_df.sort_values("Downside NPV", ascending=True).iloc[0]

# ------------------------------------------------------------
# App body
# ------------------------------------------------------------
st.title("Acacus Technologies MNVR Manufacturing Relocation Simulator")
st.markdown(
    "Presentation-ready sensitivity model for testing the financial feasibility of relocating MNVR manufacturing from China/UAE into a phased Jordan operation."
)

st.markdown("## Executive Dashboard")
col1, col2, col3, col4, col5 = st.columns(5)
with col1:
    metric_card("5-year NPV", usd(outputs["npv"]), f"Discount rate: {pct(inputs.discount_rate)}")
with col2:
    metric_card("IRR", pct(outputs["irr"]), "Project cash-flow return")
with col3:
    metric_card("Simple payback", payback_text(outputs["payback"]), "Based on cumulative free cash flow")
with col4:
    metric_card("Break-even annual units", units(outputs["break_even_units"]), f"Year 1 demand: {units(inputs.annual_units)}")
with col5:
    color = status_color(outputs["recommendation"])
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Recommendation status</div>
            <div style="margin-top: 0.9rem;"><span class="status-pill" style="background:{color};">{outputs['recommendation']}</span></div>
            <div class="metric-sub">Green: attractive | Amber: borderline | Red: not attractive</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

warnings = []
if outputs["gross_margin_per_unit"] <= 0:
    warnings.append("Gross margin per unit is zero or negative; the unit economics are not viable without pricing or COGS changes.")
if inputs.annual_units <= 0:
    warnings.append("Annual demand is zero; contract mix or manual volume must be increased before the relocation case can be evaluated.")
if not np.isfinite(outputs["irr"]):
    warnings.append("IRR cannot be calculated because the project cash flows do not contain a valid sign-change pattern.")
if not np.isfinite(outputs["payback"]):
    warnings.append("The project does not recover its cumulative investment within the five-year model horizon.")
if inputs.discount_rate > 0.25:
    warnings.append("Discount rate is very high; results should be treated as a severe risk-adjusted stress case.")
if warnings:
    for w in warnings:
        st.warning(w)

st.markdown("## Contract-Tier Simulator")
ct1, ct2, ct3, ct4 = st.columns(4)
ct1.metric("Small contracts", f"{small_count:,}", f"{small_units:,} units each")
ct2.metric("Medium contracts", f"{medium_count:,}", f"{medium_units:,} units each")
ct3.metric("Large contracts", f"{large_count:,}", f"{large_units:,} units each")
ct4.metric("Total annual demand", f"{contract_units:,.0f} units", "Contract-derived")

c_mix, c_be = st.columns([1, 1])
with c_mix:
    st.plotly_chart(fig_contract_mix(small_count, medium_count, large_count, small_units, medium_units, large_units), use_container_width=True)
    st.markdown("<div class='small-note'>Demand is contract-based because the project is driven by fleet/operator contracts rather than a smooth market CAGR.</div>", unsafe_allow_html=True)
with c_be:
    st.plotly_chart(fig_break_even(inputs, outputs), use_container_width=True)
    st.markdown("<div class='small-note'>Break-even units use fixed annual cost divided by the selected gross margin per unit.</div>", unsafe_allow_html=True)

st.markdown("## Financial Model")
fm1, fm2 = st.columns(2)
with fm1:
    st.plotly_chart(fig_cash_flow(financial_df), use_container_width=True)
    st.markdown("<div class='small-note'>Free cash flow includes operating cash flow less phased capex where applicable.</div>", unsafe_allow_html=True)
with fm2:
    st.plotly_chart(fig_cumulative_cash_flow(financial_df, outputs["cash_flows"][0]), use_container_width=True)
    st.markdown("<div class='small-note'>The payback point occurs when cumulative free cash flow crosses zero.</div>", unsafe_allow_html=True)

with st.expander("Show annual financial model table", expanded=False):
    display_df = financial_df.copy()
    currency_cols = [c for c in display_df.columns if c not in ["Year", "Units"]]
    for col in currency_cols:
        display_df[col] = display_df[col].map(lambda x: usd(x))
    display_df["Units"] = display_df["Units"].map(lambda x: f"{x:,.0f}")
    st.dataframe(display_df, use_container_width=True, hide_index=True)

st.markdown("## Sensitivity Analysis")
st.plotly_chart(fig_tornado(tornado_df, outputs["npv"]), use_container_width=True)
st.markdown(
    "<div class='small-note'>Each major operating or capex input is stressed by ±20%; discount rate is stressed by ±4 percentage points; corporate tax compares an incentive case against a conservative tax case.</div>",
    unsafe_allow_html=True,
)

with st.expander("Show tornado sensitivity table", expanded=False):
    t_display = tornado_df.sort_values("Impact Range", ascending=False).copy()
    for col in ["Low Case NPV", "High Case NPV", "Downside NPV", "Upside NPV", "Impact Range"]:
        t_display[col] = t_display[col].map(lambda x: usd(x))
    st.dataframe(t_display[["Input", "Low Case NPV", "High Case NPV", "Impact Range"]], use_container_width=True, hide_index=True)

st.markdown("## Scenario Analysis")
sc1, sc2 = st.columns([1, 1])
with sc1:
    st.plotly_chart(fig_scenario_comparison(scenarios), use_container_width=True)
with sc2:
    scenario_display = scenarios.copy()
    scenario_display["NPV"] = scenario_display["NPV"].map(lambda x: usd(x))
    scenario_display["IRR"] = scenario_display["IRR"].map(lambda x: pct(x))
    scenario_display["Payback"] = scenario_display["Payback"].map(lambda x: payback_text(x))
    scenario_display["Break-even units"] = scenario_display["Break-even units"].map(lambda x: f"{x:,.0f}")
    st.dataframe(scenario_display, use_container_width=True, hide_index=True)

scenario_tabs = st.tabs(["Conservative case", "Base case", "Optimistic case"])
scenario_interpretations = {
    "Conservative case": "This stress case assumes weaker contract conversion, lower pricing power, higher COGS, higher tax burden, and higher capital cost. A positive result here would indicate a robust relocation case.",
    "Base case": "This case reflects the current live assumptions in the control panel. It is the presenter-adjusted reference view for the relocation decision.",
    "Optimistic case": "This upside case assumes stronger demand capture, better procurement economics, an incentive tax case, and modestly lower capex. It shows the strategic upside if Phase A/B execution is strong.",
}
for tab, scenario_name in zip(scenario_tabs, scenario_interpretations.keys()):
    with tab:
        s_inputs = build_scenario_inputs(inputs, scenario_name)
        _, s_out = calculate_financials(s_inputs)
        a, b, c, d = st.columns(4)
        a.metric("NPV", usd(s_out["npv"]))
        b.metric("IRR", pct(s_out["irr"]))
        c.metric("Payback", payback_text(s_out["payback"]))
        d.metric("Break-even", units(s_out["break_even_units"]))
        st.write(scenario_interpretations[scenario_name])

st.markdown("## Presentation Summary")
st.markdown("<div class='section-card'>", unsafe_allow_html=True)
npv_statement = "financially attractive" if outputs["recommendation"] == "Attractive" else ("borderline" if outputs["recommendation"] == "Borderline" else "not financially attractive")
st.markdown(
    f"""
    **Most important NPV driver:** {main_driver['Input']} creates the widest NPV swing in the tornado analysis, with an impact range of **{usd(main_driver['Impact Range'])}**.  

    **Relocation attractiveness:** Under the current assumptions, the Jordan MNVR relocation case is **{npv_statement}**. The model produces a 5-year NPV of **{usd(outputs['npv'])}**, an IRR of **{pct(outputs['irr'])}**, and a simple payback of **{payback_text(outputs['payback'])}**.  

    **Most dangerous assumption:** The biggest downside case is **{most_dangerous['Input']}**, which can reduce NPV to **{usd(most_dangerous['Downside NPV'])}**.  

    **Management pre-commitment check:** Before committing capex, management should verify signed contract volume, actual BOM/COGS quotes, incentive-tax eligibility, Phase B equipment readiness, and whether the selected contract mix keeps year-one demand above the break-even threshold of **{units(outputs['break_even_units'])}**.
    """
)
st.markdown("</div>", unsafe_allow_html=True)

st.caption("Model notes: five-year horizon; straight-line depreciation; tax applied only to positive EBIT; capex staged by phase; all currency values are USD.")
