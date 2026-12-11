
import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="Sugar Risk Calculator",
    page_icon="📊",
    layout="wide"
)

st.title("Sugar Position Risk Calculator")
st.caption("Monte Carlo Value at Risk & Expected Shortfall")

# ------------------------------------
# 1. LOAD HISTORICAL DATA
# ------------------------------------

@st.cache_data
def load_data():
    data = pd.read_excel("Sugar_FX_Cleaned.xlsx")

    data["Date"] = pd.to_datetime(data["Date"])
    data = data.sort_values("Date")

    prices = data["Sugar_US_Spot_Prices"]

    if prices.isna().any() or (prices <= 0).any():
        raise ValueError("Invalid sugar prices detected.")

    returns = np.log(prices / prices.shift(1)).dropna()

    return (
        returns.mean(),
        returns.std(),
        float(prices.iloc[-1]),
        float(data["INR_USD"].iloc[-1]),
        len(returns)
    )

mu, sigma, latest_price, latest_fx, n_obs = load_data()

# ------------------------------------
# 2. USER INPUTS
# ------------------------------------

st.subheader("Position Parameters")

col1, col2 = st.columns(2)

with col1:
    confidence = st.selectbox(
        "Confidence Level",
        [0.90, 0.95, 0.99],
        index=1,
        format_func=lambda x: f"{x:.0%}"
    )

    quantity_mt = st.number_input(
        "Sugar Quantity (Metric Tonnes)",
        min_value=0.01,
        value=12500.0,
        step=100.0
    )

    holding_period = st.number_input(
        "Holding Period (Trading Days)",
        min_value=1,
        max_value=30,
        value=20,
        step=1
    )

with col2:
    current_price = st.number_input(
        "Sugar Price (US cents/lb)",
        min_value=0.01,
        value=latest_price,
        step=0.1
    )

    fx_rate = st.number_input(
        "Current INR/USD",
        min_value=0.01,
        value=latest_fx,
        step=0.1
    )

st.caption(
    f"Historical observations: {n_obs} | "
    f"Daily volatility: {sigma * 100:.3f}% | "
    f"Daily mean log return: {mu * 100:.4f}%"
)

# ------------------------------------
# 3. CALCULATE POSITION VALUE
# ------------------------------------

pounds_per_mt = 2204.62262

quantity_lb = quantity_mt * pounds_per_mt

position_usd = (
    quantity_lb * current_price / 100
)

position_inr = position_usd * fx_rate

# ------------------------------------
# 4. MONTE CARLO SIMULATION
# ------------------------------------

if st.button("Calculate Risk", type="primary"):

    rng = np.random.default_rng(42)

    n_simulations = 100000

    # Simulate cumulative log returns
    simulated_log_returns = rng.normal(
        loc=mu * holding_period,
        scale=sigma * np.sqrt(holding_period),
        size=n_simulations
    )

    # Calculate future prices
    future_prices = (
        current_price * np.exp(simulated_log_returns)
    )

    # Long-position P&L
    pnl_usd = (
        quantity_lb
        * (future_prices - current_price)
        / 100
    )

    # Positive values represent losses
    losses_usd = -pnl_usd

    # VaR and ES
    var_usd = np.quantile(
        losses_usd, confidence
    )

    es_usd = losses_usd[
        losses_usd >= var_usd
    ].mean()

    # INR conversion
    var_inr = var_usd * fx_rate
    es_inr = es_usd * fx_rate

    # --------------------------------
    # 5. DISPLAY RESULTS
    # --------------------------------

    st.subheader("Position Valuation")

    c1, c2 = st.columns(2)

    c1.metric(
        "Position Value (USD)",
        f"${position_usd:,.2f}"
    )

    c2.metric(
        "Position Value (INR)",
        f"₹{position_inr:,.2f}"
    )

    st.subheader("Monte Carlo Risk Estimates")

    c1, c2 = st.columns(2)

    c1.metric(
        f"{confidence:.0%} VaR (USD)",
        f"${var_usd:,.2f}"
    )

    c2.metric(
        f"{confidence:.0%} ES (USD)",
        f"${es_usd:,.2f}"
    )

    c3, c4 = st.columns(2)

    c3.metric(
        f"{confidence:.0%} VaR (INR)",
        f"₹{var_inr:,.2f}"
    )

    c4.metric(
        f"{confidence:.0%} ES (INR)",
        f"₹{es_inr:,.2f}"
    )

    st.subheader("Risk as Percentage of Position")

    st.write(
        f"VaR: {var_usd / position_usd * 100:.2f}%"
    )

    st.write(
        f"Expected Shortfall: "
        f"{es_usd / position_usd * 100:.2f}%"
    )

    # --------------------------------
    # 6. LOSS DISTRIBUTION
    # --------------------------------

    st.subheader("Simulated Loss Distribution")

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(11, 5))

    ax.hist(
        losses_usd,
        bins=80,
        alpha=0.7
    )

    ax.axvline(
        var_usd,
        color="red",
        linestyle="--",
        label=f"VaR: ${var_usd:,.0f}"
    )

    ax.axvline(
        es_usd,
        color="orange",
        linestyle="--",
        label=f"ES: ${es_usd:,.0f}"
    )

    ax.set_xlabel("Loss (USD)")
    ax.set_ylabel("Frequency")
    ax.legend()

    st.pyplot(fig)
    plt.close(fig)

    st.info(
        f"At {confidence:.0%} confidence, the estimated "
        f"loss threshold over {holding_period} trading "
        f"days is ${var_usd:,.2f}. The average loss "
        f"in the worst {100*(1-confidence):.0f}% "
        f"of scenarios is ${es_usd:,.2f}."
    )

st.caption(
    "Assumptions: fixed quantity, normally distributed "
    "independent daily log returns, constant volatility "
    "and fixed INR/USD. Estimates exclude transaction "
    "costs, hedging and liquidity effects."
)
