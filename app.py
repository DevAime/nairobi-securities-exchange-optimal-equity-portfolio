"""
NSE Portfolio Builder - Streamlit app
Reads the files that nse_portfolio_analysis.ipynb writes to ./outputs/ and lets a user build
an NSE equity + T-bill portfolio for a given capital and risk appetite.

Run:  streamlit run app.py      (from the project folder, next to outputs/)
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.optimize import minimize

st.set_page_config(page_title="NSE Portfolio Builder", page_icon="📈", layout="wide")

OUT = Path(__file__).parent / "outputs"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
REQUIRED = ["config.json", "universe.csv", "expected_returns.csv", "covariance_robust.csv",
            "covariance_sample.csv", "weekly_total_returns.csv"]


# ------------------------------------------------------------------ data
@st.cache_data
def load_data():
    missing = [f for f in REQUIRED if not (OUT / f).exists()]
    if missing:
        return None, missing
    d = {
        "cfg": json.loads((OUT / "config.json").read_text()),
        "uni": pd.read_csv(OUT / "universe.csv", index_col=0),
        "mu": pd.read_csv(OUT / "expected_returns.csv", index_col=0),
        "cov_r": pd.read_csv(OUT / "covariance_robust.csv", index_col=0),
        "cov_s": pd.read_csv(OUT / "covariance_sample.csv", index_col=0),
        "wk": pd.read_csv(OUT / "weekly_total_returns.csv", index_col=0, parse_dates=True),
    }
    for key, f in [("oos", "out_of_sample_results.csv"), ("wealth", "out_of_sample_wealth.csv"),
                   ("divs", "dividends_used.csv")]:
        p = OUT / f
        d[key] = pd.read_csv(p, index_col=0 if key != "divs" else None,
                             parse_dates=key == "wealth") if p.exists() else None
    return d, []


# ------------------------------------------------------------------ optimisation (same maths as the notebook)
def _solve(obj, n, bounds, cons):
    res = minimize(obj, np.full(n, 1.0 / n), method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 2000, "ftol": 1e-12})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def _constraints(codes, sectors, weight_cap, sector_cap):
    n = len(codes)
    cap = max(weight_cap, 1.0 / n + 1e-9)
    bounds = [(0.0, cap)] * n
    cons = [{"type": "eq", "fun": lambda w: w.sum() - 1}]
    if sector_cap and sector_cap < 1:
        secs = np.array([str(sectors.get(c, "Unknown")) for c in codes])
        masks = [secs == s for s in np.unique(secs)]
        if sum(min(m.sum() * cap, sector_cap) for m in masks) >= 1:
            cons += [{"type": "ineq", "fun": (lambda w, m=m: sector_cap - w[m].sum())} for m in masks]
    return bounds, cons


@st.cache_data(show_spinner="Optimising...")
def optimise(codes, method, shrink, haircut, weight_cap, sector_cap, rf):
    d, _ = load_data()
    codes = list(codes)
    mu_hist = d["mu"].loc[codes, "mu_sample"]
    mu = (1 - shrink) * mu_hist + shrink * mu_hist.mean()
    mu = rf + (1 - haircut) * (mu - rf)                       # haircut on expected excess returns
    cov = (d["cov_r"] if method.startswith("Robust") else d["cov_s"]).loc[codes, codes]
    m, c = mu.values, cov.values
    bounds, cons = _constraints(codes, d["uni"]["sector"].to_dict(), weight_cap, sector_cap)
    stats = lambda w: (float(w @ m), float(np.sqrt(w @ c @ w)))

    w_t = _solve(lambda w: -(w @ m - rf) / max(np.sqrt(w @ c @ w), 1e-9), len(codes), bounds, cons)
    w_g = _solve(lambda w: w @ c @ w, len(codes), bounds, cons)
    w_x = _solve(lambda w: -(w @ m), len(codes), bounds, cons)
    lo, hi = stats(w_g)[0], stats(w_x)[0]
    front = []
    for t in np.linspace(lo, hi, 30):
        cc = cons + [{"type": "eq", "fun": lambda w, t=t: w @ m - t}]
        front.append(stats(_solve(lambda w: w @ c @ w, len(codes), bounds, cc)))
    return {"w": pd.Series(w_t, index=codes), "E": stats(w_t)[0], "s": stats(w_t)[1],
            "front": pd.DataFrame(front, columns=["ret", "vol"]), "mu": mu, "vol_i": np.sqrt(np.diag(c))}


def fig_style(fig, height=430):
    fig.update_layout(template="simple_white", height=height, margin=dict(l=10, r=10, t=40, b=10),
                      font=dict(color=INK, size=13), legend=dict(bgcolor="rgba(0,0,0,0)"),
                      hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(showgrid=True, gridcolor=GRID, linecolor=GRID, title_font_color=INK2)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, linecolor=GRID, title_font_color=INK2)
    return fig


# ------------------------------------------------------------------ app
d, missing = load_data()
st.title("NSE Portfolio Builder")
if d is None:
    st.error(f"Missing files in `{OUT}`: {', '.join(missing)}. Run nse_portfolio_analysis.ipynb first.")
    st.stop()

cfg, uni = d["cfg"], d["uni"]
st.caption(f"Liquid Nairobi Securities Exchange stocks + 91-day T-bills. Price data to {cfg['data_end']}. "
           "Educational tool, not investment advice: expected returns are estimated from history.")
if d["divs"] is None or len(d["divs"]) == 0:
    st.warning("These results **exclude dividends** (no dividend data was loaded in the notebook). "
               "NSE dividend yields are high, so stock returns are understated.")

# ---------------- sidebar
sb = st.sidebar
sb.header("Investor")
capital = sb.number_input("Capital (KES)", min_value=10_000, value=1_000_000, step=50_000, format="%d")
profiles = dict(cfg["risk_profiles"])
profile = sb.radio("Risk appetite", list(profiles) + ["Custom"], index=min(1, len(profiles) - 1),
                   help="Risk aversion A in U = E[r] − ½·A·σ². Higher A = more cautious.")
A = sb.slider("Risk aversion A", 1.0, 20.0, 5.0, 0.5) if profile == "Custom" else float(profiles[profile])
VOL_CAPS = {"Conservative": 6, "Moderate": 10, "Aggressive": 16, "Custom": 10}   # % a year
vol_cap = sb.slider("Max portfolio volatility (%)", 2, 30, VOL_CAPS.get(profile, 10), 1, key=f"volcap_{profile}",
                    help="Hard risk limit for this profile. The stock share is cut until the whole portfolio's "
                         "volatility is at or below this.") / 100
rf = sb.number_input("91-day T-bill rate (%)", 0.0, 30.0, float(cfg["rf_current"]) * 100, 0.01, format="%.4f") / 100

with sb.expander("Portfolio rules", expanded=False):
    method = st.selectbox("Covariance", ["Robust (Ledoit-Wolf)", "Sample (historical)"])
    shrink = st.slider("Shrink expected returns toward the average", 0.0, 1.0, float(cfg["mu_shrink"]), 0.05,
                       help="0 = trust each stock's history fully; 1 = assume every stock earns the same.")
    haircut = st.slider("Haircut on expected excess returns (%)", 0, 90, 0, 5,
                        help="History from a strong rally overstates future returns. 50% halves the expected "
                             "return above the T-bill rate.") / 100
    weight_cap = st.slider("Max weight per stock (%)", 5, 100, int(round(cfg["weight_cap"] * 100)), 5) / 100
    has_sectors = uni["sector"].notna().any()
    sector_cap = (st.slider("Max weight per sector (%)", 20, 100,
                            int(round((cfg.get("sector_cap") or 1.0) * 100)), 5) / 100) if has_sectors else None
    max_risky = st.slider("Max share in stocks (%)", 0, 100, int(round(cfg["max_risky_share"] * 100)), 5) / 100
    tc = st.number_input("Trading cost per buy/sell (%)", 0.0, 5.0, float(cfg["tc_per_side"]) * 100, 0.1) / 100
    exclude = st.multiselect("Exclude stocks", list(uni.index),
                             format_func=lambda c: f"{c} - {uni.loc[c, 'name']}")

codes = tuple(c for c in uni.index if c not in exclude)
if len(codes) < 2:
    st.error("Keep at least two stocks.")
    st.stop()

res = optimise(codes, method, shrink, haircut, weight_cap, sector_cap, rf)
w, E, s = res["w"], res["E"], res["s"]
excess = E - rf
def allocate(A, vol_cap):
    # share in stocks: utility optimum, then the volatility limit, then the max share (no borrowing)
    if excess <= 0:
        return 0.0, "no stock portfolio beats T-bills"
    options = {"risk aversion (A)": excess / (A * s ** 2), "volatility limit": vol_cap / s, "max share in stocks": max_risky}
    reason = min(options, key=options.get)
    return float(np.clip(options[reason], 0, 1)), reason

sharpe = excess / s if s > 0 else float("nan")
y, binding = allocate(A, vol_cap)
exp_r, vol = rf + y * excess, y * s
bad_year = exp_r - 1.645 * vol

tab1, tab2, tab3, tab4 = st.tabs(["Your portfolio", "Efficient frontier", "Out-of-sample test", "Data & method"])

# ---------------- tab 1
with tab1:
    if excess <= 0:
        st.error("On these assumptions no stock portfolio beats T-bills, so the optimal answer is 100% T-bills.")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("In NSE stocks", f"{y:.0%}", f"KES {capital * y:,.0f}", delta_color="off")
    c2.metric("In T-bills", f"{1 - y:.0%}", f"KES {capital * (1 - y):,.0f}", delta_color="off")
    c3.metric("Expected return", f"{exp_r:.1%}", f"T-bill {rf:.2%}", delta_color="off")
    c4.metric("Volatility", f"{vol:.1%}")
    c5.metric("Sharpe ratio", f"{sharpe:.2f}", help="(Expected return − T-bill) / volatility of the stock portfolio. "
              "Every stock/T-bill mix on the CAL has this same Sharpe ratio; profiles differ in how much risk they take.")
    c6.metric("1-in-20 bad year", f"{bad_year:.1%}", help="Expected return − 1.645 × volatility (normal approximation).")
    st.caption(f"Stock share set by the **{binding}**.")

    st.subheader("Compare risk profiles")
    comp = []
    for name, a_ in list(profiles.items()) + ([("Custom", A)] if profile == "Custom" else []):
        cap_ = vol_cap if name == profile else VOL_CAPS.get(name, 10) / 100
        y_, why = allocate(float(a_), cap_)
        r_, v_ = rf + y_ * excess, y_ * s
        comp.append({"profile": name, "A": a_, "vol limit": f"{cap_:.0%}", "in stocks": f"{y_:.0%}",
                     "stocks (KES)": f"{capital * y_:,.0f}", "T-bills (KES)": f"{capital * (1 - y_):,.0f}",
                     "expected return": f"{r_:.1%}", "volatility": f"{v_:.1%}",
                     "Sharpe": f"{(r_ - rf) / v_:.2f}" if v_ > 0 else "-",
                     "1-in-20 bad year": f"{r_ - 1.645 * v_:.1%}", "set by": why})
    st.dataframe(pd.DataFrame(comp).set_index("profile"), width="stretch")

    st.subheader("Order ticket")
    st.caption(f"Prices are the last close in the data ({cfg['data_end']}). Type in today's prices before you use it.")
    held = w[w > 1e-4].sort_values(ascending=False)
    base = pd.DataFrame({"name": uni.loc[held.index, "name"], "weight": held.values,
                         "price": uni.loc[held.index, "last_price"].astype(float)}, index=held.index)
    base.index.name = "code"
    edited = st.data_editor(base, disabled=["name", "weight"], width="stretch",
                            column_config={"weight": st.column_config.NumberColumn("weight", format="%.3f"),
                                           "price": st.column_config.NumberColumn("price (KES)", format="%.2f",
                                                                                  min_value=0.01)})
    lot = int(cfg.get("lot_size", 1))
    risky_budget = capital * y / (1 + tc)                 # keep cash for the buying costs
    t = edited.copy()
    t["shares"] = (np.floor(risky_budget * t["weight"] / (t["price"] * lot)) * lot).astype(int)
    t["value (KES)"] = t["shares"] * t["price"]
    adv = uni.loc[t.index, "adv_12m_kes"].replace(0, np.nan)
    t["% of avg daily value"] = t["value (KES)"] / adv
    t["days to build"] = t["value (KES)"] / (adv * cfg.get("max_participation", 0.2))
    t = t[t["shares"] > 0]
    fees = t["value (KES)"].sum() * tc
    tbills = capital - t["value (KES)"].sum() - fees
    show = t.assign(weight=t["weight"].map("{:.1%}".format),
                    **{"% of avg daily value": t["% of avg daily value"].map("{:.1%}".format),
                       "days to build": t["days to build"].map("{:.2f}".format),
                       "value (KES)": t["value (KES)"].map("{:,.0f}".format)})
    st.dataframe(show, width="stretch")
    m1, m2, m3 = st.columns(3)
    m1.metric("Stocks", f"KES {t['value (KES)'].sum():,.0f}")
    m2.metric(f"Est. buying costs ({tc:.1%})", f"KES {fees:,.0f}")
    m3.metric("T-bills / cash", f"KES {tbills:,.0f}")
    if (t["days to build"] > 5).any():
        st.warning("Some positions need more than 5 days to build at "
                   f"{cfg.get('max_participation', 0.2):.0%} of daily volume: "
                   + ", ".join(t.index[t["days to build"] > 5]))
    st.download_button("Download order ticket (CSV)", t.to_csv().encode(), "nse_order_ticket.csv", "text/csv")

    left, right = st.columns(2)
    with left:
        st.subheader("Stock weights")
        wb = held.sort_values()
        fig = go.Figure(go.Bar(x=wb.values * 100, y=wb.index, orientation="h", marker_color=SERIES[0],
                               customdata=uni.loc[wb.index, ["name", "sector"]].values,
                               hovertemplate="<b>%{y}</b> %{customdata[0]}<br>%{customdata[1]}<br>%{x:.1f}%<extra></extra>"))
        fig.update_xaxes(title="Weight in the stock portfolio, %")
        st.plotly_chart(fig_style(fig, 40 + 26 * len(wb)), width="stretch")
    with right:
        st.subheader("This mix in the past")
        st.caption("Weekly path of these exact weights since the data starts. Hindsight: the weights were "
                   "chosen using this same history, so this is not a forecast.")
        r_port = d["wk"][list(held.index)].fillna(0) @ held.values
        r_mix = y * r_port + (1 - y) * ((1 + rf) ** (1 / cfg["periods_per_year"]) - 1)
        wealth = capital * (1 + r_mix).cumprod()
        dd = (wealth / wealth.cummax() - 1).min()
        fig = go.Figure(go.Scatter(x=wealth.index, y=wealth.values, mode="lines", line=dict(color=SERIES[0], width=2),
                                   hovertemplate="%{x|%d %b %Y}<br>KES %{y:,.0f}<extra></extra>"))
        fig.update_yaxes(title="Value (KES)", tickformat=",.0f")
        st.plotly_chart(fig_style(fig, 360), width="stretch")
        st.caption(f"Worst fall from a peak along the way: {dd:.1%}")

# ---------------- tab 2
with tab2:
    show_cloud = st.checkbox("Show 5,000 random portfolios", value=True)
    fig = go.Figure()
    if show_cloud:
        rng = np.random.default_rng(1)
        n = len(codes)
        Wr = np.zeros((5000, n))
        for i, k in enumerate(rng.integers(2, n + 1, 5000)):
            Wr[i, rng.choice(n, k, replace=False)] = rng.dirichlet(np.ones(k))
        cov = (d["cov_r"] if method.startswith("Robust") else d["cov_s"]).loc[list(codes), list(codes)].values
        rr, vv = Wr @ res["mu"].values, np.sqrt(np.einsum("ij,jk,ik->i", Wr, cov, Wr))
        fig.add_trace(go.Scattergl(x=vv * 100, y=rr * 100, mode="markers", name="Random portfolios",
                                   marker=dict(size=3, color="#9dc8f7", opacity=0.5), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=res["vol_i"] * 100, y=res["mu"].values * 100, mode="markers+text", name="Stocks",
                             text=list(codes), textposition="top right", textfont=dict(size=10, color=INK2),
                             marker=dict(size=8, color="#9c9c9c"),
                             customdata=uni.loc[list(codes), "name"].values,
                             hovertemplate="<b>%{text}</b> %{customdata}<br>vol %{x:.1f}%<br>exp. return %{y:.1f}%<extra></extra>"))
    fig.add_trace(go.Scatter(x=res["front"].vol * 100, y=res["front"].ret * 100, mode="lines", name="Efficient frontier",
                             line=dict(color=SERIES[1], width=3), hovertemplate="vol %{x:.1f}%<br>return %{y:.1f}%<extra></extra>"))
    if excess > 0:
        xs = np.array([0, s * max_risky])
        fig.add_trace(go.Scatter(x=xs * 100, y=(rf + excess / s * xs) * 100, mode="lines", name="CAL",
                                 line=dict(color=INK, width=1.5, dash="dash"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[s * 100], y=[E * 100], mode="markers", name=f"Tangency (Sharpe {excess / s:.2f})",
                             marker=dict(size=14, color=SERIES[1], line=dict(color="white", width=2))))
    fig.add_trace(go.Scatter(x=[vol * 100], y=[exp_r * 100], mode="markers", name="Your mix",
                             marker=dict(size=16, symbol="star", color=SERIES[7], line=dict(color="white", width=1))))
    fig.add_trace(go.Scatter(x=[0], y=[rf * 100], mode="markers", name=f"T-bill {rf:.2%}",
                             marker=dict(size=10, color=INK)))
    fig.update_xaxes(title="Annualised volatility, %", rangemode="tozero")
    fig.update_yaxes(title="Expected annual return, %")
    fig.update_layout(title="Risk and expected return under the current settings")
    st.plotly_chart(fig_style(fig, 560), width="stretch")
    st.caption("Expected returns = historical averages, shrunk and haircut by the settings in the sidebar. "
               "Every random portfolio sits on or below the frontier: the optimiser finds the best mix for each risk level.")

# ---------------- tab 3
with tab3:
    st.markdown("Strategies rebuilt every quarter from **January 2025** using **only data available at the time**, "
                "after trading costs. This is the honest test; the frontier tab uses hindsight.")
    if d["oos"] is not None:
        o = d["oos"].copy()
        pct = [c for c in o.columns if c != "sharpe"]
        for c in pct:
            o[c] = o[c].map(lambda x: "" if pd.isna(x) else f"{x:.1%}")
        if "sharpe" in o:
            o["sharpe"] = d["oos"]["sharpe"].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
        st.dataframe(o, width="stretch")
    if d["wealth"] is not None:
        fig = go.Figure()
        for i, col in enumerate(d["wealth"].columns):
            dash = "dash" if "price only" in col else "dot" if "T-bill" in col else "solid"
            color = INK if "T-bill" in col else SERIES[i % len(SERIES)]
            fig.add_trace(go.Scatter(x=d["wealth"].index, y=d["wealth"][col], mode="lines", name=col,
                                     line=dict(color=color, dash=dash, width=2),
                                     hovertemplate=col + "<br>%{x|%d %b %Y}: %{y:.3f}<extra></extra>"))
        fig.add_hline(y=1, line_color=INK2, line_width=1)
        fig.update_yaxes(title="Value of KES 1")
        fig.update_layout(title="What KES 1 became")
        st.plotly_chart(fig_style(fig, 480), width="stretch")
    if d["oos"] is None and d["wealth"] is None:
        st.info("No out-of-sample files found in outputs/.")

# ---------------- tab 4
with tab4:
    st.subheader("Liquid universe")
    u = uni.loc[list(codes)].copy()
    u["adv_12m_kes"] = u["adv_12m_kes"].map(lambda x: f"{x:,.0f}")
    if "pct_days_traded_12m" in u:
        u["pct_days_traded_12m"] = u["pct_days_traded_12m"].map(lambda x: f"{x:.0%}")
    st.dataframe(u, width="stretch")

    st.subheader("Correlation of weekly returns")
    corr = d["wk"][list(codes)].corr(min_periods=52)
    fig = go.Figure(go.Heatmap(z=corr.values, x=corr.columns, y=corr.index, zmin=-1, zmax=1,
                               colorscale=[[0, "#ec4647"], [0.5, "#efefef"], [1, "#257de0"]],
                               hovertemplate="%{y} / %{x}: %{z:.2f}<extra></extra>"))
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig_style(fig, 40 + 22 * len(codes)), width="stretch")

    st.subheader("Method")
    st.markdown(f"""
- **Universe:** NSE stocks that traded on most days with meaningful daily turnover, so prices aren't stale.
- **Returns:** weekly, total return where dividend data was available, from {d['wk'].index[0]:%b %Y} to {cfg['data_end']}.
- **Optimisation:** maximum Sharpe ratio (tangency) portfolio, long-only, with per-stock and per-sector caps.
  The robust setting uses Ledoit-Wolf covariance and shrinks expected returns toward the average.
- **Allocation:** share in stocks = (E[r] − r<sub>f</sub>) / (A·σ²), between 0 and the max share; the rest goes to 91-day T-bills.
- **Data:** daily prices from Wanjawa, B., *Kenya NSE All Stocks Prices* (Mendeley Data); T-bill rate from the CBK.
- **Limits:** history is not a forecast. Not investment advice.
""", unsafe_allow_html=True)