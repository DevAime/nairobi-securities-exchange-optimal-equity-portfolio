# Can a portfolio of NSE stocks beat the index and T-bills?

**Mean-variance optimisation on the Nairobi Securities Exchange, tested out of sample, after dividends and trading costs.**

https://nairobi-securities-exchange-optimal-equity-portfoliogit-dzygek.streamlit.app/

<img width="1530" height="682" alt="image" src="https://github.com/user-attachments/assets/b4c29fe1-7fcf-4787-afeb-646725bcb90a" />


Enter your capital and risk appetite. The app splits your money between a portfolio of liquid NSE stocks and 91-day T-bills, gives you an order ticket (shares, costs, days to build each position), and shows how the strategy did out of sample.

> Educational project, not investment advice. Expected returns are estimated from history, and history is not a forecast.

---

## Key findings

| | |
|---|---|
| **The textbook "optimal" portfolio did worst.** | Raw mean-variance (max Sharpe on historical means) returned **35.9%** a year out of sample (Jan 2025 – Jun 2026), against **52.3%** for the NSE 20. Feeding raw historical returns into an optimiser mostly fits noise. |
| **Discipline closes most of the gap.** | Shrunk expected returns, Ledoit-Wolf covariance and a 20% cap per stock reached **48.7%**. In a market-wide rally, ~2% trading costs per trade ate the rest. |
| **Stale prices fake diversification.** | Average correlation between the 22 liquid stocks is **0.06** on daily data and **0.16** on weekly data (illiquid stocks: 0.02 vs 0.05). Daily NSE data makes portfolios look safer than they are, so the analysis uses weekly returns. |
| **Liquidity is the binding constraint.** | Only **22 of 73** listed stocks trade often enough to hold. The optimal portfolio can absorb about **KES 10M** before one position (LBTY) needs more than 5 days to build at 20% of daily volume. |
| **Every strategy beat T-bills.** | All four strategies beat the 91-day T-bill (8.5% a year over the test period) by a wide margin. |

### Out of sample: what KES 1 became

Each strategy is rebuilt every quarter from January 2025 using **only data available at the time**, and pays trading costs on every rebalance.

<img width="930" height="536" alt="image" src="https://github.com/user-attachments/assets/f6ffb556-5729-45c6-ba88-c996e0f873cd" />

| Strategy | CAGR | Volatility | Sharpe | Max drawdown |
|---|---|---|---|---|
| Max Sharpe (naive) | 35.9% | 20.8% | 1.18 | -11.1% |
| Max Sharpe (robust) | 48.7% | 19.9% | 1.69 | -10.2% |
| Min variance (robust) | 46.6% | 15.7% | 2.01 | -9.6% |
| Equal weight | 48.5% | 17.0% | 1.94 | -9.2% |
| NSE 20 index (price only) | 52.3% | 17.8% | 2.00 | -9.9% |
| NASI (price only) | 48.9% | 18.7% | 1.79 | -9.8% |
| 91-day T-bill | 8.5% | – | – | – |

*Indices are price-only (no dividends). Test window: 79 weeks, 7 rebalances, one market regime, so read it as evidence, not proof.*

### 50,000 random portfolios vs the optimised frontier

Random portfolios of 2 to 22 stocks with random weights. None crosses the frontier: the optimiser finds the best mix for each level of risk. This chart is **in-sample** (it uses hindsight), which is exactly why the out-of-sample test above matters.

<img width="1622" height="1093" alt="image" src="https://github.com/user-attachments/assets/997c8e39-ab0a-4f61-8486-22dc5c33dd14" />


### Dividends change the ranking

With T-bills near 9%, a price-only analysis understates NSE stocks, especially banks.

<img width="1437" height="1484" alt="image" src="https://github.com/user-attachments/assets/a1314f8b-af71-42c4-a171-e22ba3737cc1" />


<details>
<summary>More charts: efficient frontier, correlation heatmap, capital allocation line</summary>

<img width="1528" height="1093" alt="image" src="https://github.com/user-attachments/assets/a502442e-5b3e-4a9b-a3d4-863ecafe5531" />


<img width="1908" height="1706" alt="image" src="https://github.com/user-attachments/assets/65382524-2197-4d62-8c0a-a6d2f92f1026" />


<img width="1451" height="1016" alt="image" src="https://github.com/user-attachments/assets/3e8e5a4e-27ad-43e2-a8b9-191ff3562b0b" />


</details>

---

## Method

1. **Data.** Daily prices for every NSE-listed stock, plus the NSE 10, NSE 20, NSE 25 and NASI indices, from 2022 to June 2026 (one CSV per year).
2. **Cleaning.** Column names and date formats standardised across years. Daily moves beyond ±10.5% are flagged and resolved: bonus issues and splits are adjusted, and bad prints are neutralised.
3. **Dividends.** Actual dividend records (book closure → ex-date) where available. Gaps are filled with yield-based estimates, labelled as estimates, and dropped when the price didn't fall on the ex-date.
4. **Liquid universe.** A stock must trade on at least 80% of days, turn over at least KES 1M a day on average, and have prices for at least 90% of the window.
5. **Estimation.** Weekly total returns. Expected returns shrunk 50% toward the cross-sectional mean; Ledoit-Wolf covariance.
6. **Optimisation.** Long-only max-Sharpe (tangency) and minimum-variance portfolios, capped at 20% per stock and 50% per sector, solved with SciPy SLSQP.
7. **Capital allocation line.** Share in stocks = (E[r] − r<sub>f</sub>) / (A·σ²), limited by a volatility cap per risk profile and by no borrowing. Risk-free rate = 91-day T-bill, 8.7472% (auction of 30 Nov 2026).
8. **Out-of-sample test.** Quarterly walk-forward from January 2025. The liquidity filter is re-applied at each rebalance using the trailing 12 months, and every trade pays 2% per side.

**Why the Sharpe ratio is the same for every risk profile in the app:** all profiles hold the same stock portfolio and only change how much of it they hold. Return above T-bills and volatility scale together, so their ratio, the slope of the CAL, doesn't move.

---

## Run it yourself

```bash
git clone https://github.com/YOUR-USERNAME/YOUR-REPO.git
cd YOUR-REPO
pip install -r requirements.txt

# 1. Analysis: put the yearly price CSVs in data/prices/, then run the notebook top to bottom
jupyter notebook nse_portfolio_analysis.ipynb

# 2. App: reads the files the notebook writes to outputs/
streamlit run app.py
```

The notebook also needs `scikit-learn`, `matplotlib` and `jupyter`: `pip install scikit-learn matplotlib jupyter`.

## Repository structure

```
├── nse_portfolio_analysis.ipynb   # cleaning, dividends, frontier, CAL, out-of-sample test, exports
├── app.py                         # Streamlit app
├── requirements.txt
├── data/
│   ├── prices/                    # NSE_data_all_stocks_YYYY.csv + NSE_data_stock_market_sectors.csv (download, see below)
│   └── dividends/                 # mystocks_calendar_2026.txt, dividends_manual.csv
├── outputs/                       # weights, expected returns, covariance, backtest results (read by the app)
│   └── figures/                   # charts used in this README
└── docs/screenshots/              # app screenshots
```

## Data and credits

- **Prices:** Wanjawa, B. *Kenya Nairobi Securities Exchange (NSE) All Stocks Prices* (2022–2026 editions), Mendeley Data. <!-- add the DOI for each year -->
- **Dividends:** live.mystocks.co.ke corporate-actions calendar; dividend histories from stockanalysis.com and africanfinancials.com.
- **Risk-free rate:** 91-day Treasury bill rates, Central Bank of Kenya.

## Limitations

- The out-of-sample window (Jan 2025 – Jun 2026) is short and covers one strong bull market.
- Some 2022–2025 dividends are estimated from the latest payment pattern; see the coverage table in the notebook.
- Index comparisons are price-only, because the indices exclude dividends.
- The trading cost (2% per side), lot size and ex-date convention are assumptions; check them against current broker and NSE rules.
- Expected returns from a rally period are optimistic. The app's haircut slider lets you test more conservative assumptions.

## Author

**YOUR NAME**, BSc Data Science & Analytics, United States International University – Africa
[LinkedIn](https://www.linkedin.com/in/aime-muganga-12a1042b7/) · [Email](mailto:aimemuganga07@gmail.com)

Feedback from people who manage NSE portfolios is very welcome. Open an issue or message me.
