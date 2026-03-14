"""
Price Reaction Analyser
========================
Joins earnings sentiment scores to equity price returns and tests whether
management tone in earnings calls predicts short-term price movement.

Research question:
  Does positive (negative) earnings call sentiment predict positive (negative)
  abnormal returns in the 1, 3, and 5 trading days following the call?

Methodology:
  - Event study: compute abnormal returns around earnings dates
  - Abnormal return = stock return - market return (SPY) on same day
  - Group transcripts by sentiment label and compare return distributions
  - Compute point-biserial correlation between sentiment score and returns
  - Test statistical significance with t-test

This mirrors the methodology of academic finance NLP papers.

Author: Atrija Haldar
"""

import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from scipy import stats
import os
import warnings
warnings.filterwarnings("ignore")

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    import plotly.express as px
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

OUTPUT_DIR = "output/analysis"
os.makedirs(OUTPUT_DIR, exist_ok=True)

TICKERS      = ["AAPL", "MSFT", "GOOGL", "AMZN", "META",
                "TSLA", "NVDA", "JPM", "GS", "BAC"]
MARKET_PROXY = "SPY"
EVENT_WINDOWS = [1, 3, 5]    # Days after earnings to measure return


# ── 1. Price data ──────────────────────────────────────────────────────────────

def fetch_price_data(tickers: list, market: str) -> tuple:
    """
    Downloads 6 years of daily adjusted closes.
    Returns stock returns and market returns as separate DataFrames.
    """
    print("Fetching price data for event study...")
    end   = datetime.today().strftime("%Y-%m-%d")
    start = (datetime.today() - timedelta(days=6*365)).strftime("%Y-%m-%d")

    all_t = tickers + [market]
    raw   = yf.download(all_t, start=start, end=end,
                        auto_adjust=True, progress=False)
    closes = raw["Close"].ffill().dropna()

    returns        = np.log(closes / closes.shift(1)).dropna()
    stock_returns  = returns[tickers]
    market_returns = returns[market]

    print(f"  Price data: {stock_returns.shape[0]} days")
    return stock_returns, market_returns


# ── 2. Abnormal returns ────────────────────────────────────────────────────────

def compute_abnormal_returns(stock_returns: pd.DataFrame,
                              market_returns: pd.Series) -> pd.DataFrame:
    """
    Computes daily abnormal returns for each stock.
    AR(t) = R_stock(t) - R_market(t)

    Simple market-adjusted model — appropriate for short event windows.
    """
    abnormal = stock_returns.sub(market_returns, axis=0)
    return abnormal


def compute_cumulative_abnormal_returns(abnormal: pd.DataFrame,
                                         event_date: str,
                                         ticker: str,
                                         windows: list) -> dict:
    """
    Computes Cumulative Abnormal Returns (CAR) over event windows
    starting the day after the earnings call date.

    CAR[1,N] = sum of AR from t+1 to t+N
    """
    try:
        event_dt = pd.Timestamp(event_date)
        ticker_ar = abnormal[ticker].dropna()

        # Find next available trading day after event
        future_dates = ticker_ar.index[ticker_ar.index > event_dt]
        if len(future_dates) == 0:
            return {f"car_{w}d": np.nan for w in windows}

        cars = {}
        for w in windows:
            if len(future_dates) >= w:
                car = ticker_ar.loc[future_dates[:w]].sum()
                cars[f"car_{w}d"] = round(car, 6)
            else:
                cars[f"car_{w}d"] = np.nan

        return cars

    except Exception:
        return {f"car_{w}d": np.nan for w in windows}


# ── 3. Event study ─────────────────────────────────────────────────────────────

def run_event_study(sentiment: pd.DataFrame,
                    stock_returns: pd.DataFrame,
                    market_returns: pd.Series) -> pd.DataFrame:
    """
    Joins sentiment scores to forward abnormal returns for each
    earnings event. This is the core research dataset.
    """
    print("\nRunning event study...")
    abnormal = compute_abnormal_returns(stock_returns, market_returns)

    records = []
    for _, row in sentiment.iterrows():
        ticker = row["ticker"]
        date   = str(row["date"])[:10]

        if ticker not in abnormal.columns:
            continue

        cars = compute_cumulative_abnormal_returns(
            abnormal, date, ticker, EVENT_WINDOWS
        )

        records.append({
            "ticker":          ticker,
            "date":            date,
            "quarter":         row.get("quarter", ""),
            "composite_score": row["composite_score"],
            "lm_net_score":    row["lm_net_score"],
            "vader_compound":  row["vader_compound"],
            "sentiment_label": row["sentiment_label"],
            "lm_pos_count":    row.get("lm_pos_count", 0),
            "lm_neg_count":    row.get("lm_neg_count", 0),
            **cars,
        })

    df = pd.DataFrame(records).dropna(subset=["car_1d"])
    print(f"  Event study observations: {len(df)}")
    return df


# ── 4. Statistical analysis ────────────────────────────────────────────────────

def analyse_sentiment_return_relationship(events: pd.DataFrame) -> dict:
    """
    Tests three hypotheses:

    H1: Positive sentiment transcripts predict positive abnormal returns
    H2: Negative sentiment transcripts predict negative abnormal returns
    H3: Composite score is significantly correlated with forward returns

    Reports correlation, t-statistic, p-value, and mean returns
    by sentiment group for each event window.
    """
    print("\nAnalysing sentiment-return relationship...")
    results = {}

    for window in EVENT_WINDOWS:
        col    = f"car_{window}d"
        subset = events[["composite_score", "sentiment_label", col]].dropna()

        if len(subset) < 5:
            continue

        # Correlation test
        corr, pval = stats.pearsonr(
            subset["composite_score"], subset[col]
        )

        # Group means
        group_means = subset.groupby("sentiment_label")[col].agg(
            ["mean", "std", "count"]
        ).round(5)

        # T-test: positive vs negative groups
        pos_returns = subset[subset.sentiment_label == "positive"][col]
        neg_returns = subset[subset.sentiment_label == "negative"][col]

        if len(pos_returns) >= 2 and len(neg_returns) >= 2:
            t_stat, t_pval = stats.ttest_ind(pos_returns, neg_returns)
        else:
            t_stat, t_pval = np.nan, np.nan

        results[f"{window}d"] = {
            "window":          f"{window} day",
            "n_events":        len(subset),
            "correlation":     round(corr, 4),
            "p_value":         round(pval, 4),
            "significant":     pval < 0.05,
            "t_stat_pos_neg":  round(t_stat, 3) if not np.isnan(t_stat) else "n/a",
            "t_pval_pos_neg":  round(t_pval, 4) if not np.isnan(t_pval) else "n/a",
            "group_means":     group_means,
        }

        sig = "✓ significant" if pval < 0.05 else "✗ not significant"
        print(f"  {window}-day CAR: corr={corr:.3f}, p={pval:.3f} — {sig}")
        if not group_means.empty:
            for label, row in group_means.iterrows():
                print(f"    {label:<10} mean={row['mean']:.4f}  "
                      f"n={int(row['count'])}")

    return results


def build_summary_table(events: pd.DataFrame,
                         stats_results: dict) -> pd.DataFrame:
    """Builds a clean summary table for export and presentation."""
    rows = []
    for window, res in stats_results.items():
        rows.append({
            "Event window":        res["window"],
            "N events":            res["n_events"],
            "Sentiment-return corr": res["correlation"],
            "P-value":             res["p_value"],
            "Statistically significant (p<0.05)": res["significant"],
            "T-stat (pos vs neg)": res["t_stat_pos_neg"],
        })
    return pd.DataFrame(rows)


# ── 5. Dashboard ───────────────────────────────────────────────────────────────

def build_dashboard(events: pd.DataFrame, stats_results: dict,
                    summary: pd.DataFrame):
    """
    Interactive Plotly dashboard:
      - Scatter: sentiment score vs 1-day CAR (one point per event)
      - Box plot: CAR distribution by sentiment label
      - Bar: mean CAR by sentiment group across windows
      - Table: statistical test summary
      - Heatmap: per-ticker mean sentiment vs mean return
    """
    if not PLOTLY_AVAILABLE:
        print("\n  Skipping dashboard — plotly not installed.")
        return

    print("\nBuilding analysis dashboard...")

    colors = {
        "positive": "#1D9E75",
        "neutral":  "#888780",
        "negative": "#D85A30",
    }

    fig = make_subplots(
        rows=3, cols=2,
        subplot_titles=[
            "Sentiment score vs 1-day abnormal return",
            "CAR distribution by sentiment label (1-day)",
            "Mean CAR by sentiment group across windows",
            "Statistical significance summary",
            "Per-ticker: mean sentiment vs mean 1-day CAR",
            "Sentiment score over time — all tickers",
        ],
        vertical_spacing=0.13,
        horizontal_spacing=0.1,
        specs=[
            [{"type": "scatter"}, {"type": "box"}],
            [{"type": "bar"},     {"type": "table"}],
            [{"type": "scatter"}, {"type": "scatter"}],
        ]
    )

    # 1. Scatter: score vs return
    for label, color in colors.items():
        subset = events[events.sentiment_label == label]
        if subset.empty:
            continue
        fig.add_trace(go.Scatter(
            x=subset["composite_score"],
            y=subset["car_1d"],
            mode="markers",
            name=label,
            marker=dict(color=color, size=7, opacity=0.7),
            text=subset["ticker"] + " " + subset["date"].astype(str),
            hovertemplate="%{text}<br>Score: %{x:.3f}<br>CAR: %{y:.4f}",
        ), row=1, col=1)

    # Add regression line
    clean = events[["composite_score", "car_1d"]].dropna()
    if len(clean) >= 3:
        m, b = np.polyfit(clean["composite_score"], clean["car_1d"], 1)
        x_range = np.linspace(clean["composite_score"].min(),
                               clean["composite_score"].max(), 50)
        fig.add_trace(go.Scatter(
            x=x_range, y=m * x_range + b,
            mode="lines",
            name="regression",
            line=dict(color="#185FA5", width=1.5, dash="dot"),
            showlegend=False,
        ), row=1, col=1)

    # 2. Box plot by label
    for label, color in colors.items():
        subset = events[events.sentiment_label == label]["car_1d"].dropna()
        if subset.empty:
            continue
        fig.add_trace(go.Box(
            y=subset, name=label,
            marker_color=color,
            boxmean=True,
            showlegend=False,
        ), row=1, col=2)

    # 3. Bar: mean CAR by group across windows
    for label, color in colors.items():
        means = []
        windows_labels = []
        for window_key, res in stats_results.items():
            col     = f"car_{window_key.replace('d', '')}d"
            subset  = events[events.sentiment_label == label][col].dropna()
            if not subset.empty:
                means.append(subset.mean())
                windows_labels.append(res["window"])
        if means:
            fig.add_trace(go.Bar(
                x=windows_labels, y=means,
                name=label,
                marker_color=color,
                showlegend=False,
            ), row=2, col=1)

    # 4. Summary table
    fig.add_trace(go.Table(
        header=dict(
            values=list(summary.columns),
            fill_color="#E6F1FB",
            font=dict(size=10),
            align="left",
        ),
        cells=dict(
            values=[summary[c] for c in summary.columns],
            font=dict(size=10),
            align="left",
        )
    ), row=2, col=2)

    # 5. Per-ticker scatter
    ticker_agg = events.groupby("ticker").agg(
        mean_sentiment=("composite_score", "mean"),
        mean_car_1d=("car_1d", "mean"),
        dominant_label=("sentiment_label",
                         lambda x: x.value_counts().index[0])
    ).reset_index()

    for label, color in colors.items():
        subset = ticker_agg[ticker_agg.dominant_label == label]
        if subset.empty:
            continue
        fig.add_trace(go.Scatter(
            x=subset["mean_sentiment"],
            y=subset["mean_car_1d"],
            mode="markers+text",
            text=subset["ticker"],
            textposition="top center",
            name=label,
            marker=dict(color=color, size=10),
            showlegend=False,
        ), row=3, col=1)

    # 6. Sentiment over time
    events["date_dt"] = pd.to_datetime(events["date"])
    for ticker in events["ticker"].unique()[:5]:  # Top 5 for clarity
        subset = events[events.ticker == ticker].sort_values("date_dt")
        fig.add_trace(go.Scatter(
            x=subset["date_dt"],
            y=subset["composite_score"],
            mode="lines+markers",
            name=ticker,
            line=dict(width=1.5),
            marker=dict(size=5),
            showlegend=True,
        ), row=3, col=2)

    fig.update_layout(
        title="Earnings Sentiment & Price Reaction — Research Dashboard",
        height=1100,
        template="plotly_white",
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
        barmode="group",
        font=dict(size=11),
    )
    fig.add_hline(y=0, row=1, col=1,
                  line=dict(color="gray", width=0.8, dash="dot"))
    fig.add_hline(y=0, row=1, col=2,
                  line=dict(color="gray", width=0.8, dash="dot"))
    fig.add_hline(y=0, row=2, col=1,
                  line=dict(color="gray", width=0.8, dash="dot"))

    path = f"{OUTPUT_DIR}/sentiment_analysis_dashboard.html"
    fig.write_html(path)
    print(f"  Dashboard saved: {path}")


# ── 6. Export ──────────────────────────────────────────────────────────────────

def export_analysis_outputs(events: pd.DataFrame,
                              stats_results: dict,
                              summary: pd.DataFrame):
    print("\nExporting analysis outputs...")
    events.to_csv(f"{OUTPUT_DIR}/event_study_results.csv", index=False)
    summary.to_csv(f"{OUTPUT_DIR}/statistical_summary.csv", index=False)

    # Per-ticker breakdown
    ticker_summary = events.groupby("ticker").agg(
        n_events         = ("date", "count"),
        mean_sentiment   = ("composite_score", "mean"),
        mean_car_1d      = ("car_1d", "mean"),
        mean_car_3d      = ("car_3d", "mean"),
        mean_car_5d      = ("car_5d", "mean"),
        pct_positive     = ("sentiment_label",
                            lambda x: (x == "positive").mean()),
    ).round(4).reset_index()
    ticker_summary.to_csv(f"{OUTPUT_DIR}/ticker_breakdown.csv", index=False)

    print(f"  Saved: {OUTPUT_DIR}/event_study_results.csv")
    print(f"  Saved: {OUTPUT_DIR}/statistical_summary.csv")
    print(f"  Saved: {OUTPUT_DIR}/ticker_breakdown.csv")


# ── Main ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sentiment     = pd.read_csv("output/sentiment/sentiment_scores.csv")
    stock_returns, market_returns = fetch_price_data(TICKERS, MARKET_PROXY)
    events        = run_event_study(sentiment, stock_returns, market_returns)
    stats_results = analyse_sentiment_return_relationship(events)
    summary       = build_summary_table(events, stats_results)
    build_dashboard(events, stats_results, summary)
    export_analysis_outputs(events, stats_results, summary)
    print("\nPrice reaction analysis complete.")
