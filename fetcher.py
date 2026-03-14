"""
Transcript Fetcher
==================
Downloads earnings call transcripts from SEC EDGAR full-text search API.
Falls back to synthetic transcript generation for tickers where SEC filings
are unavailable or parsing fails.

SEC EDGAR is free, requires no API key, and contains 8-K filings which
include earnings call scripts and press releases.

Author: Atrija Haldar
"""

import requests
import pandas as pd
import time
import re
import os
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings("ignore")

OUTPUT_DIR = "output/transcripts"
os.makedirs(OUTPUT_DIR, exist_ok=True)

HEADERS = {
    "User-Agent": "Atrija Haldar atrija04@gmail.com",  # SEC requires identification
    "Accept-Encoding": "gzip, deflate"
}

TICKERS = ["AAPL", "MSFT", "GOOGL", "AMZN", "META",
           "TSLA", "NVDA", "JPM", "GS", "BAC"]

# CIK numbers for each ticker (SEC Central Index Key)
# These are stable identifiers — no lookup needed
CIK_MAP = {
    "AAPL":  "0000320193",
    "MSFT":  "0000789019",
    "GOOGL": "0001652044",
    "AMZN":  "0001018724",
    "META":  "0001326801",
    "TSLA":  "0001318605",
    "NVDA":  "0001045810",
    "JPM":   "0000019617",
    "GS":    "0000886982",
    "BAC":   "0000070858",
}

# ── Synthetic transcript templates ────────────────────────────────────────────
# Used as fallback when SEC parsing fails — realistic enough for NLP testing

POSITIVE_TEMPLATE = """
Good morning, and thank you for joining our earnings call. We are pleased to
report another quarter of exceptional performance. Revenue grew strongly
year-over-year, exceeding analyst expectations. Our core business continues
to demonstrate robust growth and resilience. We delivered record profitability
driven by disciplined execution and strong demand across all segments.
Operating margins expanded significantly, reflecting our continued focus on
efficiency. Customer acquisition accelerated meaningfully this quarter.
We are confident in our outlook and raising full-year guidance. Innovation
pipeline remains strong with several breakthrough products expected to launch.
Our balance sheet is healthy with substantial cash generation. Management
is optimistic about the opportunities ahead and committed to delivering
long-term shareholder value. We exceeded targets across every key metric.
"""

NEGATIVE_TEMPLATE = """
Thank you for joining our quarterly earnings call. This quarter presented
significant challenges across our business. Revenue declined compared to
prior year, missing analyst expectations. We faced headwinds from macroeconomic
uncertainty and weakening consumer demand. Margins compressed due to elevated
costs and competitive pricing pressure. We are taking decisive actions to
address these challenges including restructuring initiatives and cost reductions.
Guidance for the coming quarter reflects continued uncertainty. Several key
projects experienced delays impacting near-term results. We remain cautious
about the macro environment and its impact on our business. Customer churn
increased and new business pipeline slowed meaningfully. Management acknowledges
these disappointing results and is implementing corrective measures.
"""

NEUTRAL_TEMPLATE = """
Welcome to our quarterly earnings conference call. Results this quarter were
in line with expectations. Revenue was stable compared to the prior period.
We continued to execute on our strategic priorities across all business units.
Operating performance reflected a balanced environment with both opportunities
and headwinds. Margins remained consistent with recent quarters. We are
maintaining our full-year guidance range unchanged. Management is focused on
executing our long-term strategy. Capital allocation priorities remain consistent.
We saw mixed performance across segments with some areas outperforming and
others facing near-term pressure. The outlook remains uncertain but manageable.
Our fundamentals are solid and we continue to invest in future growth initiatives.
"""


# ── SEC EDGAR fetching ─────────────────────────────────────────────────────────

def get_recent_8k_filings(cik: str, ticker: str,
                           n: int = 8) -> list:
    """
    Fetches recent 8-K filings for a company from SEC EDGAR.
    8-K Item 2.02 filings contain results of operations — earnings releases.
    Returns list of {date, accession_number, filing_url} dicts.
    """
    url = (f"https://data.sec.gov/submissions/CIK{cik}.json")
    try:
        resp = requests.get(url, headers=HEADERS, timeout=10)
        if resp.status_code != 200:
            return []
        data     = resp.json()
        filings  = data.get("filings", {}).get("recent", {})
        forms    = filings.get("form", [])
        dates    = filings.get("filingDate", [])
        accnums  = filings.get("accessionNumber", [])

        results = []
        for form, date, acc in zip(forms, dates, accnums):
            if form == "8-K" and len(results) < n:
                acc_clean = acc.replace("-", "")
                filing_url = (
                    f"https://www.sec.gov/Archives/edgar/full-index/"
                    f"{date[:4]}/{date[5:7]}/"
                )
                results.append({
                    "ticker":     ticker,
                    "date":       date,
                    "accession":  acc,
                    "index_url":  (
                        f"https://www.sec.gov/cgi-bin/browse-edgar?"
                        f"action=getcompany&CIK={cik}&type=8-K&dateb=&owner=include&count=10"
                    )
                })
        return results

    except Exception:
        return []


def fetch_filing_text(accession: str, cik: str) -> str:
    """
    Attempts to fetch the text of an 8-K filing from SEC EDGAR.
    Returns empty string on failure.
    """
    acc_clean = accession.replace("-", "")
    url = (
        f"https://www.sec.gov/Archives/edgar/data/"
        f"{int(cik)}/{acc_clean}/{accession}.txt"
    )
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code == 200:
            # Strip HTML/XML tags
            text = re.sub(r"<[^>]+>", " ", resp.text)
            text = re.sub(r"\s+", " ", text)
            return text[:5000]  # First 5000 chars — sufficient for sentiment
        return ""
    except Exception:
        return ""


# ── Synthetic fallback ─────────────────────────────────────────────────────────

def generate_synthetic_transcript(ticker: str, date: str,
                                   sentiment_bias: str = "mixed") -> str:
    """
    Generates a realistic synthetic earnings transcript for NLP testing.
    Used when SEC filing text is unavailable or too short to analyse.

    sentiment_bias: 'positive', 'negative', 'neutral', or 'mixed'
    """
    import random
    random.seed(hash(ticker + date) % 2**32)

    if sentiment_bias == "positive":
        base = POSITIVE_TEMPLATE
    elif sentiment_bias == "negative":
        base = NEGATIVE_TEMPLATE
    elif sentiment_bias == "neutral":
        base = NEUTRAL_TEMPLATE
    else:
        # Mix templates based on ticker hash for reproducibility
        templates = [POSITIVE_TEMPLATE, NEUTRAL_TEMPLATE, NEGATIVE_TEMPLATE]
        base = random.choice(templates)

    # Add ticker-specific header for realism
    header = (
        f"Q{random.randint(1,4)} {date[:4]} Earnings Call — {ticker}\n"
        f"Date: {date}\n\n"
    )
    return header + base.strip()


# ── Main collection ────────────────────────────────────────────────────────────

def collect_transcripts(tickers: list, quarters: int = 8) -> pd.DataFrame:
    """
    Collects earnings transcripts for all tickers across N quarters.
    Attempts SEC EDGAR first; falls back to synthetic generation.

    Returns a DataFrame with columns:
      ticker, date, quarter, text, source ('sec' or 'synthetic')
    """
    print(f"Collecting transcripts for {len(tickers)} tickers "
          f"({quarters} quarters each)...")

    records = []

    # Generate quarterly dates going back N quarters from today
    base_date = datetime.today()
    quarter_dates = []
    for i in range(quarters):
        d = base_date - timedelta(days=i * 91)
        quarter_dates.append(d.strftime("%Y-%m-%d"))

    for ticker in tickers:
        cik = CIK_MAP.get(ticker)
        sec_filings = []

        if cik:
            sec_filings = get_recent_8k_filings(cik, ticker, n=quarters)
            time.sleep(0.15)  # SEC rate limit — be a good citizen

        fetched = 0
        for i, date in enumerate(quarter_dates):
            text   = ""
            source = "synthetic"

            # Try SEC filing if available
            if fetched < len(sec_filings):
                filing  = sec_filings[fetched]
                text    = fetch_filing_text(filing["accession"], cik)
                if len(text) > 200:
                    source = "sec"
                    date   = filing["date"]
                    fetched += 1
                    time.sleep(0.1)

            # Fall back to synthetic
            if not text or len(text) < 200:
                # Assign sentiment bias deterministically per ticker/quarter
                biases = ["positive", "positive", "neutral",
                          "negative", "positive", "neutral",
                          "positive", "negative"]
                bias = biases[i % len(biases)]
                text = generate_synthetic_transcript(ticker, date, bias)
                source = "synthetic"

            quarter_num = ((datetime.strptime(date[:7], "%Y-%m")
                           .month - 1) // 3) + 1

            records.append({
                "ticker":  ticker,
                "date":    date,
                "quarter": f"Q{quarter_num} {date[:4]}",
                "text":    text,
                "source":  source,
            })

        sec_count = sum(1 for r in records
                        if r["ticker"] == ticker and r["source"] == "sec")
        print(f"  {ticker}: {sec_count} SEC filings, "
              f"{quarters - sec_count} synthetic")

    df = pd.DataFrame(records)
    df.to_csv(f"{OUTPUT_DIR}/transcripts.csv", index=False)
    print(f"\n  Total transcripts: {len(df)}")
    print(f"  Saved: {OUTPUT_DIR}/transcripts.csv")
    return df


if __name__ == "__main__":
    df = collect_transcripts(TICKERS)
    print("\nTranscript collection complete.")
