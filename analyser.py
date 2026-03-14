"""
Sentiment Analyser
==================
Scores earnings call transcripts using three complementary NLP approaches:

  1. FinBERT-style lexicon (Loughran-McDonald financial wordlist)
     Domain-specific — words like "uncertainty" are negative in finance
     but neutral in general English. This is the standard in academic
     finance NLP research.

  2. VADER (rule-based)
     Fast, interpretable, handles punctuation and capitalisation.
     Good baseline for comparison.

  3. Composite score
     Weighted combination of both — more robust than either alone.

Outputs per-transcript sentiment scores and a summary DataFrame
ready for joining to price data.

Author: Atrija Haldar
"""

import pandas as pd
import numpy as np
import re
import os
from collections import Counter
import warnings
warnings.filterwarnings("ignore")

OUTPUT_DIR = "output/sentiment"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Loughran-McDonald Financial Sentiment Lexicon ─────────────────────────────
# Subset of the full LM wordlist — the most predictive terms for
# earnings call sentiment research (based on Loughran & McDonald 2011)

LM_POSITIVE = {
    "achieve", "achievement", "acquisitions", "advance", "advances",
    "advantaged", "advantages", "best", "better", "breakthrough",
    "broad", "capabilities", "collaborative", "commitment", "committed",
    "competitive", "confidence", "confident", "deliver", "delivered",
    "delivering", "disciplined", "efficiency", "efficient", "exceeded",
    "exceeding", "exceptional", "expand", "expanding", "expansion",
    "growth", "growing", "grew", "highest", "improvement", "improved",
    "improving", "increase", "increased", "increasing", "innovation",
    "innovative", "leader", "leading", "momentum", "optimistic",
    "outperform", "outperformed", "outstanding", "profitability",
    "profitable", "progress", "promising", "raising", "record",
    "resilient", "robust", "solid", "strength", "strong", "stronger",
    "strongest", "success", "successful", "superior", "sustainable",
    "transformative", "value", "winning",
}

LM_NEGATIVE = {
    "adverse", "caution", "cautious", "challenge", "challenged",
    "challenges", "challenging", "competitive", "concern", "concerned",
    "concerns", "constrained", "constraint", "decline", "declined",
    "declining", "decrease", "decreased", "decreasing", "delay",
    "delayed", "delays", "deteriorate", "difficult", "difficulties",
    "difficulty", "disappointment", "disappointing", "disruption",
    "disruptions", "downturn", "erosion", "fail", "failed", "failure",
    "headwind", "headwinds", "impairment", "impede", "inability",
    "inflation", "instability", "insufficient", "loss", "losses",
    "lower", "missed", "missing", "negative", "obstacle", "obstacles",
    "pressure", "pressures", "recession", "restructuring", "risk",
    "risks", "risky", "shortfall", "slowing", "slowdown", "sluggish",
    "struggle", "struggled", "uncertain", "uncertainty", "unfavourable",
    "unfavorable", "volatile", "volatility", "weak", "weaken",
    "weakened", "weakening", "weakness", "worsen", "worsening",
}

LM_UNCERTAINTY = {
    "ambiguous", "appears", "approximately", "believe", "believes",
    "contingency", "depend", "depending", "doubt", "exposure",
    "fluctuate", "fluctuation", "indefinite", "indefinitely",
    "likelihood", "maybe", "might", "unclear", "uncertain",
    "uncertainty", "unpredictable", "variable", "varies",
}


# ── VADER-style rule-based scorer ─────────────────────────────────────────────

VADER_POSITIVE = {
    "good": 0.7, "great": 0.9, "excellent": 1.0, "outstanding": 1.0,
    "wonderful": 0.9, "fantastic": 0.9, "superb": 0.9, "best": 0.8,
    "better": 0.5, "improved": 0.6, "strong": 0.6, "robust": 0.7,
    "positive": 0.6, "success": 0.7, "successful": 0.7, "record": 0.8,
    "growth": 0.6, "profit": 0.6, "revenue": 0.3, "increased": 0.5,
    "exceeded": 0.8, "accelerated": 0.6, "momentum": 0.6,
}

VADER_NEGATIVE = {
    "bad": -0.7, "terrible": -1.0, "awful": -0.9, "poor": -0.6,
    "weak": -0.6, "worse": -0.6, "worst": -0.9, "declined": -0.6,
    "loss": -0.7, "losses": -0.7, "missed": -0.7, "failed": -0.8,
    "challenging": -0.4, "difficult": -0.5, "risk": -0.4,
    "pressure": -0.5, "headwind": -0.6, "slowdown": -0.7,
    "restructuring": -0.5, "uncertainty": -0.5, "cautious": -0.4,
    "disappointing": -0.8, "declined": -0.6, "decreased": -0.5,
}

INTENSIFIERS = {"very", "extremely", "highly", "significantly",
                "considerably", "substantially", "markedly"}
NEGATORS     = {"not", "no", "never", "neither", "nor", "without",
                "hardly", "barely", "scarcely"}


# ── Text preprocessing ─────────────────────────────────────────────────────────

def preprocess(text: str) -> list:
    """Lowercases, strips punctuation, tokenises."""
    text   = text.lower()
    text   = re.sub(r"[^\w\s]", " ", text)
    tokens = text.split()
    return tokens


# ── Scorer 1: Loughran-McDonald ───────────────────────────────────────────────

def lm_score(text: str) -> dict:
    """
    Computes LM sentiment scores.
    Returns positive_ratio, negative_ratio, uncertainty_ratio,
    and a composite net score in [-1, 1].
    """
    tokens    = preprocess(text)
    total     = max(len(tokens), 1)

    pos_count = sum(1 for t in tokens if t in LM_POSITIVE)
    neg_count = sum(1 for t in tokens if t in LM_NEGATIVE)
    unc_count = sum(1 for t in tokens if t in LM_UNCERTAINTY)

    pos_ratio = pos_count / total
    neg_ratio = neg_count / total
    unc_ratio = unc_count / total

    # Net score: positive dominance in [-1, 1]
    denom = pos_ratio + neg_ratio
    if denom > 0:
        net = (pos_ratio - neg_ratio) / denom
    else:
        net = 0.0

    # Uncertainty penalty: high uncertainty dampens confidence
    net = net * (1 - 0.5 * unc_ratio * 10)
    net = max(-1.0, min(1.0, net))

    return {
        "lm_positive_ratio": round(pos_ratio, 5),
        "lm_negative_ratio": round(neg_ratio, 5),
        "lm_uncertainty_ratio": round(unc_ratio, 5),
        "lm_net_score": round(net, 4),
        "lm_pos_count": pos_count,
        "lm_neg_count": neg_count,
    }


# ── Scorer 2: VADER-style ─────────────────────────────────────────────────────

def vader_score(text: str) -> dict:
    """
    Rule-based sentiment with intensifier and negation handling.
    Returns compound score in [-1, 1].
    """
    tokens     = preprocess(text)
    scores     = []
    i          = 0

    while i < len(tokens):
        token = tokens[i]
        score = 0.0

        if token in VADER_POSITIVE:
            score = VADER_POSITIVE[token]
        elif token in VADER_NEGATIVE:
            score = VADER_NEGATIVE[token]

        if score != 0.0:
            # Look back 2 tokens for negators and intensifiers
            window = tokens[max(0, i-2): i]
            if any(w in NEGATORS for w in window):
                score *= -0.75
            if any(w in INTENSIFIERS for w in window):
                score *= 1.3

            scores.append(score)
        i += 1

    if not scores:
        return {"vader_compound": 0.0, "vader_pos": 0, "vader_neg": 0}

    raw_sum   = sum(scores)
    alpha     = 15
    compound  = raw_sum / np.sqrt(raw_sum**2 + alpha)

    return {
        "vader_compound": round(compound, 4),
        "vader_pos": sum(1 for s in scores if s > 0),
        "vader_neg": sum(1 for s in scores if s < 0),
    }


# ── Composite scorer ──────────────────────────────────────────────────────────

def composite_score(lm: dict, vader: dict) -> float:
    """
    Weighted combination: LM is more domain-appropriate for earnings,
    so we weight it 60/40 vs VADER.
    """
    score = 0.6 * lm["lm_net_score"] + 0.4 * vader["vader_compound"]
    return round(score, 4)


def sentiment_label(score: float) -> str:
    """Converts numeric score to categorical label."""
    if score >  0.15:
        return "positive"
    elif score < -0.15:
        return "negative"
    else:
        return "neutral"


# ── Main scoring pipeline ──────────────────────────────────────────────────────

def score_transcripts(transcripts: pd.DataFrame) -> pd.DataFrame:
    """
    Scores all transcripts and returns enriched DataFrame with
    per-document sentiment metrics.
    """
    print(f"Scoring {len(transcripts)} transcripts...")

    results = []
    for _, row in transcripts.iterrows():
        text  = str(row["text"])
        lm    = lm_score(text)
        vader = vader_score(text)
        comp  = composite_score(lm, vader)

        result = {
            "ticker":          row["ticker"],
            "date":            row["date"],
            "quarter":         row.get("quarter", ""),
            "source":          row.get("source", ""),
            "text_length":     len(text.split()),
            **lm,
            **vader,
            "composite_score": comp,
            "sentiment_label": sentiment_label(comp),
        }
        results.append(result)

    df = pd.DataFrame(results)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["ticker", "date"]).reset_index(drop=True)

    # Summary
    label_counts = df["sentiment_label"].value_counts()
    print(f"\n  Sentiment distribution:")
    for label, count in label_counts.items():
        print(f"    {label:<12} {count:>4} transcripts")

    df.to_csv(f"{OUTPUT_DIR}/sentiment_scores.csv", index=False)
    print(f"\n  Saved: {OUTPUT_DIR}/sentiment_scores.csv")
    return df


def ticker_sentiment_summary(scores: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregates sentiment to ticker level — mean score,
    trend (latest vs earliest), and dominant label.
    """
    summary = scores.groupby("ticker").agg(
        mean_composite  = ("composite_score", "mean"),
        mean_lm         = ("lm_net_score", "mean"),
        mean_vader      = ("vader_compound", "mean"),
        n_positive      = ("sentiment_label",
                           lambda x: (x == "positive").sum()),
        n_negative      = ("sentiment_label",
                           lambda x: (x == "negative").sum()),
        n_neutral       = ("sentiment_label",
                           lambda x: (x == "neutral").sum()),
        latest_score    = ("composite_score", "last"),
        earliest_score  = ("composite_score", "first"),
        n_quarters      = ("quarter", "nunique"),
    ).reset_index()

    summary["sentiment_trend"] = (
        summary["latest_score"] - summary["earliest_score"]
    ).round(4)
    summary["dominant_label"] = summary[
        ["n_positive", "n_negative", "n_neutral"]
    ].idxmax(axis=1).str.replace("n_", "")

    summary.to_csv(f"{OUTPUT_DIR}/ticker_sentiment_summary.csv", index=False)
    print(f"  Saved: {OUTPUT_DIR}/ticker_sentiment_summary.csv")
    return summary


if __name__ == "__main__":
    transcripts = pd.read_csv("output/transcripts/transcripts.csv")
    scores      = score_transcripts(transcripts)
    summary     = ticker_sentiment_summary(scores)
    print("\nSentiment scoring complete.")
