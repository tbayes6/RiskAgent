"""10-K Risk Factor Agent - web app for the INFS 348 final demo.

Run locally:   streamlit run app.py
Needs (same folder): topic_model.joblib, paragraphs_with_themes.csv.gz
OpenAI key: set OPENAI_API_KEY as an environment variable, or in .streamlit/secrets.toml
            (on Streamlit Community Cloud: App settings -> Secrets).
"""
import os
import re
import time

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

MODEL = "gpt-5-nano"
THEME_NAMES = ["General results of operations (boilerplate)", "Stock and shareholder structure", "Tax",
               "Regulation and data privacy", "Products and competition", "Intellectual property",
               "Cybersecurity and IT systems", "Credit, capital and liquidity",
               "Supply chain and COVID-19", "\"The Company\" self-references (boilerplate)"]
COMPANIES = {
    "AAPL": "Apple", "ABBV": "AbbVie", "AMAT": "Applied Materials", "AMD": "AMD", "AMGN": "Amgen",
    "AMZN": "Amazon", "ANET": "Arista Networks", "AVGO": "Broadcom", "AXP": "American Express",
    "BAC": "Bank of America", "BRK-B": "Berkshire Hathaway", "CAT": "Caterpillar", "COST": "Costco",
    "CRWD": "CrowdStrike", "CSCO": "Cisco", "CVX": "Chevron", "GE": "GE Aerospace", "GOOGL": "Alphabet",
    "GS": "Goldman Sachs", "HD": "Home Depot", "IBM": "IBM", "INTC": "Intel", "JNJ": "Johnson & Johnson",
    "JPM": "JPMorgan Chase", "KO": "Coca-Cola", "LLY": "Eli Lilly", "LRCX": "Lam Research",
    "MA": "Mastercard", "META": "Meta Platforms", "MRK": "Merck", "MS": "Morgan Stanley",
    "MSFT": "Microsoft", "MU": "Micron", "NFLX": "Netflix", "NVDA": "NVIDIA", "ORCL": "Oracle",
    "PANW": "Palo Alto Networks", "PG": "Procter & Gamble", "PLTR": "Palantir", "PM": "Philip Morris",
    "RTX": "RTX", "TMO": "Thermo Fisher", "TSLA": "Tesla", "TXN": "Texas Instruments",
    "UNH": "UnitedHealth", "V": "Visa", "WMT": "Walmart", "XOM": "Exxon Mobil",
}

SHORT = {"Stock and shareholder structure": "Stock structure", "Regulation and data privacy": "Regulation",
         "Products and competition": "Products", "Intellectual property": "IP", "Cybersecurity and IT systems": "Cybersecurity",
         "Credit, capital and liquidity": "Credit", "Supply chain and COVID-19": "Supply chain", "Tax": "Tax"}

st.set_page_config(page_title="10-K Risk Factor Agent", page_icon="📄", layout="centered")


# ---------- Load the saved model and paragraphs once ----------
@st.cache_resource
def load_model():
    saved = joblib.load("topic_model.joblib")
    return saved["vectorizer"], saved["nmf"]


@st.cache_data
def load_paragraphs():
    return pd.read_csv("paragraphs_with_themes.csv.gz")


def get_api_key():
    try:
        return st.secrets["OPENAI_API_KEY"]
    except Exception:
        return os.environ.get("OPENAI_API_KEY")


vectorizer, nmf = load_model()
paras_df = load_paragraphs()


# ---------- Agent tools (same logic as Step 10 of the notebook) ----------
def get_paragraphs(ticker):
    return paras_df[paras_df["ticker"] == ticker].copy()


def score_topics(df):
    weights = nmf.transform(vectorizer.transform(df["text"]))
    df["theme"] = [THEME_NAMES[i] for i in weights.argmax(axis=1)]
    df["theme_weight"] = weights.max(axis=1)
    return df


def compare_years(df, top_n=3):
    shares = df.groupby("fiscal_year")["theme"].value_counts(normalize=True).unstack(fill_value=0)
    prev, last = sorted(shares.index)[-2:]
    real = [t for t in shares.columns if "boilerplate" not in t.lower()]
    change = (shares.loc[last, real] - shares.loc[prev, real]).sort_values()
    flagged = pd.concat([change.tail(top_n)[::-1], change.head(top_n)])   # top increases, then decreases
    return shares, change, flagged, prev, last


def summarize_changes(ticker, df, flagged, prev, last, api_key):
    from openai import OpenAI
    evidence = []
    for theme, chg in flagged.items():
        year = last if chg > 0 else prev
        top = df[(df["theme"] == theme) & (df["fiscal_year"] == year)].nlargest(2, "theme_weight")
        for _, r in top.iterrows():
            evidence.append(f"[{r['para_id']}] ({theme}, FY{year}) {r['text'][:600]}")
    changes = "\n".join(f"- {t}: {c * 100:+.1f} percentage points" for t, c in flagged.items())
    prompt = f"""You are helping an investment analyst review {ticker}'s 10-K Risk Factors (Item 1A).

Change in each theme's share of risk paragraphs, FY{prev} to FY{last}:
{changes}

Evidence paragraphs:
{chr(10).join(evidence)}

Write a summary of at most 150 words on what changed in {ticker}'s risk disclosures.
Rules: use only the evidence above. Cite paragraph IDs in brackets after each claim, e.g. [AAPL_2025_4].
Evidence for increases comes from FY{last}; evidence for decreases comes from FY{prev}, showing what the
company said more about before. Do not say that FY{last} evidence is missing.
If the evidence does not explain a change, say so instead of guessing."""
    client = OpenAI(api_key=api_key)
    return client.responses.create(model=MODEL, input=prompt).output_text


# ---------- Page ----------
st.title("10-K Risk Factor Agent")
st.write("Pick a company to see how the risk factors in its annual report (10-K, Item 1A) "
         "changed between its last two filings, with every claim tied to the original paragraph.")

tickers = sorted(paras_df["ticker"].unique())
col1, col2 = st.columns([3, 1])
ticker = col1.selectbox("Company", tickers, index=tickers.index("NVDA"),
                        format_func=lambda t: f"{COMPANIES.get(t, t)} ({t})")
col2.write("")
col2.write("")
run = col2.button("Analyze", type="primary", use_container_width=True)

if run:
    start = time.time()
    with st.spinner(f"Scoring {ticker}'s risk paragraphs..."):
        df = score_topics(get_paragraphs(ticker))
        shares, change, flagged, prev, last = compare_years(df)
    real = list(change.index)
    boiler = 1 - shares.loc[last, real].sum()

    st.subheader(f"{COMPANIES.get(ticker, ticker)}: FY{prev} → FY{last}")
    m1, m2, m3 = st.columns(3)
    m1.metric(f"Paragraphs FY{last}", int((df.fiscal_year == last).sum()),
              int((df.fiscal_year == last).sum() - (df.fiscal_year == prev).sum()))
    m2.metric("Biggest increase", SHORT.get(change.index[-1], change.index[-1]), f"{change.iloc[-1] * 100:+.1f} pts")
    m3.metric("Biggest decrease", SHORT.get(change.index[0], change.index[0]), f"{change.iloc[0] * 100:+.1f} pts")

    fig, ax = plt.subplots(figsize=(7, 3.4))
    vals = change * 100
    ax.barh(vals.index, vals.values, color=["#ec4647" if v < 0 else "#257de0" for v in vals.values], height=0.6)
    ax.axvline(0, color="#999", lw=0.8)
    for y, v in enumerate(vals.values):
        ax.text(v + (0.1 if v >= 0 else -0.1), y, f"{v:+.1f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=9)
    ax.set_xlabel("Change in share of risk paragraphs (percentage points)")
    ax.spines[["top", "right"]].set_visible(False)
    lim = max(abs(vals).max() * 1.3, 1)
    ax.set_xlim(-lim, lim)
    plt.tight_layout()
    st.pyplot(fig)
    st.caption(f"{boiler:.0%} of FY{last} paragraphs are boilerplate and are left out of the chart.")

    st.subheader("Agent summary")
    api_key = get_api_key()
    summary = None
    if not api_key:
        st.warning("No OpenAI API key found, so the written summary is skipped. "
                   "The chart above comes from our own model and still works.")
    else:
        with st.spinner("Writing the summary..."):
            try:
                summary = summarize_changes(ticker, df, flagged, prev, last, api_key)
                st.markdown(summary.replace("[", "**[").replace("]", "]**"))
            except Exception as e:
                st.error(f"The AI summary failed: {e}")

    st.subheader("Evidence paragraphs")
    if summary:
        ids = list(dict.fromkeys(re.findall(r"[A-Z][A-Z\-]*_\d{4}_\d+", summary)))
    else:   # no summary: show the strongest paragraph for each flagged theme instead
        ids = []
        for theme, chg in flagged.items():
            year = last if chg > 0 else prev
            ids += list(df[(df.theme == theme) & (df.fiscal_year == year)].nlargest(1, "theme_weight").para_id)
    cited = df.set_index("para_id").reindex(ids).dropna(subset=["text"])
    for pid, r in cited.iterrows():
        with st.expander(f"[{pid}] · {r['theme']} · FY{r['fiscal_year']}"):
            st.write(r["text"])

    st.caption(f"Done in {time.time() - start:.1f} seconds. Theme shares measure how much a company "
               "discloses about a topic, not how risky it is. Research support only, not investment advice.")
else:
    st.info("Choose a company and click **Analyze**.")
