# fxdashboard

Streamlit FX terminal for seven major currency pairs: technical charts, correlations, a currency-strength heat map, and forex news with sentiment.

> For education only; not financial advice.

Status: Prototype. A single-file app (`fxdashboard.py`); sibling project: [stockdashboard](https://github.com/kevinmsong/stockdashboard).

## Features

- Overview tickers for EUR/USD, GBP/USD, USD/JPY, USD/CHF, USD/CAD, AUD/USD, NZD/USD (Yahoo Finance FX symbols such as `EURUSD=X`), each with last price, change versus the previous bar, and Trend / RSI labels
- Technical signal labels per pair: Trend (close vs EMA 200), RSI (overbought above 70, oversold below 30), MACD histogram sign, and Volatility (High / Normal / Low by percentile of the rolling volatility within the day)
- Charts tab: candlesticks with EMA 20/50/200, RSI, and MACD (Plotly), plus the signal summary and a volatility gauge for the selected pair
- Correlations tab: correlation matrix of 1-minute returns across the seven pairs
- Heat Map tab: a currency-strength bar chart (not a grid heat map). For each pair, the latest 1-minute bar's return is credited to the base currency and debited from the quote currency, then averaged per currency
- Forex news from NewsAPI, split into breaking, market, and analysis sections by keyword rules, with TextBlob polarity shown as up / down / neutral markers

## Requirements

See `requirements.txt` (pinned: streamlit 1.31.0, pandas 2.2.0, numpy 1.26.0, yfinance 0.2.36, plotly 5.18.0, textblob 0.17.1, newsapi-python 0.2.7, ta 0.11.0, python-dateutil 2.8.2, pytz 2024.1).

## Setup

1. Clone the repo and create a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Obtain a NewsAPI key from [newsapi.org](https://newsapi.org/) and set `NEWS_API_KEY` in the environment. The app reads that variable at startup and stops with an error if it is missing. Do not commit the key.

```bash
cp .env.example .env
# Edit .env and set NEWS_API_KEY to your own key (the file is gitignored).
set -a
source .env
set +a
```

Or export it for the current shell:

```bash
export NEWS_API_KEY=your_newsapi_key
```

## Usage

```bash
streamlit run fxdashboard.py
```

The interval is fixed in `main()` as `timeframe = "1M"` with a one-day period, so every view uses 1-minute bars for the current day. This works only because yfinance 0.2.36 lowercases the interval to `1m` before calling Yahoo; Yahoo itself rejects `1M`. The `TIMEFRAMES` mapping in the code is not wired to any control, so there is no interval selector in the UI. Use the pair selector and the Charts / Correlations / Heat Map tabs for deeper views.

## How it works

- `MarketData.get_forex_data` downloads bars with `yf.download(symbol, period="1d", interval=timeframe)` and adds SMA 20, EMA 20/50/200, RSI 14, and the MACD histogram via the `ta` library.
- Bar-to-bar returns are stored in a column named `Daily_Return`; with 1-minute bars these are 1-minute returns, not daily returns.
- `Volatility` is the 20-bar rolling standard deviation of those 1-minute returns.
- `NewsAggregator` runs two NewsAPI `get_everything` queries per page load and scores articles with TextBlob.

## Limitations

- **Volatility gauge is an intraday proxy, not annualized volatility.** The gauge is labeled "Volatility (Annualized)" but computes the 20-bar standard deviation of 1-minute returns multiplied by sqrt(252) and 100. Scaling 1-minute returns by sqrt(252) does not annualize them (that would also need the number of 1-minute bars per trading day), so the figure understates true annualized volatility. Read it only as a relative intraday measure. The progress bar saturates at 50%.
- **Heat Map is a single-bar snapshot.** Currency strength uses only the latest 1-minute return of each pair. USD appears in all seven pairs, so its value is an average of seven returns while every other currency comes from a single pair.
- **No caching.** Each Streamlit rerun downloads data again: 7 downloads for the overview, 1 for the Charts tab, 7 for Correlations, and 7 for the Heat Map (about 22 yfinance calls), plus 2 NewsAPI requests. This is slow and can hit Yahoo rate limits or NewsAPI plan quotas.
- **Not live streaming.** The header says "Live Feed", but data refreshes only when the page reruns; there is no auto-refresh.
- **Data source.** Yahoo Finance FX quotes via the unofficial yfinance library; intraday data may be delayed or incomplete. NewsAPI results depend on your plan.
- **Sentiment is lexicon-based.** TextBlob polarity on the headline and description is a rough signal, not a market forecast.
- No tests and no screenshot are included.

## Notes

- Do not commit live NewsAPI keys; rotate any key that was previously hardcoded in source.

## License

Released under the [MIT License](LICENSE).
