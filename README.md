# 🤖 AI-Powered Stock Trading Bot

An automated intraday trading system for NSE Indian stocks using Machine Learning, Technical Analysis, and News Sentiment — built entirely with free tools.

![Python](https://img.shields.io/badge/Python-3.11-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Market](https://img.shields.io/badge/Market-NSE%20India-orange)
![Mode](https://img.shields.io/badge/Mode-Paper%20Trading-yellow)

---

## ⚠️ Disclaimer

This project is for **educational purposes only**. Past performance does not guarantee future results. Always paper trade extensively before using real money. Never trade money you cannot afford to lose.

---

## ✨ Features

- 📊 **Live Market Data** — Real-time NSE stock prices via yfinance
- 🧠 **AI Predictions** — 3 ML models (Random Forest, Gradient Boosting, XGBoost)
- 📐 **90+ Technical Indicators** — EMA, RSI, MACD, ADX, Bollinger Bands, Supertrend, VWAP and more
- 📰 **News Sentiment Analysis** — Financial-aware VADER + TextBlob with custom finance vocabulary
- 🛡️ **Risk Management** — 1% max risk per trade, 3% daily loss limit, automatic stop
- 🎯 **Smart Exits** — Stop Loss, Take Profit, Trailing Stop
- 📱 **Telegram Notifications** — Real-time alerts in Indian Rupees (₹)
- 🖥️ **Live Dashboard** — Streamlit web dashboard with charts and portfolio tracking
- 💾 **Trade Logging** — SQLite database storing every trade permanently
- 📊 **Daily Reports** — Automatic P&L summary at market close
- ⏰ **Intraday Mode** — Auto-closes all positions before 3:15 PM IST
- 🔄 **Persistent Capital** — Remembers real balance across restarts

---

## 🏗️ Project Structure

```
TradingBot/
├── README.md                  # Project documentation
├── requirements.txt           # Python dependencies
├── .gitignore                 # Files excluded from GitHub
├── LICENSE                    # MIT License
├── main.py                    # Master controller
├── run_all.bat                # One-click startup script
├── config/
│   └── config.py              # All settings (watchlist, risk, timeframes)
├── src/
│   ├── data/
│   │   └── data_collector.py  # Downloads live NSE stock data
│   ├── indicators/
│   │   └── technical_indicators.py  # 90+ technical indicators
│   ├── ai/
│   │   ├── ml_predictor.py    # ML ensemble (RF + GB + XGBoost)
│   │   └── sentiment_analyzer.py    # News sentiment analysis
│   ├── risk/
│   │   └── risk_manager.py    # Position sizing and risk rules
│   ├── trading/
│   │   ├── signal_generator.py  # Combines all signals → BUY/SELL/HOLD
│   │   ├── paper_trader.py    # Paper trading engine
│   │   └── backtester.py      # Historical backtesting
│   ├── notifications/
│   │   └── telegram_notifier.py  # Telegram alerts
│   ├── dashboard/
│   │   └── dashboard.py       # Streamlit live dashboard
│   └── utils/
│       └── database.py        # SQLite database operations
└── data/                      # Created automatically on first run
```

---

---

## 📈 Watchlist (NSE India)

| Symbol | Company |
|--------|---------|
| RELIANCE.NS | Reliance Industries |
| TCS.NS | Tata Consultancy Services |
| INFY.NS | Infosys |
| HDFCBANK.NS | HDFC Bank |
| ICICIBANK.NS | ICICI Bank |
| SBIN.NS | State Bank of India |
| WIPRO.NS | Wipro |
| AXISBANK.NS | Axis Bank |
| BAJFINANCE.NS | Bajaj Finance |
| HINDUNILVR.NS | Hindustan Unilever |

---

## 🧠 AI & Strategy

### Machine Learning Models
- **Random Forest** — 100 decision trees voting together
- **Gradient Boosting** — Sequential learning from mistakes
- **XGBoost** — Competition-winning gradient boosting

### Technical Indicators Used
- **Trend** — EMA (9/21/50/200), SMA, Supertrend
- **Momentum** — RSI, MACD, ADX
- **Volatility** — Bollinger Bands, ATR
- **Volume** — OBV, Volume MA, Buy/Sell Pressure
- **Price Levels** — VWAP, Support/Resistance, Pivot Points
- **Patterns** — Engulfing, Morning Star, Three White Soldiers, Hammer

### Signal Scoring System
Each indicator votes with a weight. Minimum score of 4/10 required to trade.

---

## 🛡️ Risk Management Rules

| Rule | Value |
|------|-------|
| Max risk per trade | 1% of capital |
| Max position size | 10% of capital |
| Daily loss limit | 3% |
| Weekly loss limit | 7% |
| Max open positions | 1 at a time |
| Force close time | 3:15 PM IST |

---

## 🚀 Getting Started

### Prerequisites
- Python 3.11+
- Windows 10/11
- Telegram account (for notifications)

### Installation

**1. Clone the repository:**
```bash
git clone https://github.com/YOUR_USERNAME/TradingBot.git
cd TradingBot
```

**2. Install dependencies:**
```bash
pip install -r requirements.txt
```

**3. Configure settings:**
```bash
# Copy the example config
cp config/config.py config/config.py

# Edit config.py and add your Telegram credentials:
# TELEGRAM_BOT_TOKEN = "your_bot_token"
# TELEGRAM_CHAT_ID = "your_chat_id"
```

**4. Set up Telegram Bot (free):**
- Open Telegram → search `@BotFather`
- Send `/newbot` and follow instructions
- Copy the token to `config.py`
- Search `@userinfobot` to get your Chat ID

**5. Train the AI:**
```bash
python main.py --mode train
```

**6. Run system test:**
```bash
python main.py --mode test
```

**7. Start paper trading:**
```bash
python main.py --mode paper
```

**8. Open dashboard:**
```bash
streamlit run src/dashboard/dashboard.py
```
Then open: http://localhost:8501

---

## 📱 Telegram Alerts

The bot sends these notifications automatically:
- 🟢 **Trade opened** — symbol, price, shares, stop loss, take profit
- 💰 **Trade closed** — entry vs exit, P&L in ₹, reason
- 📊 **Daily report** — trades, win rate, net P&L, capital
- ⚠️ **Error alerts** — if anything goes wrong

---

## 🕐 Market Schedule (IST)

| Time | Event |
|------|-------|
| 9:00 AM | Start the bot |
| 9:15 AM | NSE opens, scanning begins |
| Every 15 min | Bot scans all stocks |
| 3:15 PM | All positions force-closed |
| 3:30 PM | NSE closes |
| 4:00 PM | Daily report sent |

---

## 🛠️ Tech Stack

| Category | Technology |
|----------|-----------|
| Language | Python 3.11 |
| ML Models | Scikit-learn, XGBoost |
| Market Data | yfinance (Yahoo Finance) |
| Database | SQLite |
| Dashboard | Streamlit + Plotly |
| Sentiment | VADER + TextBlob |
| Notifications | Telegram Bot API |
| Scheduling | Schedule library |

---

## 📊 Commands Reference

```bash
python main.py --mode test        # System health check
python main.py --mode train       # Train AI models
python main.py --mode paper       # Start paper trading
python main.py --mode backtest    # Run historical backtest
python main.py --mode dashboard   # Open web dashboard
```

---

## 🔧 Configuration

Key settings in `config/config.py`:

```python
INITIAL_CAPITAL = 10000.0        # Starting capital (₹)
PRIMARY_TIMEFRAME = "15m"        # Intraday 15-minute candles
MIN_SIGNAL_SCORE = 4             # Minimum score to trade (out of 10)
MAX_RISK_PER_TRADE = 0.01        # 1% max risk per trade
MAX_DAILY_LOSS = 0.03            # Stop trading after 3% daily loss
SCAN_INTERVAL_MINUTES = 15       # Check every 15 minutes
```

---

## 📅 Roadmap

- [x] Live NSE data collection
- [x] 90+ technical indicators
- [x] AI ensemble prediction
- [x] News sentiment analysis
- [x] Paper trading engine
- [x] Telegram notifications
- [x] Live dashboard
- [x] Backtesting engine
- [x] Capital persistence across restarts
- [x] Auto force-close before market end
- [ ] Zerodha Kite API integration (real trading)
- [ ] Multi-timeframe confirmation
- [ ] Options trading support
- [ ] Portfolio diversification (multiple positions)

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first.

---

## 📄 License

MIT License — free to use, modify and distribute.

---

## 👨‍💻 Author

Built with ❤️ for learning algorithmic trading with AI.

*"The goal is not to predict the market, but to manage risk well enough that you profit over time."*