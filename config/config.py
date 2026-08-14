# =============================================================
# MAIN CONFIGURATION FILE - INDIAN INTRADAY VERSION
# Updated for Indian stock market (NSE) intraday paper trading
# =============================================================

import os
from pathlib import Path

# ─────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────
BASE_DIR = Path("C:/TradingBot")
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
BACKTEST_DATA_DIR = DATA_DIR / "backtest"
MODELS_DIR = BASE_DIR / "models" / "saved"
LOGS_DIR = BASE_DIR / "logs"
REPORTS_DIR = BASE_DIR / "reports"
DB_PATH = BASE_DIR / "data" / "trading_bot.db"

# ─────────────────────────────────────────────────────────────
# INDIAN STOCKS WATCHLIST (NSE)
# These are the most liquid, high-volume NSE stocks
# Perfect for intraday trading
# ─────────────────────────────────────────────────────────────
WATCHLIST = [
    "RELIANCE.NS",    # Reliance Industries
    "TCS.NS",         # Tata Consultancy Services
    "INFY.NS",        # Infosys
    "HDFCBANK.NS",    # HDFC Bank
    "ICICIBANK.NS",   # ICICI Bank
    "SBIN.NS",        # State Bank of India
    "WIPRO.NS",       # Wipro
    "AXISBANK.NS",    # Axis Bank
    "HINDUNILVR.NS",  # Hindustan Unilever
    "BAJFINANCE.NS",  # Bajaj Finance
]

# Primary stock to focus on
PRIMARY_STOCK = "RELIANCE.NS"

# ─────────────────────────────────────────────────────────────
# TIMEFRAMES
# For intraday we use 15 minute candles as primary
# ─────────────────────────────────────────────────────────────
TIMEFRAMES = {
    "1m":  "1 minute",
    "5m":  "5 minutes",
    "15m": "15 minutes",
    "1h":  "1 hour",
    "1d":  "1 day",
}
PRIMARY_TIMEFRAME = "15m"           # Main chart (15 min for intraday)
CONFIRMATION_TIMEFRAMES = ["1h", "1d"]  # Higher timeframes for confirmation

# ─────────────────────────────────────────────────────────────
# TRADING MODE
# "paper" = fake money (SAFE — use this first!)
# "real"  = real money (DANGEROUS — only after extensive testing!)
# ─────────────────────────────────────────────────────────────
TRADING_MODE = "paper"

# ─────────────────────────────────────────────────────────────
# CAPITAL & RISK SETTINGS
# Using Indian Rupees (₹)
# ─────────────────────────────────────────────────────────────
INITIAL_CAPITAL = 10000.0       # ₹10,000 starting capital (paper)
MAX_RISK_PER_TRADE = 0.01        # Never risk more than 1% per trade
MAX_DAILY_LOSS = 0.03            # Stop trading if we lose 3% in one day
MAX_WEEKLY_LOSS = 0.07           # Stop trading if we lose 7% in one week
MAX_OPEN_POSITIONS = 1           # Only 1 trade open at a time
MAX_POSITION_SIZE = 0.10         # Max 10% of capital in one stock
CURRENCY_SYMBOL = "₹"           # Indian Rupee symbol

# ─────────────────────────────────────────────────────────────
# INTRADAY SPECIFIC SETTINGS
# Tighter stops and targets for same-day trading
# ─────────────────────────────────────────────────────────────
# Stop Loss & Take Profit (tighter for intraday)
DEFAULT_STOP_LOSS_PCT = 0.005     # 0.5% stop loss (tight for intraday)
DEFAULT_TAKE_PROFIT_PCT = 0.01    # 1.0% take profit (2:1 reward/risk)
TRAILING_STOP_PCT = 0.003         # 0.3% trailing stop
USE_ATR_FOR_STOPS = True
ATR_STOP_MULTIPLIER = 1.0         # Tighter: 1x ATR (was 2x for swing)
ATR_PROFIT_MULTIPLIER = 2.0       # 2x ATR target (was 3x for swing)

# Force close all positions before market close
FORCE_CLOSE_BEFORE_MARKET_CLOSE = True
FORCE_CLOSE_MINUTES_BEFORE = 15   # Close 15 mins before market close
                                   # i.e. at 3:15 PM IST

# ─────────────────────────────────────────────────────────────
# TECHNICAL INDICATORS SETTINGS
# ─────────────────────────────────────────────────────────────
EMA_FAST = 9
EMA_MEDIUM = 21
EMA_SLOW = 50
EMA_TREND = 200

SMA_FAST = 10
SMA_SLOW = 30

RSI_PERIOD = 14
RSI_OVERBOUGHT = 70
RSI_OVERSOLD = 30

MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9

BB_PERIOD = 20
BB_STD = 2.0

ATR_PERIOD = 14

ADX_PERIOD = 14
ADX_THRESHOLD = 25

SUPERTREND_PERIOD = 10
SUPERTREND_MULTIPLIER = 3.0

VOLUME_MA_PERIOD = 20
VOLUME_SPIKE_THRESHOLD = 1.5

# ─────────────────────────────────────────────────────────────
# AI MODEL SETTINGS
# ─────────────────────────────────────────────────────────────
AI_MODEL_TYPE = "ensemble"
ML_LOOKBACK_PERIODS = 50
ML_PREDICTION_HORIZON = 3        # Predict 3 candles ahead (45 mins on 15m chart)
ML_TRAIN_SPLIT = 0.8
ML_CONFIDENCE_THRESHOLD = 0.60   # 60% confidence required
RETRAIN_INTERVAL_DAYS = 7

OLLAMA_MODEL = "llama3"
OLLAMA_BASE_URL = "http://localhost:11434"

# ─────────────────────────────────────────────────────────────
# SIGNAL SCORING
# ─────────────────────────────────────────────────────────────
MIN_SIGNAL_SCORE = 4             # Minimum score to enter a trade
MAX_SIGNAL_SCORE = 10
SIGNAL_WEIGHTS = {
    "trend_direction":    2,
    "macd_signal":        1,
    "rsi_signal":         1,
    "volume_confirmation":1,
    "ai_prediction":      2,
    "bb_signal":          1,
    "adx_strength":       1,
    "support_resistance": 1,
}

# ─────────────────────────────────────────────────────────────
# API KEYS
# ─────────────────────────────────────────────────────────────
ALPHA_VANTAGE_API_KEY = "YOUR_ALPHA_VANTAGE_KEY"
FINNHUB_API_KEY = "YOUR_FINNHUB_KEY"
TELEGRAM_BOT_TOKEN = "8943295977:AAEiCBVUwLypB_TuDxq_LdeVnKgxyK5AQ5w"
TELEGRAM_CHAT_ID = "6939546730"

# ─────────────────────────────────────────────────────────────
# INDIAN MARKET HOURS (IST)
# NSE trading hours: 9:15 AM to 3:30 PM IST
# ─────────────────────────────────────────────────────────────
MARKET_OPEN_HOUR = 9             # 9:15 AM IST
MARKET_OPEN_MINUTE = 15
MARKET_CLOSE_HOUR = 15           # 3:30 PM IST
MARKET_CLOSE_MINUTE = 30
TIMEZONE = "Asia/Kolkata"        # Indian Standard Time
SCAN_INTERVAL_MINUTES = 15       # Check every 15 minutes
DAILY_REPORT_HOUR = 16           # Send daily report at 4 PM IST

# ─────────────────────────────────────────────────────────────
# LOGGING
# ─────────────────────────────────────────────────────────────
LOG_LEVEL = "INFO"
LOG_FILE = str(LOGS_DIR / "trading_bot.log")
TRADE_LOG_FILE = str(LOGS_DIR / "trades.log")
MAX_LOG_SIZE_MB = 50
LOG_BACKUP_COUNT = 5

# ─────────────────────────────────────────────────────────────
# BACKTESTING
# ─────────────────────────────────────────────────────────────
BACKTEST_START_DATE = "2023-01-01"
BACKTEST_END_DATE = "2024-01-01"
BACKTEST_INITIAL_CAPITAL = 10000.0   # ₹10,000
BACKTEST_COMMISSION = 0.0003          # 0.03% (NSE intraday brokerage)
BACKTEST_SLIPPAGE = 0.0002            # 0.02% slippage

# ─────────────────────────────────────────────────────────────
# DASHBOARD
# ─────────────────────────────────────────────────────────────
DASHBOARD_PORT = 8501
DASHBOARD_HOST = "localhost"