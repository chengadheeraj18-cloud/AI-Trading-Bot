# =============================================================
# DATA COLLECTOR
# This downloads stock price data from the internet.
# Think of it like a reporter going out to gather information.
# =============================================================

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import time
import requests
from loguru import logger
import sys
sys.path.append("C:/TradingBot")
from config.config import (
    WATCHLIST, PRIMARY_STOCK, TIMEFRAMES,
    RAW_DATA_DIR, ALPHA_VANTAGE_API_KEY, FINNHUB_API_KEY
)


class DataCollector:
    """
    Downloads and manages stock market data.
    
    Supports multiple data sources:
    1. yfinance (Yahoo Finance) — completely free, no API key needed
    2. Alpha Vantage — free tier, needs free API key
    3. Finnhub — free tier, needs free API key
    """

    def __init__(self):
        self.primary_source = "yfinance"
        logger.info("📡 DataCollector initialized")

    # ─────────────────────────────────────────────────────────
    # METHOD 1: Download Historical Data
    # ─────────────────────────────────────────────────────────
    def download_historical_data(
        self,
        symbol: str,
        period: str = "2y",
        interval: str = "1d"
    ) -> pd.DataFrame:
        """
        Download historical price data.
        
        symbol   = Stock ticker like "AAPL" or "SPY"
        period   = How far back: "1d","5d","1mo","3mo","6mo","1y","2y","5y","10y","max"
        interval = Candle size: "1m","2m","5m","15m","30m","60m","90m","1h","1d","5d","1wk","1mo"
        
        Returns a DataFrame (like a spreadsheet) with columns:
        Open, High, Low, Close, Volume
        """
        try:
            logger.info(f"📥 Downloading {symbol} | Period: {period} | Interval: {interval}")
            
            ticker = yf.Ticker(symbol)
            df = ticker.history(period=period, interval=interval)
            
            if df.empty:
                logger.warning(f"⚠️ No data returned for {symbol}")
                return pd.DataFrame()
            
            # Clean up the data
            df = df.rename(columns={
                "Open": "open",
                "High": "high",
                "Low": "low",
                "Close": "close",
                "Volume": "volume"
            })
            
            # Remove timezone info from index (simplifies things)
            df.index = pd.to_datetime(df.index).tz_localize(None)
            
            # Remove any rows with missing data
            df = df.dropna(subset=["open", "high", "low", "close"])
            
            # Add useful columns
            df["symbol"] = symbol
            df["timeframe"] = interval
            df["typical_price"] = (df["high"] + df["low"] + df["close"]) / 3
            df["price_range"] = df["high"] - df["low"]
            df["body_size"] = abs(df["close"] - df["open"])
            df["is_bullish"] = df["close"] > df["open"]  # Green candle?
            
            logger.info(f"✅ Downloaded {len(df)} candles for {symbol}")
            return df
            
        except Exception as e:
            logger.error(f"❌ Error downloading {symbol}: {e}")
            return pd.DataFrame()

    # ─────────────────────────────────────────────────────────
    # METHOD 2: Get Latest Quote (Real-time-ish)
    # ─────────────────────────────────────────────────────────
    def get_latest_quote(self, symbol: str) -> dict:
        """
        Get the most recent price for a stock.
        This is "delayed" by ~15 minutes on free data sources.
        """
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.fast_info
            
            quote = {
                "symbol": symbol,
                "price": float(info.last_price or 0),
                "open": float(info.open or 0),
                "high": float(info.day_high or 0),
                "low": float(info.day_low or 0),
                "volume": float(info.three_month_average_volume or 0),
                "prev_close": float(info.previous_close or 0),
                "market_cap": float(info.market_cap or 0),
                "timestamp": datetime.now().isoformat(),
            }
            
            # Calculate change
            if quote["prev_close"] and quote["prev_close"] > 0:
                quote["change"] = quote["price"] - quote["prev_close"]
                quote["change_pct"] = (quote["change"] / quote["prev_close"]) * 100
            else:
                quote["change"] = 0
                quote["change_pct"] = 0
            
            return quote
            
        except Exception as e:
            logger.error(f"❌ Error getting quote for {symbol}: {e}")
            return {}

    # ─────────────────────────────────────────────────────────
    # METHOD 3: Download Multiple Timeframes
    # ─────────────────────────────────────────────────────────
    def download_multi_timeframe(self, symbol: str) -> dict:
        """
        Downloads data for multiple timeframes at once.
        We need different views of the same stock.
        
        Returns a dictionary: {"1d": DataFrame, "1h": DataFrame, ...}
        """
        data = {}
        
        # Settings for each timeframe
        timeframe_settings = {
            "1d":  {"period": "2y",   "interval": "1d"},
            "4h":  {"period": "60d",  "interval": "1h"},   # yfinance doesn't have 4h
            "1h":  {"period": "60d",  "interval": "1h"},
            "15m": {"period": "7d",   "interval": "15m"},
            "5m":  {"period": "5d",   "interval": "5m"},
        }
        
        for tf, settings in timeframe_settings.items():
            df = self.download_historical_data(
                symbol,
                period=settings["period"],
                interval=settings["interval"]
            )
            
            if not df.empty:
                # For 4h timeframe, resample 1h data to 4h
                if tf == "4h":
                    df = self._resample_to_4h(df)
                
                data[tf] = df
                time.sleep(0.5)  # Small pause to be polite to Yahoo's servers
        
        logger.info(f"✅ Multi-timeframe data ready for {symbol}: {list(data.keys())}")
        return data

    def _resample_to_4h(self, df: pd.DataFrame) -> pd.DataFrame:
        """Convert 1-hour data into 4-hour candles."""
        try:
            df_4h = df.resample("4H").agg({
                "open":   "first",
                "high":   "max",
                "low":    "min",
                "close":  "last",
                "volume": "sum",
            }).dropna()
            df_4h["symbol"] = df["symbol"].iloc[0] if len(df) > 0 else ""
            df_4h["timeframe"] = "4h"
            return df_4h
        except Exception as e:
            logger.error(f"❌ Resample error: {e}")
            return df

    # ─────────────────────────────────────────────────────────
    # METHOD 4: Save Data to Files
    # ─────────────────────────────────────────────────────────
    def save_data(self, df: pd.DataFrame, symbol: str, timeframe: str):
        """Save downloaded data to a CSV file."""
        try:
            filename = RAW_DATA_DIR / f"{symbol}_{timeframe}.csv"
            df.to_csv(filename)
            logger.info(f"💾 Saved: {filename}")
        except Exception as e:
            logger.error(f"❌ Error saving data: {e}")

    def load_data(self, symbol: str, timeframe: str) -> pd.DataFrame:
        """Load previously saved data from a CSV file."""
        try:
            filename = RAW_DATA_DIR / f"{symbol}_{timeframe}.csv"
            if filename.exists():
                df = pd.read_csv(filename, index_col=0, parse_dates=True)
                logger.info(f"📂 Loaded: {filename} ({len(df)} rows)")
                return df
            else:
                logger.warning(f"⚠️ File not found: {filename}")
                return pd.DataFrame()
        except Exception as e:
            logger.error(f"❌ Error loading data: {e}")
            return pd.DataFrame()

    # ─────────────────────────────────────────────────────────
    # METHOD 5: Get Stock Information
    # ─────────────────────────────────────────────────────────
    def get_stock_info(self, symbol: str) -> dict:
        """Get general information about a company."""
        try:
            ticker = yf.Ticker(symbol)
            info = ticker.info
            
            return {
                "symbol": symbol,
                "name": info.get("longName", symbol),
                "sector": info.get("sector", "Unknown"),
                "industry": info.get("industry", "Unknown"),
                "market_cap": info.get("marketCap", 0),
                "pe_ratio": info.get("trailingPE", 0),
                "beta": info.get("beta", 1.0),
                "52w_high": info.get("fiftyTwoWeekHigh", 0),
                "52w_low": info.get("fiftyTwoWeekLow", 0),
                "avg_volume": info.get("averageVolume", 0),
                "description": info.get("longBusinessSummary", "")[:500],
            }
        except Exception as e:
            logger.error(f"❌ Error getting info for {symbol}: {e}")
            return {"symbol": symbol}

    # ─────────────────────────────────────────────────────────
    # METHOD 6: Download All Watchlist Data
    # ─────────────────────────────────────────────────────────
    def download_watchlist_data(self, watchlist: list = None, save: bool = True) -> dict:
        """
        Downloads data for all stocks in our watchlist.
        This is like a news reporter covering many stocks at once.
        """
        if watchlist is None:
            watchlist = WATCHLIST
        
        all_data = {}
        
        for i, symbol in enumerate(watchlist):
            logger.info(f"📥 ({i+1}/{len(watchlist)}) Downloading {symbol}...")
            
            data = self.download_multi_timeframe(symbol)
            
            if data:
                all_data[symbol] = data
                
                if save:
                    for tf, df in data.items():
                        self.save_data(df, symbol, tf)
            
            # Pause between stocks so we don't get blocked
            time.sleep(1)
        
        logger.info(f"✅ Downloaded data for {len(all_data)} stocks")
        return all_data

    # ─────────────────────────────────────────────────────────
    # METHOD 7: News Headlines (for sentiment analysis)
    # ─────────────────────────────────────────────────────────
    def get_news_finnhub(self, symbol: str, days_back: int = 3) -> list:
        """
        Get recent news headlines for a stock using Finnhub's free API.
        """
        if FINNHUB_API_KEY == "YOUR_FINNHUB_KEY":
            return self._get_news_rss(symbol)  # Fallback to RSS
        
        try:
            end_date = datetime.now().strftime("%Y-%m-%d")
            start_date = (datetime.now() - timedelta(days=days_back)).strftime("%Y-%m-%d")
            
            url = (
                f"https://finnhub.io/api/v1/company-news"
                f"?symbol={symbol}&from={start_date}&to={end_date}"
                f"&token={FINNHUB_API_KEY}"
            )
            
            response = requests.get(url, timeout=10)
            news = response.json()
            
            articles = []
            for item in news[:20]:  # Take top 20 articles
                articles.append({
                    "headline": item.get("headline", ""),
                    "summary": item.get("summary", ""),
                    "source": item.get("source", ""),
                    "url": item.get("url", ""),
                    "datetime": datetime.fromtimestamp(
                        item.get("datetime", 0)
                    ).isoformat(),
                })
            
            logger.info(f"📰 Got {len(articles)} news articles for {symbol}")
            return articles
            
        except Exception as e:
            logger.error(f"❌ News error for {symbol}: {e}")
            return self._get_news_rss(symbol)

    def _get_news_rss(self, symbol: str) -> list:
        """Fallback: Get news from Yahoo Finance RSS feed (free, no API key)."""
        try:
            import feedparser
            
            url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={symbol}&region=US&lang=en-US"
            feed = feedparser.parse(url)
            
            articles = []
            for entry in feed.entries[:15]:
                articles.append({
                    "headline": entry.get("title", ""),
                    "summary": entry.get("summary", ""),
                    "source": "Yahoo Finance",
                    "url": entry.get("link", ""),
                    "datetime": datetime.now().isoformat(),
                })
            
            return articles
        except Exception as e:
            logger.error(f"❌ RSS news error: {e}")
            return []


# ─────────────────────────────────────────────────────────────
# TEST: Run this file directly to test it
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from loguru import logger
    
    collector = DataCollector()
    
    # Test: download SPY daily data
    print("\n📥 Testing data download for SPY...")
    df = collector.download_historical_data("SPY", period="6mo", interval="1d")
    
    if not df.empty:
        print(f"\n✅ SUCCESS! Got {len(df)} rows")
        print("\n📊 Last 5 rows:")
        print(df.tail())
        print("\n📋 Columns:", list(df.columns))
    else:
        print("❌ FAILED — check your internet connection")
    
    # Test: get a live quote
    print("\n💰 Getting live quote for SPY...")
    quote = collector.get_latest_quote("SPY")
    print(f"   Price: ${quote.get('price', 0):.2f}")
    print(f"   Change: {quote.get('change_pct', 0):.2f}%")