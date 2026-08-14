# =============================================================
# TECHNICAL INDICATORS ENGINE
# These are mathematical formulas applied to price data.
# Think of them as different lenses to look at a stock chart.
# Each indicator tells us something different about the market.
# =============================================================

import pandas as pd
import numpy as np
from loguru import logger
import sys
sys.path.append("C:/TradingBot")
from config.config import *


class TechnicalIndicators:
    """
    Calculates all technical indicators for a given price dataframe.
    
    Each method takes a DataFrame (with open/high/low/close/volume columns)
    and returns the same DataFrame WITH the new indicator column(s) added.
    """

    def __init__(self):
        logger.info("📐 TechnicalIndicators engine initialized")

    # ─────────────────────────────────────────────────────────
    # MOVING AVERAGES
    # ─────────────────────────────────────────────────────────

    def add_ema(self, df: pd.DataFrame, periods: list = None) -> pd.DataFrame:
        """
        EMA = Exponential Moving Average
        Like a regular average, but gives MORE weight to RECENT prices.
        Useful for: Identifying trend direction, crossover signals.
        
        Example: EMA 9 crossing ABOVE EMA 21 = Bullish signal
        """
        if periods is None:
            periods = [EMA_FAST, EMA_MEDIUM, EMA_SLOW, EMA_TREND]
        
        for period in periods:
            df[f"ema_{period}"] = df["close"].ewm(span=period, adjust=False).mean()
        
        # Trend based on EMA 9 vs EMA 50
        if f"ema_{EMA_FAST}" in df.columns and f"ema_{EMA_SLOW}" in df.columns:
            df["ema_trend"] = np.where(
                df[f"ema_{EMA_FAST}"] > df[f"ema_{EMA_SLOW}"], "UP", "DOWN"
            )
            df["ema_crossover"] = (
                (df[f"ema_{EMA_FAST}"] > df[f"ema_{EMA_SLOW}"]) &
                (df[f"ema_{EMA_FAST}"].shift(1) <= df[f"ema_{EMA_SLOW}"].shift(1))
            )
            df["ema_crossunder"] = (
                (df[f"ema_{EMA_FAST}"] < df[f"ema_{EMA_SLOW}"]) &
                (df[f"ema_{EMA_FAST}"].shift(1) >= df[f"ema_{EMA_SLOW}"].shift(1))
            )
        
        return df

    def add_sma(self, df: pd.DataFrame, periods: list = None) -> pd.DataFrame:
        """
        SMA = Simple Moving Average
        Basic average of the last N prices.
        Slower than EMA, good for identifying major trends.
        """
        if periods is None:
            periods = [SMA_FAST, SMA_SLOW, 100, 200]
        
        for period in periods:
            df[f"sma_{period}"] = df["close"].rolling(window=period).mean()
        
        # Price above/below 200 SMA (major trend indicator)
        if "sma_200" in df.columns:
            df["above_200sma"] = df["close"] > df["sma_200"]
        
        return df

    def add_vwap(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        VWAP = Volume Weighted Average Price
        The average price, but weighted by how much was traded at each price.
        Think of it as: "What did most traders actually pay today?"
        
        Used by: Institutional traders (big banks, hedge funds) as a benchmark.
        Signal: Price above VWAP = bullish bias. Below = bearish bias.
        """
        try:
            # VWAP is typically calculated per day
            df["vwap"] = (
                (df["typical_price"] * df["volume"]).cumsum() /
                df["volume"].cumsum()
            )
            
            df["above_vwap"] = df["close"] > df["vwap"]
            df["vwap_distance_pct"] = (df["close"] - df["vwap"]) / df["vwap"] * 100
            
        except Exception as e:
            # Fallback if typical_price not available
            df["typical_price"] = (df["high"] + df["low"] + df["close"]) / 3
            df["vwap"] = (
                (df["typical_price"] * df["volume"]).cumsum() /
                df["volume"].cumsum()
            )
            df["above_vwap"] = df["close"] > df["vwap"]
        
        return df

    # ─────────────────────────────────────────────────────────
    # MOMENTUM INDICATORS
    # ─────────────────────────────────────────────────────────

    def add_rsi(self, df: pd.DataFrame, period: int = None) -> pd.DataFrame:
        """
        RSI = Relative Strength Index (0 to 100)
        Measures how fast prices are moving.
        
        Above 70 = "Overbought" — price might be too high, could fall
        Below 30 = "Oversold"   — price might be too low, could rise
        50 line   = Neutral zone
        
        Think of it as checking if a rubber band is stretched too far.
        """
        if period is None:
            period = RSI_PERIOD
        
        delta = df["close"].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
        
        rs = gain / loss.replace(0, np.inf)
        df["rsi"] = 100 - (100 / (1 + rs))
        
        # Categorize RSI
        df["rsi_signal"] = "neutral"
        df.loc[df["rsi"] > RSI_OVERBOUGHT, "rsi_signal"] = "overbought"
        df.loc[df["rsi"] < RSI_OVERSOLD, "rsi_signal"] = "oversold"
        df.loc[(df["rsi"] > 50) & (df["rsi"] <= RSI_OVERBOUGHT), "rsi_signal"] = "bullish"
        df.loc[(df["rsi"] < 50) & (df["rsi"] >= RSI_OVERSOLD), "rsi_signal"] = "bearish"
        
        # RSI Divergence (price makes new high but RSI doesn't = warning signal)
        df["rsi_prev"] = df["rsi"].shift(1)
        
        return df

    def add_macd(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        MACD = Moving Average Convergence Divergence
        Shows the relationship between two EMAs.
        
        Components:
        - MACD Line = Fast EMA (12) minus Slow EMA (26)
        - Signal Line = 9-period EMA of MACD Line
        - Histogram = MACD Line minus Signal Line
        
        Buy signal: MACD crosses ABOVE Signal line
        Sell signal: MACD crosses BELOW Signal line
        """
        ema_fast = df["close"].ewm(span=MACD_FAST, adjust=False).mean()
        ema_slow = df["close"].ewm(span=MACD_SLOW, adjust=False).mean()
        
        df["macd"] = ema_fast - ema_slow
        df["macd_signal"] = df["macd"].ewm(span=MACD_SIGNAL, adjust=False).mean()
        df["macd_histogram"] = df["macd"] - df["macd_signal"]
        
        # Crossover signals
        df["macd_bullish"] = (
            (df["macd"] > df["macd_signal"]) &
            (df["macd"].shift(1) <= df["macd_signal"].shift(1))
        )
        df["macd_bearish"] = (
            (df["macd"] < df["macd_signal"]) &
            (df["macd"].shift(1) >= df["macd_signal"].shift(1))
        )
        
        # Histogram trend
        df["macd_hist_trend"] = np.where(
            df["macd_histogram"] > df["macd_histogram"].shift(1), "increasing", "decreasing"
        )
        
        return df

    # ─────────────────────────────────────────────────────────
    # VOLATILITY INDICATORS
    # ─────────────────────────────────────────────────────────

    def add_bollinger_bands(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Bollinger Bands — 3 lines around price
        
        Middle Band = 20-period SMA
        Upper Band  = Middle + 2 standard deviations
        Lower Band  = Middle - 2 standard deviations
        
        When price touches UPPER band = Overbought, might fall
        When price touches LOWER band = Oversold, might rise
        When bands SQUEEZE = Big move coming soon!
        
        Think of it like a rubber band — if stretched too far, it snaps back.
        """
        df["bb_middle"] = df["close"].rolling(window=BB_PERIOD).mean()
        bb_std = df["close"].rolling(window=BB_PERIOD).std()
        
        df["bb_upper"] = df["bb_middle"] + (BB_STD * bb_std)
        df["bb_lower"] = df["bb_middle"] - (BB_STD * bb_std)
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_middle"]
        
        # %B indicator: Where is price within the bands? (0 = lower, 1 = upper)
        df["bb_pct"] = (df["close"] - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"])
        
        # Signals
        df["bb_squeeze"] = df["bb_width"] < df["bb_width"].rolling(50).quantile(0.2)
        df["above_bb_upper"] = df["close"] > df["bb_upper"]
        df["below_bb_lower"] = df["close"] < df["bb_lower"]
        df["bb_signal"] = "middle"
        df.loc[df["close"] > df["bb_upper"], "bb_signal"] = "above_upper"
        df.loc[df["close"] < df["bb_lower"], "bb_signal"] = "below_lower"
        
        return df

    def add_atr(self, df: pd.DataFrame, period: int = None) -> pd.DataFrame:
        """
        ATR = Average True Range
        Measures how much a stock moves on an average day/period.
        
        High ATR = Very volatile (big swings, more risk)
        Low ATR  = Less volatile (small moves, less risk)
        
        We use ATR to set stop losses automatically:
        Stop Loss = Entry Price - (ATR × 2)
        This means our stop adapts to how volatile the stock is!
        """
        if period is None:
            period = ATR_PERIOD
        
        high = df["high"]
        low = df["low"]
        close_prev = df["close"].shift(1)
        
        # True Range = biggest of these 3:
        # 1. Today's High - Today's Low
        # 2. |Today's High - Yesterday's Close|
        # 3. |Today's Low - Yesterday's Close|
        tr1 = high - low
        tr2 = (high - close_prev).abs()
        tr3 = (low - close_prev).abs()
        
        true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
        df["atr"] = true_range.ewm(span=period, adjust=False).mean()
        df["atr_pct"] = df["atr"] / df["close"] * 100  # ATR as % of price
        
        return df

    # ─────────────────────────────────────────────────────────
    # TREND INDICATORS
    # ─────────────────────────────────────────────────────────

    def add_adx(self, df: pd.DataFrame, period: int = None) -> pd.DataFrame:
        """
        ADX = Average Directional Index (0 to 100)
        Measures the STRENGTH of a trend (not direction).
        
        0-25  = No trend (choppy, sideways market) — avoid trading!
        25-50 = Trending market — good for trend-following
        50-75 = Strong trend
        75-100= Very strong trend (rare)
        
        Also includes:
        +DI = Strength of upward moves
        -DI = Strength of downward moves
        When +DI > -DI = Bullish
        When -DI > +DI = Bearish
        """
        if period is None:
            period = ADX_PERIOD
        
        high = df["high"]
        low = df["low"]
        close = df["close"]
        
        # Calculate directional movements
        plus_dm = high.diff()
        minus_dm = low.diff().abs() * -1
        
        plus_dm = plus_dm.where((plus_dm > 0) & (plus_dm > minus_dm.abs()), 0)
        minus_dm = minus_dm.abs().where(
            (minus_dm.abs() > 0) & (minus_dm.abs() > plus_dm), 0
        )
        
        # True Range
        tr = pd.concat([
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs()
        ], axis=1).max(axis=1)
        
        # Smooth with Wilder's smoothing
        atr_adx = tr.ewm(span=period, adjust=False).mean()
        plus_di = 100 * plus_dm.ewm(span=period, adjust=False).mean() / atr_adx
        minus_di = 100 * minus_dm.ewm(span=period, adjust=False).mean() / atr_adx
        
        dx = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, 1)
        df["adx"] = dx.ewm(span=period, adjust=False).mean()
        df["plus_di"] = plus_di
        df["minus_di"] = minus_di
        
        df["adx_strong_trend"] = df["adx"] > ADX_THRESHOLD
        df["di_bullish"] = df["plus_di"] > df["minus_di"]
        
        return df

    def add_supertrend(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Supertrend Indicator
        A line that follows the price trend.
        
        When price is ABOVE the line = BUY signal (Green line)
        When price is BELOW the line = SELL signal (Red line)
        
        Think of it like a moving support/resistance line.
        """
        period = SUPERTREND_PERIOD
        multiplier = SUPERTREND_MULTIPLIER
        
        # Calculate ATR first if not present
        if "atr" not in df.columns:
            df = self.add_atr(df)
        
        # Basic upper/lower bands
        hl_avg = (df["high"] + df["low"]) / 2
        df["st_upper_basic"] = hl_avg + (multiplier * df["atr"])
        df["st_lower_basic"] = hl_avg - (multiplier * df["atr"])
        
        # Initialize
        df["supertrend"] = np.nan
        df["supertrend_direction"] = "up"
        
        # FIX: Seed the very first row so the loop below has something
        # real to compare against. Without this, row 0 stays "nan" forever
        # and that breaks every comparison that follows.
        if len(df) > 0:
            first_valid = df["st_upper_basic"].first_valid_index()
            if first_valid is not None:
                df.loc[first_valid, "supertrend"] = df.loc[first_valid, "st_upper_basic"]
        
        sup_col = df.columns.get_loc("supertrend")
        dir_col = df.columns.get_loc("supertrend_direction")
        
        for i in range(1, len(df)):
            try:
                prev_supertrend = df["supertrend"].iloc[i-1]
                
                # If previous value is still NaN (e.g. early warmup rows),
                # just seed this row and move to the next iteration.
                if pd.isna(prev_supertrend):
                    df.iloc[i, sup_col] = df["st_upper_basic"].iloc[i]
                    continue
                
                # Upper band
                if (df["st_upper_basic"].iloc[i] < prev_supertrend or
                        df["close"].iloc[i-1] > prev_supertrend):
                    upper = df["st_upper_basic"].iloc[i]
                else:
                    upper = prev_supertrend
                
                # Lower band
                if (df["st_lower_basic"].iloc[i] > prev_supertrend or
                        df["close"].iloc[i-1] < prev_supertrend):
                    lower = df["st_lower_basic"].iloc[i]
                else:
                    lower = prev_supertrend
                
                # Current value
                if df["close"].iloc[i] <= upper:
                    df.iloc[i, sup_col] = upper
                    df.iloc[i, dir_col] = "down"
                else:
                    df.iloc[i, sup_col] = lower
                    df.iloc[i, dir_col] = "up"
                    
            except Exception:
                df.iloc[i, sup_col] = df["st_upper_basic"].iloc[i]
        
        df["st_buy_signal"] = (
            (df["supertrend_direction"] == "up") &
            (df["supertrend_direction"].shift(1) == "down")
        )
        df["st_sell_signal"] = (
            (df["supertrend_direction"] == "down") &
            (df["supertrend_direction"].shift(1) == "up")
        )
        
        return df

    # ─────────────────────────────────────────────────────────
    # VOLUME ANALYSIS
    # ─────────────────────────────────────────────────────────

    def add_volume_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Volume shows how many shares are being traded.
        
        High volume + price rising = Strong move, many buyers
        High volume + price falling = Strong move, many sellers
        Low volume + price moving = Weak move, might reverse
        
        Volume spike = Something big might be happening!
        """
        # Volume Moving Average
        df["volume_ma"] = df["volume"].rolling(window=VOLUME_MA_PERIOD).mean()
        df["volume_ratio"] = df["volume"] / df["volume_ma"]
        df["volume_spike"] = df["volume_ratio"] > VOLUME_SPIKE_THRESHOLD
        
        # OBV = On Balance Volume (tracks money flowing in/out)
        df["obv"] = 0.0
        obv_col = df.columns.get_loc("obv")
        close_col = df.columns.get_loc("close")
        volume_col = df.columns.get_loc("volume")
        
        for i in range(1, len(df)):
            if df["close"].iloc[i] > df["close"].iloc[i-1]:
                df.iloc[i, obv_col] = df["obv"].iloc[i-1] + df["volume"].iloc[i]
            elif df["close"].iloc[i] < df["close"].iloc[i-1]:
                df.iloc[i, obv_col] = df["obv"].iloc[i-1] - df["volume"].iloc[i]
            else:
                df.iloc[i, obv_col] = df["obv"].iloc[i-1]
        
        df["obv_ema"] = df["obv"].ewm(span=20, adjust=False).mean()
        
        # Volume trend
        df["volume_trend"] = np.where(df["obv"] > df["obv_ema"], "accumulation", "distribution")
        
        # Buying vs selling pressure
        df["buy_volume"] = df["volume"] * ((df["close"] - df["low"]) / (df["high"] - df["low"] + 0.0001))
        df["sell_volume"] = df["volume"] - df["buy_volume"]
        df["buy_pressure"] = df["buy_volume"] / (df["buy_volume"] + df["sell_volume"] + 0.0001)
        
        return df

    # ─────────────────────────────────────────────────────────
    # SUPPORT & RESISTANCE
    # ─────────────────────────────────────────────────────────

    def add_support_resistance(self, df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
        """
        Support = Price level where buyers tend to show up (floor)
        Resistance = Price level where sellers tend to show up (ceiling)
        
        Stocks often bounce between these levels like a ball bouncing off walls.
        Breaking through resistance = Strong bullish signal
        Breaking through support = Strong bearish signal
        """
        # Pivot Points (classic support/resistance calculation)
        df["pivot"] = (df["high"].shift(1) + df["low"].shift(1) + df["close"].shift(1)) / 3
        df["r1"] = 2 * df["pivot"] - df["low"].shift(1)   # First resistance level
        df["s1"] = 2 * df["pivot"] - df["high"].shift(1)  # First support level
        df["r2"] = df["pivot"] + (df["high"].shift(1) - df["low"].shift(1))   # Second resistance
        df["s2"] = df["pivot"] - (df["high"].shift(1) - df["low"].shift(1))   # Second support
        
        # Rolling high/low as support/resistance
        df["rolling_high"] = df["high"].rolling(window=window).max()
        df["rolling_low"] = df["low"].rolling(window=window).min()
        
        # Distance from support/resistance (percentage)
        df["dist_from_resistance"] = (df["rolling_high"] - df["close"]) / df["close"] * 100
        df["dist_from_support"] = (df["close"] - df["rolling_low"]) / df["close"] * 100
        
        # Near support or resistance?
        df["near_resistance"] = df["dist_from_resistance"] < 1.0  # Within 1%
        df["near_support"] = df["dist_from_support"] < 1.0         # Within 1%
        
        return df

    # ─────────────────────────────────────────────────────────
    # BREAKOUT DETECTION
    # ─────────────────────────────────────────────────────────

    def add_breakout_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Breakout = Price escaping from a range it was stuck in.
        
        Imagine a bird in a cage — breakout is when it escapes!
        Breakouts often lead to big moves in the breakout direction.
        
        We look for:
        - Price breaking above rolling high (bullish breakout)
        - Price breaking below rolling low (bearish breakout)
        - Volume must be high for confirmation (no fake breakouts!)
        """
        # Price breakout
        df["breakout_high"] = (
            (df["close"] > df["rolling_high"].shift(1)) &
            (df["volume_spike"] == True)
        ) if "rolling_high" in df.columns and "volume_spike" in df.columns else False
        
        df["breakout_low"] = (
            (df["close"] < df["rolling_low"].shift(1)) &
            (df["volume_spike"] == True)
        ) if "rolling_low" in df.columns and "volume_spike" in df.columns else False
        
        # Candle patterns (simple versions)
        # Doji = Open ≈ Close (indecision candle)
        df["doji"] = df["body_size"] < (df["price_range"] * 0.1) if "body_size" in df.columns else False
        
        # Engulfing candle (strong reversal signal)
        df["bullish_engulfing"] = (
            (df["close"] > df["open"]) &
            (df["open"] < df["close"].shift(1)) &
            (df["close"] > df["open"].shift(1))
        )
        df["bearish_engulfing"] = (
            (df["close"] < df["open"]) &
            (df["open"] > df["close"].shift(1)) &
            (df["close"] < df["open"].shift(1))
        )
        
        # Hammer (bullish reversal at bottom)
        if "body_size" in df.columns and "price_range" in df.columns:
            lower_shadow = df["open"].combine(df["close"], min) - df["low"]
            upper_shadow = df["high"] - df["open"].combine(df["close"], max)
            df["hammer"] = (
                (lower_shadow > df["body_size"] * 2) &
                (upper_shadow < df["body_size"]) &
                (df["close"] > df["open"])
            )
        
        return df

    # ─────────────────────────────────────────────────────────
    # CANDLESTICK PATTERNS
    # ─────────────────────────────────────────────────────────

    def add_candlestick_patterns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Candlestick patterns are chart formations that signal reversals.
        They were invented by Japanese rice traders 300+ years ago!
        """
        o = df["open"]
        h = df["high"]
        l = df["low"]
        c = df["close"]
        
        body = abs(c - o)
        candle_range = h - l
        
        # Morning Star (3-candle bullish reversal)
        df["morning_star"] = (
            (c.shift(2) < o.shift(2)) &                    # First: bearish
            (body.shift(1) < body.shift(2) * 0.3) &        # Second: small body
            (c > o) &                                       # Third: bullish
            (c > (o.shift(2) + c.shift(2)) / 2)           # Third closes above midpoint of first
        )
        
        # Evening Star (3-candle bearish reversal)
        df["evening_star"] = (
            (c.shift(2) > o.shift(2)) &                    # First: bullish
            (body.shift(1) < body.shift(2) * 0.3) &        # Second: small body
            (c < o) &                                       # Third: bearish
            (c < (o.shift(2) + c.shift(2)) / 2)           # Third closes below midpoint of first
        )
        
        # Shooting Star (bearish at top)
        upper_shadow = h - c.combine(o, max)
        df["shooting_star"] = (
            (upper_shadow > body * 2) &
            (body > 0) &
            (c < o)
        )
        
        # Three White Soldiers (strong bullish)
        df["three_white_soldiers"] = (
            (c > o) & (c.shift(1) > o.shift(1)) & (c.shift(2) > o.shift(2)) &
            (c > c.shift(1)) & (c.shift(1) > c.shift(2)) &
            (o > o.shift(1)) & (o.shift(1) > o.shift(2))
        )
        
        # Three Black Crows (strong bearish)
        df["three_black_crows"] = (
            (c < o) & (c.shift(1) < o.shift(1)) & (c.shift(2) < o.shift(2)) &
            (c < c.shift(1)) & (c.shift(1) < c.shift(2)) &
            (o < o.shift(1)) & (o.shift(1) < o.shift(2))
        )
        
        return df

    # ─────────────────────────────────────────────────────────
    # MASTER FUNCTION: Add ALL Indicators at Once
    # ─────────────────────────────────────────────────────────

    def add_all_indicators(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Adds every indicator to the dataframe at once.
        Call this function and you get everything!
        """
        if df.empty:
            logger.warning("⚠️ Empty dataframe passed to indicator engine")
            return df
        
        if len(df) < 50:
            logger.warning(f"⚠️ Very short dataframe ({len(df)} rows), some indicators may be NaN")
        
        # Ensure required columns exist
        if "typical_price" not in df.columns:
            df["typical_price"] = (df["high"] + df["low"] + df["close"]) / 3
        if "body_size" not in df.columns:
            df["body_size"] = abs(df["close"] - df["open"])
        if "price_range" not in df.columns:
            df["price_range"] = df["high"] - df["low"]
        
        logger.info("📐 Calculating all technical indicators...")
        
        try:
            df = self.add_ema(df)
            df = self.add_sma(df)
            df = self.add_vwap(df)
            df = self.add_rsi(df)
            df = self.add_macd(df)
            df = self.add_bollinger_bands(df)
            df = self.add_atr(df)
            df = self.add_adx(df)
            df = self.add_volume_indicators(df)
            df = self.add_support_resistance(df)
            df = self.add_supertrend(df)
            df = self.add_breakout_signals(df)
            df = self.add_candlestick_patterns(df)
            
            # Drop rows with too many NaN values (from calculation warmup)
            df = df.dropna(subset=["rsi", "macd", "bb_upper", "adx"])
            
            logger.info(f"✅ All indicators calculated. Final shape: {df.shape}")
            
        except Exception as e:
            logger.error(f"❌ Error calculating indicators: {e}")
        
        return df


# ─────────────────────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.data.data_collector import DataCollector
    
    collector = DataCollector()
    indicators = TechnicalIndicators()
    
    print("📥 Downloading test data...")
    df = collector.download_historical_data("SPY", period="1y", interval="1d")
    
    print("📐 Calculating indicators...")
    df = indicators.add_all_indicators(df)
    
    print(f"\n✅ Success! Shape: {df.shape}")
    print("\n📋 Indicator columns added:")
    new_cols = [c for c in df.columns if c not in ["open","high","low","close","volume"]]
    for col in new_cols:
        print(f"   • {col}: {df[col].iloc[-1]:.4f}" if pd.api.types.is_numeric_dtype(df[col]) else f"   • {col}: {df[col].iloc[-1]}")