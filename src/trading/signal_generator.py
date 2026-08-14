# =============================================================
# SIGNAL GENERATOR
# Combines ALL indicators + AI to generate BUY/SELL/HOLD signals.
# Think of it as a "conference room" where all our experts vote.
# Each indicator gets a vote, and we only trade if enough agree.
# =============================================================

import pandas as pd
import numpy as np
from datetime import datetime
from loguru import logger
import sys
sys.path.append("C:/TradingBot")
from config.config import *
from src.indicators.technical_indicators import TechnicalIndicators
from src.ai.ml_predictor import MLPredictor
from src.ai.sentiment_analyzer import SentimentAnalyzer
from src.utils.database import save_signal


class SignalGenerator:
    """
    Generates trading signals by combining:
    1. Technical indicators (10+ indicators)
    2. AI model prediction
    3. News sentiment
    4. Multi-timeframe confirmation
    
    A signal is only generated when:
    - Score >= 6 out of 10 (configurable)
    - AI confidence >= 65%
    - Risk conditions are met
    """

    def __init__(self):
        self.indicators = TechnicalIndicators()
        self.predictor = MLPredictor()
        self.sentiment = SentimentAnalyzer()
        logger.info("📊 SignalGenerator initialized")

    def generate_signal(
        self,
        df: pd.DataFrame,
        symbol: str,
        timeframe: str = "1h",
        include_ai: bool = True,
        include_sentiment: bool = True
    ) -> dict:
        """
        Main function: Analyze a stock and generate a signal.
        
        Returns a dictionary with:
        - signal: "BUY", "SELL", or "HOLD"
        - score: 0-10 (how strong the signal is)
        - details: breakdown of each indicator's contribution
        """
        if df.empty or len(df) < 50:
            return {"signal": "HOLD", "score": 0, "reason": "Insufficient data"}

        # Add indicators if not already calculated
        if "rsi" not in df.columns:
            df = self.indicators.add_all_indicators(df)

        latest = df.iloc[-1]
        prev = df.iloc[-2] if len(df) > 1 else latest

        score_buy = 0
        score_sell = 0
        details = {}

        # ─── INDICATOR 1: Trend Direction (EMA) ──────────────
        # Are we trading in the direction of the trend?
        if f"ema_{EMA_FAST}" in df.columns and f"ema_{EMA_SLOW}" in df.columns:
            if latest[f"ema_{EMA_FAST}"] > latest[f"ema_{EMA_SLOW}"]:
                score_buy += SIGNAL_WEIGHTS["trend_direction"]
                details["ema_trend"] = "✅ BULLISH (Fast EMA > Slow EMA)"
            else:
                score_sell += SIGNAL_WEIGHTS["trend_direction"]
                details["ema_trend"] = "🔴 BEARISH (Fast EMA < Slow EMA)"

        # ─── INDICATOR 2: MACD Signal ─────────────────────────
        if "macd" in df.columns and "macd_signal" in df.columns:
            if latest["macd"] > latest["macd_signal"]:
                score_buy += SIGNAL_WEIGHTS["macd_signal"]
                details["macd"] = "✅ BULLISH (MACD > Signal)"
            else:
                score_sell += SIGNAL_WEIGHTS["macd_signal"]
                details["macd"] = "🔴 BEARISH (MACD < Signal)"

        # ─── INDICATOR 3: RSI ─────────────────────────────────
        if "rsi" in df.columns:
            rsi = latest["rsi"]
            if RSI_OVERSOLD < rsi < 50:
                score_buy += SIGNAL_WEIGHTS["rsi_signal"]
                details["rsi"] = f"✅ BUY ZONE ({rsi:.1f} — recovering from oversold)"
            elif 50 <= rsi < RSI_OVERBOUGHT:
                score_buy += SIGNAL_WEIGHTS["rsi_signal"] * 0.5
                details["rsi"] = f"↗️ NEUTRAL BULLISH ({rsi:.1f})"
            elif rsi >= RSI_OVERBOUGHT:
                score_sell += SIGNAL_WEIGHTS["rsi_signal"]
                details["rsi"] = f"🔴 OVERBOUGHT ({rsi:.1f} ≥ {RSI_OVERBOUGHT})"
            elif rsi <= RSI_OVERSOLD:
                score_sell += SIGNAL_WEIGHTS["rsi_signal"] * 0.5
                details["rsi"] = f"⚠️ OVERSOLD ({rsi:.1f} ≤ {RSI_OVERSOLD}) — potential bounce"
            else:
                details["rsi"] = f"➡️ NEUTRAL ({rsi:.1f})"

        # ─── INDICATOR 4: Volume Confirmation ─────────────────
        if "volume_ratio" in df.columns:
            vol_ratio = latest["volume_ratio"]
            if vol_ratio > VOLUME_SPIKE_THRESHOLD:
                # High volume — adds to whichever direction
                if latest.get("is_bullish", False):
                    score_buy += SIGNAL_WEIGHTS["volume_confirmation"]
                    details["volume"] = f"✅ BULLISH VOLUME SPIKE ({vol_ratio:.1f}x average)"
                else:
                    score_sell += SIGNAL_WEIGHTS["volume_confirmation"]
                    details["volume"] = f"🔴 BEARISH VOLUME SPIKE ({vol_ratio:.1f}x average)"
            else:
                details["volume"] = f"➡️ NORMAL VOLUME ({vol_ratio:.2f}x average)"

        # ─── INDICATOR 5: Bollinger Bands ─────────────────────
        if "bb_pct" in df.columns:
            bb_pct = latest["bb_pct"]
            if bb_pct < 0.2:  # Near lower band
                score_buy += SIGNAL_WEIGHTS["bb_signal"]
                details["bollinger"] = f"✅ NEAR LOWER BAND (potential bounce, %B={bb_pct:.2f})"
            elif bb_pct > 0.8:  # Near upper band
                score_sell += SIGNAL_WEIGHTS["bb_signal"]
                details["bollinger"] = f"🔴 NEAR UPPER BAND (potential pullback, %B={bb_pct:.2f})"
            else:
                details["bollinger"] = f"➡️ MIDDLE OF BANDS (%B={bb_pct:.2f})"

        # ─── INDICATOR 6: ADX Trend Strength ──────────────────
        if "adx" in df.columns:
            adx = latest["adx"]
            if adx > ADX_THRESHOLD:
                score_buy += SIGNAL_WEIGHTS["adx_strength"] * (
                    1 if latest.get("di_bullish", False) else -1
                )
                details["adx"] = f"✅ STRONG TREND (ADX={adx:.1f} > {ADX_THRESHOLD})"
            else:
                details["adx"] = f"⚠️ WEAK/NO TREND (ADX={adx:.1f} < {ADX_THRESHOLD}) — caution"

        # ─── INDICATOR 7: Support/Resistance ──────────────────
        if "near_support" in df.columns and "near_resistance" in df.columns:
            if latest.get("near_support", False):
                score_buy += SIGNAL_WEIGHTS["support_resistance"]
                details["sr"] = "✅ NEAR SUPPORT LEVEL — good buy zone"
            elif latest.get("near_resistance", False):
                score_sell += SIGNAL_WEIGHTS["support_resistance"]
                details["sr"] = "🔴 NEAR RESISTANCE LEVEL — watch for rejection"
            elif latest.get("breakout_high", False):
                score_buy += SIGNAL_WEIGHTS["support_resistance"]
                details["sr"] = "🚀 BREAKOUT ABOVE RESISTANCE!"
            else:
                details["sr"] = "➡️ IN BETWEEN SUPPORT/RESISTANCE"

        # ─── INDICATOR 8: Supertrend ──────────────────────────
        if "supertrend_direction" in df.columns:
            if latest["supertrend_direction"] == "up":
                score_buy += 0.5
                details["supertrend"] = "✅ SUPERTREND BULLISH"
            else:
                score_sell += 0.5
                details["supertrend"] = "🔴 SUPERTREND BEARISH"

        # ─── INDICATOR 9: VWAP Position ───────────────────────
        if "above_vwap" in df.columns:
            if latest.get("above_vwap", False):
                score_buy += 0.5
                details["vwap"] = f"✅ ABOVE VWAP (${latest.get('vwap', 0):.2f})"
            else:
                score_sell += 0.5
                details["vwap"] = f"🔴 BELOW VWAP (${latest.get('vwap', 0):.2f})"

        # ─── INDICATOR 10: Candlestick Patterns ───────────────
        if latest.get("bullish_engulfing", False):
            score_buy += 0.5
            details["candle_pattern"] = "✅ BULLISH ENGULFING PATTERN"
        elif latest.get("bearish_engulfing", False):
            score_sell += 0.5
            details["candle_pattern"] = "🔴 BEARISH ENGULFING PATTERN"
        elif latest.get("three_white_soldiers", False):
            score_buy += 1.0
            details["candle_pattern"] = "✅ THREE WHITE SOLDIERS (Strong buy)"
        elif latest.get("three_black_crows", False):
            score_sell += 1.0
            details["candle_pattern"] = "🔴 THREE BLACK CROWS (Strong sell)"
        elif latest.get("morning_star", False):
            score_buy += 0.7
            details["candle_pattern"] = "✅ MORNING STAR (Bullish reversal)"

        # ─── AI PREDICTION ────────────────────────────────────
        ai_result = {"prediction": "HOLD", "confidence": 0.5}
        if include_ai:
            try:
                ai_result = self.predictor.predict(df)
                ai_confidence = ai_result.get("confidence", 0)

                if ai_result["prediction"] == "BUY" and ai_confidence >= ML_CONFIDENCE_THRESHOLD:
                    score_buy += SIGNAL_WEIGHTS["ai_prediction"]
                    details["ai"] = f"🤖 AI: BUY (confidence: {ai_confidence:.0%})"
                elif ai_result["prediction"] == "SELL" and ai_confidence >= ML_CONFIDENCE_THRESHOLD:
                    score_sell += SIGNAL_WEIGHTS["ai_prediction"]
                    details["ai"] = f"🤖 AI: SELL (confidence: {ai_confidence:.0%})"
                else:
                    details["ai"] = f"🤖 AI: HOLD (confidence too low or neutral)"
            except Exception as e:
                details["ai"] = f"🤖 AI: Error ({str(e)[:30]})"

        # ─── NEWS SENTIMENT ───────────────────────────────────
        sentiment_result = {"overall_score": 0, "label": "neutral"}
        if include_sentiment:
            try:
                sentiment_result = self.sentiment.analyze_symbol_news(symbol)
                sent_score = sentiment_result.get("overall_score", 0)

                if sent_score > 0.1:
                    score_buy += 0.5
                    details["sentiment"] = f"📰 POSITIVE NEWS (score: {sent_score:.3f})"
                elif sent_score < -0.1:
                    score_sell += 0.5
                    details["sentiment"] = f"📰 NEGATIVE NEWS (score: {sent_score:.3f})"
                else:
                    details["sentiment"] = f"📰 NEUTRAL NEWS (score: {sent_score:.3f})"
            except Exception as e:
                details["sentiment"] = f"📰 News: N/A"

        # ─── FINAL DECISION ───────────────────────────────────
        # Normalize scores to 0-10
        total_possible = MAX_SIGNAL_SCORE
        buy_score_normalized = min(score_buy, total_possible)
        sell_score_normalized = min(score_sell, total_possible)

        # Determine signal
        if buy_score_normalized >= MIN_SIGNAL_SCORE and buy_score_normalized > sell_score_normalized:
            final_signal = "BUY"
            final_score = buy_score_normalized
        elif sell_score_normalized >= MIN_SIGNAL_SCORE and sell_score_normalized > buy_score_normalized:
            final_signal = "SELL"
            final_score = sell_score_normalized
        else:
            final_signal = "HOLD"
            final_score = max(buy_score_normalized, sell_score_normalized)

        signal_result = {
            "symbol": symbol,
            "timeframe": timeframe,
            "signal": final_signal,
            "score": round(final_score, 2),
            "buy_score": round(buy_score_normalized, 2),
            "sell_score": round(sell_score_normalized, 2),
            "ai_confidence": ai_result.get("confidence", 0),
            "ai_prediction": ai_result.get("prediction", "HOLD"),
            "sentiment_score": sentiment_result.get("overall_score", 0),
            "price": float(latest["close"]),
            "rsi": float(latest.get("rsi", 0)),
            "macd": float(latest.get("macd", 0)),
            "adx": float(latest.get("adx", 0)),
            "atr": float(latest.get("atr", 0)),
            "volume_ratio": float(latest.get("volume_ratio", 1)),
            "details": details,
            "timestamp": datetime.now().isoformat(),
            "min_score_required": MIN_SIGNAL_SCORE,
        }

        # ─── LOG RESULT ───────────────────────────────────────
        signal_emoji = "🟢" if final_signal == "BUY" else "🔴" if final_signal == "SELL" else "⚪"
        logger.info(
            f"\n{signal_emoji} SIGNAL: {final_signal} | {symbol} | {timeframe}\n"
            f"   Score: {final_score:.1f}/{total_possible} "
            f"(Buy: {buy_score_normalized:.1f}, Sell: {sell_score_normalized:.1f})\n"
            f"   Price: ${float(latest['close']):.2f} | "
            f"RSI: {float(latest.get('rsi', 0)):.1f} | "
            f"ADX: {float(latest.get('adx', 0)):.1f}"
        )

        for indicator, analysis in details.items():
            logger.info(f"   {indicator}: {analysis}")

        # Save signal to database
        save_signal({
            "symbol": symbol,
            "timeframe": timeframe,
            "timestamp": signal_result["timestamp"],
            "signal_type": final_signal,
            "signal_score": final_score,
            "ai_confidence": signal_result["ai_confidence"],
            "price": signal_result["price"],
            "rsi": signal_result["rsi"],
            "macd": signal_result["macd"],
            "adx": signal_result["adx"],
            "atr": signal_result["atr"],
            "volume_ratio": signal_result["volume_ratio"],
            "trend": details.get("ema_trend", ""),
            "notes": str(details),
        })

        return signal_result
# ─────────────────────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.data.data_collector import DataCollector

    collector = DataCollector()
    generator = SignalGenerator()

    print("📥 Downloading test data for AAPL...")
    df = collector.download_historical_data("AAPL", period="1y", interval="1d")

    print("📊 Generating trading signal...")
    signal = generator.generate_signal(df, "AAPL", "1d", include_ai=True, include_sentiment=True)

    print(f"\n{'='*50}")
    print(f"FINAL SIGNAL: {signal['signal']}")
    print(f"Score: {signal['score']}/10")
    print(f"AI says: {signal['ai_prediction']} (confidence: {signal['ai_confidence']:.0%})")
    print(f"News sentiment: {signal['sentiment_score']:.3f}")
    print(f"{'='*50}")