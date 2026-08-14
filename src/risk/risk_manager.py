# =============================================================
# RISK MANAGER
# The most important module — this protects your money!
# Updated for Indian Rupee (₹) display
# =============================================================

import pandas as pd
import numpy as np
from datetime import datetime, date
from loguru import logger
import sys
sys.path.append("C:/TradingBot")
from config.config import *
from src.utils.database import get_open_trades, get_daily_stats


class RiskManager:
    """
    Enforces all risk rules:
    - Maximum 1% risk per trade
    - Maximum 1 open position at a time
    - Maximum 3% daily loss
    - Maximum 7% weekly loss
    - Automatic stop if limits hit
    """

    def __init__(self, capital: float = None, mode: str = None):
        self.capital = capital or INITIAL_CAPITAL
        self.current_capital = self.capital
        self.mode = mode or TRADING_MODE
        self.daily_pnl = 0.0
        self.weekly_pnl = 0.0
        self.is_trading_allowed = True
        self.stop_reason = ""
        self.currency = CURRENCY_SYMBOL
        logger.info(
            f"🛡️ RiskManager initialized | "
            f"Capital: {self.currency}{self.capital:,.2f} | "
            f"Mode: {self.mode}"
        )

    def can_trade(self) -> tuple:
        """Master check: Is it safe to open a new trade?"""
        daily_loss_pct = abs(self.daily_pnl) / self.current_capital
        if self.daily_pnl < 0 and daily_loss_pct >= MAX_DAILY_LOSS:
            reason = (
                f"❌ Daily loss limit reached "
                f"({daily_loss_pct:.1%} >= {MAX_DAILY_LOSS:.1%})"
            )
            logger.warning(reason)
            self.is_trading_allowed = False
            self.stop_reason = reason
            return False, reason

        weekly_loss_pct = abs(self.weekly_pnl) / self.current_capital
        if self.weekly_pnl < 0 and weekly_loss_pct >= MAX_WEEKLY_LOSS:
            reason = (
                f"❌ Weekly loss limit reached "
                f"({weekly_loss_pct:.1%} >= {MAX_WEEKLY_LOSS:.1%})"
            )
            logger.warning(reason)
            self.is_trading_allowed = False
            self.stop_reason = reason
            return False, reason

        open_trades = get_open_trades(self.mode)
        if len(open_trades) >= MAX_OPEN_POSITIONS:
            reason = (
                f"⏸️ Max positions open "
                f"({len(open_trades)}/{MAX_OPEN_POSITIONS})"
            )
            return False, reason

        if self.current_capital < 100:
            reason = f"❌ Insufficient capital (< {self.currency}100)"
            return False, reason

        return True, "✅ Trading allowed"

    def calculate_position_size(
        self,
        entry_price: float,
        stop_loss_price: float,
        symbol: str = ""
    ) -> dict:
        """
        Calculates HOW MANY SHARES to buy.
        Uses the 1% Risk Rule.
        """
        if entry_price <= 0 or stop_loss_price <= 0:
            return {"shares": 0, "position_value": 0, "reason": "Invalid prices"}

        if stop_loss_price >= entry_price:
            return {"shares": 0, "position_value": 0, "reason": "Stop loss must be below entry"}

        risk_per_share = entry_price - stop_loss_price
        max_risk_dollars = self.current_capital * MAX_RISK_PER_TRADE
        risk_based_shares = max_risk_dollars / risk_per_share

        max_position_value = self.current_capital * MAX_POSITION_SIZE
        max_shares_by_size = max_position_value / entry_price

        final_shares = min(risk_based_shares, max_shares_by_size)
        final_shares = max(1, int(final_shares))

        position_value = final_shares * entry_price
        actual_risk = final_shares * risk_per_share
        risk_pct = actual_risk / self.current_capital

        c = self.currency
        logger.info(
            f"📊 Position Size Calc for {symbol}:\n"
            f"   Entry: {c}{entry_price:.2f} | Stop: {c}{stop_loss_price:.2f}\n"
            f"   Risk/share: {c}{risk_per_share:.2f}\n"
            f"   Shares: {final_shares} | Value: {c}{position_value:.2f}\n"
            f"   Risk: {c}{actual_risk:.2f} ({risk_pct:.2%} of capital)"
        )

        return {
            "shares": final_shares,
            "position_value": round(position_value, 2),
            "risk_dollars": round(actual_risk, 2),
            "risk_pct": round(risk_pct, 4),
            "risk_per_share": round(risk_per_share, 2),
        }

    def calculate_stops(
        self,
        entry_price: float,
        atr: float = None,
        direction: str = "long"
    ) -> dict:
        """Calculate stop loss, take profit, and trailing stop prices."""
        c = self.currency
        if direction == "long":
            if atr and USE_ATR_FOR_STOPS:
                stop_loss = entry_price - (atr * ATR_STOP_MULTIPLIER)
                take_profit = entry_price + (atr * ATR_PROFIT_MULTIPLIER)
                trailing_stop = entry_price - (atr * 1.5)
                method = "ATR-based"
            else:
                stop_loss = entry_price * (1 - DEFAULT_STOP_LOSS_PCT)
                take_profit = entry_price * (1 + DEFAULT_TAKE_PROFIT_PCT)
                trailing_stop = entry_price * (1 - TRAILING_STOP_PCT)
                method = "Percentage-based"
        else:
            if atr and USE_ATR_FOR_STOPS:
                stop_loss = entry_price + (atr * ATR_STOP_MULTIPLIER)
                take_profit = entry_price - (atr * ATR_PROFIT_MULTIPLIER)
                trailing_stop = entry_price + (atr * 1.5)
                method = "ATR-based"
            else:
                stop_loss = entry_price * (1 + DEFAULT_STOP_LOSS_PCT)
                take_profit = entry_price * (1 - DEFAULT_TAKE_PROFIT_PCT)
                trailing_stop = entry_price * (1 + TRAILING_STOP_PCT)
                method = "Percentage-based"

        risk_reward = abs(take_profit - entry_price) / abs(entry_price - stop_loss)

        logger.info(
            f"🎯 Stop Calculation ({method}):\n"
            f"   Entry: {c}{entry_price:.2f}\n"
            f"   Stop Loss: {c}{stop_loss:.2f} "
            f"({abs(stop_loss/entry_price - 1):.2%})\n"
            f"   Take Profit: {c}{take_profit:.2f} "
            f"({abs(take_profit/entry_price - 1):.2%})\n"
            f"   Risk/Reward: 1:{risk_reward:.1f}"
        )

        return {
            "stop_loss": round(stop_loss, 2),
            "take_profit": round(take_profit, 2),
            "trailing_stop": round(trailing_stop, 2),
            "risk_reward_ratio": round(risk_reward, 2),
            "method": method,
        }

    def update_trailing_stop(
        self,
        current_price: float,
        current_trailing_stop: float,
        direction: str = "long",
        atr: float = None
    ) -> float:
        """Update trailing stop — moves with price but never backwards."""
        if direction == "long":
            if atr:
                new_stop = current_price - (atr * 1.5)
            else:
                new_stop = current_price * (1 - TRAILING_STOP_PCT)
            return max(new_stop, current_trailing_stop)
        else:
            if atr:
                new_stop = current_price + (atr * 1.5)
            else:
                new_stop = current_price * (1 + TRAILING_STOP_PCT)
            return min(new_stop, current_trailing_stop)

    def check_exit_conditions(
        self,
        current_price: float,
        trade: dict
    ) -> dict:
        """Check if we should exit a trade."""
        entry_price = trade.get("entry_price", 0)
        stop_loss = trade.get("stop_loss", 0)
        take_profit = trade.get("take_profit", 0)
        trailing_stop = trade.get("trailing_stop", 0)
        direction = "long"

        if direction == "long":
            pnl_pct = (current_price - entry_price) / entry_price
        else:
            pnl_pct = (entry_price - current_price) / entry_price

        result = {
            "should_exit": False,
            "reason": "",
            "pnl_pct": round(pnl_pct, 4),
            "current_price": current_price
        }

        c = self.currency
        if direction == "long" and current_price <= stop_loss:
            result["should_exit"] = True
            result["reason"] = f"Stop Loss hit @ {c}{current_price:.2f}"
            result["exit_type"] = "stop_loss"
            return result

        if direction == "long" and current_price >= take_profit:
            result["should_exit"] = True
            result["reason"] = f"Take Profit hit @ {c}{current_price:.2f} 🎉"
            result["exit_type"] = "take_profit"
            return result

        if trailing_stop and direction == "long" and current_price <= trailing_stop:
            result["should_exit"] = True
            result["reason"] = f"Trailing Stop hit @ {c}{current_price:.2f}"
            result["exit_type"] = "trailing_stop"
            return result

        return result

    def record_trade_result(self, pnl: float):
        """Update daily and weekly P&L after a trade closes."""
        self.daily_pnl += pnl
        self.weekly_pnl += pnl
        self.current_capital += pnl

        daily_loss_pct = self.daily_pnl / self.current_capital
        c = self.currency

        logger.info(
            f"💰 Trade result: {c}{pnl:+.2f} | "
            f"Daily P&L: {c}{self.daily_pnl:+.2f} ({daily_loss_pct:.2%}) | "
            f"Capital: {c}{self.current_capital:,.2f}"
        )

        if self.daily_pnl < 0 and abs(daily_loss_pct) >= MAX_DAILY_LOSS:
            logger.warning(
                "⛔ DAILY LOSS LIMIT REACHED — Stopping trading for today!"
            )
            self.is_trading_allowed = False

    def reset_daily_stats(self):
        """Call this at the start of each new trading day."""
        self.daily_pnl = 0.0
        self.is_trading_allowed = True
        self.stop_reason = ""
        logger.info("🔄 Daily stats reset")

    def get_risk_summary(self) -> dict:
        """Get a summary of current risk status."""
        return {
            "capital": self.current_capital,
            "daily_pnl": self.daily_pnl,
            "weekly_pnl": self.weekly_pnl,
            "daily_loss_pct": self.daily_pnl / self.current_capital,
            "weekly_loss_pct": self.weekly_pnl / self.current_capital,
            "trading_allowed": self.is_trading_allowed,
            "stop_reason": self.stop_reason,
            "daily_limit_remaining": (
                MAX_DAILY_LOSS * self.current_capital
            ) + self.daily_pnl,
        }


# ─────────────────────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    from src.utils.database import initialize_database
    initialize_database()

    risk = RiskManager(capital=10000, mode="paper")

    print("🛡️ Testing position size calculation...")
    position = risk.calculate_position_size(
        entry_price=1318.40,
        stop_loss_price=1311.80,
        symbol="RELIANCE.NS"
    )
    print(f"   Shares to buy: {position['shares']}")
    print(f"   Position value: {CURRENCY_SYMBOL}{position['position_value']}")
    print(f"   Risk amount: {CURRENCY_SYMBOL}{position['risk_dollars']} ({position['risk_pct']:.2%})")

    print("\n🎯 Testing stop loss / take profit calculation...")
    stops = risk.calculate_stops(entry_price=1318.40, atr=12.5, direction="long")
    print(f"   Stop Loss: {CURRENCY_SYMBOL}{stops['stop_loss']}")
    print(f"   Take Profit: {CURRENCY_SYMBOL}{stops['take_profit']}")
    print(f"   Risk/Reward: 1:{stops['risk_reward_ratio']}")

    print("\n✅ Testing can_trade check...")
    can_trade, reason = risk.can_trade()
    print(f"   Allowed: {can_trade} | Reason: {reason}")