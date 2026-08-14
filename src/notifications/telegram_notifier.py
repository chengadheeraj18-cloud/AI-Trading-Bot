# =============================================================
# TELEGRAM NOTIFIER
# Sends messages to your phone when the bot does something.
# Updated for Indian Rupee (₹) display.
# Fixed: signal score and P&L percentage now display correctly.
# =============================================================

import requests
from datetime import datetime
from loguru import logger
import sys
sys.path.append("C:/TradingBot")
from config.config import TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, CURRENCY_SYMBOL


class TelegramNotifier:
    """
    Sends messages to Telegram.
    """

    def __init__(self):
        self.token = TELEGRAM_BOT_TOKEN
        self.chat_id = TELEGRAM_CHAT_ID
        self.currency = CURRENCY_SYMBOL
        self.enabled = (
            self.token != "YOUR_TELEGRAM_BOT_TOKEN" and
            self.chat_id != "YOUR_TELEGRAM_CHAT_ID"
        )
        if self.enabled:
            logger.info("📱 Telegram notifier enabled")
        else:
            logger.info("📱 Telegram notifier DISABLED (no token set)")

    def send_message(self, message: str, parse_mode: str = "HTML") -> bool:
        """Send a message to Telegram."""
        if not self.enabled:
            logger.debug(f"📱 [Telegram DISABLED] Would send: {message[:100]}")
            return False

        try:
            url = f"https://api.telegram.org/bot{self.token}/sendMessage"
            response = requests.post(url, json={
                "chat_id": self.chat_id,
                "text": message,
                "parse_mode": parse_mode,
            }, timeout=10)

            if response.status_code == 200:
                return True
            else:
                logger.error(f"❌ Telegram error: {response.text}")
                return False

        except Exception as e:
            logger.error(f"❌ Telegram send error: {e}")
            return False

    def send_trade_alert(self, trade: dict):
        """
        Send a formatted trade alert.

        FIX: signal score was always showing 0.0 because the trade
        dict stores 'signal_score' but the score passed in from
        open_trade() also includes 'score' as a separate key.
        We now check both keys and use whichever is non-zero.
        """
        signal = trade.get("signal", trade.get("side", "?"))
        emoji = "🟢" if signal == "BUY" else "🔴" if signal == "SELL" else "⚪"
        c = self.currency

        # Fix: check 'score' first (from signal dict), then 'signal_score'
        score = float(trade.get("score") or trade.get("signal_score") or 0)

        # Fix: AI confidence — ensure it's displayed as percentage correctly
        ai_conf = float(trade.get("ai_confidence") or 0)
        if ai_conf > 1:
            ai_conf = ai_conf / 100  # already in percentage form

        message = f"""
{emoji} <b>TRADE ALERT</b>

📌 <b>{signal}</b> — {trade.get('symbol', '?')}
💰 Price: <b>{c}{trade.get('price', 0):.2f}</b>
📊 Shares: {trade.get('shares', 0)}
💵 Value: {c}{trade.get('position_value', 0):.2f}

🛡️ Stop Loss: {c}{trade.get('stop_loss', 0):.2f}
🎯 Take Profit: {c}{trade.get('take_profit', 0):.2f}

📈 Signal Score: {score:.1f}/10
🤖 AI Confidence: {ai_conf:.0%}
📰 Sentiment: {trade.get('sentiment', 'neutral')}

🕐 Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
🎭 Mode: {trade.get('mode', 'paper').upper()}
"""
        self.send_message(message)

    def send_exit_alert(self, trade: dict, exit_reason: str, pnl: float):
        """
        Send a trade exit notification.

        FIX: pnl_pct was showing 0.00% because the trade dict passed
        to this function still had the initial pnl_pct=0.0 value.
        We now calculate pnl_pct directly from entry_price and pnl
        so it's always correct regardless of what's in the trade dict.
        """
        emoji = "💰" if pnl > 0 else "💸"
        pnl_emoji = "📈" if pnl > 0 else "📉"
        c = self.currency

        entry_price = float(trade.get("entry_price") or 0)
        quantity = float(trade.get("quantity") or 1)
        exit_price = float(trade.get("exit_price") or 0)

        # Calculate pnl_pct directly — never trust the stored value
        if entry_price > 0 and quantity > 0:
            trade_value = entry_price * quantity
            pnl_pct = pnl / trade_value * 100  # as percentage e.g. -0.19
        else:
            pnl_pct = 0.0

        message = f"""
{emoji} <b>TRADE CLOSED</b>

📌 {trade.get('symbol', '?')}
🏷️ Exit Reason: <b>{exit_reason}</b>

💵 Entry: {c}{entry_price:.2f}
💵 Exit: {c}{exit_price:.2f}
{pnl_emoji} P&L: <b>{c}{pnl:+.2f} ({pnl_pct:+.2f}%)</b>

🕐 Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""
        self.send_message(message)

    def send_daily_report(self, stats: dict):
        """Send end-of-day report."""
        win_rate = stats.get("win_rate", 0)
        net_pnl = stats.get("net_pnl", 0)
        emoji = "🎉" if net_pnl > 0 else "😔"
        c = self.currency

        message = f"""
{emoji} <b>DAILY REPORT</b>
📅 {datetime.now().strftime('%A, %B %d %Y')}

📊 Trades: {stats.get('total_trades', 0)}
✅ Winners: {stats.get('winning_trades', 0)}
❌ Losers: {stats.get('losing_trades', 0)}
🎯 Win Rate: {win_rate:.1%}

💰 Net P&L: <b>{c}{net_pnl:+.2f}</b>
📈 Best Trade: {c}{stats.get('best_trade_pnl', 0):+.2f}
📉 Worst Trade: {c}{stats.get('worst_trade_pnl', 0):+.2f}

💼 Capital: {c}{stats.get('capital_end', 0):,.2f}
"""
        self.send_message(message)

    def send_error_alert(self, error: str, module: str = ""):
        """Send error notification."""
        message = f"""
⚠️ <b>BOT ERROR</b>

Module: {module}
Error: {error[:200]}
Time: {datetime.now().strftime('%H:%M:%S')}
"""
        self.send_message(message)

    def send_startup_message(self, mode: str, capital: float):
        """Send message when bot starts."""
        c = self.currency
        message = f"""
🚀 <b>TRADING BOT STARTED</b>

🎭 Mode: <b>{mode.upper()}</b>
💰 Capital: {c}{capital:,.2f}
🕐 Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
⚙️ Status: Running...

{'⚠️ PAPER TRADING — No real money at risk' if mode == 'paper' else '💰 REAL TRADING — Real money active!'}
"""
        self.send_message(message)


# ─────────────────────────────────────────────────────────────
# TEST
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    notifier = TelegramNotifier()

    print("📱 Sending test trade alert...")
    notifier.send_trade_alert({
        "signal": "BUY",
        "symbol": "INFY.NS",
        "price": 1075.30,
        "shares": 1,
        "position_value": 1075.30,
        "stop_loss": 1070.87,
        "take_profit": 1084.17,
        "score": 7.5,          # ← this should now show correctly
        "ai_confidence": 0.65,
        "sentiment": "positive",
        "mode": "paper"
    })
    print("✅ Trade alert sent!")

    print("\n📱 Sending test exit alert...")
    notifier.send_exit_alert(
        trade={
            "symbol": "TCS.NS",
            "entry_price": 2187.10,
            "exit_price": 2183.00,
            "quantity": 4,
        },
        exit_reason="Trailing Stop hit @ ₹2183.00",
        pnl=-5.41   # ← pnl_pct should now show -0.06% not 0.00%
    )
    print("✅ Exit alert sent! Check Telegram.")