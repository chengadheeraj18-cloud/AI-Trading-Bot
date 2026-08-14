# =============================================================
# DATABASE MODULE
# This is like a super-organized filing cabinet for all our data.
# We use SQLite — a free database that lives in one file.
# =============================================================

import sqlite3
import pandas as pd
from datetime import datetime
from loguru import logger
import sys
sys.path.append("C:/TradingBot")
from config.config import DB_PATH


def get_connection():
    """
    Opens a connection to our database.
    Think of it like opening a filing cabinet.
    """
    return sqlite3.connect(str(DB_PATH))


def initialize_database():
    """
    Creates all the tables we need.
    Tables are like folders inside our filing cabinet.
    """
    conn = get_connection()
    cursor = conn.cursor()

    # ─── TABLE 1: Trades ───────────────────────────────────────
    # Every trade we make gets recorded here
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            trade_id TEXT UNIQUE,
            symbol TEXT NOT NULL,
            side TEXT NOT NULL,           -- 'BUY' or 'SELL'
            entry_price REAL,
            exit_price REAL,
            quantity REAL,
            entry_time TEXT,
            exit_time TEXT,
            stop_loss REAL,
            take_profit REAL,
            trailing_stop REAL,
            pnl REAL,                     -- Profit or Loss
            pnl_pct REAL,                 -- P&L as percentage
            status TEXT DEFAULT 'OPEN',   -- 'OPEN', 'CLOSED', 'CANCELLED'
            exit_reason TEXT,             -- Why we exited
            signal_score REAL,
            ai_confidence REAL,
            mode TEXT DEFAULT 'paper',    -- 'paper' or 'real'
            commission REAL DEFAULT 0,
            notes TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # ─── TABLE 2: Market Data ──────────────────────────────────
    # Historical and live price data
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS market_data (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            open_price REAL,
            high_price REAL,
            low_price REAL,
            close_price REAL,
            volume REAL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            UNIQUE(symbol, timeframe, timestamp)
        )
    """)

    # ─── TABLE 3: Signals ─────────────────────────────────────
    # Every buy/sell signal we generate
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS signals (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT NOT NULL,
            timeframe TEXT NOT NULL,
            timestamp TEXT NOT NULL,
            signal_type TEXT,             -- 'BUY', 'SELL', 'HOLD'
            signal_score REAL,
            ai_confidence REAL,
            price REAL,
            rsi REAL,
            macd REAL,
            ema_fast REAL,
            ema_slow REAL,
            adx REAL,
            atr REAL,
            volume_ratio REAL,
            trend TEXT,
            notes TEXT,
            acted_upon INTEGER DEFAULT 0, -- Did we trade on this?
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # ─── TABLE 4: Portfolio ───────────────────────────────────
    # Tracks our overall account value over time
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS portfolio (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            total_capital REAL,
            available_capital REAL,
            invested_capital REAL,
            total_pnl REAL,
            total_pnl_pct REAL,
            daily_pnl REAL,
            weekly_pnl REAL,
            open_positions INTEGER,
            total_trades INTEGER,
            winning_trades INTEGER,
            losing_trades INTEGER,
            win_rate REAL,
            mode TEXT DEFAULT 'paper',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # ─── TABLE 5: Daily Reports ───────────────────────────────
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS daily_reports (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            report_date TEXT UNIQUE,
            total_trades INTEGER,
            winning_trades INTEGER,
            losing_trades INTEGER,
            gross_pnl REAL,
            net_pnl REAL,
            best_trade_pnl REAL,
            worst_trade_pnl REAL,
            max_drawdown REAL,
            sharpe_ratio REAL,
            win_rate REAL,
            avg_win REAL,
            avg_loss REAL,
            profit_factor REAL,
            capital_end REAL,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # ─── TABLE 6: Error Logs ──────────────────────────────────
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS error_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            error_type TEXT,
            error_message TEXT,
            module TEXT,
            function_name TEXT,
            severity TEXT DEFAULT 'ERROR',
            resolved INTEGER DEFAULT 0,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    # ─── TABLE 7: News Sentiment ──────────────────────────────
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS news_sentiment (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            symbol TEXT,
            headline TEXT,
            source TEXT,
            sentiment_score REAL,       -- -1.0 to +1.0
            sentiment_label TEXT,       -- 'positive', 'negative', 'neutral'
            published_at TEXT,
            url TEXT,
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()
    logger.info("✅ Database initialized successfully!")


def save_trade(trade_data: dict):
    """Save a trade to the database."""
    conn = get_connection()
    try:
        df = pd.DataFrame([trade_data])
        df.to_sql("trades", conn, if_exists="append", index=False)
        conn.commit()
        logger.info(f"💾 Trade saved: {trade_data.get('trade_id')}")
    except Exception as e:
        logger.error(f"❌ Error saving trade: {e}")
    finally:
        conn.close()


def update_trade(trade_id: str, update_data: dict):
    """Update an existing trade (e.g., when we close it)."""
    conn = get_connection()
    try:
        set_clause = ", ".join([f"{k} = ?" for k in update_data.keys()])
        values = list(update_data.values()) + [trade_id]
        conn.execute(
            f"UPDATE trades SET {set_clause} WHERE trade_id = ?",
            values
        )
        conn.commit()
        logger.info(f"🔄 Trade updated: {trade_id}")
    except Exception as e:
        logger.error(f"❌ Error updating trade: {e}")
    finally:
        conn.close()


def get_open_trades(mode: str = "paper"):
    """Get all currently open trades."""
    conn = get_connection()
    try:
        df = pd.read_sql(
            "SELECT * FROM trades WHERE status = 'OPEN' AND mode = ?",
            conn, params=(mode,)
        )
        return df
    except Exception as e:
        logger.error(f"❌ Error fetching open trades: {e}")
        return pd.DataFrame()
    finally:
        conn.close()


def get_all_trades(mode: str = "paper", limit: int = 1000):
    """Get all trades (closed and open)."""
    conn = get_connection()
    try:
        df = pd.read_sql(
            "SELECT * FROM trades WHERE mode = ? ORDER BY created_at DESC LIMIT ?",
            conn, params=(mode, limit)
        )
        return df
    except Exception as e:
        logger.error(f"❌ Error fetching trades: {e}")
        return pd.DataFrame()
    finally:
        conn.close()


def save_signal(signal_data: dict):
    """Save a trading signal."""
    conn = get_connection()
    try:
        df = pd.DataFrame([signal_data])
        df.to_sql("signals", conn, if_exists="append", index=False)
        conn.commit()
    except Exception as e:
        logger.error(f"❌ Error saving signal: {e}")
    finally:
        conn.close()


def save_portfolio_snapshot(portfolio_data: dict):
    """Save current portfolio state."""
    conn = get_connection()
    try:
        df = pd.DataFrame([portfolio_data])
        df.to_sql("portfolio", conn, if_exists="append", index=False)
        conn.commit()
    except Exception as e:
        logger.error(f"❌ Error saving portfolio: {e}")
    finally:
        conn.close()


def get_portfolio_history(days: int = 30):
    """Get portfolio value history."""
    conn = get_connection()
    try:
        df = pd.read_sql(
            """SELECT * FROM portfolio 
               WHERE created_at >= datetime('now', ?) 
               ORDER BY created_at""",
            conn, params=(f"-{days} days",)
        )
        return df
    except Exception as e:
        logger.error(f"❌ Error fetching portfolio history: {e}")
        return pd.DataFrame()
    finally:
        conn.close()


def log_error(error_type: str, message: str, module: str = "", function: str = "", severity: str = "ERROR"):
    """Log an error to the database."""
    conn = get_connection()
    try:
        conn.execute(
            """INSERT INTO error_logs (error_type, error_message, module, function_name, severity)
               VALUES (?, ?, ?, ?, ?)""",
            (error_type, message, module, function, severity)
        )
        conn.commit()
    except Exception as e:
        logger.error(f"❌ Error logging error: {e}")
    finally:
        conn.close()


def save_news_sentiment(sentiment_data: dict):
    """Save news sentiment data."""
    conn = get_connection()
    try:
        df = pd.DataFrame([sentiment_data])
        df.to_sql("news_sentiment", conn, if_exists="append", index=False)
        conn.commit()
    except Exception as e:
        logger.error(f"❌ Error saving sentiment: {e}")
    finally:
        conn.close()


def get_daily_stats(date: str = None):
    """Get statistics for a specific day."""
    if not date:
        date = datetime.now().strftime("%Y-%m-%d")

    conn = get_connection()
    try:
        df = pd.read_sql(
            """SELECT 
                COUNT(*) as total_trades,
                SUM(CASE WHEN pnl > 0 THEN 1 ELSE 0 END) as winning_trades,
                SUM(CASE WHEN pnl < 0 THEN 1 ELSE 0 END) as losing_trades,
                SUM(pnl) as total_pnl,
                MAX(pnl) as best_trade,
                MIN(pnl) as worst_trade,
                AVG(pnl) as avg_pnl
               FROM trades 
               WHERE DATE(exit_time) = ? AND status = 'CLOSED'""",
            conn, params=(date,)
        )
        return df
    except Exception as e:
        logger.error(f"❌ Error fetching daily stats: {e}")
        return pd.DataFrame()
    finally:
        conn.close()


if __name__ == "__main__":
    # Test: run this file directly to create the database
    initialize_database()
    print("✅ Database created at:", DB_PATH)