@echo off
title AI Trading Bot - Dashboard
cd C:\TradingBot
echo ============================================
echo   AI TRADING BOT - DASHBOARD
echo ============================================
echo   Opening browser at: http://localhost:8501
echo   Press Ctrl+C to stop
echo ============================================
echo.
streamlit run src\dashboard\dashboard.py
pause