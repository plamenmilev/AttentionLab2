@echo off
chcp 65001 >nul
REM Пуска интерфейса на прототипа в браузъра.
setlocal
cd /d "%~dp0.."
set PYTHONDONTWRITEBYTECODE=1
dss\.venv\Scripts\python -B -m streamlit run dss\app.py
