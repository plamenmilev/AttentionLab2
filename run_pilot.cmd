@echo off
chcp 65001 >nul
REM Пълно пускане на пилота на вариант 2: снимка, сверка, контролно възпроизвеждане, пилот, сравнителна таблица.
setlocal
cd /d "%~dp0"
if exist ".venv\Scripts\activate.bat" call .venv\Scripts\activate.bat

python -m attentionlab2.snapshot ensure || goto :error
python -m attentionlab2.control || goto :error
python run_experiments.py --pilot || goto :error
echo.
echo Готово. Сравнителната таблица е в outputs\вариант2\В2_сравнителна_таблица.md (и .xlsx).
goto :eof

:error
echo.
echo Пускането спря. Провери съобщението по-горе.
exit /b 1
