@echo off
chcp 65001 >nul
REM Еднократна настройка: виртуална среда + пакети за AttentionLab2.
setlocal
cd /d "%~dp0"

if not exist ".venv" (
    echo Създаване на виртуална среда...
    python -m venv .venv || goto :error
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip || goto :error
python -m pip install -r requirements.txt || goto :error
echo.
echo Готово. Пилотът се пуска с run_pilot.cmd
goto :eof

:error
echo.
echo Настройката се провали. Провери съобщението по-горе.
exit /b 1
