@echo off
chcp 65001 >nul
REM Еднократна настройка на прототипа: отделна виртуална среда dss\.venv.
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
echo Готово. Следва: dss\.venv\Scripts\python -B -m dss.build_params (от папката AttentionLab2)
goto :eof
:error
echo Настройката се провали. Провери съобщението по-горе.
exit /b 1
