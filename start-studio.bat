@echo off
cd /d "%~dp0"
if not exist .venv\ready (
  echo First run: installing. This downloads several GB.
  python -m venv .venv || goto fail
  .venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 || goto fail
  .venv\Scripts\python -m pip install -r requirements.txt || goto fail
  echo ok> .venv\ready
)
start "" cmd /c "timeout /t 20 >nul & start http://127.0.0.1:8000/#app"
.venv\Scripts\python server.py || goto fail
exit /b
:fail
echo Something went wrong. Copy the messages above.
pause
