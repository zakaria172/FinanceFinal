@echo off
rem Change directory to the project root (one level up from tests/)
cd /d "%~dp0.."

echo Current Directory: %CD%

echo Activate virtual environment...
if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
) else (
    echo Virtual environment not found at .venv. Using global python...
)

echo Running tests...
rem Set PYTHONPATH to ensure src module is found
set PYTHONPATH=%PYTHONPATH%;.
python -m pytest tests -v

if %errorlevel% neq 0 (
    echo Tests failed with error code %errorlevel%
) else (
    echo All tests passed!
)
pause
