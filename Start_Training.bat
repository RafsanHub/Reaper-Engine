@echo off
title Reaper 1.0.0 - 1-Click GPU Trainer (GTX 1650)
color 0B
cd /d "%~dp0"

echo ================================================================
echo       REAPER 1.0.0 - 1-CLICK PORTABLE TRAINING (PC GPU)
echo ================================================================
echo.

if not exist "reaper.exe" (
    color 0C
    echo [ERROR] Ei folder-e "reaper.exe" file-ti nei!
    echo.
    echo Koronio:
    echo   1. GitHub Actions -> "Reaper-1.0.0-Windows-EXE" download kore unzip koro.
    echo   2. "reaper.exe" copy kore ei folder-e (%~dp0) rakho.
    echo   3. Tarpor abar Start_Training.bat double-click koro!
    echo.
    pause
    exit /b 1
)

set "CONDA_ACTIVATE="
if exist "C:\Users\rkbro\miniconda3\Scripts\activate.bat" set "CONDA_ACTIVATE=C:\Users\rkbro\miniconda3\Scripts\activate.bat"
if not defined CONDA_ACTIVATE if exist "%USERPROFILE%\miniconda3\Scripts\activate.bat" set "CONDA_ACTIVATE=%USERPROFILE%\miniconda3\Scripts\activate.bat"
if not defined CONDA_ACTIVATE if exist "%LOCALAPPDATA%\miniconda3\Scripts\activate.bat" set "CONDA_ACTIVATE=%LOCALAPPDATA%\miniconda3\Scripts\activate.bat"
if not defined CONDA_ACTIVATE if exist "C:\ProgramData\miniconda3\Scripts\activate.bat" set "CONDA_ACTIVATE=C:\ProgramData\miniconda3\Scripts\activate.bat"

if not defined CONDA_ACTIVATE (
    color 0C
    echo [ERROR] Miniconda khuje pawa jayni!
    pause
    exit /b 1
)

call "%CONDA_ACTIVATE%"
call conda activate reaper

echo [OK] GTX 1650 Environment Ready! Training shuru hocche...
echo [TIP] Jekono somoy bondho korte chaile Ctrl+C chapo (Auto-Save hobe).
echo.

python training\train_reaper.py --dir "%~dp0"

echo.
pause
