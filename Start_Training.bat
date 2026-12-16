@echo off
title Reaper 1.1.0 Pro - 1-Click GPU Trainer (GTX 1650)
color 0B
cd /d "%~dp0"

echo ================================================================
echo      REAPER 1.1.0 PRO - 1-CLICK PORTABLE TRAINING (PC GPU)
echo ================================================================
echo.

if not exist "reaper.exe" goto :NO_EXE

set "CONDA_ACTIVATE="
if exist "C:\Users\rkbro\miniconda3\Scripts\activate.bat" set "CONDA_ACTIVATE=C:\Users\rkbro\miniconda3\Scripts\activate.bat"
if not defined CONDA_ACTIVATE if exist "%USERPROFILE%\miniconda3\Scripts\activate.bat" set "CONDA_ACTIVATE=%USERPROFILE%\miniconda3\Scripts\activate.bat"
if not defined CONDA_ACTIVATE if exist "%LOCALAPPDATA%\miniconda3\Scripts\activate.bat" set "CONDA_ACTIVATE=%LOCALAPPDATA%\miniconda3\Scripts\activate.bat"
if not defined CONDA_ACTIVATE if exist "C:\ProgramData\miniconda3\Scripts\activate.bat" set "CONDA_ACTIVATE=C:\ProgramData\miniconda3\Scripts\activate.bat"

if not defined CONDA_ACTIVATE goto :NO_CONDA

call "%CONDA_ACTIVATE%"
call conda activate reaper

echo [OK] GTX 1650 Environment Ready! High-Depth Pro Training shuru hocche...
echo [TIP] Jekono somoy bondho korte chaile Ctrl+C chapo.
echo.

python training\train_reaper.py --dir .

echo.
pause
exit /b 0

:NO_EXE
color 0C
echo [ERROR] Ei folder-e reaper.exe file-ti nei!
echo GitHub Actions theke Reaper-1.1.0-Pro-Windows-EXE download kore ei folder-e rakho.
echo.
pause
exit /b 1

:NO_CONDA
color 0C
echo [ERROR] Miniconda khuje pawa jayni!
echo.
pause
exit /b 1
