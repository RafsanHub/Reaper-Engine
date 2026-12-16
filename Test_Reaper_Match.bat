@echo off
title Reaper 1.1.0 Pro Arena - New NNUE vs Old HCE
color 0A
cd /d "%~dp0"

echo ================================================================
echo      REAPER 1.1.0 PRO ARENA: NEW NNUE vs OLD PHASE-1 HCE
echo ================================================================
echo.

if not exist "reaper.exe" goto :NO_EXE
if not exist "reaper.rnue" goto :NO_NET

set "CONDA_ACTIVATE="
if exist "C:\Users\rkbro\miniconda3\Scripts\activate.bat" set "CONDA_ACTIVATE=C:\Users\rkbro\miniconda3\Scripts\activate.bat"
if not defined CONDA_ACTIVATE if exist "%USERPROFILE%\miniconda3\Scripts\activate.bat" set "CONDA_ACTIVATE=%USERPROFILE%\miniconda3\Scripts\activate.bat"
if not defined CONDA_ACTIVATE if exist "%LOCALAPPDATA%\miniconda3\Scripts\activate.bat" set "CONDA_ACTIVATE=%LOCALAPPDATA%\miniconda3\Scripts\activate.bat"
if not defined CONDA_ACTIVATE if exist "C:\ProgramData\miniconda3\Scripts\activate.bat" set "CONDA_ACTIVATE=C:\ProgramData\miniconda3\Scripts\activate.bat"

if not defined CONDA_ACTIVATE goto :NO_CONDA

call "%CONDA_ACTIVATE%"
call conda activate reaper

python training\test_match.py .
echo.
pause
exit /b 0

:NO_EXE
color 0C
echo [ERROR] reaper.exe pawa jayni!
pause
exit /b 1

:NO_NET
color 0C
echo [ERROR] reaper.rnue pawa jayni! Agey training chalao.
pause
exit /b 1

:NO_CONDA
color 0C
echo [ERROR] Miniconda pawa jayni!
pause
exit /b 1
