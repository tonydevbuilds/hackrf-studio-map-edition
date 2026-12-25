@echo off
REM Starts HackRF Studio 2. Add  --sim  to start straight into the simulator.
REM First argument --gpu: HackRF Studio 2 GPU (the hackrf-studio-gpu environment; see setup_windows.bat --gpu).
setlocal
cd /d "%~dp0"
set "HRS_ENV=hackrf-studio"
set "HRS_GPU="
if /i "%~1"=="--gpu" ( set "HRS_ENV=hackrf-studio-gpu" & set "HACKRF_STUDIO_EDITION=gpu" & set "HRS_GPU=1" )
for %%P in ("%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\miniforge3" "%ProgramData%\miniforge3" "%USERPROFILE%\mambaforge" "%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%ProgramData%\radioconda" "%USERPROFILE%\radioconda") do (
    if exist "%%~P\condabin\conda.bat" ( set "CONDA_BAT=%%~P\condabin\conda.bat" & goto :found )
)
set "CONDA_BAT=conda"
:found
call "%CONDA_BAT%" activate %HRS_ENV% || ( echo Run setup_windows.bat first. & pause & exit /b 1 )
python tools\fix_qt_dll_conflict.py -q
if defined HRS_GPU ( python -m hackrf_studio %2 %3 %4 %5 %6 %7 %8 %9 ) else ( python -m hackrf_studio %* )
if errorlevel 1 pause
