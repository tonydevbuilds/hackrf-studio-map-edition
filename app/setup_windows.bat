@echo off
REM One-time setup: creates (or updates) the "hackrf-studio" conda environment,
REM then offers a desktop icon (a Start menu entry is always added).
REM Run this from the Miniforge Prompt, or double-click it after installing Miniforge.
REM   setup_windows.bat --gpu   sets up HackRF Studio 2 GPU instead (environment-gpu.yml).
setlocal
cd /d "%~dp0"
set "HRS_ENV=hackrf-studio"
set "HRS_YML=environment.yml"
set "HRS_NAME=HackRF Studio 2"
set "HRS_ARG="
if /i "%~1"=="--gpu" ( set "HRS_ENV=hackrf-studio-gpu" & set "HRS_YML=environment-gpu.yml" & set "HRS_NAME=HackRF Studio 2 GPU" & set "HRS_ARG=--gpu" & set "HACKRF_STUDIO_EDITION=gpu" )
call :find_conda || goto :noconda
call "%CONDA_BAT%" env list | findstr /b /c:"%HRS_ENV% " >nul
if %errorlevel%==0 (
    echo Updating existing %HRS_ENV% environment...
    call "%CONDA_BAT%" env update -n %HRS_ENV% -f %HRS_YML% --prune
) else (
    echo Creating %HRS_ENV% environment. This downloads ~500 MB and takes a few minutes...
    call "%CONDA_BAT%" env create -f %HRS_YML%
)
if errorlevel 1 ( echo. & echo Setup failed. See the messages above. & pause & exit /b 1 )
call "%CONDA_BAT%" run -n %HRS_ENV% python tools\fix_qt_dll_conflict.py
echo.
echo Checking for a HackRF...
call "%CONDA_BAT%" run -n %HRS_ENV% hackrf_info
echo.
REM Desktop icon: asked here once; the app then doesn't ask again (Tools ^> Create desktop icon later).
choice /C YN /M "Create a desktop icon for %HRS_NAME%"
if errorlevel 2 ( set "HRS_DESK=--no-desktop" ) else ( set "HRS_DESK=--desktop" )
call "%CONDA_BAT%" run -n %HRS_ENV% python -m hackrf_studio.edition --shortcuts %HRS_DESK%
echo.
echo Setup finished. Start %HRS_NAME% from the Start menu (or the desktop icon),
echo or double-click run_windows.bat %HRS_ARG%
pause
exit /b 0

:find_conda
for %%P in ("%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\miniforge3" "%ProgramData%\miniforge3" "%USERPROFILE%\mambaforge" "%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%ProgramData%\radioconda" "%USERPROFILE%\radioconda") do (
    if exist "%%~P\condabin\conda.bat" ( set "CONDA_BAT=%%~P\condabin\conda.bat" & exit /b 0 )
)
where conda >nul 2>nul && ( set "CONDA_BAT=conda" & exit /b 0 )
exit /b 1

:noconda
echo Could not find conda. Install Miniforge first:
echo   https://github.com/conda-forge/miniforge/releases/latest  (Miniforge3-Windows-x86_64.exe)
pause
exit /b 1
