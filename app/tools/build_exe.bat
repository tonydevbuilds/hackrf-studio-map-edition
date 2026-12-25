@echo off
REM Builds a portable "HackRF Studio 2" folder with HackRF Studio 2.exe (and a zip of it).
REM Run after setup_windows.bat. Output: dist\HackRF Studio 2\  and  dist\HackRF-Studio-2-Windows.zip
setlocal
cd /d "%~dp0\.."
for %%P in ("%USERPROFILE%\miniforge3" "%LOCALAPPDATA%\miniforge3" "%ProgramData%\miniforge3" "%USERPROFILE%\mambaforge" "%USERPROFILE%\miniconda3" "%USERPROFILE%\anaconda3" "%ProgramData%\radioconda" "%USERPROFILE%\radioconda") do (
    if exist "%%~P\condabin\conda.bat" ( set "CONDA_BAT=%%~P\condabin\conda.bat" & goto :found )
)
set "CONDA_BAT=conda"
:found
call "%CONDA_BAT%" activate hackrf-studio || ( echo Run setup_windows.bat first. & pause & exit /b 1 )
python tools\fix_qt_dll_conflict.py -q
python -m pip install --upgrade "pyinstaller>=6.10" || ( pause & exit /b 1 )
pyinstaller --noconfirm --clean --distpath dist --workpath build packaging\hackrf_studio.spec || ( echo Build failed. & pause & exit /b 1 )
copy /y "packaging\READ ME FIRST.txt" "dist\HackRF Studio 2\" >nul
copy /y "HackRF_Frequency_Database.xlsx" "dist\HackRF Studio 2\" >nul
if exist "dist\HackRF-Studio-2-Windows.zip" del "dist\HackRF-Studio-2-Windows.zip"
powershell -NoProfile -Command "Compress-Archive -Path 'dist\HackRF Studio 2' -DestinationPath 'dist\HackRF-Studio-2-Windows.zip'"
echo.
echo Done:  %CD%\dist\HackRF Studio 2\HackRF Studio 2.exe
echo Zip :  %CD%\dist\HackRF-Studio-2-Windows.zip
if not "%1"=="--no-pause" pause
