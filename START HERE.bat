@echo off
title HackRF Studio Map Edition
setlocal
cd /d "%~dp0"
if not exist "app\hackrf_studio\__main__.py" goto :notunzipped
if not exist "tools\micromamba.exe" goto :notunzipped
set "HOME_DIR=%LOCALAPPDATA%\HackRFStudioWisconsin"
set "MAMBA_ROOT_PREFIX=%HOME_DIR%\parts"
set "ENVDIR=%HOME_DIR%\env-gpu"
set "HACKRF_STUDIO_EDITION=gpu"
set "CONDA_OVERRIDE_CUDA=12.9"
set "MM=%~dp0tools\micromamba.exe"
set "PYTHONNOUSERSITE=1"
if exist "%HOME_DIR%\ready-gpu.txt" goto :map

echo.
echo   First start only: getting the parts it needs from the internet.
echo   About 800 MB. This can take 10 to 25 minutes. Leave this window open.
echo.
if not exist "%HOME_DIR%" mkdir "%HOME_DIR%"
if exist "%ENVDIR%" rmdir /s /q "%ENVDIR%"
echo   Step 1 of 3: radio and graphics card parts...
"%MM%" create -y -q -p "%ENVDIR%" -f "tools\parts-gpu.yml"
if errorlevel 1 goto :failed
echo   Step 2 of 3: screen and map parts...
"%ENVDIR%\python.exe" -m pip install -q --no-warn-script-location --disable-pip-version-check "PySide6>=6.6" "pyqtgraph>=0.13.7" "sounddevice>=0.4.6" "sgp4>=2.22" "pyserial>=3.5" "nvidia-ml-py>=12"
if errorlevel 1 goto :failed
echo   Step 3 of 3: finishing...
call :paths
pushd app
"%ENVDIR%\python.exe" tools\fix_qt_dll_conflict.py -q
popd
echo ready> "%HOME_DIR%\ready-gpu.txt"

:map
set "MAPS=%USERPROFILE%\Documents\HackRF Studio\Maps"
if exist "%MAPS%\wisconsin\pack.json" goto :urh
echo   Putting the Wisconsin map in place...
xcopy "map\wisconsin" "%MAPS%\wisconsin\" /E /I /Q /Y >nul
if errorlevel 1 echo   The map could not be copied. The program will open without it.

:urh
set "URHDIR=%HOME_DIR%\env-urh"
if exist "%HOME_DIR%\ready-urh.txt" goto :go
echo   Adding Universal Radio Hacker, for taking apart signals. One time, a few minutes...
if exist "%URHDIR%" rmdir /s /q "%URHDIR%"
"%MM%" create -y -q -p "%URHDIR%" -f "tools\parts-urh.yml"
if errorlevel 1 goto :nourh
"%URHDIR%\python.exe" -m pip install -q --no-warn-script-location --disable-pip-version-check --only-binary=:all: "urh==2.10.0" "PyQt6==6.10.*" "PyQt6-Qt6==6.10.*"
if errorlevel 1 goto :nourh
echo ready> "%HOME_DIR%\ready-urh.txt"
goto :go
:nourh
echo   Radio Hacker could not be added just now. HackRF Studio will still open,
echo   and START HERE will try again next time.

:go
if exist "%HOME_DIR%\ready-urh.txt" set "HACKRF_STUDIO_URH=%HOME_DIR%\env-urh\python.exe"
echo.
nvidia-smi -L >nul 2>nul
if errorlevel 1 echo   No NVIDIA card or driver found. It will run on the processor instead.
echo   Opening HackRF Studio. Keep this window open while you use it.
call :paths
cd app
"%ENVDIR%\python.exe" -m hackrf_studio %*
if errorlevel 1 goto :crashed
exit /b 0

:paths
set "CONDA_PREFIX=%ENVDIR%"
set "PATH=%ENVDIR%;%ENVDIR%\Library\mingw-w64\bin;%ENVDIR%\Library\usr\bin;%ENVDIR%\Library\bin;%ENVDIR%\Scripts;%PATH%"
exit /b 0

:notunzipped
echo.
echo   The files are still inside the zip.
echo   Close this window. Right-click the zip file, choose "Extract All",
echo   open the new folder, and double-click START HERE again.
echo.
pause
exit /b 1

:failed
echo.
echo   Something could not be downloaded. Check the internet connection
echo   and double-click START HERE again. If it stops again, send Claude
echo   a picture of this window.
echo.
pause
exit /b 1

:crashed
echo.
echo   HackRF Studio closed with an error. Send Claude a picture of this window.
echo.
pause
exit /b 1
