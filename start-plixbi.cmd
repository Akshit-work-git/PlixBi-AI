@echo off
setlocal EnableExtensions
cd /d "%~dp0"

set "PLIXBI_PYTHON="

rem Prefer the Python launcher when it has a registered Python 3 runtime.
where py.exe >nul 2>nul
if not errorlevel 1 (
  py.exe -3 -c "import sys" >nul 2>nul
  if not errorlevel 1 set "PLIXBI_PYTHON=py.exe -3"
)

rem Try the ordinary command, ignoring the Microsoft Store placeholder.
if not defined PLIXBI_PYTHON (
  if /I not "%~1"=="--help" start "" "%~dp0serve\static\index.html"
  where python.exe >nul 2>nul
  if not errorlevel 1 (
    python.exe -c "import sys" >nul 2>nul
    if not errorlevel 1 set "PLIXBI_PYTHON=python.exe"
  )
)

rem Fall back to standard per-user installations.
if not defined PLIXBI_PYTHON (
  for /d %%P in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
    if exist "%%~fP\python.exe" set "PLIXBI_PYTHON=%%~fP\python.exe"
  )
)

rem Packaged Windows apps can expose an isolated LOCALAPPDATA. Check the real user profile too.
if not defined PLIXBI_PYTHON (
  for /d %%P in ("%USERPROFILE%\AppData\Local\Programs\Python\Python3*") do (
    if exist "%%~fP\python.exe" set "PLIXBI_PYTHON=%%~fP\python.exe"
  )
)

if not defined PLIXBI_PYTHON (
  echo.
  echo [PlixBi] Python was not found. The PlixBi workspace is open.
  echo Open PlixBi chat to start the real on-device model automatically.
  echo Install Python later only if you want to connect a PlixBi Scratch checkpoint.
  echo.
  pause
  exit /b 0
)

echo.
echo  PLIXBI
echo  Local intelligence
echo  --------------------------------------------------
echo  Starting PlixBi and opening it in your browser...
echo  Press Ctrl+C to stop the server.
echo.

if "%PLIXBI_PYTHON%"=="py.exe -3" (
  py.exe -3 -m serve.launch %*
) else (
  "%PLIXBI_PYTHON%" -m serve.launch %*
)

if errorlevel 1 (
  echo.
  echo [PlixBi] Startup failed. The error is shown above.
  pause
  exit /b 1
)

echo.
echo [PlixBi] The server has stopped. Keep this window open while using PlixBi.
pause

endlocal

