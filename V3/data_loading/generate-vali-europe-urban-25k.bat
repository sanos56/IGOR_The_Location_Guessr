@echo off
setlocal
cd /d "%~dp0"
set "VALI=%USERPROFILE%\.dotnet\tools\vali.exe"

if not exist "%VALI%" (
    echo Vali was not found at "%VALI%".
    echo Run setup-vali.ps1 first.
    pause
    exit /b 1
)

"%VALI%" generate --file "%~dp0Vali-Europe-Urban-25k.json"
set "RESULT=%ERRORLEVEL%"
if "%RESULT%"=="100" set "RESULT=0"

if not "%RESULT%"=="0" (
    echo Vali urban map generation exited with code %RESULT%.
) else (
    echo Expected output: "%~dp0Vali-Europe-Urban-25k-locations.json"
)

pause
exit /b %RESULT%
