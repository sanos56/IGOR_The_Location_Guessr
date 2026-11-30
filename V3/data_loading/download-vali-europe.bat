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

"%VALI%" download --country europe
set "RESULT=%ERRORLEVEL%"
if "%RESULT%"=="100" set "RESULT=0"

if not "%RESULT%"=="0" (
    echo Vali download exited with code %RESULT%.
) else (
    echo Vali Europe download completed.
)

pause
exit /b %RESULT%
