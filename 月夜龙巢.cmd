@echo off
setlocal
set "viewer=%~dp0build\vs\Release\dragon.exe"
if not exist "%viewer%" set "viewer=%~dp0build\windows\Release\dragon.exe"
if not exist "%viewer%" (
    echo Build the Release viewer first. See README.md for the CMake commands.
    pause
    exit /b 1
)
"%viewer%" --scene "%~dp0assets\scenes\moonlit-eyrie\eyrie.gltf" --mode hybrid --width 1600 --height 900 --hide-panel %*
if errorlevel 1 pause
