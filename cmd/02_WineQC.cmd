@echo off
setlocal
if not exist "%~dp0..\outputs\app\WineQC.html" (
 echo WineQC.html is missing. Extract the full package before launching.
 pause
 exit /b 1
)
start "" "%~dp0..\outputs\app\WineQC.html"
