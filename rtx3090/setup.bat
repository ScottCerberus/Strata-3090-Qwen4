@echo off
"%~dp0control\python\python.exe" -B "%~dp0control\setup_model.py" %*
set code=%errorlevel%
rem opened by a double click: keep the window so the message can be read
echo "%cmdcmdline%" | "%SystemRoot%\System32\find.exe" /i "%~nx0" >nul && pause
exit /b %code%
