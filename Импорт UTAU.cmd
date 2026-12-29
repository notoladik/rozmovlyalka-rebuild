@echo off
setlocal
set "PYTHONDONTWRITEBYTECODE=1"
set "PYTHONW=%LocalAppData%\Programs\Python\Python310\pythonw.exe"
if exist "%PYTHONW%" (
    start "" "%PYTHONW%" "%~dp0tools\utau_import_gui.pyw"
    exit /b
)
where pyw.exe >nul 2>nul
if not errorlevel 1 (
    start "" pyw.exe -3.10 "%~dp0tools\utau_import_gui.pyw"
    exit /b
)
echo Python 3.10 with Tkinter is required to open the UTAU importer.
pause
