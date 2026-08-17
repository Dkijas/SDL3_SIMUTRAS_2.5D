@echo off
setlocal
rem Run the demo with the existing software renderer (reference picture).
rem The trailing dot keeps %~dp0's backslash from escaping the quote.
cd /d "%~dp0."

if not exist "build\simutrans\simutrans.exe" (
	echo build\simutrans\simutrans.exe not found - build first, see BUILDING.md
	exit /b 1
)
if not exist "simutrans\pak\" (
	echo simutrans\pak not found - install pak64 there, see README.md
	exit /b 1
)

rem Clear every renderer variable by prefix so a leftover development
rem setting cannot silently change what this launcher runs.
for /f "delims==" %%v in ('set SIMUTRANS_ 2^>nul') do set "%%v="
for /f "delims==" %%v in ('set GPU3_ 2^>nul') do set "%%v="

set SIMUTRANS_RENDERER=software

rem The log records which renderer actually ran; attach it to any report.
if "%~1"=="" (
	"build\simutrans\simutrans.exe" -singleuser -set_basedir "%~dp0simutrans" -objects pak -debug 3 > simu-software.log 2>&1
) else (
	"build\simutrans\simutrans.exe" -singleuser -set_basedir "%~dp0simutrans" -objects pak -debug 3 -load "%~1" > simu-software.log 2>&1
)
endlocal
