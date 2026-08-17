@echo off
setlocal
rem Run the full automated regression suite (286 cases) with the software
rem renderer. Needs pak64 at simutrans\pak. The game window stays open when
rem the suite is done; success is the line "Tests completed successfully"
rem in simu-tests.log (this script checks for it after you close the game).
cd /d "%~dp0."

if not exist "build\simutrans\simutrans.exe" (
	echo build\simutrans\simutrans.exe not found - build first, see BUILDING.md
	exit /b 1
)
if not exist "simutrans\pak\" (
	echo simutrans\pak not found - install pak64 there, see README.md
	exit /b 1
)

for /f "delims==" %%v in ('set SIMUTRANS_ 2^>nul') do set "%%v="
for /f "delims==" %%v in ('set GPU3_ 2^>nul') do set "%%v="
set SIMUTRANS_RENDERER=software

"build\simutrans\simutrans.exe" -set_basedir "%~dp0simutrans" -objects pak -scenario automated-tests -debug 2 -lang en -fps 100 > simu-tests.log 2>&1

findstr /c:"Tests completed successfully" simu-tests.log >nul && (
	echo SUITE PASSED - see simu-tests.log
) || (
	echo Success line not found - inspect simu-tests.log
)
endlocal
