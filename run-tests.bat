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

rem The automated-tests scenario is versioned in tests\ of this repository.
rem Install/refresh it inside the pakset before running: a stale copy left
rem inside the pakset would silently run an older, smaller test list.
if not exist "simutrans\pak\scenario\automated-tests\" mkdir "simutrans\pak\scenario\automated-tests"
copy /y "tests\scenario.nut"     "simutrans\pak\scenario\automated-tests\" >nul
copy /y "tests\all_tests.nut"    "simutrans\pak\scenario\automated-tests\" >nul
copy /y "tests\test_helpers.nut" "simutrans\pak\scenario\automated-tests\" >nul
copy /y "tests\*.sve"            "simutrans\pak\scenario\automated-tests\" >nul
if exist "simutrans\pak\scenario\automated-tests\tests\" rmdir /s /q "simutrans\pak\scenario\automated-tests\tests"
xcopy /e /i /y "tests\tests" "simutrans\pak\scenario\automated-tests\tests" >nul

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
