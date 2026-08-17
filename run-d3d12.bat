@echo off
setlocal
rem Run the demo with the GPU renderer on Direct3D 12.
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

set SIMUTRANS_RENDERER=gpu3
set SIMUTRANS_GPU3_DRIVER=direct3d12
set SIMUTRANS_GPU3_SHADERS=%~dp0src\simutrans\display\shaders\compiled
rem The validated scheduler/frame pair is the build default since the last
rem preview; setting it explicitly keeps the launcher meaningful even in a
rem shell where something else was exported.
set GPU3_COMMAND_PATH=unified
set GPU3_FRAME_PATH=late

rem The log is the only place that says which device and backend really ran.
if "%~1"=="" (
	"build\simutrans\simutrans.exe" -singleuser -set_basedir "%~dp0simutrans" -objects pak -debug 3 > simu-d3d12.log 2>&1
) else (
	"build\simutrans\simutrans.exe" -singleuser -set_basedir "%~dp0simutrans" -objects pak -debug 3 -load "%~1" > simu-d3d12.log 2>&1
)
endlocal
