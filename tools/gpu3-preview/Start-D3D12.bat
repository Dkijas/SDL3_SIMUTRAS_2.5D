@echo off
setlocal
rem The trailing backslash of %~dp0 would escape the closing quote, so the
rem dot is there on purpose - and the executable is named with its full path
rem rather than relied on being found in the current directory.
cd /d "%~dp0."

rem A preview must never inherit a development control. Every renderer variable
rem this build knows about is cleared first, by prefix rather than by name, so a
rem shell that has SIMUTRANS_Q28_CTL or an atlas-size stress left over from
rem something else cannot silently turn this into a negative-control run.
for /f "delims==" %%v in ('set SIMUTRANS_ 2^>nul') do set "%%v="
for /f "delims==" %%v in ('set GPU3_ 2^>nul') do set "%%v="

set SIMUTRANS_RENDERER=gpu3
set SIMUTRANS_GPU3_DRIVER=direct3d12
rem The renderer has two selectable command schedulers and two frame paths.
rem The validated pair - "unified" and "late" - are now the build defaults, so
rem these two lines are belt and braces rather than a correction. They stay
rem because a package should state the configuration it was measured on
rem instead of inheriting whatever a future build happens to default to.
set GPU3_COMMAND_PATH=unified
set GPU3_FRAME_PATH=late

rem The log is not optional noise: it is the only place that says which backend
rem was actually selected, and it is what a bug report should carry.
if "%~1"=="" (
	"%~dp0simutrans.exe" -singleuser -objects pak/ -debug 3 > simu-d3d12.log 2>&1
) else (
	"%~dp0simutrans.exe" -singleuser -objects pak/ -debug 3 -load "%~1" > simu-d3d12.log 2>&1
)
endlocal
