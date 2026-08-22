@echo off
setlocal
rem The trailing backslash of %~dp0 would escape the closing quote, so the
rem dot is there on purpose - and the executable is named with its full path
rem rather than relied on being found in the current directory.
cd /d "%~dp0."

rem See Diagnostics-D3D12.bat. Quit normally or the summary is never written.
for /f "delims==" %%v in ('set SIMUTRANS_ 2^>nul') do set "%%v="
for /f "delims==" %%v in ('set GPU3_ 2^>nul') do set "%%v="

set SIMUTRANS_RENDERER=gpu3
set SIMUTRANS_GPU3_DRIVER=vulkan
rem The renderer has two selectable command schedulers and two frame paths.
rem The validated pair - "unified" and "late" - are now the build defaults, so
rem these two lines are belt and braces rather than a correction. They stay
rem because a package should state the configuration it was measured on
rem instead of inheriting whatever a future build happens to default to.
set GPU3_COMMAND_PATH=unified
set GPU3_FRAME_PATH=late
set SIMUTRANS_Q26_DIAG=1

if "%~1"=="" (
	"%~dp0simutrans.exe" -singleuser -objects pak/ -debug 3 > simu-vulkan-diagnostics.log 2>&1
) else (
	"%~dp0simutrans.exe" -singleuser -objects pak/ -debug 3 -load "%~1" > simu-vulkan-diagnostics.log 2>&1
)
endlocal
