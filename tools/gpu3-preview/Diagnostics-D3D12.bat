@echo off
setlocal
rem The trailing backslash of %~dp0 would escape the closing quote, so the
rem dot is there on purpose - and the executable is named with its full path
rem rather than relied on being found in the current directory.
cd /d "%~dp0."

rem Same as Start-D3D12, with the renderer's own end-of-run summary switched on.
rem It is a report, not a control: it changes no drawing and no state, it only
rem makes the run print what it did. Use it when a bug report needs numbers.
rem
rem The summary is written at the end, so QUIT NORMALLY - closing the window
rem with the X is fine, killing the process is not.
for /f "delims==" %%v in ('set SIMUTRANS_ 2^>nul') do set "%%v="
for /f "delims==" %%v in ('set GPU3_ 2^>nul') do set "%%v="

set SIMUTRANS_RENDERER=gpu3
set SIMUTRANS_GPU3_DRIVER=direct3d12
rem The renderer has two selectable command schedulers and two frame paths, and
rem the DEFAULT of each is the legacy one. Everything that was validated -
rem Q26 through Q30.1, every capture, every negative control - ran on "unified"
rem and "late". The defaults are the older code and are not what the
rem pixel-identity claim was measured on, so a preview asks for the validated
rem pair by name rather than inheriting whatever the build falls back to.
set GPU3_COMMAND_PATH=unified
set GPU3_FRAME_PATH=late
set SIMUTRANS_Q26_DIAG=1

if "%~1"=="" (
	"%~dp0simutrans.exe" -singleuser -objects pak/ -debug 3 > simu-d3d12-diagnostics.log 2>&1
) else (
	"%~dp0simutrans.exe" -singleuser -objects pak/ -debug 3 -load "%~1" > simu-d3d12-diagnostics.log 2>&1
)
endlocal
