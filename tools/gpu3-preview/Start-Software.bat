@echo off
setlocal
rem The trailing backslash of %~dp0 would escape the closing quote, so the
rem dot is there on purpose - and the executable is named with its full path
rem rather than relied on being found in the current directory.
cd /d "%~dp0."

rem The reference renderer. The clearing loop matters most here: a leftover
rem SIMUTRANS_GPU3_* would be harmless, but a leftover SIMUTRANS_RENDERER=gpu3
rem would make this launcher quietly run the thing it is supposed to be
rem compared against.
for /f "delims==" %%v in ('set SIMUTRANS_ 2^>nul') do set "%%v="
for /f "delims==" %%v in ('set GPU3_ 2^>nul') do set "%%v="

set SIMUTRANS_RENDERER=software

if "%~1"=="" (
	"%~dp0simutrans.exe" -singleuser -objects pak/ -debug 3 > simu-software.log 2>&1
) else (
	"%~dp0simutrans.exe" -singleuser -objects pak/ -debug 3 -load "%~1" > simu-software.log 2>&1
)
endlocal
