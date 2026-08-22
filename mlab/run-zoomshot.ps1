# Zoomshot ladder runner for the rebase worktree (harness binary).
param(
    [string]$Renderer = "software",
    [string]$Driver = "",
    [string]$Save = "tutorial64.sve",
    [Parameter(Mandatory=$true)][string]$OutDir,
    [string]$Night = '',
    [string]$ExtraArgs = '',
    [string]$Q40 = '',
    [string]$R3 = '',
    [string]$Prof = '',
    [string]$Order = '',
    [switch]$Ovl,
    [string]$Pak = 'pak',
    [int]$TimeoutMin = 20
)
$wt = "C:\Users\Victor\dev\_wt\gpu3-cut09a"
Set-Location $wt
New-Item -ItemType Directory -Force $OutDir | Out-Null
Get-ChildItem env: | Where-Object {$_.Name -like 'SIMUTRANS_*' -or $_.Name -like 'GPU3_*' -or $_.Name -like 'Q12_*'} | ForEach-Object { Remove-Item "env:$($_.Name)" }
$env:SIMUTRANS_RENDERER = $Renderer
if ($Driver -ne "") { $env:SIMUTRANS_GPU3_DRIVER = $Driver }
$env:SIMUTRANS_GPU3_SHADERS = "$wt\src\simutrans\display\shaders\compiled"
$env:Q12_ZOOMSHOT = $OutDir
if ($Night -ne '') { $env:Q12_NIGHT = $Night }
$env:Q12_CAPTURE = '1'
if ($Q40 -ne '') { $env:SIMUTRANS_Q40_DIRTY = $Q40 }
if ($R3 -ne '') { $env:GPU3_R3_MODE = $R3 }
if ($Prof -ne '') { $env:GPU3_PROF = $Prof }
if ($Order -ne '') { $env:SIMUTRANS_Q4B_ORDER = $Order }
if ($Order -ne '') { $env:SIMUTRANS_Q26_4B_PROG = ($Order -replace 'order\.csv','prog.txt') }
if ($Ovl) { $env:SIMUTRANS_Q26_4B_OVL = '1' }
if ($env:ZS_STATIC -eq '1') { $env:Q12_STATIC = '1' }
if ($env:ZS_RECDUMP -eq '1') { $env:SIMUTRANS_Q4B_RECDUMP = "$OutDir/recdump.csv" }
if ($env:ZS_CLIPLOG -eq '1') { $env:SIMUTRANS_Q4B_CLIPLOG = "$OutDir/cliplog.txt" }
if ($env:ZS_PRESENT) { $env:SIMUTRANS_GPU3_PRESENT = $env:ZS_PRESENT }
if ($env:ZS_CLIPREJ -eq '1') { $env:SIMUTRANS_Q6_CLIPREJ = "$OutDir/cliprej.csv" }
if ($env:ZS_RECBOX) { $env:SIMUTRANS_Q4B_RECBOX = $env:ZS_RECBOX; $env:SIMUTRANS_Q4B_RECDUMP = "$OutDir/recdump.csv" }
if ($env:ZS_RECFRAME) { $env:SIMUTRANS_Q4B_RECFRAME = $env:ZS_RECFRAME }
if ($env:ZS_UPLOG -eq '1') { $env:SIMUTRANS_Q6_UPLOG = "$OutDir/uplog.csv" }
if ($env:ZS_ATLASDUMP -eq '1') { $env:SIMUTRANS_Q6_ATLASDUMP = '1' }
if ($env:ZS_4BCTL) { $env:SIMUTRANS_Q26_4B_CTL = $env:ZS_4BCTL }
if ($env:ZS_SNAP) { $env:SIMUTRANS_GPU3_SNAPSHOT = $env:ZS_SNAP }
if ($env:ZS_TRACE -eq '1') { $env:SIMUTRANS_GPU3_TRACE = '1' }
if ($env:ZS_ATLAS) { $env:SIMUTRANS_GPU3_ATLAS_SIZE = $env:ZS_ATLAS }
if ($env:ZS_CTL) { $env:SIMUTRANS_GPU3_CONTROL = $env:ZS_CTL }
if ($env:ZS_TRACEWIN) { $env:SIMUTRANS_GPU3_TRACE_WIN = $env:ZS_TRACEWIN }
if ($env:ZS_CYCLES) { $env:Q12_ZOOM_CYCLES = $env:ZS_CYCLES }
if ($env:ZS_PLAN -eq '1') { $env:SIMUTRANS_Q7_PLAN = "$OutDir/plan.csv" }
if ($env:ZS_PLANLEVEL) { $env:SIMUTRANS_Q7_PLANLEVEL = $env:ZS_PLANLEVEL }
if ($env:ZS_PLANCMDS -eq '1') { $env:SIMUTRANS_Q7_PLANCMDS = '1' }
if ($env:ZS_CAP) { $env:SIMUTRANS_Q26_CAP = $env:ZS_CAP }
# CUT-08 probe pass-throughs.
if ($env:ZS_C8)      { $env:SIMUTRANS_C8 = $env:ZS_C8 }
if ($env:ZS_C8BENCH) { $env:SIMUTRANS_C8_BENCH = $env:ZS_C8BENCH }
if ($env:ZS_C8LEVEL) { $env:SIMUTRANS_C8_LEVEL = $env:ZS_C8LEVEL }
if ($env:ZS_C8WARM)  { $env:SIMUTRANS_C8_WARM = $env:ZS_C8WARM }
if ($env:ZS_C8FENCE) { $env:SIMUTRANS_C8_FENCE = $env:ZS_C8FENCE }
if ($env:ZS_C8CTL)   { $env:SIMUTRANS_C8_CONTROL = $env:ZS_C8CTL }
# CUT-09A 17: the readback positive control needs a pass-through, because the
# runner wipes every SIMUTRANS_* variable before it starts.
if ($env:ZS_RB)      { $env:SIMUTRANS_GPU3_PRESENT_READBACK = $env:ZS_RB }
# CUT-09A 42: the forced-round-trip control needs the same pass-through.
if ($env:ZS_Q5CTL)   { $env:SIMUTRANS_Q26_Q5_CTL = $env:ZS_Q5CTL }
$env:SIMUTRANS_Q30_DIR = $OutDir
$env:SIMUTRANS_Q30_TAG = 'cap'
$env:SIMUTRANS_Q16A_DIR = $OutDir
$env:SIMUTRANS_Q16A_TAG = 'cap'
$log = "$OutDir\run.log"
$argl = @('-singleuser','-set_basedir',"$wt\basedir",'-objects',$Pak,'-debug','2','-load',$Save)
if ($ExtraArgs -ne '') { $argl += $ExtraArgs.Split(' ') }
# CUT-09A: the A/B needs to alternate two binaries inside one session, so the
# executable is selectable. ZS_EXE takes a full path; anything else is a build
# directory inside this worktree.
$exe = if ($env:ZS_EXE) { $env:ZS_EXE } else { "$wt\build-harness\simutrans\simutrans.exe" }
$p = Start-Process -FilePath $exe -ArgumentList $argl -RedirectStandardOutput "$log.out" -RedirectStandardError $log -PassThru
$null = $p.Handle
"PID=$($p.Id) zoomshot $Renderer/$Driver $Save -> $OutDir"
$deadline = (Get-Date).AddMinutes($TimeoutMin)
while (-not $p.HasExited -and (Get-Date) -lt $deadline) { Start-Sleep -Seconds 5 }
if ($p.HasExited) { "EXITED code=$($p.ExitCode)" } else { Stop-Process -Id $p.Id -Force; "DEADLINE-STOPPED by session PID" }
(Select-String -Path $log -Pattern "zoomshot level" -ErrorAction SilentlyContinue | Measure-Object).Count
